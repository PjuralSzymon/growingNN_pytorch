"""How much an action should grow or shrink a layer, measured on a batch of simulation data.

Shrinking changes the network's output at once, so its amount is measured: the largest cut that
keeps the loss on the batch within a tolerance (`Calibration.loss`, `smallest_passing`).

Growing is function-preserving, so there is nothing to measure at once. Its amount comes from how
full the layer is (`grow_factor`): the effective rank of the layer's outputs over its width, scaled
down when the loss pushes on this layer less than on the others.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.fx as fx
import torch.nn as nn

from growingnn.core import config
from growingnn.core.config import PASSTHROUGH_MODULES_TO_UPDATE
from growingnn.core.logger import logger
from growingnn.utils.fx import NodeTypeChecker

_CHUNK = 256
_MEASURED_MODULES = (nn.Linear, nn.Conv2d)


def _device(gm: nn.Module) -> torch.device:
    param = next(gm.parameters(), None)
    return param.device if param is not None else torch.device("cpu")


@dataclass
class Calibration:
    """A fixed batch of simulation training data and the loss to measure on it."""

    inputs: torch.Tensor
    targets: torch.Tensor
    criterion: nn.Module

    @staticmethod
    def from_config(running_config) -> "Calibration | None":
        """Batch from the calibration loader (the training data), else from the simulation training
        loader; None when there is no loader or criterion."""
        loader = getattr(running_config, "calibration_loader", None)
        if loader is None:
            loader = getattr(running_config, "sim_train_loader", None)
        criterion = getattr(running_config, "criterion", None)
        if loader is None or criterion is None:
            return None
        cached = getattr(running_config, "_calibration_cache", None)
        if cached is not None and cached[0] is loader and cached[1].criterion is criterion:
            return cached[1]
        inputs, targets, count = [], [], 0
        for batch_inputs, batch_targets in loader:
            inputs.append(batch_inputs)
            targets.append(batch_targets)
            count += len(batch_inputs)
            if count >= config.AMOUNT_CALIBRATION_SAMPLES:
                break
        if not inputs:
            return None
        limit = config.AMOUNT_CALIBRATION_SAMPLES
        calibration = Calibration(torch.cat(inputs)[:limit], torch.cat(targets)[:limit], criterion)
        running_config._calibration_cache = (loader, calibration)
        return calibration

    def enough_to_measure_cuts(self) -> bool:
        """True when the batch is large enough to pick a shrink amount from its loss."""
        return len(self.inputs) >= config.AMOUNT_MIN_CALIBRATION_SAMPLES

    def chunks(self, device: torch.device):
        for start in range(0, len(self.inputs), _CHUNK):
            yield (self.inputs[start:start + _CHUNK].to(device),
                   self.targets[start:start + _CHUNK].to(device))

    def loss(self, gm: nn.Module) -> float:
        """Mean loss of *gm* on the batch, in evaluation mode."""
        device = _device(gm)
        was_training = gm.training
        gm.eval()
        total = 0.0
        try:
            with torch.no_grad():
                for inputs, targets in self.chunks(device):
                    total += float(self.criterion(gm(inputs), targets)) * len(inputs)
        finally:
            gm.train(was_training)
        return total / len(self.inputs)


def smallest_passing(low: int, high: int, passes: Callable[[int], bool]) -> int:
    """Smallest value in [low, high] that passes, assuming *high* passes and passing is monotone."""
    while low < high:
        middle = (low + high) // 2
        if passes(middle):
            high = middle
        else:
            low = middle + 1
    return low


@dataclass
class LayerStatistics:
    width: int
    fullness: float | None  # effective rank of the outputs / width; None with too few observations
    pressure: float         # this layer's gradient/weight ratio over the mean of all layers
    importance: torch.Tensor  # per unit: |output x gradient of the loss w.r.t. the output|


class _Recorder(fx.Interpreter):
    def __init__(self, gm: fx.GraphModule, wanted: set[fx.Node]):
        super().__init__(gm)
        self.wanted = wanted
        self.values: dict[fx.Node, torch.Tensor] = {}

    def run_node(self, n: fx.Node):
        out = super().run_node(n)
        if n in self.wanted and torch.is_tensor(out):
            self.values[n] = out
            # Later in-place operations (ReLU(inplace=True), +=) then change the copy, not the
            # recorded value, so its gradient stays available.
            return out.clone()
        return out


def _output_chain(gm: fx.GraphModule, node: fx.Node) -> list[fx.Node]:
    """*node* followed by the normalization and activation nodes that only it feeds."""
    chain = [node]
    while len(chain[-1].users) == 1:
        user = next(iter(chain[-1].users))
        is_norm = user.op == "call_module" and isinstance(
            gm.get_submodule(user.target), PASSTHROUGH_MODULES_TO_UPDATE)
        is_activation = (NodeTypeChecker.is_passthrough(gm, user)
                         and not NodeTypeChecker.is_flatten_node(user, gm)
                         and not NodeTypeChecker.is_pool_node(user, gm))
        if not (is_norm or is_activation):
            break
        chain.append(user)
    return chain


def _effective_rank(second_moment: torch.Tensor, total: torch.Tensor, count: int) -> float:
    """Number of directions the outputs span: exp of the entropy of their variance spectrum."""
    mean = total / count
    covariance = second_moment / count - torch.outer(mean, mean)
    spectrum = torch.linalg.eigvalsh(covariance).clamp(min=0)
    if float(spectrum.sum()) <= 0.0:
        return 0.0
    share = spectrum / spectrum.sum()
    share = share[share > 1e-12]
    return math.exp(-float((share * share.log()).sum()))


def layer_statistics(gm: fx.GraphModule, calibration: Calibration) -> dict[str, LayerStatistics]:
    """Fullness, gradient pressure and unit importance of every Linear and Conv2d call in *gm*."""
    layers = {str(node.target): node for node in gm.graph.nodes
              if node.op == "call_module" and isinstance(gm.get_submodule(node.target), _MEASURED_MODULES)}
    if not layers:
        return {}
    chains = {name: _output_chain(gm, node) for name, node in layers.items()}
    recorder = _Recorder(gm, {node for chain in chains.values() for node in chain})
    modules = {name: gm.get_submodule(name) for name in layers}
    weights = [modules[name].weight for name in layers]
    device = _device(gm)
    widths = {name: modules[name].weight.shape[0] for name in layers}
    second = {name: torch.zeros(w, w, dtype=torch.float64, device=device) for name, w in widths.items()}
    total = {name: torch.zeros(w, dtype=torch.float64, device=device) for name, w in widths.items()}
    importance = {name: torch.zeros(w, dtype=torch.float64, device=device) for name, w in widths.items()}
    observations = dict.fromkeys(layers, 0)
    weight_grads = [torch.zeros_like(weight) for weight in weights]

    was_training = gm.training
    gm.eval()
    try:
        for inputs, targets in calibration.chunks(device):
            recorder.values.clear()
            loss = calibration.criterion(recorder.run(inputs), targets) * len(inputs)
            outputs = {}
            for name, chain in chains.items():
                # The last node in the chain that still has one entry per unit on dimension 1.
                value = next((recorder.values[node] for node in reversed(chain)
                              if node in recorder.values and recorder.values[node].dim() >= 2
                              and recorder.values[node].shape[1] == widths[name]), None)
                if value is not None and value.requires_grad:
                    outputs[name] = value
            names = list(outputs)
            grads = torch.autograd.grad(loss, [outputs[name] for name in names] + weights, allow_unused=True)
            for name, grad in zip(names, grads[:len(names)]):
                value = outputs[name].detach()
                units = value.double().transpose(1, -1).reshape(-1, widths[name])
                second[name] += units.T @ units
                total[name] += units.sum(0)
                observations[name] += len(units)
                if grad is not None:
                    taylor = value * grad
                    if taylor.dim() > 2:
                        taylor = taylor.flatten(2).sum(2)
                    importance[name] += taylor.abs().sum(0).double()
            for accumulated, grad in zip(weight_grads, grads[len(names):]):
                if grad is not None:
                    accumulated += grad
    finally:
        gm.train(was_training)

    relative = {name: float(grad.norm() / weight.detach().norm().clamp(min=1e-12))
                for name, grad, weight in zip(layers, weight_grads, weights)}
    mean_relative = sum(relative.values()) / len(relative)
    statistics = {}
    for name, width in widths.items():
        # With fewer observations than twice the width the rank says nothing about the layer.
        fullness = None
        if observations[name] >= 2 * width:
            fullness = _effective_rank(second[name], total[name], observations[name]) / width
        pressure = relative[name] / mean_relative if mean_relative > 0 else 0.0
        statistics[name] = LayerStatistics(width, fullness, pressure, importance[name].cpu())
    return statistics


def safe_layer_statistics(gm: fx.GraphModule, calibration: Calibration | None) -> dict[str, LayerStatistics]:
    """`layer_statistics`, or no statistics when there is no batch or the measurement fails."""
    if calibration is None:
        return {}
    try:
        return layer_statistics(gm, calibration)
    except Exception as error:  # noqa: BLE001 - candidates fall back to default amounts
        logger.warning("Layer statistics failed, actions use default amounts: %s", error)
        return {}


def grow_factor(statistics: LayerStatistics | None) -> float | None:
    """Factor to grow a layer's width by: back to the target fullness, scaled by gradient pressure.

    None means there is no estimate (use a default); a factor below `GROW_MIN_FACTOR` means the
    layer has room left and should not grow.
    """
    if statistics is None or statistics.fullness is None:
        return None
    wanted = max(0.0, statistics.fullness / config.GROW_TARGET_FULLNESS - 1.0)
    return min(config.GROW_MAX_FACTOR, 1.0 + wanted * min(1.0, statistics.pressure))
