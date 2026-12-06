"""Factor finder: one size per layer for the actions that change how big a layer is.

`AddNeurons`, `WidenConv`, `DelNeurons` and `LowRankFactorize` offer one candidate per layer instead
of one per fixed ratio. The size is a value in [0, 1] mapped into a range set per action in
`growingnn/core/config.py`:

    size = low + value * (high - low)

so it can never leave the range. Before that, each action cuts its configured range down to what
the layer allows (`valid_range`): for example at least 5 neurons left after a shrink, or at most
the weight matrix limit after a growth. A layer gets no candidate only when no part of the range
is allowed. The value comes from how much of its width the layer uses:

    usage  = (directions needed to keep FACTOR_FINDER_ENERGY of the variance of the layer's
              standardized outputs) / width                                         in [0, 1]
    grow   = usage        a layer that uses all of its width grows the most
    shrink = 1 - usage    a layer that uses little of its width loses the most

Without a measurement the value is 0.5, the middle of the range.

Measuring is one forward pass over a small sample of training data (`FACTOR_FINDER_SAMPLES`
images) with hooks on every `Linear` and `Conv2d`. A dense layer's outputs give one row per image.
A convolution's outputs are sampled at `FACTOR_FINDER_POSITIONS` random pixel positions per image,
so its statistics stay small. The value does not need to be exact: it only picks a point inside a
range that is safe anyway.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from growingnn.core import config

_CHUNK = 128


# ----------------------------------------------------------------------------- size from a value


def grow_value(usage: float | None) -> float:
    """How strongly to grow, in [0, 1]: the fuller the layer, the more."""
    return 0.5 if usage is None else min(1.0, max(0.0, usage))


def shrink_value(usage: float | None) -> float:
    """How strongly to shrink, in [0, 1]: the emptier the layer, the more."""
    return 0.5 if usage is None else 1.0 - grow_value(usage)


def _bounds(value_range: tuple[float, float]) -> tuple[float, float]:
    low, high = value_range
    if low > high:
        raise ValueError(f"range {value_range} must be (low, high) with low <= high")
    return low, high


def in_range(value: float, value_range: tuple[float, float]) -> float:
    """low + value * (high - low), with *value* clipped to [0, 1]."""
    low, high = _bounds(value_range)
    return min(high, max(low, low + min(1.0, max(0.0, value)) * (high - low)))


def valid_range(config_range: tuple[float, float], lowest: float, highest: float) -> tuple[float, float] | None:
    """The part of *config_range* this layer can use: between *lowest* and *highest*, the limits
    the network puts on this layer. None when no part of the configured range is allowed.

    Example: a configured range of (2, 4) on a layer that can grow by at most 2.5 gives (2, 2.5).
    """
    low, high = _bounds(config_range)
    low, high = max(low, lowest), min(high, highest)
    return (low, high) if low <= high else None


def scaled_width(width: int, factor: float) -> int:
    """*width* times *factor*, rounded down as the actions do. The small term keeps a factor that
    is exactly a whole width (such as 5 / 30) from landing one below it through float rounding."""
    return int(width * factor + 1e-9)


def ratio_for_width(old_width: int, new_width: int) -> float:
    """A ratio the neuron actions turn into exactly *new_width*: they store a ratio and compute
    int(old_width * ratio). The shortest of 3, 4 or 6 decimals (rounded up) that gives the width,
    else the middle of the step."""
    for digits in (3, 4, 6):
        ratio = math.ceil(new_width / old_width * 10 ** digits) / 10 ** digits
        if int(old_width * ratio) == new_width:
            return ratio
    return (new_width + 0.5) / old_width


def grow_factor(usage: float | None, factor_range: tuple[float, float]) -> float:
    """Growth factor (new size / old size) in *factor_range*: the grow value's point in it."""
    return in_range(grow_value(usage), factor_range)


def keep_fraction(usage: float | None, keep_range: tuple[float, float]) -> float:
    """Share of the layer a shrink keeps, in *keep_range*: the stronger the shrink, the less."""
    low, high = _bounds(keep_range)
    return min(high, max(low, high - shrink_value(usage) * (high - low)))


# ----------------------------------------------------------------------------- measuring


def sample_inputs(running_config: config.RunningConfig) -> torch.Tensor | None:
    """The first `FACTOR_FINDER_SAMPLES` inputs of the calibration loader (the training data), else
    of the simulation training loader; None without a loader. Cached on the config."""
    loader = running_config.calibration_loader
    if loader is None:
        loader = running_config.sim_train_loader
    if loader is None:
        return None
    cached = running_config.factor_finder_sample
    if cached is not None and cached[0] is loader:
        return cached[1]
    inputs, count = [], 0
    for batch in loader:
        batch_inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
        inputs.append(batch_inputs)
        count += len(batch_inputs)
        if count >= config.FACTOR_FINDER_SAMPLES:
            break
    sample = torch.cat(inputs)[:config.FACTOR_FINDER_SAMPLES] if inputs else None
    running_config.factor_finder_sample = (loader, sample)
    return sample


def _rows(output: torch.Tensor, positions: int, generator: torch.Generator) -> torch.Tensor:
    """One row per image (dense) or per sampled pixel position (convolution), float64."""
    z = output.detach()
    if z.dim() > 2:
        n, c = z.shape[:2]
        flat = z.reshape(n, c, -1)
        if flat.shape[2] > positions:
            index = torch.randint(flat.shape[2], (n, 1, positions), device=z.device, generator=generator)
            flat = flat.gather(2, index.expand(n, c, positions))
        z = flat.transpose(1, 2).reshape(-1, c)
    return z.double()


def usage_of(mean: torch.Tensor, second: torch.Tensor, energy: float = config.FACTOR_FINDER_ENERGY) -> float:
    """Share of the width needed to keep *energy* of the variance of the standardized outputs.

    Standardizing (correlation instead of covariance) makes the measure independent of each
    output's scale, as a following normalization would. Outputs that never vary count as unused.
    """
    width = len(mean)
    covariance = second - torch.outer(mean, mean)
    std = covariance.diagonal().clamp(min=0).sqrt()
    live = std > 1e-8 * float(std.max()) if float(std.max()) > 0 else torch.zeros(width, dtype=torch.bool)
    if not bool(live.any()):
        return 0.0
    s = std[live]
    correlation = covariance[live][:, live] / (s[:, None] * s[None, :])
    spectrum = torch.linalg.eigvalsh(correlation).flip(0).clamp(min=0)
    cumulative = torch.cumsum(spectrum, 0) / spectrum.sum()
    needed = int((cumulative >= energy - 1e-12).nonzero()[0]) + 1
    return needed / width


def measure_layers(gm: nn.Module, inputs: torch.Tensor | None,
                   positions: int = config.FACTOR_FINDER_POSITIONS) -> dict[str, float]:
    """One forward pass over *inputs* (evaluation mode, no gradients); the usage of every Linear
    and Conv2d by module name. A layer whose outputs are not finite gets no entry, so its actions
    take the middle of their range. The model is left as it was."""
    if inputs is None or len(inputs) == 0:
        return {}
    parameter = next(gm.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    generator = torch.Generator(device=device).manual_seed(0)
    sums: dict[str, list] = {}

    def hook_for(name: str):
        def hook(_module, _inputs, output):
            rows = _rows(output, positions, generator)
            acc = sums.setdefault(name, [0.0, 0.0, 0])
            acc[0] = acc[0] + rows.sum(0)
            acc[1] = acc[1] + rows.T @ rows
            acc[2] += len(rows)
        return hook

    handles = [module.register_forward_hook(hook_for(name)) for name, module in gm.named_modules()
               if isinstance(module, (nn.Linear, nn.Conv2d))]
    modes = [(module, module.training) for module in gm.modules()]
    gm.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(inputs), _CHUNK):
                gm(inputs[start:start + _CHUNK].to(device))
    finally:
        for handle in handles:
            handle.remove()
        for module, training in modes:
            module.training = training
    usage = {}
    for name, (total, second, count) in sums.items():
        mean, second_moment = (total / count).cpu(), (second / count).cpu()
        if bool(torch.isfinite(mean).all()) and bool(torch.isfinite(second_moment).all()):
            usage[name] = usage_of(mean, second_moment)
    return usage
