"""Make a layer's output wider or narrower, together with every layer that reads it.

When a layer gets more (or fewer) output features, the weights that read them and the
per-feature values (e.g. a BatchNorm scale) must change size too. This module resizes all of
them at once; ``AddNeurons``, ``DelNeurons`` and ``WidenConv`` use it.

- ``layer_output_with_its_readers``: a layer's output and every parameter that changes with its
  size (a ``WidthGroup``);
- ``can_resize_layer_output``: whether that output may change to a new size;
- ``resize_layer_output``: rescale it to a new size with the quasi-identity (``DelNeurons``);
- ``copy_features_of_layer_output``: grow it with copies of its features that differ a little, so the
  network computes almost what it did before (``AddNeurons``);
- ``add_features_to_layer_output``: grow it with new random features that nothing reads yet
  (``WidenConv``). The actions then call ``dry_run.raise_if_network_output_shapes_changed`` to
  check the network still runs.

How it is built:

- ``LayerOutputResizer`` changes every parameter axis of one layer output, in place;
- ``rescale_axis`` rescales one axis, growing or shrinking, with the quasi-identity reshaper
  (``reproject_axis``), so the new weights behave as close to the old ones as possible;
- ``copy_axis`` copies the entries of one axis; a reader gets an equal part of the old weight for
  every copy;
- ``grow_axis`` adds entries at the end of one axis and leaves the old ones as they are;
  ``new_entries_for_role`` picks what they get by the axis's role (output side, reader,
  per-feature value);
- ``SizeAttributeFinder`` finds the attributes (``out_features``, ``num_features``, ...) that
  describe a parameter's size, so they are kept in step.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable
from functools import lru_cache, partial
from typing import TYPE_CHECKING

import torch
import torch.fx as fx
import torch.nn as nn

from growingnn.core import config
from growingnn.utils.fx.op_roles import ConstantSlot, ParamAxis
from growingnn.utils.fx.width_groups import WidthGroup
from growingnn.utils.quaziIdentity import get_reshsper

if TYPE_CHECKING:
    from growingnn.core.traced_model import TracedModel


def resize_layer_output(gm: fx.GraphModule, layer_output: WidthGroup, new_size: int) -> None:
    """Rescale every parameter axis of *layer_output* to *new_size* in place with the
    quasi-identity; see :meth:`LayerOutputResizer.resize`."""
    LayerOutputResizer(gm).resize(layer_output, new_size)


def copy_features_of_layer_output(gm: fx.GraphModule, layer_output: WidthGroup, new_size: int, difference: float,
                                  seed: int | None = None) -> None:
    """Grow *layer_output* to *new_size* in place with copies of its features, which differ by *difference*;
    see :meth:`LayerOutputResizer.copy_features`."""
    LayerOutputResizer(gm).copy_features(layer_output, new_size, difference, seed)


def add_features_to_layer_output(gm: fx.GraphModule, layer_output: WidthGroup, new_size: int) -> None:
    """Grow *layer_output* to *new_size* in place without changing what the network computes; see
    :meth:`LayerOutputResizer.add_features`."""
    LayerOutputResizer(gm).add_features(layer_output, new_size)


def layer_output_with_its_readers(traced: TracedModel, layer: str) -> WidthGroup:
    """*layer*'s output, with every parameter axis whose size is tied to it: the layer's own output
    side, the input side of the layers that read it, and per-feature values in between.
    ValueError when the output has no single size."""
    layer_output = traced.layer_output_group(layer)
    if layer_output is None:
        raise ValueError(f"{layer}'s output has no single size")
    return layer_output


def size_scaled_by_ratio(size: int, ratio: float) -> int:
    """*size* times *ratio*, rounded down, and at least 1."""
    return max(1, int(size * ratio))


def can_resize_layer_output(layer_output: WidthGroup, new_size: int) -> bool:
    """True when *layer_output* may change to *new_size*: it is resizable and a shrink keeps at
    least MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL features. Size limits on growing belong to the
    actions."""
    if not layer_output.resizable or new_size == layer_output.size:
        return False
    return new_size > layer_output.size or new_size >= config.MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL


def fits_linear_matrix_size_limit(size: int, weights: int, new_size: int) -> bool:
    """True when a linear layer with *weights* entries and *size* outputs fits the size limit the
    neuron actions have always used at *new_size* outputs: the square of the larger size, and the
    grown weight matrix, stay within MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE."""
    limit = config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE
    inputs = weights // size
    return max(size, new_size) ** 2 <= limit and inputs * new_size <= limit


def rescale_axis(tensor: torch.Tensor, param: ParamAxis, layer_output: WidthGroup, new_size: int) -> torch.Tensor:
    """*tensor* with *param*'s axis rescaled to *new_size* (see :func:`reproject_axis`)."""
    return reproject_axis(tensor, param.axis, new_size, average=param in layer_output.features)


def reproject_axis(tensor: torch.Tensor, axis: int, new_size: int, *, average: bool = False) -> torch.Tensor:
    """*tensor* with *axis* rescaled to *new_size* by the quasi-identity reshaper (``get_reshsper``),
    growing or shrinking, so the values stay as close to the old ones as possible. With *average*
    (one value per feature, such as a BatchNorm scale or running variance) each new entry is a
    weighted average of the old ones, so the values keep their size. Integer tensors take the
    entry of the nearest old feature.

    Growing more than twice, some new features get no old feature from the reshaper (an all-zero
    column): their weights start at zero, and their per-feature values and integers are taken from
    the nearest old feature, so nothing is divided by zero."""
    old_size = tensor.shape[axis]
    matrix = get_reshsper(old_size, new_size, device=tensor.device,
                          dtype=tensor.dtype if tensor.dtype.is_floating_point else None)
    if average or not tensor.dtype.is_floating_point:
        matrix = _nearest_old_feature_for_empty_columns(matrix, old_size, new_size)
    if not tensor.dtype.is_floating_point:
        return tensor.index_select(axis, matrix.argmax(dim=0)).contiguous()
    if average:
        matrix = matrix / matrix.sum(dim=0, keepdim=True)
    moved = tensor.movedim(axis, -1) @ matrix
    return moved.movedim(-1, axis).contiguous()


def copy_axis(tensor: torch.Tensor, param: ParamAxis, layer_output: WidthGroup, new_size: int, *,
              copied_from: torch.Tensor) -> torch.Tensor:
    """*tensor* with *param*'s axis grown to *new_size*: entry i is a copy of the old entry ``copied_from[i]``.
    A layer that reads the output adds up what it reads, so there every copy gets an equal part of the old
    weight, and the sum stays the same."""
    copied_from = copied_from.to(tensor.device)
    copied = tensor.index_select(param.axis, copied_from)
    if param in layer_output.absorbers:
        copies = torch.bincount(copied_from, minlength=layer_output.size)[copied_from]
        copied = copied / copies.view([-1 if axis == param.axis else 1 for axis in range(tensor.dim())])
    return copied.contiguous()


def choose_features_to_copy(old_size: int, new_size: int, generator: torch.Generator | None) -> torch.Tensor:
    """The old feature that each of *new_size* features is a copy of. Every old feature gets the same number of
    copies; when that does not come out even, random ones get one more."""
    copies = torch.full((old_size,), new_size // old_size)
    copies[torch.randperm(old_size, generator=generator)[:new_size % old_size]] += 1
    return torch.repeat_interleave(torch.arange(old_size), copies)


def _nearest_old_feature_for_empty_columns(matrix: torch.Tensor, old_size: int, new_size: int) -> torch.Tensor:
    """*matrix* with each all-zero column (a new feature no old feature maps to) replaced by a one
    at the old feature nearest to it in relative position."""
    empty = matrix.sum(dim=0) == 0
    if not empty.any():
        return matrix
    matrix = matrix.clone()
    for column in torch.nonzero(empty).flatten().tolist():
        nearest = min(old_size - 1, int((column + 0.5) * old_size / new_size))
        matrix[nearest, column] = 1
    return matrix


def grow_axis(tensor: torch.Tensor, param: ParamAxis, layer_output: WidthGroup, new_size: int) -> torch.Tensor:
    """*tensor* with entries added at the end of *param*'s axis up to *new_size*, chosen by its role in
    *layer_output* (see :func:`new_entries_for_role`). The old entries stay as they are."""
    shape = list(tensor.shape)
    shape[param.axis] = new_size - layer_output.size
    return torch.cat([tensor, new_entries_for_role(tensor, shape, param, layer_output)], dim=param.axis).contiguous()


def new_entries_for_role(tensor: torch.Tensor, shape: list[int], param: ParamAxis,
                         layer_output: WidthGroup) -> torch.Tensor:
    """The entries of *shape* added to *tensor*, by *param*'s role in *layer_output*:

    - the layer's output side: random weights with the spread of the existing ones, zero biases;
    - the input side of a layer that reads the output: zeros, so new features change nothing yet;
    - one value per feature (norm weights, running statistics, biases on the way): the neutral value
      the operation roles found, which keeps the new features finite.

    A layer with its own default initialization replaces the first and the last afterwards, see
    :meth:`LayerOutputResizer._initialize_new_features`."""
    like = {"dtype": tensor.dtype, "device": tensor.device}
    if param in layer_output.producer_params:
        if tensor.dim() < 2 or not tensor.dtype.is_floating_point:
            return torch.zeros(shape, **like)
        spread = float(tensor.detach().float().std()) if tensor.numel() > 1 else 0.0
        return torch.randn(shape, **like) * (spread or 0.02)
    if param in layer_output.absorbers:
        return torch.zeros(shape, **like)
    return torch.full(shape, layer_output.features.get(param, 0.0), **like)


class LayerOutputResizer:
    """Resizes layer outputs of one graph module in place."""

    def __init__(self, gm: fx.GraphModule):
        self.gm = gm

    def resize(self, layer_output: WidthGroup, new_size: int) -> None:
        """Resize every parameter axis of *layer_output* to *new_size*. Raises ValueError when it is
        not resizable. Every axis is rescaled with the quasi-identity (see :func:`rescale_axis`);
        size attributes such as ``out_features`` are kept in step with the parameters."""
        self._replace_every_axis(layer_output, new_size, rescale_axis)

    def copy_features(self, layer_output: WidthGroup, new_size: int, difference: float, seed: int | None = None) -> None:
        """Grow *layer_output* to *new_size* with copies of its features. Raises ValueError when it is not
        resizable or *new_size* is not larger. The same *seed* gives the same copies and changes.

        1. A copy has the weights of its feature, and whatever reads the output reads every copy with an
           equal part of the old weight (:func:`copy_axis`). So exact copies change nothing, with two
           exceptions: a norm over all features changes a little when only some of them are copied, and
           queries and keys of an attention that grow together give larger scores.
        2. Equal copies get equal gradients and stay equal, so they can learn nothing new. So every copy
           gets a random change, *difference* times as long as the weights of its feature: 0 leaves the
           copies equal, 0.1 changes each by 10% of its size. The changes of the copies of one feature add
           up to zero, so small ones almost cancel out where the copies are read."""
        if new_size <= layer_output.size:
            raise ValueError("copying features must make the layer output larger")
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        copied_from = choose_features_to_copy(layer_output.size, new_size, generator)
        with torch.no_grad():
            changes = self._random_changes_of_copies(layer_output, copied_from, generator)
            self._replace_every_axis(layer_output, new_size, partial(copy_axis, copied_from=copied_from))
            for name, change in changes.items():
                self.gm.get_parameter(name).add_(change, alpha=difference)

    def add_features(self, layer_output: WidthGroup, new_size: int) -> None:
        """Grow *layer_output* to *new_size* without changing what the network computes. Raises
        ValueError when it is not resizable or *new_size* is not larger. The old weights stay as
        they are. The new features get the default initialization of the layers that make them or
        pass them on, and every layer that reads them starts with zero weights for them (see
        :func:`new_entries_for_role`), so they add nothing yet and learn freely from the first step.

        Not the quasi-identity: growing by a whole factor it makes each new feature an exact copy of
        an old one, read with the same weights. Copies get the same gradient, so they stay copies
        and the wider layer learns nothing a narrower one could not."""
        old_size = layer_output.size
        if new_size <= old_size:
            raise ValueError("adding features must make the layer output larger")
        self._replace_every_axis(layer_output, new_size, grow_axis)
        with torch.no_grad():
            self._initialize_new_features(layer_output.producer_params | set(layer_output.features),
                                          layer_output.absorbers, old_size)

    def _replace_every_axis(self, layer_output: WidthGroup, new_size: int,
                            change_axis: Callable[[torch.Tensor, ParamAxis, WidthGroup, int], torch.Tensor]) -> None:
        """Change every parameter axis of *layer_output* to *new_size* with *change_axis*
        (:func:`rescale_axis`, :func:`copy_axis` or :func:`grow_axis`) and keep size attributes such as
        ``out_features`` in step with the parameters."""
        if not layer_output.resizable:
            raise ValueError("the layer output is pinned, blocked or has no producing layer")
        if new_size < 1:
            raise ValueError("a layer output needs at least one feature")
        old_size = layer_output.size
        if new_size == old_size:
            return
        with torch.no_grad():
            for param in sorted(layer_output.params(), key=lambda p: (p.name, p.axis)):
                resized = change_axis(self._tensor(param.name), param, layer_output, new_size)
                self._replace_tensor(param.name, resized)
            for slot in layer_output.constants:
                self._set_constant(slot, old_size, new_size)
            self._refresh_size_attributes(layer_output.params(), old_size, new_size)
        layer_output.size = new_size

    def _random_changes_of_copies(self, layer_output: WidthGroup, copied_from: torch.Tensor,
                                  generator: torch.Generator | None) -> dict[str, torch.Tensor]:
        """A random change for every copy (copy i is made from the old feature ``copied_from[i]``), by the name
        of every weight that makes the features and in its new shape. The changes of the copies of one feature
        add up to zero. Each is as long as all weights that make the feature together. A feature with one copy
        does not change, and neither does a bias."""
        parameters = dict(self.gm.named_parameters())
        weights = {param: parameters[param.name] for param in sorted(layer_output.producer_params, key=lambda p: (p.name, p.axis))
                   if param.name in parameters}
        weights = {param: weight for param, weight in weights.items() if weight.dim() > 1 and weight.dtype.is_floating_point}
        copies = torch.bincount(copied_from)
        random_rows: dict[ParamAxis, torch.Tensor] = {}
        squared_size_of_feature, squared_size_of_random = torch.zeros(len(copies)), torch.zeros(len(copies))
        for param, weight in weights.items():
            old_rows = weight.movedim(param.axis, 0).flatten(1).float().cpu()
            rows = torch.randn(len(copied_from), old_rows.shape[1], generator=generator)
            mean_of_the_copies = torch.zeros_like(old_rows).index_add_(0, copied_from, rows) / copies[:, None]
            random_rows[param] = rows - mean_of_the_copies[copied_from]
            squared_size_of_feature += old_rows.square().sum(1)
            squared_size_of_random.index_add_(0, copied_from, random_rows[param].square().sum(1) / copies[copied_from])
        scale = (squared_size_of_feature / squared_size_of_random.clamp_min(torch.finfo(torch.float32).tiny)).sqrt()
        scale = torch.where(copies > 1, scale, 0.0)[copied_from]

        changes = {}
        for param, weight in weights.items():
            change = (random_rows[param] * scale[:, None]).unflatten(1, weight.movedim(param.axis, 0).shape[1:])
            change = change.movedim(0, param.axis).to(weight.device, weight.dtype)
            for reader in layer_output.absorbers:
                if reader.name == param.name:  # the layer also reads this output, as a residual branch of one layer does
                    change = copy_axis(change, reader, layer_output, len(copied_from), copied_from=copied_from)
            changes[param.name] = change
        return changes

    def _initialize_new_features(self, makers: set[ParamAxis], absorbers: set[ParamAxis],
                                 old_size: int) -> None:
        """Give the new entries of every axis in *makers* (the axes that produce the new features or
        hold one value per feature) the default initialization of its layer: the values
        ``reset_parameters`` draws for a layer of the new size (Kaiming-uniform weights and uniform
        bias for linear layers and convolutions; weight 1, bias 0, mean 0 and variance 1 for
        BatchNorm). A depthwise convolution on the way gets real kernels for the new features this
        way; with zero kernels and zero readers they would never get a gradient. Entries that read a
        new feature stay zero, also in a layer that both reads and produces the output (a
        convolution in a residual block)."""
        by_owner: dict[str, list[ParamAxis]] = {}
        for param in sorted(makers, key=lambda p: (p.name, p.axis)):
            by_owner.setdefault(param.name.rpartition(".")[0], []).append(param)
        for owner, params in by_owner.items():
            module = self._module(owner)
            if not callable(getattr(module, "reset_parameters", None)):
                continue
            fresh = copy.deepcopy(module)
            fresh.reset_parameters()
            for param in params:
                local = param.name.rpartition(".")[2]
                target, source = getattr(module, local), getattr(fresh, local)
                new = target.narrow(param.axis, old_size, target.shape[param.axis] - old_size)
                new.copy_(source.narrow(param.axis, old_size, source.shape[param.axis] - old_size))
        for param in absorbers:
            tensor = self._tensor(param.name)
            tensor.narrow(param.axis, old_size, tensor.shape[param.axis] - old_size).zero_()

    def _module(self, path: str) -> nn.Module:
        return self.gm.get_submodule(path) if path else self.gm

    def _tensor(self, name: str) -> torch.Tensor:
        owner, _, local = name.rpartition(".")
        if local in self._module(owner)._parameters:
            return self.gm.get_parameter(name)
        return self.gm.get_buffer(name)

    def _replace_tensor(self, name: str, value: torch.Tensor) -> None:
        owner, _, local = name.rpartition(".")
        module = self._module(owner)
        if local in module._parameters:
            old = module._parameters[local]
            module._parameters[local] = nn.Parameter(value, requires_grad=old.requires_grad)
        else:
            module._buffers[local] = value

    def _set_constant(self, slot: ConstantSlot, old_size: int, new_size: int) -> None:
        module = self.gm.get_submodule(slot.module)
        value = getattr(module, slot.attr)
        if slot.index is None:
            if value == old_size:
                setattr(module, slot.attr, new_size)
            return
        items = list(value)
        if items[slot.index] == old_size:
            items[slot.index] = new_size
            setattr(module, slot.attr, type(value)(items))

    def _refresh_size_attributes(self, params: set[ParamAxis], old_size: int, new_size: int) -> None:
        for param in params:
            owner, _, local = param.name.rpartition(".")
            for attr, index in SizeAttributeFinder.for_module(self._module(owner)).get((local, param.axis), ()):
                self._set_constant(ConstantSlot(owner, attr, index), old_size, new_size)


class SizeAttributeFinder:
    """Finds the module attributes that describe a parameter's size (``out_features``,
    ``num_features``, ``normalized_shape``, ...): the module's class is built again on the ``meta``
    device with one constructor argument changed, and the parameter axis that follows it is the one
    the argument describes."""

    # Size change used to find which constructor argument sets which parameter axis.
    PROBE_STEP = 5

    @staticmethod
    def for_module(module: nn.Module) -> dict[tuple[str, int], list[tuple[str, int | None]]]:
        """Map (parameter name, axis) of *module* to the attributes (name, tuple index) that hold
        its size."""
        arguments = SizeAttributeFinder.constructor_arguments(module)
        try:
            hash(arguments)
        except TypeError:  # a constructor argument such as a dict: build the class without the cache
            return SizeAttributeFinder.size_attributes.__wrapped__(type(module), arguments)
        return SizeAttributeFinder.size_attributes(type(module), arguments)

    @staticmethod
    def constructor_arguments(module: nn.Module) -> tuple[tuple[str, object], ...]:
        """Constructor arguments the module keeps as attributes of the same name."""
        try:
            signature = inspect.signature(type(module).__init__)
        except (TypeError, ValueError):
            return ()
        found = []
        for name, parameter in list(signature.parameters.items())[1:]:
            if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                continue
            value = vars(module).get(name, inspect.Parameter.empty)
            if value is inspect.Parameter.empty:
                if parameter.default is inspect.Parameter.empty:
                    return ()  # the class cannot be built again from what the module keeps
                continue
            if isinstance(value, list):
                value = tuple(value)
            found.append((name, value))
        return tuple(found)

    @staticmethod
    @lru_cache(maxsize=256)
    def size_attributes(cls: type, arguments: tuple[tuple[str, object], ...]
                        ) -> dict[tuple[str, int], list[tuple[str, int | None]]]:
        """Map (parameter name, axis) to the attributes (name, tuple index) that hold its size,
        for class *cls* built with *arguments*; an argument whose change moves exactly that
        parameter axis by the same amount describes it."""
        if not arguments:
            return {}
        kwargs = dict(arguments)
        base = SizeAttributeFinder._build_shapes(cls, kwargs)
        if base is None:
            return {}
        found: dict[tuple[str, int], list[tuple[str, int | None]]] = {}
        for name, value in kwargs.items():
            for index, changed in SizeAttributeFinder._changed_values(value):
                shapes = SizeAttributeFinder._build_shapes(cls, {**kwargs, name: changed})
                if shapes is None:
                    continue
                for param, shape in shapes.items():
                    old = base.get(param)
                    if old is None or len(old) != len(shape):
                        continue
                    for axis, (before, after) in enumerate(zip(old, shape)):
                        if after == before + SizeAttributeFinder.PROBE_STEP:
                            found.setdefault((param, axis), []).append((name, index))
        return found

    @staticmethod
    def _changed_values(value: object):
        step = SizeAttributeFinder.PROBE_STEP
        if isinstance(value, int) and not isinstance(value, bool):
            yield None, value + step
        elif isinstance(value, tuple) and value and all(isinstance(v, int) and not isinstance(v, bool) for v in value):
            for index in range(len(value)):
                items = list(value)
                items[index] += step
                yield index, tuple(items)

    @staticmethod
    def _build_shapes(cls: type, kwargs: dict) -> dict[str, tuple[int, ...]] | None:
        try:
            with torch.device("meta"):
                module = cls(**kwargs)
        except Exception:  # noqa: BLE001 - this argument combination is not valid for the class
            return None
        named = list(module.named_parameters()) + list(module.named_buffers())
        return {name: tuple(tensor.shape) for name, tensor in named}
