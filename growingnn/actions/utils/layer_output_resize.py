"""Make a layer's output wider or narrower, together with every layer that reads it.

When a layer gets more (or fewer) output features, the weights that read them and the
per-feature values (e.g. a BatchNorm scale) must change size too. This module resizes all of
them at once; ``AddNeurons``, ``DelNeurons`` and ``WidenConv`` use it.

- ``layer_output_with_its_readers``: a layer's output and every parameter that changes with its
  size (a ``WidthGroup``);
- ``can_resize_layer_output``: whether that output may change to a new size;
- ``resize_layer_output``: resize it. The actions then call
  ``dry_run.raise_if_network_output_shapes_changed`` to check the network still runs.

How it is built:

- ``LayerOutputResizer`` changes every parameter axis of one layer output, in place;
- ``shrink_axis`` and ``grow_axis`` change one axis; ``new_entries_for_role`` picks what a grown
  axis gets by its role (output side, reader, per-feature value);
- ``SizeAttributeFinder`` finds the attributes (``out_features``, ``num_features``, ...) that
  describe a parameter's size, so they are kept in step.
"""

from __future__ import annotations

import copy
import inspect
from functools import lru_cache

import torch
import torch.fx as fx
import torch.nn as nn

from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx.op_roles import ConstantSlot, ParamAxis
from growingnn.utils.fx.width_groups import WidthGroup
from growingnn.utils.quaziIdentity import get_reshsper


def resize_layer_output(gm: fx.GraphModule, layer_output: WidthGroup, new_size: int) -> None:
    """Resize every parameter axis of *layer_output* to *new_size* in place; see
    :class:`LayerOutputResizer`."""
    LayerOutputResizer(gm).resize(layer_output, new_size)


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


def shrink_axis(tensor: torch.Tensor, axis: int, new_size: int) -> torch.Tensor:
    """*tensor* with *axis* cut to *new_size*: the quasi-identity reshaper re-projects it (integer
    tensors keep their first entries). The same for every role."""
    if not tensor.dtype.is_floating_point:
        return tensor.narrow(axis, 0, new_size).contiguous()
    matrix = get_reshsper(tensor.shape[axis], new_size, dtype=tensor.dtype, device=tensor.device)
    moved = tensor.movedim(axis, -1) @ matrix
    return moved.movedim(-1, axis).contiguous()


def grow_axis(tensor: torch.Tensor, param: ParamAxis, layer_output: WidthGroup, extra: int) -> torch.Tensor:
    """*tensor* with *extra* entries added at the end of *param*'s axis, chosen by its role in
    *layer_output* (see :func:`new_entries_for_role`)."""
    shape = list(tensor.shape)
    shape[param.axis] = extra
    return torch.cat([tensor, new_entries_for_role(tensor, shape, param, layer_output)], dim=param.axis).contiguous()


def new_entries_for_role(tensor: torch.Tensor, shape: list[int], param: ParamAxis,
                         layer_output: WidthGroup) -> torch.Tensor:
    """The entries of *shape* added to *tensor*, by *param*'s role in *layer_output*:

    - the layer's output side: random weights with the spread of the existing ones (the layer's own
      default initialization replaces them afterwards when it has one, see
      :meth:`LayerOutputResizer._initialize_new_features`), zero biases;
    - the input side of a layer that reads the output: zeros, so new features change nothing yet;
    - one value per feature (norm weights, running statistics, biases on the way): the neutral value
      the operation roles found, which keeps the new features finite."""
    like = {"dtype": tensor.dtype, "device": tensor.device}
    if param in layer_output.producer_params:
        if tensor.dim() < 2 or not tensor.dtype.is_floating_point:
            return torch.zeros(shape, **like)
        spread = float(tensor.float().std()) if tensor.numel() > 1 else 0.0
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
        not resizable. Growing keeps the network's output (see :func:`new_entries_for_role`);
        size attributes such as ``out_features`` are kept in step with the parameters."""
        if not layer_output.resizable:
            raise ValueError("the layer output is pinned, blocked or has no producing layer")
        if new_size < 1:
            raise ValueError("a layer output needs at least one feature")
        old_size = layer_output.size
        if new_size == old_size:
            return
        with torch.no_grad():
            for param in sorted(layer_output.params(), key=lambda p: (p.name, p.axis)):
                tensor = self._tensor(param.name)
                if new_size > old_size:
                    resized = grow_axis(tensor, param, layer_output, new_size - old_size)
                else:
                    resized = shrink_axis(tensor, param.axis, new_size)
                self._replace_tensor(param.name, resized)
            for slot in layer_output.constants:
                self._set_constant(slot, old_size, new_size)
            self._refresh_size_attributes(layer_output.params(), old_size, new_size)
            if new_size > old_size:
                self._initialize_new_features(layer_output.producer_params, layer_output.absorbers, old_size)
        layer_output.size = new_size

    def _initialize_new_features(self, producers: set[ParamAxis], absorbers: set[ParamAxis],
                                 old_size: int) -> None:
        """Give the new entries of every producer axis the default initialization of its layer: the
        values ``reset_parameters`` draws for a layer of the new size (Kaiming-uniform weights and
        uniform bias for linear layers and convolutions). Entries that read a new feature stay
        zero, also in a layer that both reads and produces the output (a convolution in a residual
        block)."""
        by_owner: dict[str, list[ParamAxis]] = {}
        for param in sorted(producers, key=lambda p: (p.name, p.axis)):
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
