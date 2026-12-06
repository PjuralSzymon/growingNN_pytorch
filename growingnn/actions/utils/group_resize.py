"""Change the size of one width group by editing parameter tensors along the group's axes.

Nothing here knows a layer class. Every parameter axis in the group is resized; the new entries
are initialized by the axis's role, so a grown network computes what it did before:

- **producer** axes (the output side of a layer): new entries take the layer's default
  initialization (``reset_parameters``), as a new layer of that size would; a layer without one
  gets random weights with the spread of its existing weights and zero bias. The new features
  carry signal and differ from each other;
- **absorber** axes (the input side of the next layers): new entries are zero, so the new features
  add nothing to what those layers compute;
- **per-feature** parameters (norm weights, running statistics, biases added along the way): the
  neutral value the operation roles found, which keeps the new features finite.

Shrinking re-projects every axis with the quasi-identity reshaper, as the neuron actions did.

Module attributes that describe a parameter's size (``out_features``, ``num_features``,
``normalized_shape``, ...) are found by building the module's class again on the ``meta`` device
with one constructor argument changed and watching which parameter axis follows; they are then
kept in step with the parameters.
"""

from __future__ import annotations

import copy
import inspect
from functools import lru_cache

import torch
import torch.fx as fx
import torch.nn as nn

from growingnn.actions.utils.dry_run import output_shapes
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx.op_roles import ConstantSlot, ParamAxis
from growingnn.utils.fx.width_groups import WidthGroup
from growingnn.utils.quaziIdentity import get_reshsper

# Size change used to find which constructor argument sets which parameter axis.
_PROBE_STEP = 5


def resize_group(gm: fx.GraphModule, group: WidthGroup, new_size: int) -> None:
    """Resize every parameter axis of *group* to *new_size* in place (function-preserving when
    growing). Raises ValueError for a group that is not resizable."""
    if not group.resizable:
        raise ValueError("the width group is pinned, blocked or has no producing layer")
    if new_size < 1:
        raise ValueError("a width group needs at least one feature")
    old_size = group.size
    if new_size == old_size:
        return
    producers, absorbers = group.producer_params, group.absorbers
    with torch.no_grad():
        for param in sorted(group.params(), key=lambda p: (p.name, p.axis)):
            tensor = _tensor(gm, param.name)
            if new_size > old_size:
                if param in producers:
                    fill = None
                elif param in absorbers:
                    fill = 0.0
                else:
                    fill = group.features.get(param, 0.0)
                resized = _grow(tensor, param.axis, new_size - old_size, fill)
            else:
                resized = _reproject(tensor, param.axis, new_size)
            _replace_tensor(gm, param.name, resized)
        for slot in group.constants:
            _set_constant(gm, slot, old_size, new_size)
        _refresh_size_attributes(gm, group.params(), old_size, new_size)
        if new_size > old_size:
            _initialize_new_features(gm, producers, absorbers, old_size)
    group.size = new_size


def _initialize_new_features(gm: fx.GraphModule, producers: set[ParamAxis], absorbers: set[ParamAxis],
                             old_size: int) -> None:
    """Give the new entries of every producer axis the default initialization of its layer: the
    values ``reset_parameters`` draws for a layer of the new size (Kaiming-uniform weights and
    uniform bias for linear layers and convolutions). Entries that read a new feature stay zero,
    also in a layer that both reads and produces the width (a convolution in a residual block)."""
    by_owner: dict[str, list[ParamAxis]] = {}
    for param in sorted(producers, key=lambda p: (p.name, p.axis)):
        by_owner.setdefault(param.name.rpartition(".")[0], []).append(param)
    for owner, params in by_owner.items():
        module = gm.get_submodule(owner) if owner else gm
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
        tensor = _tensor(gm, param.name)
        tensor.narrow(param.axis, old_size, tensor.shape[param.axis] - old_size).zero_()


def produced_group(traced: TracedModel, layer: str) -> WidthGroup:
    """The width group that *layer* produces; ValueError when it produces none or several."""
    group = traced.layer_output_group(layer)
    if group is None:
        raise ValueError(f"{layer} produces no single width group")
    return group


def resize_group_checked(traced: TracedModel, group: WidthGroup, new_size: int) -> None:
    """Resize *group* and run the network: it must still give outputs of the same shapes.

    The width groups come from probing every operation, so a resize that breaks the network means
    an operation was read wrongly. The error is raised here, where the action is known, and not
    in the next training step.
    """
    probe = traced.probe()
    expected = output_shapes(traced.gm, probe)
    resize_group(traced.gm, group, new_size)
    if output_shapes(traced.gm, probe) != expected:
        raise RuntimeError(f"resizing a width to {new_size} changed the network's output shape")


def scaled_width(size: int, ratio: float) -> int:
    return max(1, int(size * ratio))


def can_resize_group(group: WidthGroup, new_size: int) -> bool:
    """True when *group* may change to *new_size*: it is resizable and a shrink keeps at least
    MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL features. Size limits on growing belong to the
    actions."""
    if not group.resizable or new_size == group.size:
        return False
    return new_size > group.size or new_size >= config.MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL


def within_linear_matrix_limit(size: int, weights: int, new_size: int) -> bool:
    """The size limit the neuron actions have always used for a linear layer with *weights*
    entries producing *size* features: the square of the larger width, and the grown weight
    matrix, stay within MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE."""
    limit = config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE
    inputs = weights // size
    return max(size, new_size) ** 2 <= limit and inputs * new_size <= limit


def _tensor(gm: fx.GraphModule, name: str) -> torch.Tensor:
    return gm.get_parameter(name) if _is_parameter(gm, name) else gm.get_buffer(name)


def _is_parameter(gm: fx.GraphModule, name: str) -> bool:
    owner, _, local = name.rpartition(".")
    module = gm.get_submodule(owner) if owner else gm
    return local in module._parameters


def _grow(tensor: torch.Tensor, axis: int, extra: int, fill: float | None) -> torch.Tensor:
    shape = list(tensor.shape)
    shape[axis] = extra
    if fill is not None or tensor.dim() < 2 or not tensor.dtype.is_floating_point:
        new = torch.full(shape, 0.0 if fill is None else fill, dtype=tensor.dtype, device=tensor.device)
    else:
        spread = float(tensor.float().std()) if tensor.numel() > 1 else 0.0
        new = torch.randn(shape, dtype=tensor.dtype, device=tensor.device) * (spread or 0.02)
    return torch.cat([tensor, new], dim=axis).contiguous()


def _reproject(tensor: torch.Tensor, axis: int, new_size: int) -> torch.Tensor:
    if not tensor.dtype.is_floating_point:
        return tensor.narrow(axis, 0, new_size).contiguous()
    matrix = get_reshsper(tensor.shape[axis], new_size, dtype=tensor.dtype, device=tensor.device)
    moved = tensor.movedim(axis, -1) @ matrix
    return moved.movedim(-1, axis).contiguous()


def _replace_tensor(gm: fx.GraphModule, name: str, value: torch.Tensor) -> None:
    owner, _, local = name.rpartition(".")
    module = gm.get_submodule(owner) if owner else gm
    if local in module._parameters:
        old = module._parameters[local]
        module._parameters[local] = nn.Parameter(value, requires_grad=old.requires_grad)
    else:
        module._buffers[local] = value


def _set_constant(gm: fx.GraphModule, slot: ConstantSlot, old_size: int, new_size: int) -> None:
    module = gm.get_submodule(slot.module)
    value = getattr(module, slot.attr)
    if slot.index is None:
        if value == old_size:
            setattr(module, slot.attr, new_size)
        return
    items = list(value)
    if items[slot.index] == old_size:
        items[slot.index] = new_size
        setattr(module, slot.attr, type(value)(items))


def _refresh_size_attributes(gm: fx.GraphModule, params: set[ParamAxis], old_size: int, new_size: int) -> None:
    for param in params:
        owner, _, local = param.name.rpartition(".")
        module = gm.get_submodule(owner) if owner else gm
        for attr, index in _size_attributes(module).get((local, param.axis), ()):
            _set_constant(gm, ConstantSlot(owner, attr, index), old_size, new_size)


def _constructor_arguments(module: nn.Module) -> tuple[tuple[str, object], ...]:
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


def _size_attributes(module: nn.Module) -> dict[tuple[str, int], list[tuple[str, int | None]]]:
    arguments = _constructor_arguments(module)
    try:
        hash(arguments)
    except TypeError:  # a constructor argument such as a dict: build the class without the cache
        return size_attributes.__wrapped__(type(module), arguments)
    return size_attributes(type(module), arguments)


@lru_cache(maxsize=256)
def size_attributes(cls: type, arguments: tuple[tuple[str, object], ...]) -> dict[tuple[str, int], list[tuple[str, int | None]]]:
    """Map (parameter name, axis) to the attributes (name, tuple index) that hold its size.

    The class is built on the ``meta`` device with each integer argument changed in turn; an
    argument whose change moves exactly that parameter axis by the same amount describes it.
    """
    if not arguments:
        return {}
    kwargs = dict(arguments)
    base = _build_shapes(cls, kwargs)
    if base is None:
        return {}
    found: dict[tuple[str, int], list[tuple[str, int | None]]] = {}
    for name, value in kwargs.items():
        for index, changed in _changed_values(value):
            shapes = _build_shapes(cls, {**kwargs, name: changed})
            if shapes is None:
                continue
            for param, shape in shapes.items():
                old = base.get(param)
                if old is None or len(old) != len(shape):
                    continue
                for axis, (before, after) in enumerate(zip(old, shape)):
                    if after == before + _PROBE_STEP:
                        found.setdefault((param, axis), []).append((name, index))
    return found


def _changed_values(value: object):
    if isinstance(value, int) and not isinstance(value, bool):
        yield None, value + _PROBE_STEP
    elif isinstance(value, tuple) and value and all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        for index in range(len(value)):
            items = list(value)
            items[index] += _PROBE_STEP
            yield index, tuple(items)


def _build_shapes(cls: type, kwargs: dict) -> dict[str, tuple[int, ...]] | None:
    try:
        with torch.device("meta"):
            module = cls(**kwargs)
    except Exception:  # noqa: BLE001 - this argument combination is not valid for the class
        return None
    named = list(module.named_parameters()) + list(module.named_buffers())
    return {name: tuple(tensor.shape) for name, tensor in named}
