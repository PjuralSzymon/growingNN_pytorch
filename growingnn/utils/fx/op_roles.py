"""What each operation of a graph does to the axes of its tensors, found by running it.

No class, module name or list of operations is consulted. Every operation is run again on its
recorded inputs with one axis made larger, sometimes together with the matching axes of its
parameters, and the result says what the axis means to the operation:

- **carries**: the operation runs and the same axis of its output grows by the same amount, with
  the new entries at the end (an activation, a bias add, a norm, a pooling, a transpose);
- **absorbs**: the operation runs and its output keeps its shape, usually because parameter axes
  grew with the input (the input side of a linear layer or a convolution);
- **blocks**: nothing makes the operation accept the larger axis, or the new entries do not land
  at the end of the output (a reshape to a fixed head shape, a concatenation of a later input).

An operation **produces** an output axis when making one of its parameter axes larger makes that
output axis larger (the output side of a linear layer, a convolution or an embedding).

Inputs whose axis has the same size are enlarged together when one alone does not run, which is
how sums, gates and other merges are recognized. Parameters are read through the graph's
``get_attr`` nodes, through operations on parameters only (a transposed weight), and through the
module of a ``call_module`` node, so a home-made layer is analysed like a built-in one. Integer
attributes of a module that hold a width (``LayerNorm.normalized_shape``) are enlarged with it
when the module needs them to run.

The batch axis (axis 0) and axes of size one (broadcast axes) are never enlarged.
"""

from __future__ import annotations

import contextlib
import itertools
import operator
import zlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterator

import torch
import torch.fx as fx
import torch.nn as nn
from torch.utils._pytree import tree_map

from growingnn.utils.fx.dry_run import evaluation_mode
from growingnn.utils.fx.position_attention import is_query_or_key_of_a_head

# How much an axis is enlarged during a probe.
DELTA = 3
# Upper bound on the parameter-axis combinations tried for one input axis.
_MAX_COMBINATIONS = 256
# Values tried for the new entries of a parameter that is enlarged together with the features.
_NEUTRAL_CANDIDATES = (1.0, 0.0)


class AxisEffect(Enum):
    CARRIES = "carries"
    ABSORBS = "absorbs"
    BLOCKS = "blocks"


@dataclass(frozen=True)
class TensorAxis:
    """Axis *axis* of the *output*-th tensor that node *node* computes."""

    node: str
    output: int
    axis: int


@dataclass(frozen=True)
class ParamAxis:
    """Axis *axis* of the parameter or buffer at path *name* in the graph module."""

    name: str
    axis: int


@dataclass(frozen=True)
class ConstantSlot:
    """An integer attribute of a module that holds a width (*index* inside a tuple attribute)."""

    module: str
    attr: str
    index: int | None


@dataclass(frozen=True)
class AxisRole:
    """What the operation does when axis *input* of one of its inputs grows."""

    input: TensorAxis
    effect: AxisEffect
    partners: tuple[TensorAxis, ...] = ()       # other inputs that must grow with it
    params: tuple[ParamAxis, ...] = ()          # parameter axes that must grow with it
    constants: tuple[ConstantSlot, ...] = ()    # module attributes that must grow with it
    output: TensorAxis | None = None            # the output axis that grows (CARRIES)
    neutral: tuple[tuple[ParamAxis, float], ...] = ()  # value for new parameter entries (CARRIES)
    more_outputs: tuple[TensorAxis, ...] = ()   # axes of further outputs that grow too (values and indices)


@dataclass(frozen=True)
class Production:
    """Growing *params* (and *constants*) grows *output*: the operation creates this width."""

    params: tuple[ParamAxis, ...]
    constants: tuple[ConstantSlot, ...]
    output: TensorAxis


@dataclass
class OpRole:
    node: str
    axes: list[AxisRole] = field(default_factory=list)
    productions: list[Production] = field(default_factory=list)

    def role_of(self, axis: TensorAxis) -> AxisRole | None:
        return next((role for role in self.axes if axis == role.input or axis in role.partners), None)


@dataclass
class GraphRoles:
    """Roles of every operation, plus the shapes of every tensor the graph computed."""

    ops: dict[str, OpRole]
    shapes: dict[str, list[tuple[int, ...]]]   # node name -> shapes of its tensor outputs
    inputs: list[str]                          # placeholder node names
    outputs: list[TensorAxis]                  # axes the graph returns (batch axis excluded)
    users: dict[str, list[str]]                # node name -> names of the nodes that read it


def analyse_graph_roles(gm: fx.GraphModule, *example_inputs: torch.Tensor) -> GraphRoles:
    """Run *gm* on *example_inputs* and find the role of every operation along every axis."""
    values = _record_values(gm, example_inputs)
    params = _parameter_nodes(gm)
    prober = _Prober(gm, values, params)
    ops: dict[str, OpRole] = {}
    shapes = {node.name: [tuple(t.shape) for t in _tensors(values.get(node))]
              for node in gm.graph.nodes}
    for node in gm.graph.nodes:
        if node.op in ("call_function", "call_method", "call_module") and node not in params:
            if _tensors(values.get(node)):
                ops[node.name] = prober.analyse(node)
    output_node = next(node for node in gm.graph.nodes if node.op == "output")
    outputs = [TensorAxis(src.name, index, axis)
               for src in output_node.all_input_nodes if src not in params
               for index, shape in enumerate(shapes[src.name]) for axis in range(1, len(shape))]
    inputs = [node.name for node in gm.graph.nodes if node.op == "placeholder"]
    users = {node.name: [user.name for user in node.users] for node in gm.graph.nodes}
    return GraphRoles(ops, shapes, inputs, outputs, users)


def layer_modules(gm: fx.GraphModule, roles: GraphRoles) -> frozenset[str]:
    """Paths of the modules that act as layers: their parameters create a width (a production),
    as a linear layer, a convolution or an embedding does. Norms, activations and pooling only
    carry the widths they receive. The query and the key of an attention head are left out: they
    belong to their head, and the actions that work on layers leave them alone."""
    return frozenset(str(node.target) for node in gm.graph.nodes
                     if node.op == "call_module" and node.name in roles.ops and roles.ops[node.name].productions
                     and not is_query_or_key_of_a_head(node))


def _record_values(gm: fx.GraphModule, example_inputs: tuple[torch.Tensor, ...]) -> dict[fx.Node, Any]:
    values: dict[fx.Node, Any] = {}

    class Recorder(fx.Interpreter):
        def run_node(self, node):
            result = super().run_node(node)
            values[node] = result
            return result

    with evaluation_mode(gm):
        Recorder(gm).run(*example_inputs)
    return values


def _parameter_nodes(gm: fx.GraphModule) -> set[fx.Node]:
    """get_attr nodes and the operations computed from them alone (e.g. a transposed weight)."""
    found: set[fx.Node] = set()
    for node in gm.graph.nodes:
        if node.op == "get_attr" or (
                node.op in ("call_function", "call_method") and node.all_input_nodes
                and all(arg in found for arg in node.all_input_nodes)):
            found.add(node)
    return found


def _tensors(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (tuple, list)) and value and all(isinstance(v, torch.Tensor) for v in value):
        return list(value)
    return []


@dataclass(frozen=True)
class _Names:
    """Renaming of the nodes, parameters and module of one operation."""

    nodes: dict[str, str]
    params: dict[str, str]
    modules: dict[str, str]

    def inverse(self) -> _Names:
        flip = lambda mapping: {new: old for old, new in mapping.items()}
        return _Names(flip(self.nodes), flip(self.params), flip(self.modules))

    def module(self, path: str) -> str:
        for old, new in self.modules.items():
            if path == old or path.startswith(old + "."):
                return new + path[len(old):]
        return path


def _relabel(role: OpRole, names: _Names) -> OpRole:
    tensor = lambda t: None if t is None else TensorAxis(names.nodes.get(t.node, t.node), t.output, t.axis)
    param = lambda p: ParamAxis(names.params.get(p.name, p.name), p.axis)
    constant = lambda c: ConstantSlot(names.module(c.module), c.attr, c.index)
    axes = [AxisRole(tensor(r.input), r.effect, tuple(map(tensor, r.partners)), tuple(map(param, r.params)),
                     tuple(map(constant, r.constants)), tensor(r.output),
                     tuple((param(p), value) for p, value in r.neutral),
                     tuple(map(tensor, r.more_outputs))) for r in role.axes]
    productions = [Production(tuple(map(param, p.params)), tuple(map(constant, p.constants)), tensor(p.output))
                   for p in role.productions]
    return OpRole(names.nodes.get(role.node, role.node), axes, productions)


def _settings(module: nn.Module) -> tuple:
    """Plain attributes of *module* and its submodules (sizes, rates, flags) that can change what
    the module computes."""
    plain = (int, float, bool, str, type(None))
    found = []
    for path, sub in module.named_modules():
        for attr, value in sorted(vars(sub).items()):
            if attr.startswith("_"):
                continue
            if isinstance(value, plain) or (isinstance(value, (tuple, list)) and all(isinstance(v, plain) for v in value)):
                found.append((path, attr, value))
        found.append((path, type(sub), sub.training))
    return tuple(found)


@dataclass
class _Run:
    """One enlarged run of an operation."""

    inputs: dict[tuple[fx.Node, int], float | None] = field(default_factory=dict)  # None: random
    params: dict[ParamAxis, float | None] = field(default_factory=dict)    # None: random fill
    constants: tuple[ConstantSlot, ...] = ()
    seed: int = 0


class _Prober:
    def __init__(self, gm: fx.GraphModule, values: dict[fx.Node, Any], params: set[fx.Node]):
        self.gm = gm
        self.values = values
        self.params = params
        self._cache: dict[str, OpRole] = {}

    # ----- slots of one operation -------------------------------------------------------------

    def _param_slots(self, node: fx.Node) -> dict[str, torch.Tensor]:
        if node.op == "call_module":
            module = self.gm.get_submodule(str(node.target))
            named = itertools.chain(module.named_parameters(), module.named_buffers())
            return {f"{node.target}.{name}": tensor for name, tensor in named}
        slots: dict[str, torch.Tensor] = {}
        stack = [arg for arg in node.all_input_nodes if arg in self.params]
        while stack:
            current = stack.pop()
            if current.op == "get_attr":
                value = self.values.get(current)
                if isinstance(value, torch.Tensor):
                    slots[str(current.target)] = value
            else:
                stack.extend(current.all_input_nodes)
        return slots

    def _constant_slots(self, node: fx.Node) -> dict[ConstantSlot, int]:
        if node.op != "call_module":
            return {}
        found: dict[ConstantSlot, int] = {}
        root = self.gm.get_submodule(str(node.target))
        for path, module in root.named_modules():
            full = f"{node.target}.{path}" if path else str(node.target)
            for attr, value in vars(module).items():
                if attr.startswith("_"):
                    continue
                if isinstance(value, int) and not isinstance(value, bool):
                    found[ConstantSlot(full, attr, None)] = value
                elif isinstance(value, (tuple, list)) and value and all(
                        isinstance(v, int) and not isinstance(v, bool) for v in value):
                    for index, item in enumerate(value):
                        found[ConstantSlot(full, attr, index)] = item
        return found

    def _activation_inputs(self, node: fx.Node) -> list[fx.Node]:
        return [arg for arg in node.all_input_nodes
                if arg not in self.params and isinstance(self.values.get(arg), torch.Tensor)]

    # ----- running ----------------------------------------------------------------------------

    def _run(self, node: fx.Node, run: _Run) -> list[torch.Tensor] | None:
        """Outputs of *node* with the enlargements of *run*; None when it does not run."""
        def enlarge(tensor: torch.Tensor, key: str, axes: list[tuple[int, float | None]]) -> torch.Tensor:
            for axis, fill in axes:
                tensor = torch.cat([tensor, _extra(tensor, axis, fill, run.seed, key)], dim=axis)
            return tensor

        param_values: dict[str, torch.Tensor] = {}
        for slot, value in self._param_slots(node).items():
            axes = [(p.axis, fill) for p, fill in run.params.items() if p.name == slot]
            param_values[slot] = enlarge(value, slot, axes) if axes else value

        computed: dict[fx.Node, Any] = {}

        def load(arg: Any) -> Any:
            if not isinstance(arg, fx.Node):
                return arg
            if arg in self.params:
                return parameter_value(arg)
            value = self.values[arg]
            axes = [(axis, fill) for (src, axis), fill in run.inputs.items() if src is arg]
            return enlarge(value, arg.name, axes) if axes and isinstance(value, torch.Tensor) else value

        def parameter_value(arg: fx.Node) -> Any:
            if arg not in computed:
                if arg.op == "get_attr":
                    computed[arg] = param_values.get(str(arg.target), self.values.get(arg))
                else:
                    args, kwargs = tree_map(load, (arg.args, arg.kwargs))
                    computed[arg] = _call(self.gm, arg, args, kwargs, param_values={})
            return computed[arg]

        try:
            args, kwargs = tree_map(load, (node.args, node.kwargs))
            with evaluation_mode(self.gm), self._constants_enlarged(run.constants):
                local, meta_local = {}, {}
                if node.op == "call_module":
                    prefix = f"{node.target}."
                    local = {name[len(prefix):]: value for name, value in param_values.items()
                             if any(p.name == name for p in run.params)}
                    meta_local = {name[len(prefix):]: _meta(value) for name, value in param_values.items()}
                _check_shapes_on_meta(self.gm, node, args, kwargs, meta_local)
                result = _call(self.gm, node, args, kwargs, local)
        except Exception:  # noqa: BLE001 - any failure means the operation rejects this enlargement
            return None
        tensors = _tensors(result)
        return tensors or None

    @contextlib.contextmanager
    def _constants_enlarged(self, constants: tuple[ConstantSlot, ...]) -> Iterator[None]:
        saved: list[tuple[nn.Module, str, Any]] = []
        try:
            for slot in constants:
                module = self.gm.get_submodule(slot.module)
                value = getattr(module, slot.attr)
                saved.append((module, slot.attr, value))
                if slot.index is None:
                    setattr(module, slot.attr, value + DELTA)
                else:
                    items = list(value)
                    items[slot.index] += DELTA
                    setattr(module, slot.attr, type(value)(items))
            yield
        finally:
            for module, attr, value in reversed(saved):
                setattr(module, attr, value)

    # ----- analysis ---------------------------------------------------------------------------

    def analyse(self, node: fx.Node) -> OpRole:
        """Roles of *node*. Operations with the same signature (operation, module settings,
        argument shapes) are probed once: a 24-layer decoder costs about as much as one layer."""
        key = self._signature(node)
        names = self._relative_names(node)
        if key not in self._cache:
            self._cache[key] = _relabel(self._analyse(node), names)
        return _relabel(self._cache[key], names.inverse())

    def _signature(self, node: fx.Node) -> str:
        def describe(arg: Any) -> Any:
            if not isinstance(arg, fx.Node):
                return arg
            if arg in self.params:
                return "parameter"
            value = self.values.get(arg)
            if isinstance(value, torch.Tensor):
                return ("tensor", tuple(value.shape), value.dtype)
            if _tensors(value):
                return ("tensors", tuple((tuple(t.shape), t.dtype) for t in value))
            return ("value", value)

        if node.op == "call_module":
            module = self.gm.get_submodule(str(node.target))
            target: Any = (type(module), _settings(module))
        else:
            target = node.target
        slots = tuple((tuple(t.shape), t.dtype) for t in self._param_slots(node).values())
        return repr((node.op, target, tree_map(describe, (node.args, node.kwargs)), slots))

    def _relative_names(self, node: fx.Node) -> _Names:
        """Node, parameter and module names of *node* mapped to names that do not depend on where
        the operation sits in the graph."""
        nodes = {source.name: f"#input{index}" for index, source in enumerate(node.all_input_nodes)}
        nodes[node.name] = "#output"
        params = {slot: f"#param{index}" for index, slot in enumerate(self._param_slots(node))}
        modules = {str(node.target): "#module"} if node.op == "call_module" else {}
        return _Names(nodes, params, modules)

    def _analyse(self, node: fx.Node) -> OpRole:
        role = OpRole(node.name)
        base_shapes = [tuple(t.shape) for t in _tensors(self.values[node])]
        for source in node.all_input_nodes:
            if source not in self.params and isinstance(self.values.get(source), (tuple, list)):
                role.axes.extend(_selected_output(node, source, self.values))
        if role.axes:  # indexing into a tuple of outputs: nothing to probe
            return role
        activations = self._activation_inputs(node)
        done: set[tuple[fx.Node, int]] = set()
        for source in activations:
            for axis in range(1, self.values[source].dim()):
                if (source, axis) in done or self.values[source].shape[axis] == 1:
                    continue
                axis_role = self._axis_role(node, source, axis, activations, base_shapes)
                done.add((source, axis))
                for partner in axis_role.partners:
                    done.add((next(a for a in activations if a.name == partner.node), partner.axis))
                role.axes.append(axis_role)
        role.productions = self._productions(node, base_shapes)
        return role

    def _axis_role(self, node, source, axis, activations, base_shapes) -> AxisRole:
        size = self.values[source].shape[axis]
        here = TensorAxis(source.name, 0, axis)
        slots = self._param_slots(node)
        partner_sets = [[]]
        partners = _broadcast_partners(source, axis, activations, self.values)
        if partners:
            partner_sets.append(partners)
        constants = [slot for slot, value in self._constant_slots(node).items() if value == size]
        for partner_set in partner_sets:
            inputs = {(source, axis): None, **{p: None for p in partner_set}}
            for constant_set in ([], constants) if constants else ([],):
                for combo in _combinations(slots, size):
                    run = _Run(inputs=dict(inputs), params={p: None for p in combo},
                               constants=tuple(constant_set))
                    result = self._run(node, run)
                    if result is None:
                        continue
                    shapes = [tuple(t.shape) for t in result]
                    run = self._fewest_constants(node, run)
                    partner_axes = tuple(TensorAxis(p.name, 0, a) for p, a in partner_set)
                    if shapes == base_shapes:
                        return AxisRole(here, AxisEffect.ABSORBS, partner_axes, tuple(combo), run.constants)
                    grown = _grown_axes(base_shapes, shapes)
                    if not grown or not all(self._new_entries_at_end(node, run, axis) for axis in grown):
                        return AxisRole(here, AxisEffect.BLOCKS, partner_axes)
                    neutral = self._neutral_values(node, run, grown[0])
                    if neutral is None:
                        return AxisRole(here, AxisEffect.BLOCKS, partner_axes)
                    outputs = [TensorAxis(node.name, index, grown_axis) for index, grown_axis in grown]
                    return AxisRole(here, AxisEffect.CARRIES, partner_axes, tuple(combo), run.constants,
                                    outputs[0], tuple(neutral.items()), tuple(outputs[1:]))
        return AxisRole(here, AxisEffect.BLOCKS)

    def _fewest_constants(self, node: fx.Node, run: _Run) -> _Run:
        """Drop the enlarged constants the operation runs without."""
        needed = list(run.constants)
        for slot in list(needed):
            trial = _Run(run.inputs, run.params, tuple(c for c in needed if c != slot))
            if self._run(node, trial) is not None:
                needed.remove(slot)
        return _Run(run.inputs, run.params, tuple(needed))

    def _new_entries_at_end(self, node: fx.Node, run: _Run, grown: tuple[int, int]) -> bool:
        """The new entries land at the end of the grown axis: the last entries change with the new
        values, or the old entries keep their values and places (as when the new entries only meet
        zeros, after a ReLU on a small probe)."""
        index, axis = grown
        first = self._run(node, _Run(run.inputs, run.params, run.constants, seed=1))
        second = self._run(node, _Run(run.inputs, run.params, run.constants, seed=2))
        if first is None or second is None:
            return False
        tail = lambda tensor: tensor[index].narrow(axis, tensor[index].shape[axis] - DELTA, DELTA)
        if not torch.equal(tail(first), tail(second)):
            return True
        before = _tensors(self.values[node])[index]
        return torch.equal(first[index].narrow(axis, 0, before.shape[axis]), before)

    def _neutral_values(self, node: fx.Node, run: _Run, grown: tuple[int, int]) -> dict[ParamAxis, float] | None:
        """Values for the new parameter entries: identity on the new features if possible, else
        any values that keep the new features finite."""
        if not run.params:
            return {}
        index, axis = grown
        params = list(run.params)
        finite: dict[ParamAxis, float] | None = None
        if len(params) <= 6:  # fewest non-zero values first: BatchNorm gets weight 1, bias 0, mean 0, var 1
            choices = sorted(itertools.product(_NEUTRAL_CANDIDATES, repeat=len(params)),
                             key=lambda values: sum(value != 0 for value in values))
        else:
            choices = [tuple([c] * len(params)) for c in _NEUTRAL_CANDIDATES]
        source_axis = next(iter(run.inputs))
        for values in choices:
            trial = _Run(run.inputs, dict(zip(params, values)), run.constants)
            result = self._run(node, trial)
            if result is None:
                continue
            out = result[index]
            new_out = out.narrow(axis, out.shape[axis] - DELTA, DELTA)
            if not torch.isfinite(new_out).all():
                continue
            candidate = dict(zip(params, values))
            finite = finite or candidate
            new_in = self._enlarged_input_tail(trial, source_axis)
            if new_in is not None and new_in.shape == new_out.shape and torch.allclose(
                    new_out.float(), new_in.float(), rtol=1e-3, atol=1e-4):
                return candidate
        return finite

    def _enlarged_input_tail(self, run: _Run, source_axis: tuple[fx.Node, int]) -> torch.Tensor | None:
        """The new entries _run appended to the probed input."""
        source, axis = source_axis
        value = self.values[source]
        if not value.dtype.is_floating_point:
            return None
        return _extra(value, axis, None, run.seed, source.name)

    def _productions(self, node: fx.Node, base_shapes) -> list[Production]:
        found: list[Production] = []
        covered: set[ParamAxis] = set()
        slots = self._param_slots(node)
        constants = self._constant_slots(node)
        for name, tensor in slots.items():
            for axis in range(tensor.dim()):
                start = ParamAxis(name, axis)
                if start in covered:
                    continue
                size = tensor.shape[axis]
                others = {n: t for n, t in slots.items() if n != name}
                matching_constants = [slot for slot, value in constants.items() if value == size]
                production = self._production_from(node, start, others, size, matching_constants, base_shapes)
                if production is not None:
                    found.append(production)
                    covered.update(production.params)
        return found

    def _production_from(self, node, start, others, size, constants, base_shapes) -> Production | None:
        for constant_set in ([], constants) if constants else ([],):
            for combo in _combinations(others, size):
                params = (start, *combo)
                run = _Run(params={p: None for p in params}, constants=tuple(constant_set))
                result = self._run(node, run)
                if result is None:
                    continue
                grown = _grown_axis(base_shapes, [tuple(t.shape) for t in result])
                if grown is None or grown[1] == 0:
                    break  # this parameter axis does not create an output axis
                run = self._fewest_constants(node, run)
                if not self._new_entries_at_end(node, run, grown):
                    break
                return Production(params, run.constants, TensorAxis(node.name, *grown))
        return None


def _extra(tensor: torch.Tensor, axis: int, fill: float | None, seed: int, key: str) -> torch.Tensor:
    """DELTA new entries along *axis*: *fill*, or noise that depends only on *seed* and *key*.

    The noise is positive (between 0.5 and 1.5), so operations such as ReLU do not turn the new
    entries into zeros and hide where they went."""
    shape = list(tensor.shape)
    shape[axis] = DELTA
    if fill is not None:
        return torch.full(shape, fill, dtype=tensor.dtype, device=tensor.device)
    if not tensor.dtype.is_floating_point:
        return torch.zeros(shape, dtype=tensor.dtype, device=tensor.device)
    generator = torch.Generator().manual_seed(zlib.crc32(f"{seed}/{key}/{axis}".encode()))
    noise = torch.rand(shape, generator=generator, dtype=torch.float32) + 0.5
    return noise.to(device=tensor.device, dtype=tensor.dtype)


def _meta(value: Any) -> Any:
    return torch.empty_like(value, device="meta") if isinstance(value, torch.Tensor) else value


def _check_shapes_on_meta(gm: fx.GraphModule, node: fx.Node, args, kwargs,
                          param_values: dict[str, torch.Tensor]) -> None:
    """Run *node* on shape-only copies of its arguments first, so a wrong shape raises an error.

    Some CPU kernels do not check their arguments and crash the process instead (in PyTorch 2.11,
    scaled_dot_product_attention with keys and values of different lengths). An operation without
    a meta implementation is not checked here.
    """
    meta_args, meta_kwargs = tree_map(_meta, (args, kwargs))
    try:
        _call(gm, node, meta_args, meta_kwargs, param_values)
    except NotImplementedError:
        pass


def _call(gm: fx.GraphModule, node: fx.Node, args, kwargs, param_values: dict[str, torch.Tensor]):
    if node.op == "call_module":
        module = gm.get_submodule(str(node.target))
        if param_values:
            return torch.func.functional_call(module, param_values, tuple(args), kwargs, strict=False)
        return module(*args, **kwargs)
    if node.op == "call_method":
        receiver, *rest = args
        return getattr(receiver, node.target)(*rest, **kwargs)
    return node.target(*args, **kwargs)


def _combinations(slots: dict[str, torch.Tensor], size: int) -> list[tuple[ParamAxis, ...]]:
    """Ways to enlarge at most one axis of size *size* per parameter, fewest enlargements first."""
    options = [[None] + [ParamAxis(name, axis) for axis in range(tensor.dim()) if tensor.shape[axis] == size]
               for name, tensor in slots.items()]
    options = [choice for choice in options if len(choice) > 1]
    combos: list[tuple[ParamAxis, ...]] = []
    for chosen in itertools.product(*options):
        combos.append(tuple(p for p in chosen if p is not None))
        if len(combos) >= _MAX_COMBINATIONS * 4:
            break
    combos.sort(key=len)
    return combos[:_MAX_COMBINATIONS]


def _broadcast_partners(source: fx.Node, axis: int, activations: list[fx.Node],
                        values: dict[fx.Node, Any]) -> list[tuple[fx.Node, int]]:
    """Other inputs whose axis lines up with *axis* (counted from the end) and has its size."""
    shape = values[source].shape
    from_end = axis - len(shape)
    partners = []
    for other in activations:
        if other is source:
            continue
        other_shape = values[other].shape
        other_axis = len(other_shape) + from_end
        if other_axis >= 1 and other_shape[other_axis] == shape[axis]:
            partners.append((other, other_axis))
    return partners


def _grown_axes(base: list[tuple[int, ...]], shapes: list[tuple[int, ...]]) -> list[tuple[int, int]]:
    """(output index, axis) of every output axis that grew by DELTA; empty when anything else
    changed or one output grew on several axes. Several outputs may grow together, as the values
    and the indices of a max over another axis do."""
    if len(base) != len(shapes):
        return []
    grown = []
    for index, (before, after) in enumerate(zip(base, shapes)):
        if len(before) != len(after):
            return []
        for axis, (b, a) in enumerate(zip(before, after)):
            if a == b + DELTA:
                grown.append((index, axis))
            elif a != b:
                return []
    one_axis_per_output = len({index for index, _ in grown}) == len(grown)
    return grown if one_axis_per_output else []


def _grown_axis(base: list[tuple[int, ...]], shapes: list[tuple[int, ...]]) -> tuple[int, int] | None:
    """(output index, axis) when exactly one output axis grew by DELTA and nothing else changed."""
    grown = _grown_axes(base, shapes)
    return grown[0] if len(grown) == 1 else None


def _selected_output(node: fx.Node, source: fx.Node, values: dict[fx.Node, Any]) -> list[AxisRole]:
    """Indexing a tuple of outputs passes the selected tensor's axes through unchanged."""
    if node.target is not operator.getitem or not isinstance(node.args[1], int):
        return []
    index = node.args[1]
    value = values[source][index]
    if not isinstance(value, torch.Tensor):
        return []
    return [AxisRole(TensorAxis(source.name, index, axis), AxisEffect.CARRIES,
                     output=TensorAxis(node.name, 0, axis)) for axis in range(1, value.dim())]
