"""Capture any PyTorch model as the FX graph that growingnn analyses and edits.

``torch.export`` records the model by running its Python code, so ``if`` statements on
configuration values and tensor shapes are handled (``fx.symbolic_trace`` fails on them,
which rules it out for Hugging Face models such as Qwen or Llama). Its graph is written in
low-level ``aten`` operations, so four passes bring it back to the form the rest of
growingnn works with:

1. Every call of a leaf module (``nn.Linear``, ``nn.Conv2d``, a norm, a dropout, ...) becomes
   a ``call_module`` node again. Layers stay layers, and ``train()``/``eval()`` keep their
   meaning for batch norm and dropout. Casts to the dtype a tensor already has are skipped first:
   Hugging Face's RMSNorm starts with ``hidden_states.to(torch.float32)``, which returns the input
   itself, so the residual sum after it reads the cast and the norm would seem to have two outputs.
2. A parameter read through reshapes that give back its own shape is read directly. Hugging Face
   hands ``conv.weight.squeeze(1)`` to a helper that calls ``F.conv1d(x, weight.unsqueeze(1))``
   (LFM, Qwen3.5); without this pass the convolution would not see its own parameter.
3. Common ``aten`` operations get their usual torch functions back (``aten.add.Tensor`` becomes
   ``operator.add``, ``aten.relu.default`` becomes ``torch.relu``, ...). Operations without a
   torch function stay as they are, and the graph analysis treats them as unknown.
4. The export's shape metadata is removed; ``LayerShapeAnalyser`` computes shapes afresh.

What the export cannot do:

- An ``if`` on tensor values (``if x.sum() > 0``) cannot be exported.
- Other ``if`` statements are recorded with the branch they took during the export, which runs
  in evaluation mode. A functional dropout that the export recorded as switched off
  (``F.dropout(x, p, self.training)``) becomes a dropout module, so it follows ``train()`` and
  ``eval()`` again; other code that depends on ``self.training`` keeps its evaluation branch.
- Input dimensions of size one in *example* stay fixed. Every other input dimension may
  change size afterwards, unless the model itself fixes it (a channel count, for example).
"""

from __future__ import annotations

import operator
from dataclasses import dataclass

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

aten = torch.ops.aten

# Only operations whose arguments match the torch function one to one belong here.
_TORCH_FUNCTIONS = {
    aten.add.Tensor: operator.add,
    aten.relu.default: torch.relu,
    aten.leaky_relu.default: F.leaky_relu,
    aten.elu.default: F.elu,
    aten.gelu.default: F.gelu,
    aten.silu.default: F.silu,
    aten.sigmoid.default: torch.sigmoid,
    aten.tanh.default: torch.tanh,
    aten.flatten.using_ints: torch.flatten,
    aten.squeeze.dim: torch.squeeze,
    aten.unsqueeze.default: torch.unsqueeze,
    aten.reshape.default: torch.reshape,
    aten.permute.default: torch.permute,
    aten.transpose.int: torch.transpose,
    aten.cat.default: torch.cat,
    aten.split.Tensor: torch.split,
    aten.dropout.default: F.dropout,
    aten.max_pool2d.default: F.max_pool2d,
    aten.avg_pool2d.default: F.avg_pool2d,
    aten.adaptive_avg_pool2d.default: F.adaptive_avg_pool2d,
}

# In-place operations, such as ``out += identity`` in torchvision's ResNet. They are rewritten
# out of place only when no other node reads the tensor they overwrite.
_IN_PLACE_TORCH_FUNCTIONS = {
    aten.add_.Tensor: operator.add,
    aten.relu_.default: torch.relu,
}

# Operations that return (values, indices) where the torch function returns the values alone.
_VALUES_ONLY_TORCH_FUNCTIONS = {
    aten.adaptive_max_pool2d.default: F.adaptive_max_pool2d,
}

# Casts that return the tensor itself when it already has the dtype and device asked for.
_CASTS = {aten.to.dtype, aten.to.dtype_layout, aten.to.device}

# Reshapes that keep the order of the elements: a chain of them that ends in the shape it started
# from gives back the same tensor.
_ORDER_KEEPING_RESHAPES = {
    aten.squeeze.dim, aten.squeeze.dims, aten.squeeze.default, aten.unsqueeze.default,
    aten.view.default, aten.reshape.default, aten._unsafe_view.default,
    aten.flatten.using_ints, aten.unflatten.int,
}

# Channel dropout (F.dropout1d/2d/3d) by the rank of its input.
_CHANNEL_DROPOUT_MODULES = {3: nn.Dropout1d, 4: nn.Dropout2d, 5: nn.Dropout3d}

_SHAPE_METADATA = ("val", "tensor_meta", "example_value")


@dataclass
class _LeafModuleCall:
    """The consecutive graph nodes that one call of a leaf module produced."""

    path: str
    nodes: list[fx.Node]

    def own_attributes(self) -> set[fx.Node]:
        """get_attr inputs that read this module's own parameters and buffers."""
        return {node for node in self._external_inputs()
                if node.op == "get_attr" and str(node.target).startswith(f"{self.path}.")}

    def tensor_inputs(self) -> list[fx.Node]:
        """Tensors the call reads from outside. Sizes read from outside (the export reuses one
        ``x.size()`` across calls, as in GPT-2's Conv1D) are left out: the module computes them
        again when it is called."""
        own = self.own_attributes()
        return [node for node in self._external_inputs()
                if node not in own and isinstance(node.meta.get("val"), torch.Tensor)]

    def outputs(self) -> list[fx.Node]:
        """Nodes whose result is used outside the call."""
        inside = set(self.nodes)
        return [node for node in self.nodes if any(user not in inside for user in node.users)]

    def _external_inputs(self) -> list[fx.Node]:
        inside = set(self.nodes)
        found = [node for member in self.nodes for node in member.all_input_nodes if node not in inside]
        return list(dict.fromkeys(found))


def export_graph_module(model: nn.Module, example: torch.Tensor) -> fx.GraphModule:
    """Export *model* with *example* as input and return its editable graph.

    *example* needs a batch of at least two, otherwise the export fixes the batch size to one.
    Parameters stay shared with *model*.
    """
    was_training = model.training
    model.eval()
    try:
        exported = torch.export.export(
            model, (example,), dynamic_shapes=(_every_dimension_may_change(example),)
        ).module()
        graph = exported.graph
        _remove_input_guards(graph)
        _skip_casts_that_change_nothing(graph)
        _restore_leaf_module_calls(graph, model, exported)
        _restore_functional_dropout(graph, exported)
        _read_parameters_reshaped_back_directly(graph, exported)
        _restore_torch_functions(graph)
        graph.eliminate_dead_code()  # e.g. a recurrent state the model computes and discards
        _remove_unused_attributes(graph)
        _remove_shape_metadata(graph)
        graph.lint()
        gm = fx.GraphModule(exported, graph, class_name=type(model).__name__)
        _check_same_output(model, gm, example)
    finally:
        model.train(was_training)
    gm.train(was_training)
    return gm


def _every_dimension_may_change(example: torch.Tensor) -> dict[int, object]:
    """Let the export decide per dimension: dynamic where the model allows it, else fixed."""
    return {dim: torch.export.Dim.AUTO for dim, size in enumerate(example.shape) if size > 1}


def _remove_input_guards(graph: fx.Graph) -> None:
    """Drop the export's checks: the input-shape guard (ShapeProp probes use a batch of one) and
    the operations that only assert metadata (they compute nothing, read values inside residual
    blocks, and go stale once a width changes)."""
    for node in reversed(list(graph.nodes)):
        guard = node.op == "call_module" and str(node.target).startswith("_guards")
        assertion = node.op == "call_function" and "val" in node.meta and node.meta["val"] is None
        if not node.users and (guard or assertion):
            graph.erase_node(node)


def _skip_casts_that_change_nothing(graph: fx.Graph) -> None:
    """Readers of a cast to the dtype and device a tensor already has read the tensor itself, as
    ``Tensor.to`` returns it; the unused casts are removed later with the other dead code."""
    for node in graph.nodes:
        if node.op != "call_function" or node.target not in _CASTS or node.kwargs.get("copy"):
            continue
        source, cast = node.args[0], node.meta.get("val")
        before = source.meta.get("val") if isinstance(source, fx.Node) else None
        if (isinstance(before, torch.Tensor) and isinstance(cast, torch.Tensor)
                and (before.dtype, before.device) == (cast.dtype, cast.device)):
            node.replace_all_uses_with(source)


def _restore_leaf_module_calls(graph: fx.Graph, model: nn.Module, exported: nn.Module) -> None:
    for call in _leaf_module_calls(graph, model):
        inputs, outputs = call.tensor_inputs(), call.outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            continue  # e.g. a rotary embedding with two inputs: its operations stay in the graph
        exported.set_submodule(call.path, model.get_submodule(call.path))
        with graph.inserting_before(outputs[0]):
            module_node = graph.call_module(call.path, args=(inputs[0],))
        module_node.meta["nn_module_stack"] = outputs[0].meta.get("nn_module_stack", {})
        module_node.meta["val"] = outputs[0].meta.get("val")  # later calls read it as their input
        outputs[0].replace_all_uses_with(module_node)
        for node in reversed(call.nodes):
            graph.erase_node(node)


def _leaf_module_calls(graph: fx.Graph, model: nn.Module) -> list[_LeafModuleCall]:
    """Group operation nodes by the leaf-module call that produced them, in graph order."""
    calls: list[_LeafModuleCall] = []
    current_key = None
    for node in graph.nodes:
        owner = _innermost_module(node)
        if owner is None or node.op != "call_function" or not _is_leaf(model, owner[1]):
            current_key = None
            continue
        key, path = owner
        inside = calls[-1].nodes if key == current_key else []
        if not isinstance(node.meta.get("val"), torch.Tensor) and not any(arg in inside for arg in node.all_input_nodes):
            continue  # a size read from outside the call: it stays, later calls may reuse it
        if key != current_key:
            calls.append(_LeafModuleCall(path, []))
            current_key = key
        calls[-1].nodes.append(node)
    return calls


def _innermost_module(node: fx.Node) -> tuple[str, str] | None:
    """(call key, module path) of the innermost module call that produced *node*."""
    stack = node.meta.get("nn_module_stack")
    if not stack:
        return None
    key, (path, _module_type) = list(stack.items())[-1]
    return key, path


def _is_leaf(model: nn.Module, path: str) -> bool:
    if not path:
        return False
    try:
        module = model.get_submodule(path)
    except AttributeError:
        return False
    return next(module.children(), None) is None


def _restore_functional_dropout(graph: fx.Graph, exported: nn.Module) -> None:
    """Turn each functional dropout that the export recorded as switched off into a dropout module.

    The export runs in evaluation mode, so ``F.dropout(x, p, self.training)`` is recorded with
    ``training=False`` and would stay off during training. A dropout written with a literal
    ``training=True`` is recorded as switched on and is left as it is.
    """
    count = 0
    for node in list(graph.nodes):
        if node.op != "call_function" or len(node.args) != 3:
            continue
        source, rate, training = node.args
        module_class = _dropout_module(node.target, source.meta.get("val"))
        if training or not rate or module_class is None:
            continue
        name = f"functional_dropout_{count}"
        while hasattr(exported, name):
            count += 1
            name = f"functional_dropout_{count}"
        count += 1
        exported.add_module(name, module_class(rate))
        with graph.inserting_before(node):
            module_node = graph.call_module(name, args=(source,))
        module_node.meta["val"] = node.meta.get("val")
        node.replace_all_uses_with(module_node)
        graph.erase_node(node)


def _dropout_module(target: object, value: object) -> type[nn.Module] | None:
    """The dropout module that does what the functional dropout *target* does to *value*."""
    if target is aten.dropout.default:
        return nn.Dropout
    if target is aten.feature_dropout.default and isinstance(value, torch.Tensor):
        return _CHANNEL_DROPOUT_MODULES.get(value.dim())
    return None


def _read_parameters_reshaped_back_directly(graph: fx.Graph, exported: nn.Module) -> None:
    """Operations that read a parameter through reshapes ending in the parameter's own shape
    (``w.squeeze(1).unsqueeze(1)``) read the parameter itself; the unused reshapes are removed
    later with the other dead code."""
    for node in graph.nodes:
        source = node
        while isinstance(source, fx.Node) and source.op == "call_function" and source.target in _ORDER_KEEPING_RESHAPES:
            source = source.args[0]
        if source is node or not isinstance(source, fx.Node) or source.op != "get_attr":
            continue
        reshaped = node.meta.get("val")
        if reshaped is not None and reshaped.shape == operator.attrgetter(source.target)(exported).shape:
            node.replace_all_uses_with(source)


def _restore_torch_functions(graph: fx.Graph) -> None:
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        if node.target in _VALUES_ONLY_TORCH_FUNCTIONS:
            _keep_values_only(graph, node)
            continue
        if node.target in _TORCH_FUNCTIONS:
            replacement = _TORCH_FUNCTIONS[node.target]
        elif node.target in _IN_PLACE_TORCH_FUNCTIONS and _overwrites_an_unshared_result(node):
            replacement = _IN_PLACE_TORCH_FUNCTIONS[node.target]
        else:
            continue
        if replacement is operator.add and node.kwargs:
            continue  # add with alpha has no operator.add equivalent
        if replacement is F.elu and len(node.args) > 2:
            continue  # aten.elu's scale arguments have no place in F.elu
        node.target = replacement


def _keep_values_only(graph: fx.Graph, node: fx.Node) -> None:
    """Replace an operation that returns (values, indices) by its torch function, which returns
    the values, when nothing reads the indices."""
    picks = list(node.users)
    if not all(pick.target is operator.getitem for pick in picks):
        return
    if any(pick.args[1] != 0 and pick.users for pick in picks):
        return
    node.target = _VALUES_ONLY_TORCH_FUNCTIONS[node.target]
    for pick in picks:
        pick.replace_all_uses_with(node)  # only the picks of the values have users
        graph.erase_node(pick)


def _overwrites_an_unshared_result(node: fx.Node) -> bool:
    """True when the tensor an in-place operation overwrites is an intermediate result that
    nothing else reads, so computing it out of place gives the same values."""
    overwritten = node.args[0]
    is_intermediate = overwritten.op in ("call_function", "call_module")
    return is_intermediate and len(overwritten.users) == 1


def _remove_unused_attributes(graph: fx.Graph) -> None:
    """Parameters and buffers now read inside restored module calls."""
    for node in list(graph.nodes):
        if node.op == "get_attr" and not node.users:
            graph.erase_node(node)


def _remove_shape_metadata(graph: fx.Graph) -> None:
    """Export shapes are symbolic and go stale after edits; ShapeProp recomputes them."""
    for node in graph.nodes:
        for key in _SHAPE_METADATA:
            node.meta.pop(key, None)


def _check_same_output(model: nn.Module, gm: fx.GraphModule, example: torch.Tensor) -> None:
    """Fail loudly when the rebuilt graph computes something other than the model.

    The export may reorder floating-point sums, so the tolerance grows with the size of the
    output: on Qwen3.5-0.8B logits of about 18 differ by 1.5e-5 in torch.export's own graph.
    """
    gm.eval()
    with torch.no_grad():
        expected, actual = model(example), gm(example)
    if isinstance(expected, torch.Tensor) and expected.is_floating_point() and expected.numel():
        tolerance = 1e-5 * max(1.0, float(expected.abs().max()))
        torch.testing.assert_close(actual, expected, rtol=1.3e-6, atol=tolerance,
                                   msg="Exported graph does not match the model's output")
        return
    torch.testing.assert_close(actual, expected, msg="Exported graph does not match the model's output")
