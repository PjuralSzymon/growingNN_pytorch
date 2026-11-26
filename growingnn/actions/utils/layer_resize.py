import copy

import torch
import torch.fx as fx
import torch.nn as nn

from growingnn.core import config
from growingnn.core.config import PASSTHROUGH_MODULES_TO_UPDATE, PROPAGATION_RESIZABLE_MODULES, PASSTHROUGH_MODULES
from growingnn.core.logger import logger
from growingnn.actions.utils.dry_run import edit_keeps_network_working
from growingnn.utils.fx import ModuleResolver, NodeEditor, NodeTypeChecker, NodeWidthAnalyser, PropagationVerdict
from growingnn.actions.utils.layer_Factory import ConvFactory, LinearFactory
from growingnn.utils.quaziIdentity import get_reshsper


def _find_conv_submodule(mod: nn.Module, prefix: str) -> tuple[str, nn.Conv2d] | None:
    if isinstance(mod, nn.Conv2d):
        return prefix, mod
    if isinstance(mod, nn.Sequential):
        for name, child in mod.named_children():
            path = f"{prefix}.{name}" if prefix else name
            found = _find_conv_submodule(child, path)
            if found is not None:
                return found
    return None


def _sequential_branch_resizable(mod: nn.Module) -> bool:
    if isinstance(mod, PROPAGATION_RESIZABLE_MODULES) or isinstance(mod, PASSTHROUGH_MODULES_TO_UPDATE):
        return True
    if isinstance(mod, PASSTHROUGH_MODULES):
        return False
    if isinstance(mod, nn.Sequential):
        return any(_sequential_branch_resizable(child) for child in mod.children())
    return False


def _rescale_sequential_output(gm, name: str, mod: nn.Sequential, width: int) -> None:
    found = _find_conv_submodule(mod, name)
    if found is None:
        return
    path, conv = found
    if conv.out_channels != width:
        NodeEditor.replace_submodule(gm, path, ConvFactory.create_conv_with_rescaled_output_channels(conv, width))


def _rescale_sequential_input(gm, name: str, mod: nn.Sequential, width: int) -> None:
    """Resize the input of the first convolution or linear layer inside a residual branch."""
    for child_name, child in mod.named_children():
        path = f"{name}.{child_name}"
        if isinstance(child, nn.Conv2d):
            if child.in_channels != width:
                NodeEditor.replace_submodule(gm, path, ConvFactory.create_conv_with_rescaled_input_channels(child, width))
            return
        if isinstance(child, nn.Linear):
            if child.in_features != width:
                NodeEditor.replace_submodule(gm, path, LinearFactory.create_linear_with_rescaled_connections(child, width))
            return


def _sequential_input_width(mod: nn.Sequential) -> int | None:
    for child in mod.children():
        if isinstance(child, nn.Conv2d):
            return child.in_channels
        if isinstance(child, nn.Linear):
            return child.in_features
    return None


def _norm_feature_width(mod: nn.Module) -> int | None:
    if isinstance(mod, PASSTHROUGH_MODULES_TO_UPDATE):
        return int(mod.num_features)
    if isinstance(mod, nn.LayerNorm):
        shape = mod.normalized_shape
        if isinstance(shape, tuple):
            return int(shape[-1]) if shape else None
        return int(shape)
    return None


def _module_output_width(mod: nn.Module) -> int:
    if isinstance(mod, nn.Linear):
        return mod.out_features
    if isinstance(mod, nn.Conv2d):
        return mod.out_channels
    norm_w = _norm_feature_width(mod)
    if norm_w is not None:
        return norm_w
    raise TypeError(f"Unsupported module type for width query: {type(mod).__name__}")


def _rescale_batch_norm(gm, name, mod, width):
    if mod.num_features == width:
        return
    device, dtype = mod.weight.device, mod.weight.dtype
    bn = type(mod)(width, eps=mod.eps, momentum=mod.momentum, affine=mod.affine, track_running_stats=mod.track_running_stats)
    bn = bn.to(device=device, dtype=dtype)
    with torch.no_grad():
        if mod.affine:
            R = get_reshsper(mod.num_features, width, dtype=mod.weight.dtype, device=mod.weight.device)
            bn.weight.copy_((R.T @ mod.weight).contiguous())
            bn.bias.copy_((R.T @ mod.bias).contiguous())
        if mod.track_running_stats:
            R = get_reshsper(mod.num_features, width, dtype=mod.running_mean.dtype, device=mod.running_mean.device)
            bn.running_mean.copy_((R.T @ mod.running_mean).contiguous())
            bn.running_var.copy_((R.T @ mod.running_var).contiguous())
            bn.num_batches_tracked.copy_(mod.num_batches_tracked)
    NodeEditor.replace_submodule(gm, name, bn)


def _rescale_layer_norm(gm, name, mod: nn.LayerNorm, width: int) -> None:
    if _norm_feature_width(mod) == width:
        return
    device, dtype = mod.weight.device, mod.weight.dtype
    # Keep trailing-dim LayerNorm (ViT-style); drop leading normalized dims if any.
    ln = nn.LayerNorm(width, eps=mod.eps, elementwise_affine=mod.elementwise_affine)
    ln = ln.to(device=device, dtype=dtype)
    with torch.no_grad():
        if mod.elementwise_affine:
            old_w = _norm_feature_width(mod)
            R = get_reshsper(old_w, width, dtype=mod.weight.dtype, device=mod.weight.device)
            ln.weight.copy_((R.T @ mod.weight.reshape(-1)).contiguous())
            ln.bias.copy_((R.T @ mod.bias.reshape(-1)).contiguous())
    NodeEditor.replace_submodule(gm, name, ln)


def _rescale_linear_output(gm, name, mod: nn.Linear, width: int) -> None:
    if mod.out_features != width:
        NodeEditor.replace_submodule(gm, name, LinearFactory.create_linear_with_rescaled_neurons(mod, width))


def _rescale_linear_input(gm, name, mod: nn.Linear, width: int) -> None:
    if mod.in_features != width:
        NodeEditor.replace_submodule(gm, name, LinearFactory.create_linear_with_rescaled_connections(mod, width))


def _rescale_conv_output(gm, name, mod: nn.Conv2d, width: int) -> None:
    if mod.out_channels != width:
        NodeEditor.replace_submodule(gm, name, ConvFactory.create_conv_with_rescaled_output_channels(mod, width))


def _rescale_conv_input(gm, name, mod: nn.Conv2d, width: int) -> None:
    if mod.in_channels != width:
        NodeEditor.replace_submodule(gm, name, ConvFactory.create_conv_with_rescaled_input_channels(mod, width))


_OUTPUT_RESIZE_CHAIN = (
    (nn.Linear, _rescale_linear_output),
    (nn.Conv2d, _rescale_conv_output),
    (PASSTHROUGH_MODULES_TO_UPDATE, _rescale_batch_norm),
    (nn.LayerNorm, _rescale_layer_norm),
)
_INPUT_RESIZE_CHAIN = (
    (nn.Linear, _rescale_linear_input),
    (nn.Conv2d, _rescale_conv_input),
    (PASSTHROUGH_MODULES_TO_UPDATE, _rescale_batch_norm),
    (nn.LayerNorm, _rescale_layer_norm),
    (nn.Sequential, _rescale_sequential_input),
)


def _apply_output_resize(gm, name: str, mod: nn.Module, width: int) -> bool:
    for types, handler in _OUTPUT_RESIZE_CHAIN:
        if isinstance(mod, types):
            handler(gm, name, mod, width)
            return True
    return False


def _apply_input_resize(gm, name: str, mod: nn.Module, width: int) -> bool:
    for types, handler in _INPUT_RESIZE_CHAIN:
        if isinstance(mod, types):
            handler(gm, name, mod, width)
            return True
    return False


def _rescale_output_neurons(gm, name, mod, width):
    _apply_output_resize(gm, name, mod, width)


def _rescale_input_connections(gm, name, mod, width):
    if not NodeWidthAnalyser.all_sites_match_width(gm, name, width):
        return
    _apply_input_resize(gm, name, mod, width)


_HEAD_NAME_CANDIDATES = ("output", "head", "fc", "classifier")


def _find_head_linear_name(gm: fx.GraphModule) -> str | None:
    """Prefer a named classifier Linear; else a Linear reached only through passthrough/norm."""
    for name in _HEAD_NAME_CANDIDATES:
        mod = ModuleResolver.get_layer_module(name, gm)
        if isinstance(mod, nn.Linear):
            return name
    output_node = next((n for n in gm.graph.nodes if n.op == "output"), None)
    if output_node is None or not output_node.all_input_nodes:
        return None
    cur = output_node.all_input_nodes[0]
    seen: set[fx.Node] = set()
    while cur is not None and cur not in seen:
        seen.add(cur)
        if cur.op == "call_module":
            mod = ModuleResolver.get_layer_module(cur.target, gm)
            if isinstance(mod, nn.Linear):
                return str(cur.target)
            if isinstance(mod, (PASSTHROUGH_MODULES, PASSTHROUGH_MODULES_TO_UPDATE, nn.LayerNorm)):
                cur = cur.all_input_nodes[0] if cur.all_input_nodes else None
                continue
            return None
        if NodeTypeChecker.is_passthrough(gm, cur):
            cur = cur.all_input_nodes[0] if cur.all_input_nodes else None
            continue
        return None
    return None


def _snapshot_pinned_head_out(gm: fx.GraphModule) -> tuple[str | None, int | None]:
    """Return (head_name, out_features) to keep fixed during the global fix sweep."""
    name = _find_head_linear_name(gm)
    if name is None:
        return None, None
    mod = ModuleResolver.get_layer_module(name, gm)
    if not isinstance(mod, nn.Linear):
        return None, None
    return name, int(mod.out_features)


def _module_input_width(mod: nn.Module) -> int | None:
    if isinstance(mod, nn.Linear):
        return mod.in_features
    if isinstance(mod, nn.Conv2d):
        return mod.in_channels
    if isinstance(mod, nn.Sequential):
        return _sequential_input_width(mod)
    return _norm_feature_width(mod)


def _agreed_input_width(gm: fx.GraphModule, node: fx.Node) -> int | None:
    if not node.all_input_nodes:
        return None
    widths = [NodeWidthAnalyser.node_output_width(gm, inp) for inp in node.all_input_nodes]
    if any(w is None for w in widths) or len(set(widths)) != 1:
        return None
    return widths[0]


def _nearest_output_resize_target(
    gm: fx.GraphModule, node: fx.Node
) -> tuple[str, nn.Module] | None:
    """Walk upstream through passthrough/BN/add to the nearest Linear/Conv/Sequential to rescale."""
    seen: set[fx.Node] = set()
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if cur.op == "call_module":
            mod = ModuleResolver.get_layer_module(cur.target, gm)
            if mod is None:
                continue
            name = str(cur.target)
            if isinstance(mod, PROPAGATION_RESIZABLE_MODULES):
                return name, mod
            if isinstance(mod, nn.Sequential) and _sequential_branch_resizable(mod):
                return name, mod
            # BN / LayerNorm follow the producer; do not stop here or add-sync oscillates.
            if isinstance(mod, (PASSTHROUGH_MODULES, PASSTHROUGH_MODULES_TO_UPDATE, nn.LayerNorm)):
                stack.extend(cur.all_input_nodes)
                continue
        if NodeTypeChecker.is_passthrough(gm, cur) or NodeTypeChecker.is_add(cur):
            stack.extend(cur.all_input_nodes)
    return None


def _current_site_output_width(gm: fx.GraphModule, name: str, mod: nn.Module) -> int | None:
    if isinstance(mod, nn.Sequential):
        found = _find_conv_submodule(mod, name)
        return None if found is None else found[1].out_channels
    if isinstance(mod, (PROPAGATION_RESIZABLE_MODULES, PASSTHROUGH_MODULES_TO_UPDATE)):
        return _module_output_width(mod)
    return None


def _fix_site_output_width(gm: fx.GraphModule, name: str, mod: nn.Module, width: int) -> bool:
    before = _current_site_output_width(gm, name, mod)
    if before == width:
        return False
    if isinstance(mod, nn.Sequential):
        _rescale_sequential_output(gm, name, mod, width)
    else:
        _rescale_output_neurons(gm, name, mod, width)
    updated = ModuleResolver.get_layer_module(name, gm)
    if updated is None:
        return before != width
    after = _current_site_output_width(gm, name, updated)
    return after != before


def _fix_module_input_mismatch(gm: fx.GraphModule, node: fx.Node) -> bool:
    if node.op != "call_module":
        return False
    mod = ModuleResolver.get_layer_module(node.target, gm)
    if mod is None:
        return False
    name = str(node.target)
    target_w = _agreed_input_width(gm, node)
    if target_w is None:
        return False
    current = _module_input_width(mod)
    if current is None or current == target_w:
        return False
    if isinstance(mod, (PROPAGATION_RESIZABLE_MODULES, PASSTHROUGH_MODULES_TO_UPDATE, nn.LayerNorm, nn.Sequential)):
        _rescale_input_connections(gm, name, mod, target_w)
        updated = ModuleResolver.get_layer_module(name, gm)
        return updated is not None and _module_input_width(updated) == target_w and current != target_w
    return False


def _fix_add_input_mismatch(
    gm: fx.GraphModule,
    node: fx.Node,
    *,
    align_add_to: int,
    pinned_head_name: str | None,
) -> bool:
    if not NodeTypeChecker.is_add(node):
        return False
    widths: list[int] = []
    for inp in node.all_input_nodes:
        w = NodeWidthAnalyser.node_output_width(gm, inp)
        if w is None:
            return False
        widths.append(w)
    if len(set(widths)) <= 1:
        return False
    target = align_add_to if align_add_to in widths else min(widths)
    changed = False
    for inp in node.all_input_nodes:
        site = _nearest_output_resize_target(gm, inp)
        if site is None:
            continue
        name, mod = site
        if pinned_head_name is not None and name == pinned_head_name:
            continue
        if _fix_site_output_width(gm, name, mod, target):
            changed = True
    return changed


def _fix_norm_mismatch(gm: fx.GraphModule, node: fx.Node) -> bool:
    if node.op != "call_module":
        return False
    mod = ModuleResolver.get_layer_module(node.target, gm)
    if not isinstance(mod, (PASSTHROUGH_MODULES_TO_UPDATE, nn.LayerNorm)):
        return False
    target_w = _agreed_input_width(gm, node)
    current = _module_input_width(mod)
    if target_w is None or current is None or current == target_w:
        return False
    name = str(node.target)
    _rescale_input_connections(gm, name, mod, target_w)
    updated = ModuleResolver.get_layer_module(name, gm)
    return updated is not None and _module_input_width(updated) == target_w


def _pin_head_output(gm: fx.GraphModule, head_name: str | None, pinned_head_out: int | None) -> bool:
    if head_name is None or pinned_head_out is None:
        return False
    mod = ModuleResolver.get_layer_module(head_name, gm)
    if not isinstance(mod, nn.Linear) or mod.out_features == pinned_head_out:
        return False
    _rescale_linear_output(gm, head_name, mod, pinned_head_out)
    updated = ModuleResolver.get_layer_module(head_name, gm)
    return isinstance(updated, nn.Linear) and updated.out_features == pinned_head_out


def _graph_has_width_mismatch(gm: fx.GraphModule) -> bool:
    for node in gm.graph.nodes:
        if NodeTypeChecker.is_add(node):
            widths = [NodeWidthAnalyser.node_output_width(gm, inp) for inp in node.all_input_nodes]
            if widths and all(w is not None for w in widths) and len(set(widths)) > 1:
                return True
            continue
        if node.op != "call_module":
            continue
        mod = ModuleResolver.get_layer_module(node.target, gm)
        if mod is None:
            continue
        current = _module_input_width(mod)
        if current is None:
            continue
        target_w = _agreed_input_width(gm, node)
        if target_w is not None and current != target_w:
            return True
    return False


def fix_graph_widths(
    gm: fx.GraphModule,
    *,
    align_add_to: int,
    pinned_head_out: int | None,
    pinned_head_name: str | None = None,
    max_passes: int = 32,
) -> None:
    """
    Sequentially sweep the FX graph and fix width mismatches until stable.

    Reuses existing rescale helpers. Does not recurse from the edited layer.
    """
    head_name = pinned_head_name
    if head_name is None and pinned_head_out is not None:
        head_name, _ = _snapshot_pinned_head_out(gm)

    for pass_idx in range(max_passes):
        changed = False
        for node in list(gm.graph.nodes):
            if _fix_module_input_mismatch(gm, node):
                changed = True
            if _fix_add_input_mismatch(
                gm, node, align_add_to=align_add_to, pinned_head_name=head_name
            ):
                changed = True
            if _fix_norm_mismatch(gm, node):
                changed = True
            if _pin_head_output(gm, head_name, pinned_head_out):
                changed = True
        logger.debug("fix_graph_widths pass=%s changed=%s", pass_idx, changed)
        if not changed:
            break
    else:
        logger.error("fix_graph_widths: exceeded max_passes=%s", max_passes)

    if _graph_has_width_mismatch(gm):
        raise RuntimeError(
            f"fix_graph_widths failed to resolve width mismatches after {max_passes} passes"
        )


def _within_linear_matrix_limit(mod: nn.Linear, new_out: int) -> bool:
    max_side = max(mod.out_features, new_out)
    return (
        max_side * max_side <= config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE
        and mod.in_features * new_out <= config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE
    )


def can_resize_linear_output(
    gm: nn.Module | fx.GraphModule,
    layer_id: str,
    new_width: int,
    probe: torch.Tensor | None = None,
) -> bool:
    """Return True when a Linear layer output can be rescaled to new_width and propagated.

    When the new width reaches an operation the propagation rules do not know, the resize is tried
    on a copy of the network with *probe* as input; without a probe such a resize is refused.
    """
    gm = gm if isinstance(gm, fx.GraphModule) else fx.symbolic_trace(gm)
    mod = ModuleResolver.get_layer_module(layer_id, gm)
    if not isinstance(mod, nn.Linear) or new_width == mod.out_features:
        return False
    if new_width < mod.out_features:
        if new_width < config.MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL:
            return False
    elif not _within_linear_matrix_limit(mod, new_width):
        return False
    node = ModuleResolver.find_call_module(gm.graph.nodes, layer_id)
    verdict = NodeWidthAnalyser.propagation_verdict(gm, node)
    if verdict is PropagationVerdict.UNKNOWN and probe is not None:
        return edit_keeps_network_working(gm, probe, lambda candidate: resize_layer_output(candidate, layer_id, new_width))
    return verdict is PropagationVerdict.SAFE


def resize_layer_output(gm: nn.Module | fx.GraphModule, layer_id: str, new_width: int) -> fx.GraphModule:
    """Resize a Linear layer's output to new_width, then fix all graph width mismatches."""
    gm = gm if isinstance(gm, fx.GraphModule) else fx.symbolic_trace(gm)
    mod = ModuleResolver.get_layer_module(layer_id, gm)
    if not isinstance(mod, nn.Linear):
        raise TypeError(f"{layer_id} is {type(mod).__name__}, not nn.Linear")
    head_name, pinned_head_out = _snapshot_pinned_head_out(gm)
    NodeEditor.replace_submodule(gm, layer_id, LinearFactory.create_linear_with_rescaled_neurons(mod, new_width))
    fix_graph_widths(
        gm,
        align_add_to=new_width,
        pinned_head_out=pinned_head_out,
        pinned_head_name=head_name,
    )
    gm.recompile()
    for tensor in list(gm.parameters()) + list(gm.buffers()):
        if tensor.numel() > 0 and not tensor.is_contiguous():
            tensor.data = tensor.data.contiguous()
    return gm


def largest_linear_output(mod: nn.Linear) -> int:
    """Largest output width `can_resize_linear_output` accepts for *mod* (weight matrix size limit)."""
    limit = config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE
    return min(int(limit ** 0.5), limit // mod.in_features)


def grow_layer_output(gm: nn.Module | fx.GraphModule, layer_id: str, new_width: int) -> fx.GraphModule:
    """Widen a Linear layer's output, propagate the width, and keep the network's function.

    As in `resize_conv_output`: old weights keep their values and positions, new neurons get the
    default random incoming weights, and every layer that reads them starts from zero weights.
    """
    gm = gm if isinstance(gm, fx.GraphModule) else fx.symbolic_trace(gm)
    mod = ModuleResolver.get_layer_module(layer_id, gm)
    if not isinstance(mod, nn.Linear):
        raise TypeError(f"{layer_id} is {type(mod).__name__}, not nn.Linear")
    if new_width <= mod.out_features:
        raise ValueError("growing must increase the neuron count")
    before = {name: copy.deepcopy(module) for name, module in gm.named_modules()
              if isinstance(module, (nn.Conv2d, nn.Linear, *PASSTHROUGH_MODULES_TO_UPDATE))}
    resize_layer_output(gm, layer_id, new_width)
    _keep_old_weights_and_zero_new_inputs(gm, before)
    return gm


def _width_is_absorbed(gm: fx.GraphModule, node: fx.Node) -> bool:
    """True when every path from *node* reaches a convolution or linear layer through channel-wise operations.

    Those layers read the new channels with zero weights, so a wider *node* leaves the network's
    output shape and values unchanged. Flatten counts only after global pooling, where it keeps the
    channel count.
    """
    pending, seen = list(node.users), set()
    while pending:
        cur = pending.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if cur.op == "call_module":
            module = ModuleResolver.get_layer_module(cur.target, gm)
            if isinstance(module, nn.Linear) or (isinstance(module, nn.Conv2d) and module.groups == 1):
                continue
            if isinstance(module, nn.Sequential) and _sequential_branch_resizable(module):
                continue
        if NodeTypeChecker.is_flatten_node(cur, gm):
            if not NodeTypeChecker.is_global_pool(cur.all_input_nodes[0], gm):
                return False
        elif not (NodeTypeChecker.is_passthrough(gm, cur) or NodeTypeChecker.is_add(cur)
                  or NodeTypeChecker.is_pool_node(cur, gm)
                  or (cur.op == "call_module" and isinstance(
                      ModuleResolver.get_layer_module(cur.target, gm), PASSTHROUGH_MODULES_TO_UPDATE))):
            return False
        pending.extend(cur.users)
    return True


def can_resize_conv_output(gm: fx.GraphModule, layer_id: str) -> bool:
    """Return True when an ungrouped convolution can be widened and the new width propagated."""
    mod = ModuleResolver.get_layer_module(layer_id, gm)
    if not isinstance(mod, nn.Conv2d) or mod.groups != 1:
        return False
    node = next((n for n in gm.graph.nodes if n.op == "call_module" and n.target == layer_id), None)
    return (node is not None and not NodeWidthAnalyser.propagation_hits_unsizable(gm, node)
            and _width_is_absorbed(gm, node))


def _keep_old_weights_and_zero_new_inputs(gm: fx.GraphModule, before: dict[str, nn.Module]) -> None:
    """Initialize every grown layer so the network computes what it did before growing.

    Old weights keep their values and positions. New output channels get the layer's default random
    initialization; inputs from new channels get zero weights. New channels only add terms to the sums
    that later layers compute, so those zeros make every sum, and the output, unchanged.
    """
    def size(module):
        return module.weight.shape if isinstance(module, (nn.Conv2d, nn.Linear)) else (module.num_features,)

    with torch.no_grad():
        for name, mod in gm.named_modules():
            old = before.get(name)
            if old is None or type(old) is not type(mod) or size(old) == size(mod):
                continue
            if any(new < previous for new, previous in zip(size(mod), size(old))):
                raise RuntimeError(f"{name} shrank while widening")
            mod.reset_parameters()
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                outputs, inputs = old.weight.shape[:2]
                mod.weight[:, inputs:] = 0
                mod.weight[:outputs, :inputs] = old.weight
                if mod.bias is not None:
                    mod.bias[:outputs] = old.bias
                continue
            for attr in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                value = getattr(old, attr)
                if value is None:
                    continue
                target = getattr(mod, attr)
                if value.dim() == 0:
                    target.copy_(value)
                else:
                    target[:old.num_features] = value


def resize_conv_output(gm: fx.GraphModule, layer_id: str, new_width: int) -> fx.GraphModule:
    """Widen an ungrouped convolution, propagate the new width, and keep the network's function.

    Every layer the new width reaches grows with it: BatchNorm, the partners of residual sums, and the
    layers that read the channels, up to the classifier after global pooling.
    """
    mod = ModuleResolver.get_layer_module(layer_id, gm)
    if not isinstance(mod, nn.Conv2d) or mod.groups != 1:
        raise ValueError(f"{layer_id} must be an ungrouped Conv2d")
    if new_width <= mod.out_channels:
        raise ValueError("convolution widening must increase the channel count")
    if not can_resize_conv_output(gm, layer_id):
        raise ValueError(f"Cannot safely propagate width from {layer_id}")
    before = {name: copy.deepcopy(module) for name, module in gm.named_modules()
              if isinstance(module, (nn.Conv2d, nn.Linear, *PASSTHROUGH_MODULES_TO_UPDATE))}
    head_name, head_width = _snapshot_pinned_head_out(gm)
    _rescale_conv_output(gm, layer_id, mod, new_width)
    fix_graph_widths(gm, align_add_to=new_width, pinned_head_out=head_width,
                     pinned_head_name=head_name)
    _keep_old_weights_and_zero_new_inputs(gm, before)
    gm.recompile()
    return gm


_INDEXED_MODULES = (nn.Conv2d, nn.Linear, nn.LayerNorm, *PASSTHROUGH_MODULES_TO_UPDATE)


def _keep_selected_units(gm: fx.GraphModule, before: dict[str, nn.Module], keep: torch.Tensor,
                         old_width: int) -> None:
    """Give every shrunk layer the old values of the kept units, in their old order.

    The width propagation resized each layer that reads or carries the units. Here each of them
    gets its old weights back, restricted to *keep*: rows for layers that produce the units,
    columns for layers that read them, entries for normalization layers.
    """
    def select(tensor: torch.Tensor, dim: int, new_size: int, name: str) -> torch.Tensor:
        if tensor.shape[dim] == new_size:
            return tensor
        if tensor.shape[dim] != old_width or new_size != len(keep):
            raise RuntimeError(
                f"{name} changed from {tensor.shape[dim]} to {new_size}, not by the removed units")
        return tensor.index_select(dim, keep.to(tensor.device))

    with torch.no_grad():
        for name, mod in gm.named_modules():
            old = before.get(name)
            if old is None or type(old) is not type(mod):
                continue
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                if old.weight.shape == mod.weight.shape:
                    continue
                weight = select(old.weight, 0, mod.weight.shape[0], name)
                weight = select(weight, 1, mod.weight.shape[1], name)
                mod.weight.copy_(weight)
                if mod.bias is not None:
                    mod.bias.copy_(select(old.bias, 0, mod.bias.shape[0], name))
                continue
            for attr in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                value, target = getattr(old, attr, None), getattr(mod, attr, None)
                if value is None or target is None:
                    continue
                if value.dim() == 0:
                    target.copy_(value)
                else:
                    target.copy_(select(value.reshape(-1), 0, target.numel(), name).reshape(target.shape))


def prune_layer_output(gm: fx.GraphModule, layer_id: str, keep) -> fx.GraphModule:
    """Remove a Linear layer's output neurons except *keep* (indices), and propagate the new width.

    The kept neurons and everything that reads them keep their weights exactly, so the network
    computes what it did before minus the removed neurons' contribution.
    """
    mod = ModuleResolver.get_layer_module(layer_id, gm)
    if not isinstance(mod, nn.Linear):
        raise TypeError(f"{layer_id} is {type(mod).__name__}, not nn.Linear")
    keep = torch.as_tensor(sorted({int(index) for index in keep}), dtype=torch.long)
    old_width = mod.out_features
    if len(keep) == 0 or int(keep[-1]) >= old_width or int(keep[0]) < 0:
        raise ValueError(f"keep must name between 1 and {old_width} existing neurons")
    if len(keep) == old_width:
        return gm
    before = {name: copy.deepcopy(module) for name, module in gm.named_modules()
              if isinstance(module, _INDEXED_MODULES)}
    resize_layer_output(gm, layer_id, len(keep))
    _keep_selected_units(gm, before, keep, old_width)
    return gm
