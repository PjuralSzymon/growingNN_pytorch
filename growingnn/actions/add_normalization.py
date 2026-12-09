"""Insert a normalization layer after an editable layer, before its activation."""

from __future__ import annotations

from growingnn.actions.action import Action
from growingnn.actions.utils.normalization_factory import NormalizationFactory
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import ModelStructureEditor, ModuleResolver, NodeTypeChecker
from growingnn.utils.fx.sum_nodes import layer_output_tail


class AddNormalization(Action):
    """params: [layer name, normalization kind, width, new module name].

    The new layer keeps PyTorch's default initialization (BatchNorm: weight 1, bias 0, running
    mean 0, running variance 1). A BatchNorm leaves the evaluation output unchanged; in training
    mode it normalizes with batch statistics from the first step, so the output changes. A
    LayerNorm normalizes each sample in both modes, so it changes the output in both.
    """

    def _execute(self, traced: TracedModel) -> None:
        layer_name, kind, width, name = self.params
        gm = traced.gm
        tail = layer_output_tail(ModuleResolver.find_call_module(gm.graph.nodes, layer_name))
        if tail is None:
            raise ValueError(f'{layer_name!r} only feeds residual sums; there is no output to normalize.')
        ModelStructureEditor.insert_module_after(gm, tail, NormalizationFactory.create(kind, width), name)

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(traced: TracedModel) -> list[Action]:
        """Offer a normalization after every editable layer that has none and does not feed the output."""
        gm = traced.gm
        out_shapes, _ = traced.shapes()
        actions: list[Action] = []
        for node in gm.graph.nodes:
            if node.op != 'call_module' or str(node.target) not in traced.layers():
                continue
            tail = layer_output_tail(node)
            if tail is None or any(user.op == 'output' or NodeTypeChecker.is_normalization(user, gm)
                                   for user in tail.users):
                continue
            shape = out_shapes.get(str(node.target))
            module = ModuleResolver.get_layer_module(node, gm)
            norm = NormalizationFactory.normalization_kind_and_width_for_layer_output(module, shape) if shape is not None else None
            if norm is None:
                continue
            name = ModuleResolver.unique_call_module_name('norm', gm)
            actions.append(AddNormalization([str(node.target), *norm, name]))
        return actions

    def __str__(self):
        return f' ( Add Normalization Action: {self.params} ) '
