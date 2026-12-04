"""New layers are built when an action runs, not when it is listed."""

import torch
import torch.nn as nn

from growingnn.actions.add_res_linear_layer import AddResLinearLayer
from growingnn.actions.add_seq_linear_layer import AddSeqLinearLayer
from growingnn.core.traced_model import TracedModel
from growingnn.utils.deferred_layer import deferred, materialize
from tests.model_factory import ModelFactory


def test_deferred_layer_has_no_weights_until_materialized():
    layer = deferred(lambda: nn.Linear(4, 4), lambda: nn.Linear(4, 4))

    assert isinstance(layer, nn.Linear) and layer.in_features == 4
    assert all(p.device.type == "meta" for p in layer.parameters())
    assert all(p.device.type != "meta" for p in materialize(layer).parameters())


def test_materialize_returns_a_normal_module_unchanged():
    layer = nn.Linear(3, 3)

    assert materialize(layer) is layer


def test_listed_linear_actions_hold_no_weights():
    traced = TracedModel.create(ModelFactory.complex_residual_many_widths(), (1, 4))

    actions = (AddSeqLinearLayer.generate_all_actions(traced)
               + AddResLinearLayer.generate_all_actions(traced))

    assert actions
    assert all(p.device.type == "meta" for action in actions for p in action.params[2].parameters())


def test_executing_a_listed_action_builds_the_identity_layer():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=4), (1, 4))
    x = torch.randn(3, 4)
    traced.gm.eval()
    before = traced.gm(x)
    action = AddSeqLinearLayer.generate_all_actions(traced)[0]

    action.execute(traced)

    torch.testing.assert_close(traced.gm(x), before)
    new = next(m for name, m in traced.gm.named_modules() if name.startswith("seq_linear"))
    assert all(p.device.type != "meta" for p in new.parameters())
    torch.testing.assert_close(new.weight, torch.eye(4))
