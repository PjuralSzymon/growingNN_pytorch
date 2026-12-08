import torch
import torch.fx as fx
import torch.nn as nn

from growingnn.actions.residual_block import MergeBlocks, ResidualBlockAction
from growingnn.core.traced_model import TracedModel
from tests.model_factory import ModelFactory


def _traced():
    return TracedModel.create(fx.symbolic_trace(ModelFactory.residual_skip()), (2, 4))


def test_residual_skip_discovers_duplicate_and_keeps_the_last_block():
    actions = ResidualBlockAction.generate_all_actions(_traced())
    assert [action.params[0] for action in actions] == ["duplicate"]


def test_duplicate_residual_region_copies_parameters_and_keeps_output_shape():
    traced = _traced()
    probe = torch.randn(2, 4)
    expected_shape = traced.gm(probe).shape
    before = sum(parameter.numel() for parameter in traced.gm.parameters())

    ResidualBlockAction.generate_all_actions(traced, shrink=False)[0].execute(traced)

    traced.gm.graph.lint()
    assert sum(parameter.numel() for parameter in traced.gm.parameters()) > before
    assert traced.gm(probe).shape == expected_shape


def test_shrink_after_duplicate_keeps_output_shape_and_graph_valid():
    traced = _traced()
    probe = torch.randn(2, 4)
    expected_shape = traced.gm(probe).shape
    ResidualBlockAction.generate_all_actions(traced, shrink=False)[0].execute(traced)
    traced.invalidate()

    ResidualBlockAction.generate_all_actions(traced, grow=False)[0].execute(traced)

    traced.gm.graph.lint()
    assert traced.gm(probe).shape == expected_shape


def test_merge_blocks_merge_parameters_into_averages_or_sums():
    first, second = nn.Linear(3, 2), nn.Linear(3, 2)
    expected_mean = (first.weight + second.weight).detach() / 2
    expected_sum = expected_mean + second.weight.detach()

    MergeBlocks.merge_parameters_into(first, second, sum_parameters=False)
    assert torch.allclose(first.weight, expected_mean)

    MergeBlocks.merge_parameters_into(first, second, sum_parameters=True)
    assert torch.allclose(first.weight, expected_sum)


def test_merge_blocks_merge_parameters_into_averages_running_statistics():
    first, second = nn.BatchNorm1d(2), nn.BatchNorm1d(2)
    first.running_mean.fill_(2.0)
    second.running_mean.fill_(4.0)

    MergeBlocks.merge_parameters_into(first, second, sum_parameters=True)

    assert torch.allclose(first.running_mean, torch.full((2,), 3.0))
