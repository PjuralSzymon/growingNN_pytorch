"""Unit tests for delete-layer shape helpers."""

import torch
import torch.fx as fx
import torch.nn as nn
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


from growingnn.actions.delete_layer import DelLayer
from growingnn.utils.fx import ModelStructureEditor
from growingnn.utils.fx import LayerBypassFinder
from tests.model_factory import ModelFactory
from growingnn.core.traced_model import TracedModel


def test_del_layer_generate_finds_removable_middle_layer():
    """
    DelLayer.generate_all_actions should propose deleting a middle layer when bridge shapes match.
    """

    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_3())

    # Act
    actions = DelLayer.generate_all_actions(TracedModel.create(gm, (1, 4)))

    # Assert
    assert any(action.params == ["l2"] for action in actions)


def test_layer_before_for_each_layer_after_pairs_different_predecessor_shapes():
    """
    LayerBypassFinder.layer_before_for_each_layer_after should pair predecessors to successors individually instead of requiring one uniform width.
    """

    # Arrange
    output_shapes = {"a": (1, 8), "b": (1, 16)}
    input_shapes = {"ca": (1, 8), "cb": (1, 16)}

    # Act
    matching = LayerBypassFinder.layer_before_for_each_layer_after(["a", "b"], ["ca", "cb"], output_shapes, input_shapes)

    # Assert
    assert matching == {"ca": "a", "cb": "b"}


def test_can_delete_layer_by_connecting_layers_before_to_layers_after_true_for_pairwise_branch_mids():
    """
    LayerBypassFinder.can_delete_layer_by_connecting_layers_before_to_layers_after should allow deleting one branch middle layer without requiring all predecessors to share one width.
    """

    # Arrange
    class PairwiseBranches(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 8)
            self.b = nn.Linear(4, 16)
            self.mid_a = nn.Linear(8, 8)
            self.mid_b = nn.Linear(16, 16)
            self.ca = nn.Linear(8, 4)
            self.cb = nn.Linear(16, 4)

        def forward(self, x):
            return self.ca(self.mid_a(self.a(x))) + self.cb(self.mid_b(self.b(x)))

    gm = fx.symbolic_trace(PairwiseBranches())

    # Act
    result = LayerBypassFinder.can_delete_layer_by_connecting_layers_before_to_layers_after(TracedModel.create(gm, (1, 4)), "mid_a")

    # Assert
    assert result is True


def test_can_delete_layer_by_connecting_layers_before_to_layers_after_true_for_merge_branch_residual():
    """
    Residual branches that only feed nary_add should be deletable without uniform bypass shapes.
    """

    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())
    ModelStructureEditor.add_new_residual_layer(gm, "l1", "l2", nn.Linear(4, 4), name="res1")

    # Act
    result = LayerBypassFinder.can_delete_layer_by_connecting_layers_before_to_layers_after(TracedModel.create(gm, (1, 4)), "res1")

    # Assert
    assert result is True


def test_delete_pairwise_branch_mid_preserves_forward_shape():
    """
    delete_layer should bypass only the compatible predecessor branch instead of summing every input.
    """

    # Arrange
    class PairwiseBranches(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 8)
            self.b = nn.Linear(4, 16)
            self.mid_a = nn.Linear(8, 8)
            self.mid_b = nn.Linear(16, 16)
            self.ca = nn.Linear(8, 4)
            self.cb = nn.Linear(16, 4)

        def forward(self, x):
            return self.ca(self.mid_a(self.a(x))) + self.cb(self.mid_b(self.b(x)))

    gm = fx.symbolic_trace(PairwiseBranches())
    x = torch.randn(2, 4)

    # Act
    ModelStructureEditor.delete_layer(TracedModel.create(gm, (1, 4)), "mid_a")
    y = gm(x)

    # Assert
    assert y.shape == (2, 4)
    assert not hasattr(gm, "mid_a")


def test_can_delete_layer_by_connecting_layers_before_to_layers_after_false_when_no_predecessor_fits_the_successor():
    """
    The middle of 4 -> 6 -> 8 -> 2 cannot be bypassed: the last layer reads 8 features, the first
    gives 6.
    """
    # Arrange
    traced = TracedModel.create(nn.Sequential(nn.Linear(4, 6), nn.Linear(6, 8), nn.Linear(8, 2)), (1, 4))

    # Act
    result = LayerBypassFinder.can_delete_layer_by_connecting_layers_before_to_layers_after(traced, "1")

    # Assert
    assert result is False
