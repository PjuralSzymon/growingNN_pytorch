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
from growingnn.utils.fx import LayerBypassFinder, ModuleDeletion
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


def test_a_square_middle_layer_of_one_branch_hands_its_input_on():
    """
    LayerBypassFinder.how_to_delete should allow deleting one branch middle layer without requiring all predecessors to share one width.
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
    result = LayerBypassFinder.how_to_delete(TracedModel.create(gm, (1, 4)), "mid_a")

    # Assert
    assert result is ModuleDeletion.HAND_THE_INPUT_ON


def test_a_residual_layer_that_growth_added_leaves_its_sum():
    """
    Residual branches that only feed nary_add should be deletable without uniform bypass shapes.
    """

    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())
    ModelStructureEditor.add_new_residual_layer(gm, "l1", "l2", nn.Linear(4, 4), name="res1")

    # Act
    result = LayerBypassFinder.how_to_delete(TracedModel.create(gm, (1, 4)), "res1")

    # Assert
    assert result is ModuleDeletion.LEAVE_THE_SUMS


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


def test_a_layer_cannot_be_deleted_when_no_layer_before_fits_the_layer_after():
    """
    The middle of 4 -> 6 -> 8 -> 2 cannot be bypassed: the last layer reads 8 features, the first
    gives 6.
    """
    # Arrange
    traced = TracedModel.create(nn.Sequential(nn.Linear(4, 6), nn.Linear(6, 8), nn.Linear(8, 2)), (1, 4))

    # Act
    result = LayerBypassFinder.how_to_delete(traced, "1")

    # Assert
    assert result is None


def _modules(traced):
    return {str(node.target) for node in traced.gm.graph.nodes if node.op == "call_module"}


def _delete_and_check_only_it_left(model, input_shape, module):
    """Delete *module*: only it leaves, and the output keeps its shape."""
    traced = TracedModel.create(model, input_shape)
    x = torch.randn(3, *input_shape[1:])
    before_modules, before_output = _modules(traced), traced.gm(x)
    assert module in [action.params[0] for action in DelLayer.generate_all_actions(traced)]

    DelLayer([module]).execute(traced)

    assert before_modules - _modules(traced) == {module}
    assert traced.gm(x).shape == before_output.shape


class _NormAndDropoutBetweenLayers(nn.Module):
    """What AddNormalization and AddSeqDropoutLayer leave between two layers."""

    def __init__(self):
        super().__init__()
        self.l1, self.norm, self.drop, self.l2 = nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Dropout(0.2), nn.Linear(8, 2)

    def forward(self, x):
        return self.l2(self.drop(self.norm(self.l1(x))))


class _AttentionLikeBlock(nn.Module):
    """GPT-2's attention in small: a layer three times wider, split, mixed, then a projection as
    wide as its input; the block ends in a dropout and a residual sum, the MLP in a wider layer."""

    def __init__(self):
        super().__init__()
        self.qkv, self.proj, self.drop = nn.Linear(8, 24), nn.Linear(8, 8), nn.Dropout(0.1)
        self.up, self.act, self.down, self.head = nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8), nn.Linear(8, 2)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        x = x + self.drop(self.proj(torch.softmax(q * k, dim=-1) * v))
        x = x + self.down(self.act(self.up(x)))
        return self.head(x)


class _SharedActivation(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2, self.l3, self.act = nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 2), nn.ReLU()

    def forward(self, x):
        return self.l3(self.act(self.l2(self.act(self.l1(x)))))


def test_a_norm_and_a_dropout_between_layers_are_deleted_one_at_a_time():
    """The norms and dropouts that growth adds can be taken out again."""
    _delete_and_check_only_it_left(_NormAndDropoutBetweenLayers(), (1, 4), "norm")
    _delete_and_check_only_it_left(_NormAndDropoutBetweenLayers(), (1, 4), "drop")


def test_the_dropout_that_ends_a_residual_branch_is_deleted_without_its_branch():
    """Deleting the dropout leaves the attention's layers in place; ResidualBlockAction removes whole branches."""
    _delete_and_check_only_it_left(_AttentionLikeBlock(), (1, 5, 8), "drop")


def test_a_layer_as_wide_as_its_input_is_deleted_alone_when_the_layer_before_is_wider():
    """GPT-2's attention projection: its input comes out of the split and mix, not from the wider layer before."""
    _delete_and_check_only_it_left(_AttentionLikeBlock(), (1, 5, 8), "proj")


def test_a_layer_that_ends_a_branch_and_changes_the_width_is_not_offered():
    """Deleting the MLP's last layer alone would leave a sum of different widths; removing the whole
    MLP would take more than the layer the action is named after."""
    traced = TracedModel.create(_AttentionLikeBlock(), (1, 5, 8))

    offered = [action.params[0] for action in DelLayer.generate_all_actions(traced)]

    assert "down" not in offered and "act" in offered


def test_a_module_called_twice_is_deleted_from_one_place_and_stays_for_the_other():
    """The model reuses one ReLU after l1 and after l2: each place is a candidate of its own."""
    traced = TracedModel.create(_SharedActivation(), (1, 4))
    x = torch.randn(3, 4)
    places = [action.params for action in DelLayer.generate_all_actions(traced) if action.params[0] == "act"]
    assert places == [["act", "act"], ["act", "act_1"]]

    DelLayer(places[0]).execute(traced)

    calls = [node.target for node in traced.gm.graph.nodes if node.op == "call_module"]
    assert calls == ["l1", "l2", "act", "l3"]  # the ReLU after l1 is gone, the one after l2 stays
    model = traced.gm
    assert torch.equal(model(x), model.l3(torch.relu(model.l2(model.l1(x)))))
