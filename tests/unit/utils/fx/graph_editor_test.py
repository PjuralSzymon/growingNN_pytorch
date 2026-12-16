"""Unit tests for ``growingnn.utils.fx.graph_editor``."""

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.fx as fx

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from growingnn.actions.utils.layer_Factory import Layer_Type, LinearFactory
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import ModelStructureEditor, ModuleResolver
from growingnn.utils.fx.position_average import is_plain_position_average
from growingnn.utils.fx.sum_nodes import nary_add
from tests.model_factory import ModelFactory


def test_add_new_residual_layer_zero_branch_preserves_output():
    """
    A zero-weight residual branch should leave the forward pass unchanged.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())
    x = torch.randn(1, 4)
    y_initial = gm(x)
    layer = nn.Linear(4, 4)
    layer.weight.data.zero_()
    layer.bias.data.zero_()

    # Act
    ModelStructureEditor.add_new_residual_layer(gm, "l1", "l2", layer, name="res1")
    y_after = gm(x)

    # Assert
    assert torch.allclose(y_after, y_initial)


def test_add_new_residual_layer_adds_call_module_node():
    """
    add_new_residual_layer should insert a new call_module target into the graph.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())

    # Act
    ModelStructureEditor.add_new_residual_layer(gm, "l1", "l2", nn.Linear(4, 4), name="res1")
    nodes = list(gm.graph.nodes)

    # Assert
    assert ModuleResolver.find_call_module(nodes, "res1") is not None


def test_add_new_residual_layer_uses_single_nary_add_for_multiple_branches():
    """
    Multiple residual branches at the same dst should share one nary_add node.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())
    x = torch.randn(1, 4)
    y0 = gm(x)
    layer1 = nn.Linear(4, 4)
    layer1.weight.data.zero_()
    layer1.bias.data.zero_()
    layer2 = nn.Linear(4, 4)
    layer2.weight.data.zero_()
    layer2.bias.data.zero_()

    # Act
    ModelStructureEditor.add_new_residual_layer(gm, "l1", "l2", layer1, name="res1")
    ModelStructureEditor.add_new_residual_layer(gm, "l1", "l2", layer2, name="res2")
    nary_nodes = [node for node in gm.graph.nodes if node.op == "call_function" and node.target is nary_add]

    # Assert
    assert torch.allclose(gm(x), y0)
    assert len(nary_nodes) == 1
    assert len(nary_nodes[0].args) == 3


def test_add_new_residual_layer_flattens_existing_binary_add():
    """
    A residual at dst should flatten add(add(a, b), dst) into one nary_add with all branches.
    """
    # Arrange
    class NestedAddModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(4, 4)
            self.l2 = nn.Linear(4, 4)
            self.contract = nn.Linear(4, 4)

        def forward(self, x):
            a = self.l1(x)
            b = self.l2(a)
            mid = a + b
            c = self.contract(mid)
            return mid + c

    gm = fx.symbolic_trace(NestedAddModel())
    x = torch.randn(2, 4)
    y0 = gm(x)
    layer = nn.Linear(4, 4)
    layer.weight.data.zero_()
    layer.bias.data.zero_()

    # Act
    ModelStructureEditor.add_new_residual_layer(gm, "l1", "contract", layer, name="res1")
    nary_nodes = [node for node in gm.graph.nodes if node.op == "call_function" and node.target is nary_add]
    output_sum = next(arg for node in gm.graph.nodes if node.op == "output" for arg in node.args)

    # Assert
    assert torch.allclose(gm(x), y0)
    assert len(nary_nodes) == 1
    assert len(nary_nodes[0].args) == 4
    assert output_sum is nary_nodes[0]


def test_add_new_seq_layer_eye_preserves_output_simple_chain():
    """
    An EYE linear inserted between l1 and l2 should not change outputs.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())
    x = torch.randn(2, 4)
    y0 = gm(x)
    layer = LinearFactory.create_linear(4, 4, Layer_Type.EYE)

    # Act
    ModelStructureEditor.add_new_seq_layer(gm, "l1", "l2", layer, name="seq1")

    # Assert
    assert torch.allclose(gm(x), y0)


def test_add_new_seq_layer_eye_on_residual_skip_branch():
    """
    Sequential insert on l1→l4 should keep the residual graph valid and unchanged in output.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.residual_skip())
    x = torch.randn(2, 4)
    y0 = gm(x)
    layer = LinearFactory.create_linear(4, 4, Layer_Type.EYE)

    # Act
    ModelStructureEditor.add_new_seq_layer(gm, "l1", "l4", layer, name="seq_l1_l4")

    # Assert
    assert torch.allclose(gm(x), y0)


def test_delete_layer_removes_middle_layer_from_linear_chain():
    """
    delete_layer should bypass a middle linear and drop its submodule from gm.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_3())

    # Act
    ModelStructureEditor.delete_layer(TracedModel.create(gm, (1, 4)), "l2")
    module_names = [str(n.target) for n in gm.graph.nodes if n.op == "call_module"]

    # Assert
    assert module_names == ["l1", "l3"]
    assert not hasattr(gm, "l2")


def test_delete_layer_removes_branch_layer_from_residual_graph():
    """
    delete_layer on a branch module should leave other call_module nodes intact.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.residual_skip())

    # Act
    ModelStructureEditor.delete_layer(TracedModel.create(gm, (1, 4)), "l2")
    module_names = [str(n.target) for n in gm.graph.nodes if n.op == "call_module"]

    # Assert
    assert module_names == ["l1", "l3", "l4"]
    assert not hasattr(gm, "l2")


def test_delete_layer_after_nary_add_residual_passes_lint():
    """
    delete_layer should remove a residual branch from nary_add without rewiring its source into the sum.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())
    ModelStructureEditor.add_new_residual_layer(gm, "l1", "l2", nn.Linear(4, 4), name="res1")

    # Act
    ModelStructureEditor.delete_layer(TracedModel.create(gm, (1, 4)), "res1")

    # Assert
    gm.graph.lint()
    assert not hasattr(gm, "res1")
    nary_nodes = [node for node in gm.graph.nodes if node.op == "call_function" and node.target is nary_add]
    assert len(nary_nodes) == 0


def test_delete_merge_branch_residual_eye_preserves_forward():
    """
    A residual EYE branch that only feeds nary_add should be removable without shape bypass.
    """

    # Arrange
    class ResEyeBranch(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(4, 4)
            self.l2 = nn.Linear(4, 4)
            self.l3 = nn.Linear(4, 4)

        def forward(self, x):
            return self.l3(self.l2(self.l1(x)) + self.l2(self.l1(x)))

    gm = fx.symbolic_trace(ResEyeBranch())
    eye = nn.Linear(4, 4)
    eye.weight.data.zero_()
    eye.bias.data.zero_()
    ModelStructureEditor.add_new_residual_layer(gm, "l1", "l2", eye, name="res1")
    x = torch.randn(2, 4)
    y_before = gm(x)

    # Act
    ModelStructureEditor.delete_layer(TracedModel.create(gm, (1, 4)), "res1")
    y_after = gm(x)

    # Assert
    assert not hasattr(gm, "res1")
    assert torch.allclose(y_before, y_after)


def test_delete_layer_prunes_unreachable_trunk_branches():
    """
    delete_layer should remove orphaned subgraphs that no longer reach the graph output.
    """

    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())
    ModelStructureEditor.add_new_residual_layer(gm, "l1", "l2", nn.Linear(4, 4), name="res1")
    x = torch.randn(2, 4)

    # Act
    ModelStructureEditor.delete_layer(TracedModel.create(gm, (1, 4)), "res1")
    y = gm(x)

    # Assert
    from growingnn.utils.fx import GraphConnectivity
    assert GraphConnectivity.nodes_reachable_from_output(gm) == set(gm.graph.nodes)
    assert y.shape == (2, 4)
    assert not hasattr(gm, "res1")


def test_add_new_seq_layer_raises_when_src_equals_dst():
    """
    add_new_seq_layer should reject identical src and dst endpoints.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())

    # Act / Assert
    with pytest.raises(ValueError, match="src and dst must differ"):
        ModelStructureEditor.add_new_seq_layer(
            gm, "l1", "l1", nn.Linear(4, 4), name="seq_bad",
        )


class _OneResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre = nn.Linear(4, 4)
        self.l1 = nn.Linear(4, 4)
        self.l2 = nn.Linear(4, 4)
        self.post = nn.Linear(4, 2)

    def forward(self, x):
        y = self.pre(x)
        return self.post(y + self.l2(self.l1(y)))


def _block_nodes(gm):
    by_target = {str(node.target): node for node in gm.graph.nodes if node.op == "call_module"}
    add = next(node for node in gm.graph.nodes if node.op == "call_function")
    return by_target["pre"], add, {by_target["l1"], by_target["l2"], add}


def test_bypass_region_wires_the_entry_to_the_readers_and_deletes_the_modules():
    torch.manual_seed(0)
    model = _OneResidualBlock()
    gm = fx.symbolic_trace(model)
    entry, exit_node, members = _block_nodes(gm)
    x = torch.randn(3, 4)

    ModelStructureEditor.bypass_region(gm, entry, exit_node, members)

    assert torch.allclose(gm(x), model.post(model.pre(x)))
    assert not hasattr(gm, "l1") and not hasattr(gm, "l2")


def test_copy_region_after_runs_the_region_twice_with_copied_modules():
    torch.manual_seed(0)
    model = _OneResidualBlock()
    gm = fx.symbolic_trace(model)
    entry, exit_node, members = _block_nodes(gm)
    x = torch.randn(3, 4)

    ModelStructureEditor.copy_region_after(gm, entry, exit_node, members, set(),
                                           lambda node: copy.deepcopy(gm.get_submodule(str(node.target))))

    def block(y):
        return y + model.l2(model.l1(y))
    assert torch.allclose(gm(x), model.post(block(block(model.pre(x)))), atol=1e-6)
    assert hasattr(gm, "l1_copy_0") and hasattr(gm, "l2_copy_0")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_add_new_position_average_branch_is_read_by_every_former_reader():
    """
    add_new_position_average_branch should add layer(average(node)) to what each reader of the node gets.
    """
    class TwoReaders(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(4, 4)
            self.left = nn.Linear(4, 2)
            self.right = nn.Linear(4, 2)

        def forward(self, x):
            x = self.first(x)
            return self.left(x) * self.right(x)

    model = TwoReaders()
    gm = fx.symbolic_trace(model)
    layer = nn.Linear(4, 4)
    x = torch.randn(2, 5, 4)

    new_sum = ModelStructureEditor.add_new_position_average_branch(
        gm, ModuleResolver.find_node(gm, "first"), layer, "branch", feature_axis=2, only_earlier=False)

    stream = model.first(x)
    stream = stream + layer(stream.mean(1, keepdim=True))
    torch.testing.assert_close(gm(x), model.left(stream) * model.right(stream))
    assert {reader.name for reader in new_sum.users} == {"left", "right"}


def test_add_query_and_key_to_position_average_reads_what_is_averaged():
    """
    add_query_and_key_to_position_average should weigh the positions by the two new layers' products.
    """
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2)))
    ModelStructureEditor.add_new_position_average_branch(
        gm, ModuleResolver.find_node(gm, "_0"), nn.Identity(), "branch", feature_axis=2, only_earlier=False)
    average = next(node for node in gm.graph.nodes if is_plain_position_average(node))
    query, key = nn.Linear(4, 3), nn.Linear(4, 3)
    x = torch.randn(2, 5, 4)

    ModelStructureEditor.add_query_and_key_to_position_average(gm, average, query, "query", key, "key")

    stream = gm.get_submodule("0")(x)
    weights = (query(stream) @ key(stream).transpose(1, 2) / 3 ** 0.5).softmax(-1)
    torch.testing.assert_close(gm(x), gm.get_submodule("1")(stream + weights @ stream))
    assert not is_plain_position_average(average)
