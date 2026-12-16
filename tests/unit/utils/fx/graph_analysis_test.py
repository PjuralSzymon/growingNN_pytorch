"""Unit tests for ``growingnn.utils.fx.graph_analysis``."""

import sys
from pathlib import Path

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from growingnn.utils.fx import LayerBridgeFinder, LayerShapeAnalyser, ModuleClassifier, GraphStructureQuery, GraphConnectivity
from growingnn.core.traced_model import TracedModel
from tests.model_factory import ModelFactory
from tests.qwen_like_model import QwenLikeConfig, QwenLikeForCausalLM


def _layers(gm: fx.GraphModule, input_shape: tuple[int, ...]) -> frozenset[str]:
    """Modules the role analysis recognizes as layers."""
    return TracedModel.create(gm, input_shape).layers()


def _linear_params(in_features: int, out_features: int, *, bias: bool = True) -> int:
    total = in_features * out_features
    if bias:
        total += out_features
    return total


def _conv2d_params(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    *,
    bias: bool = True,
) -> int:
    total = kernel_size * kernel_size * in_channels * out_channels
    if bias:
        total += out_channels
    return total


def _bn1d_params(num_features: int) -> int:
    return 2 * num_features


def test_find_equal_conv_output_shapes_requires_matching_rank4():
    """
    find_equal_conv_output_shapes should be true only for equal 4D shapes.
    """

    # Arrange / Act / Assert
    assert LayerBridgeFinder.find_equal_conv_output_shapes((1, 8, 7, 7), (1, 8, 7, 7)) is True
    assert LayerBridgeFinder.find_equal_conv_output_shapes((1, 8, 7, 7), (1, 16, 7, 7)) is False
    assert LayerBridgeFinder.find_equal_conv_output_shapes((1, 8), (1, 8)) is False


def test_find_equal_conv_output_shapes_returns_false_when_shape_is_none():
    """
    find_equal_conv_output_shapes should be false when either argument is None.
    """

    # Arrange / Act / Assert
    assert LayerBridgeFinder.find_equal_conv_output_shapes(None, (1, 8, 7, 7)) is False
    assert LayerBridgeFinder.find_equal_conv_output_shapes((1, 8, 7, 7), None) is False


def test_find_res_conv_before_linear_sizes_returns_none_when_linear_features_not_multiple_of_channels():
    """
    find_res_conv_before_linear_sizes should reject linear inputs that are not divisible by conv channels.
    """

    # Arrange / Act
    sizes = LayerBridgeFinder.find_res_conv_before_linear_sizes((1, 8, 7, 7), (1, 10), (1, 32))

    # Assert
    assert sizes is None


def test_find_res_conv_before_linear_sizes_maps_channels_to_linear_output():
    """
    find_res_conv_before_linear_sizes should map conv channels to the linear output features.
    """

    # Arrange / Act
    sizes = LayerBridgeFinder.find_res_conv_before_linear_sizes(
        (1, 8, 7, 7), (1, 64), (1, 32)
    )

    # Assert
    assert sizes == (8, 32)


def test_find_seq_conv_bridge_channels_returns_channel_count_when_shapes_match():
    """
    find_seq_conv_bridge_channels should return channel width when from/to 4D shapes are equal.
    """

    # Arrange / Act
    channels = LayerBridgeFinder.find_seq_conv_bridge_channels((1, 16, 14, 14), (1, 16, 14, 14))

    # Assert
    assert channels == 16


def test_find_seq_conv_bridge_channels_returns_none_when_shapes_differ():
    """
    find_seq_conv_bridge_channels should return None when activation shapes do not match.
    """

    # Arrange / Act
    channels = LayerBridgeFinder.find_seq_conv_bridge_channels((1, 16, 14, 14), (1, 8, 14, 14))

    # Assert
    assert channels is None


def test_collect_layer_shapes_records_conv_outputs():
    """
    After ShapeProp, collect_layer_shapes should list a shape tuple for each
    traced Conv2d submodule (e.g. c1, c2).
    """

    # Arrange
    model = ModelFactory.simple_conv_chain_2()
    gm = fx.symbolic_trace(model)
    x = torch.randn(1, 4, 16, 16)

    # Act
    shapes, _ = LayerShapeAnalyser.collect_layer_shapes(gm, x)

    # Assert
    assert "c1" in shapes and "c2" in shapes
    assert shapes["c1"] == (1, 4, 16, 16)
    assert shapes["c2"] == (1, 4, 16, 16)


def test_collect_layer_shapes_input_matches_predecessor_output():
    """
    The input shape collect_layer_shapes records for c2 should match the output shape recorded for c1.
    """

    # Arrange
    model = ModelFactory.simple_conv_chain_2()
    gm = fx.symbolic_trace(model)
    x = torch.randn(1, 4, 16, 16)

    # Act
    out_shapes, in_shapes = LayerShapeAnalyser.collect_layer_shapes(gm, x)

    # Assert
    assert in_shapes["c2"] == out_shapes["c1"]
    assert in_shapes["c1"] == (1, 4, 16, 16)


def test_module_dependency_pairs_linear_chain():
    """
    module_dependency_pairs on a 3-layer chain should list dependency into the first hidden pair.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_3())

    # Act
    pairs = set(GraphStructureQuery.module_dependency_pairs(gm, _layers(gm, (1, 4))))

    # Assert
    assert pairs == {("l1", "l2")}


def test_module_dependency_pairs_linear_chain_with_activation():
    """
    Activations between linears should not create spurious dependency pairs.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_3_with_activation())

    # Act
    # The model cannot run (its pool shrinks the features to one), so its layers are given.
    pairs = set(GraphStructureQuery.module_dependency_pairs(gm, {"l1", "l2", "l3"}))

    # Assert
    assert pairs == {("l1", "l2")}


def test_module_dependency_pairs_deeply_nested_submodules():
    """
    Deeply nested submodule graphs should still yield dependency pairs.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.deeply_nested_submodules())

    # Act
    pairs = set(GraphStructureQuery.module_dependency_pairs(gm, _layers(gm, (1, 4))))

    # Assert
    assert len(pairs) == 10


def test_avoid_dependency_pairs_with_activation():
    """
    Adding activations should not change the count of dependency pairs on the residual model.
    """
    # Arrange
    gm_normal = fx.symbolic_trace(ModelFactory.complex_residual_many_widths())
    gm_activations = fx.symbolic_trace(ModelFactory.complex_residual_many_widths_with_activation())

    # Act
    pairs_normal = set(GraphStructureQuery.module_dependency_pairs(gm_normal, _layers(gm_normal, (1, 4))))
    pairs_activations = set(GraphStructureQuery.module_dependency_pairs(gm_activations, _layers(gm_activations, (1, 4))))

    # Assert
    assert len(pairs_normal) == len(pairs_activations)


def test_module_dependency_pairs_with_residual_skip():
    """
    Residual topology should expose transitive pairs including skip (l1, l4).
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.residual_skip())

    # Act
    pairs = set(GraphStructureQuery.module_dependency_pairs(gm, _layers(gm, (1, 4))))

    # Assert
    assert pairs == {
        ("l1", "l2"),
        ("l1", "l3"),
        ("l1", "l4"),
        ("l2", "l3"),
    }


def test_module_sequential_pairs_linear_chain():
    """
    module_sequential_pairs should list only immediate editable successors.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_3())

    # Act / Assert
    assert set(GraphStructureQuery.module_sequential_pairs(gm, _layers(gm, (1, 4)))) == {("l1", "l2"), ("l2", "l3")}


def test_module_sequential_pairs_include_boundary_conv_to_linear():
    """
    module_sequential_pairs should connect boundary conv and linear when only they are editable.
    """

    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_mnist_cnn())

    # Act
    pairs = set(GraphStructureQuery.module_sequential_pairs(gm, _layers(gm, (1, 1, 28, 28))))

    # Assert
    assert pairs == {("conv1", "linear")}


def test_module_sequential_pairs_with_residual_skip():
    """
    Sequential pairs on a residual graph follow the main path and branch merge.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.residual_skip())

    # Act / Assert
    assert set(GraphStructureQuery.module_sequential_pairs(gm, _layers(gm, (1, 4)))) == {
        ("l1", "l2"),
        ("l1", "l4"),
        ("l2", "l3"),
    }


def test_is_hidden_module_true_for_middle_module():
    """
    is_hidden_module should be true for a middle call_module in a chain.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_3())
    l2_node = next(n for n in gm.graph.nodes if n.op == "call_module" and n.target == "l2")

    # Act
    result = ModuleClassifier.is_hidden_module(l2_node)

    # Assert
    assert result is True


def test_get_all_hidden_modules_returns_only_hidden_linear_chain_modules():
    """
    get_all_hidden_modules on a 3-layer chain should list only the middle layer.
    """
    # Arrange
    model = ModelFactory.simple_chain_3()

    # Act
    result = GraphStructureQuery.get_all_hidden_modules(model)

    # Assert
    assert result == ["l2"]


def test_get_all_hidden_modules_returns_only_hidden_conv_chain_modules():
    """
    get_all_hidden_modules on a conv pipeline should list middle conv/pool/linear ids.
    """
    # Arrange
    model = ModelFactory.simple_conv_chain_2()

    # Act
    result = GraphStructureQuery.get_all_hidden_modules(model)

    # Assert
    assert result == ["c2", "pool", "l1"]


def test_get_all_hidden_layers_keeps_only_hidden_modules_that_are_layers():
    """
    get_all_hidden_layers should drop hidden modules that are not layers (the pool) and layers
    that are not hidden (the first conv).
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_conv_chain_2())

    # Act
    result = GraphStructureQuery.get_all_hidden_layers(gm, {"c1", "c2", "l1"})

    # Assert
    assert result == ["c2", "l1"]


def test_linear_layers_and_home_made_layers_are_layers_and_activations_are_not():
    """
    Layers are recognized by what they do (their parameters create a width), not by their class.
    """
    # Arrange
    class HomeMadeDense(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 4))

        def forward(self, x):
            return x @ self.w

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1, self.act, self.dense = nn.Linear(4, 4), nn.ReLU(), HomeMadeDense()

        def forward(self, x):
            return self.dense(self.act(self.l1(x)))

    # Act
    layers = TracedModel.create(Net(), (1, 4)).layers()

    # Assert
    assert layers == {"l1", "dense"}


def test_get_amount_of_parameters_single_linear_layer():
    """
    A traced Linear(4, 3) should contribute 4*3 weights plus 3 bias terms (15 total).
    """

    # Arrange
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 3)

        def forward(self, x):
            return self.fc(x)

    gm = fx.symbolic_trace(Model())
    expected = _linear_params(4, 3)

    # Act
    count = GraphStructureQuery.get_amount_of_parameters(gm)

    # Assert
    assert count == expected


def test_get_amount_of_parameters_linear_chain_sums_each_layer():
    """
    Two linear layers (4->3 and 3->2) should sum to 15 + 8 = 23 parameters.
    """

    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2_diffrent_input_output_features())
    expected = _linear_params(4, 3) + _linear_params(3, 2)

    # Act
    count = GraphStructureQuery.get_amount_of_parameters(gm)

    # Assert
    assert count == expected


def test_get_amount_of_parameters_ignores_relu_and_dropout():
    """
    ReLU, Dropout, and AdaptiveAvgPool1d have no weights; three linears and BatchNorm1d still count (68 total).
    """

    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_3_with_activation())
    expected = (
        _linear_params(4, 4)
        + _linear_params(4, 4)
        + _linear_params(4, 4)
        + _bn1d_params(4)
    )

    # Act
    count = GraphStructureQuery.get_amount_of_parameters(gm)

    # Assert
    assert count == expected


def test_get_amount_of_parameters_single_conv2d_layer():
    """
    Conv2d(2, 4, kernel_size=3) should contribute 3*3*2*4 weights plus 4 bias terms (76 total).
    """

    # Arrange
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(2, 4, kernel_size=3)

        def forward(self, x):
            return self.conv(x)

    gm = fx.symbolic_trace(Model())
    expected = _conv2d_params(2, 4, 3)

    # Act
    count = GraphStructureQuery.get_amount_of_parameters(gm)

    # Assert
    assert count == expected


def test_get_amount_of_parameters_conv2d_without_bias():
    """
    Conv2d with bias=False should count only the kernel weights (3*3*1*2 = 18).
    """

    # Arrange
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 2, kernel_size=3, bias=False)

        def forward(self, x):
            return self.conv(x)

    gm = fx.symbolic_trace(Model())
    expected = _conv2d_params(1, 2, 3, bias=False)

    # Act
    count = GraphStructureQuery.get_amount_of_parameters(gm)

    # Assert
    assert count == expected


def test_get_amount_of_parameters_conv_plus_linear_head():
    """
    Conv2d(1, 2, 3) plus Linear(2, 3) should sum to 20 + 9 = 29 parameters.
    """

    # Arrange
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 2, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(2, 3)

        def forward(self, x):
            x = self.pool(self.conv(x))
            return self.fc(x.flatten(1))

    gm = fx.symbolic_trace(Model())
    expected = _conv2d_params(1, 2, 3) + _linear_params(2, 3)

    # Act
    count = GraphStructureQuery.get_amount_of_parameters(gm)

    # Assert
    assert count == expected


def test_get_amount_of_parameters_includes_batch_norm():
    """
    BatchNorm1d(4) adds 8 parameters (scale and bias) on top of two linear layers.
    """

    # Arrange
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(4, 4)
            self.bn = nn.BatchNorm1d(4)
            self.l2 = nn.Linear(4, 2)

        def forward(self, x):
            return self.l2(self.bn(self.l1(x)))

    gm = fx.symbolic_trace(Model())
    expected = _linear_params(4, 4) + _bn1d_params(4) + _linear_params(4, 2)

    # Act
    count = GraphStructureQuery.get_amount_of_parameters(gm)

    # Assert
    assert count == expected


def test_get_amount_of_parameters_counts_shared_module_once():
    """
    The same Linear submodule used twice in forward should be counted once (9 params, not 18).
    """

    # Arrange
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(2, 3)

        def forward(self, x):
            return self.l(self.l(x))

    gm = fx.symbolic_trace(Model())
    expected = _linear_params(2, 3)

    # Act
    count = GraphStructureQuery.get_amount_of_parameters(gm)

    # Assert
    assert count == expected


def test_get_amount_of_parameters_full_conv_chain_matches_manual_sum():
    """
    simple_conv_chain_2 should match hand-counted conv and linear layers (pool has zero params).
    """

    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_conv_chain_2())
    expected = (
        _conv2d_params(4, 4, 3)
        + _conv2d_params(4, 4, 3)
        + _linear_params(4, 4)
        + _linear_params(4, 4)
    )

    # Act
    count = GraphStructureQuery.get_amount_of_parameters(gm)

    # Assert
    assert count == expected


def test_get_input_layers_and_output_layers_for_middle_layer():
    """
    get_input_layers / get_output_layers should return sequential neighbours of a hidden layer.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_3())

    # Act
    pairs = GraphStructureQuery.module_sequential_pairs(gm, _layers(gm, (1, 4)))
    inputs = GraphStructureQuery.get_input_layers("l2", pairs)
    outputs = GraphStructureQuery.get_output_layers("l2", pairs)

    # Assert
    assert inputs == ["l1"]
    assert outputs == ["l3"]


def test_path_has_dropout_detects_dropout_between_editable_pair():
    """
    path_has_dropout should be True after a Dropout sits between two Linear modules.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_3(neurons=10))
    assert GraphStructureQuery.path_has_dropout(gm, "l1", "l2") is False
    from growingnn.utils.fx import ModelStructureEditor

    ModelStructureEditor.add_new_seq_layer(gm, "l1", "l2", nn.Dropout(0.2), "seq_dropout_0")

    # Act
    result = GraphStructureQuery.path_has_dropout(gm, "l1", "l2")

    # Assert
    assert result is True


def test_node_shape_reads_shape_from_shapeprop_metadata():
    """
    node_shape should return a tuple after ShapeProp has populated node.meta.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())
    x = torch.randn(1, 4)
    LayerShapeAnalyser.collect_layer_shapes(gm, x)
    l1 = next(n for n in gm.graph.nodes if n.target == "l1")

    # Act
    shape = LayerShapeAnalyser.node_shape(l1)

    # Assert
    assert shape == (1, 4)


def test_make_probe_builds_tensor_from_input_shape():
    """
    make_probe should build a tensor with the given input shape on the graph device.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())

    # Act
    probe = LayerShapeAnalyser.make_probe(gm, (1, 4))

    # Assert
    assert tuple(probe.shape) == (1, 4)


def test_input_shape_for_layer_reads_first_arg_node_shape():
    """
    input_shape_for_layer should mirror the output shape of the layer's first fx input.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())
    x = torch.randn(1, 4)
    LayerShapeAnalyser.collect_layer_shapes(gm, x)
    l2 = next(n for n in gm.graph.nodes if n.target == "l2")

    # Act
    in_shape = LayerShapeAnalyser.input_shape_for_layer(l2)

    # Assert
    assert in_shape == (1, 4)


def test_collect_layer_shapes_returns_output_and_input_maps():
    """
    collect_layer_shapes should return two dicts keyed by call_module target.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())
    x = torch.randn(1, 4)

    # Act
    outputs, inputs = LayerShapeAnalyser.collect_layer_shapes(gm, x)

    # Assert
    assert "l1" in outputs and "l2" in outputs
    assert "l2" in inputs


def test_linear_feature_dim_and_conv_channels():
    """
    linear_feature_dim and conv_channels should read the feature/channel axis only.
    """
    # Arrange / Act / Assert
    assert LayerBridgeFinder.linear_feature_dim((1, 8)) == 8
    assert LayerBridgeFinder.linear_feature_dim((1, 8, 7, 7)) is None
    assert LayerBridgeFinder.conv_channels((1, 8, 7, 7)) == 8
    assert LayerBridgeFinder.conv_channels((1, 8)) is None


def test_prune_unreachable_nodes_removes_dangling_branch():
    """
    prune_unreachable_nodes should erase side branches that no longer reach the graph output.
    """

    # Arrange
    class DeadBranch(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Linear(4, 4)
            self.orphan = nn.Linear(4, 4)
            self.head = nn.Linear(4, 4)

        def forward(self, x):
            h = self.stem(x)
            self.orphan(h)
            return self.head(h)

    gm = fx.symbolic_trace(DeadBranch())

    # Act
    from growingnn.utils.fx.graph_editor import prune_unreachable_nodes
    removed = prune_unreachable_nodes(gm)

    # Assert
    assert "orphan" in removed
    assert not hasattr(gm, "orphan")
    assert GraphConnectivity.nodes_reachable_from_output(gm) == set(gm.graph.nodes)
    assert [node.target for node in gm.graph.nodes if node.op == "call_module"] == ["stem", "head"]



class _ManyResidualSums(nn.Module):
    """Forty residual sums in a row: 2**40 paths from the last layer back to the first."""

    def __init__(self, blocks: int = 40):
        super().__init__()
        self.first = nn.Linear(4, 4)
        self.blocks = nn.ModuleList(nn.Linear(4, 4) for _ in range(blocks))
        self.last = nn.Linear(4, 4)

    def forward(self, x):
        x = self.first(x)
        for block in self.blocks:
            x = x + block(x)
        return self.last(x)


def test_path_search_stays_fast_with_many_residual_sums():
    """
    path_dst_to_src should visit each node once instead of trying every path through the sums.
    """
    # Arrange
    gm = fx.symbolic_trace(_ManyResidualSums())
    nodes = list(gm.graph.nodes)
    first = next(n for n in nodes if n.target == "first")
    last = next(n for n in nodes if n.target == "last")
    unreachable = next(n for n in nodes if n.op == "placeholder")

    # Act
    path = GraphConnectivity.path_dst_to_src(last, first)
    no_path = GraphConnectivity.path_dst_to_src(first, last)

    # Assert
    assert path[0] is last and path[-1] is first
    assert all(later in earlier.all_input_nodes for earlier, later in zip(path, path[1:]))
    assert no_path is None
    assert GraphConnectivity.path_dst_to_src(unreachable, unreachable) == [unreachable]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_residual_linear_bridge_needs_features_on_the_last_axis_of_matching_outputs():
    from growingnn.utils.fx.layer_bridges import LayerBridgeFinder

    assert LayerBridgeFinder.find_bridge_res_linear_sizes((2, 5, 8), (2, 5, 16), 2, 2) == (8, 16)
    assert LayerBridgeFinder.find_bridge_res_linear_sizes((2, 5, 8), (2, 6, 16), 2, 2) is None
    assert LayerBridgeFinder.find_bridge_res_linear_sizes((2, 8, 4, 4), (2, 8, 4, 4), 1, 1) is None


def test_seq_linear_bridge_keeps_the_features_the_next_layer_reads():
    from growingnn.utils.fx.layer_bridges import LayerBridgeFinder

    assert LayerBridgeFinder.find_seq_linear_sizes((2, 5, 8), 2) == (8, 8)
    assert LayerBridgeFinder.find_seq_linear_sizes((2, 8, 4, 4), 1) is None
    assert LayerBridgeFinder.find_seq_linear_sizes(None, 1) is None


def test_graph_connectivity_walks_ancestors_and_descendants_in_graph_order():
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2)))
    x, first, relu, last, output = list(gm.graph.nodes)

    assert GraphConnectivity.ancestors(relu) == {x, first}
    assert GraphConnectivity.descendants(relu) == {last, output}
    assert GraphConnectivity.in_graph_order(gm, {last, x, relu}) == [x, relu, last]


def _main_path_points(traced: TracedModel) -> list[str]:
    traced.shapes()
    return [node.name for node in GraphStructureQuery.main_path_points(traced.gm, traced.layers())]


def test_main_path_points_are_the_embedding_and_the_sums_of_a_decoder():
    """
    main_path_points should find the token embedding and the sum after every attention and MLP
    branch except the last one, which the final normalization and the output layer read.
    """
    config = QwenLikeConfig(num_layers=2)
    traced = TracedModel.create(QwenLikeForCausalLM(config), (1, 16), torch.long)

    points = _main_path_points(traced)

    sums = [node.name for node in traced.gm.graph.nodes
            if node.name in points and node.op == "call_function"]
    assert points[0] == "embed_tokens"
    assert len(sums) == len(points) - 1 == 2 * config.num_layers


def test_main_path_points_skip_the_network_output_and_a_sum_inside_a_branch():
    """
    main_path_points should leave out a sum inside a branch and a sum that is the network's output.
    """
    class SumInsideABranch(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(4, 4)
            self.inner = nn.Linear(4, 4)
            self.outer = nn.Linear(4, 4)

        def forward(self, x):
            x = self.first(x)
            branch = torch.relu(x)
            return x + self.outer(branch + self.inner(branch))

    traced = TracedModel.create(SumInsideABranch(), (1, 4))

    assert _main_path_points(traced) == ["first"]


def test_readers_past_linear_operations_stops_at_the_first_other_operation():
    """
    readers_past_linear_operations should look through a dropout and a flatten and stop at a ReLU.
    """
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)
            self.dropout = nn.Dropout(0.1)
            self.head = nn.Linear(4 * 16, 2)
            self.other = nn.Linear(4 * 16, 2)

        def forward(self, x):
            x = self.dropout(self.conv(x))
            return self.head(x.flatten(1)) + self.other(torch.relu(x).flatten(1))

    gm = TracedModel.create(Model(), (1, 3, 4, 4)).gm
    conv = next(node for node in gm.graph.nodes if node.target == "conv")

    readers = GraphStructureQuery.readers_past_linear_operations(gm, conv)

    assert {node.name for node in readers} == {"head", "relu"}


def _nodes_every_path_passes(gm: fx.GraphModule) -> set[str]:
    return {node.name for node in gm.graph.nodes if node.op not in ("placeholder", "output")
            and GraphConnectivity.every_path_to_the_output_passes(gm, node)}


def test_every_path_to_the_output_passes_only_points_off_the_branches():
    """
    every_path_to_the_output_passes should hold before and after a residual block, not inside it,
    whether or not the shapes were measured.
    """
    traced = TracedModel.create(ModelFactory.residual_skip(), (1, 4))

    before_shapes = _nodes_every_path_passes(traced.gm)
    traced.shapes()

    assert before_shapes == _nodes_every_path_passes(traced.gm) == {"l1", "add"}


def test_every_path_to_the_output_passes_follows_a_path_through_a_chunk():
    """
    every_path_to_the_output_passes should see the path of an operation that returns several tensors.
    """
    class AroundTheLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(4, 4)
            self.second = nn.Linear(4, 4)

        def forward(self, x):
            x = self.first(x)
            left, right = x.chunk(2, dim=-1)
            return self.second(x) + torch.cat([right, left], dim=-1)

    traced = TracedModel.create(AroundTheLayer(), (1, 4))
    traced.shapes()

    assert _nodes_every_path_passes(traced.gm) == {"first", "add"}


def test_every_path_to_the_output_passes_ignores_a_size_read_from_the_input():
    """
    every_path_to_the_output_passes should not take a size of the input for a path of values.
    """
    class ReadsASize(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(4, 4)

        def forward(self, x):
            return self.first(x).reshape(x.size(0), -1)

    traced = TracedModel.create(fx.symbolic_trace(ReadsASize()), (1, 3, 4))
    traced.shapes()

    assert "first" in _nodes_every_path_passes(traced.gm)
