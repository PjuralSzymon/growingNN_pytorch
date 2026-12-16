"""Unit tests for ``growingnn.utils.fx.node_analysis``."""

import operator
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.fx as fx

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from growingnn.utils.fx import ModuleResolver, NodeTypeChecker
from tests.model_factory import ModelFactory


def test_find_call_module_raises_for_missing_target():
    """
    find_call_module should raise ValueError when no call_module matches the name.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())
    nodes = list(gm.graph.nodes)

    # Act / Assert
    assert ModuleResolver.find_call_module(nodes, "l1") is not None
    with pytest.raises(ValueError, match="No call_module node"):
        ModuleResolver.find_call_module(nodes, "res1")


def test_get_layer_module_resolves_dotted_submodule_path():
    """
    get_layer_module should use get_submodule for nested targets like block.inner.
    """
    # Arrange
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = nn.Linear(4, 4)

        def forward(self, x):
            return self.inner(x)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = Block()

        def forward(self, x):
            return self.block(x)

    gm = fx.symbolic_trace(Model())

    # Act
    mod = ModuleResolver.get_layer_module("block.inner", gm)

    # Assert
    assert isinstance(mod, nn.Linear)


def test_get_layer_module_accepts_fx_node_target():
    """
    get_layer_module should accept an fx.Node and read its .target string.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())
    l1 = next(n for n in gm.graph.nodes if n.target == "l1")

    # Act
    mod = ModuleResolver.get_layer_module(l1, gm)

    # Assert
    assert isinstance(mod, nn.Linear)


def test_get_layer_module_returns_none_for_missing_path():
    """
    get_layer_module should return None when the submodule path does not exist.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())

    # Act
    mod = ModuleResolver.get_layer_module("missing.layer", gm)

    # Assert
    assert mod is None


def test_unique_call_module_name_avoids_existing_targets():
    """
    unique_call_module_name should append a numeric suffix when base is already taken.
    """
    # Arrange
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())
    gm.add_module("seq_linear_0", nn.Linear(4, 4))

    # Act
    name = ModuleResolver.unique_call_module_name("seq_linear", gm)

    # Assert
    assert name == "seq_linear_1"


def test_is_flatten_node_true_for_module_and_function_forms():
    """
    is_flatten_node should be true for nn.Flatten and torch.flatten sites.
    """
    # Arrange
    class FlattenModuleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.flat = nn.Flatten()

        def forward(self, x):
            return self.flat(x)

    class FlattenFunctionNet(nn.Module):
        def forward(self, x):
            return torch.flatten(x, 1)

    gm_mod = fx.symbolic_trace(FlattenModuleNet())
    gm_fn = fx.symbolic_trace(FlattenFunctionNet())

    # Act / Assert
    mod_flat = next(n for n in gm_mod.graph.nodes if n.op == "call_module")
    assert NodeTypeChecker.is_flatten_node(mod_flat, gm_mod) is True
    fn_flat = next(n for n in gm_fn.graph.nodes if n.op == "call_function")
    assert NodeTypeChecker.is_flatten_node(fn_flat, gm_fn) is True


def test_two_d_pool_kind_returns_adaptive_avg_for_module_pool():
    """
    two_d_pool_kind should return adaptive_avg for AdaptiveAvgPool2d modules.
    """
    # Arrange
    class PoolNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d(1)

        def forward(self, x):
            return self.pool(x)

    gm = fx.symbolic_trace(PoolNet())
    pool_node = next(n for n in gm.graph.nodes if n.op == "call_module")

    # Act
    kind = NodeTypeChecker.two_d_pool_kind(pool_node, gm)

    # Assert
    assert kind == "adaptive_avg"
    assert NodeTypeChecker.is_pool_node(pool_node, gm) is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_acts_as_convolution_and_dense_layer_follow_the_weight_axes():
    from growingnn.utils.fx.node_analysis import acts_as_convolution, acts_as_dense_layer

    assert acts_as_dense_layer(nn.Linear(4, 3).weight) and not acts_as_convolution(nn.Linear(4, 3).weight)
    for conv in (nn.Conv1d(2, 3, 3), nn.Conv2d(2, 3, 3), nn.Conv3d(2, 3, 3)):
        assert acts_as_convolution(conv.weight) and not acts_as_dense_layer(conv.weight)


def test_activation_and_scale_keeping_checks():
    gm = fx.symbolic_trace(nn.Sequential(nn.Linear(4, 4), nn.GELU(), nn.Dropout(), nn.Linear(4, 2)))
    _, first, gelu, dropout, _, _ = list(gm.graph.nodes)

    assert NodeTypeChecker.is_activation(gelu, gm)
    assert not NodeTypeChecker.is_activation(first, gm)
    assert NodeTypeChecker.is_scale_keeping_module(gm.get_submodule(str(dropout.target)))
    assert not NodeTypeChecker.is_scale_keeping_module(gm.get_submodule(str(gelu.target)))


def test_find_node_returns_the_named_node_or_raises():
    """
    find_node should return the graph node with the given name and raise ValueError when it is gone.
    """
    gm = fx.symbolic_trace(ModelFactory.simple_chain_2())

    assert ModuleResolver.find_node(gm, "l1").target == "l1"
    with pytest.raises(ValueError, match="No node 'res1'"):
        ModuleResolver.find_node(gm, "res1")


@pytest.mark.parametrize("module, expected", [
    (nn.Flatten(), True),
    (nn.Dropout(0.5), True),
    (nn.Dropout(0.0), True),
    (nn.BatchNorm2d(4), True),
    (nn.AvgPool2d(2), True),
    (nn.AdaptiveAvgPool2d(1), True),
    (nn.MaxPool2d(2), False),
    (nn.GroupNorm(2, 4), False),
    (nn.ReLU(), False),
    (nn.PReLU(), False),
    (nn.Conv2d(4, 4, 1), False),
], ids=str)
def test_keeps_a_linear_path_linear_for_modules(module, expected):
    """
    keeps_a_linear_path_linear should hold for modules that are linear without being a layer.
    """
    gm = fx.symbolic_trace(nn.Sequential(module))
    node = next(node for node in gm.graph.nodes if node.op == "call_module")

    assert NodeTypeChecker.keeps_a_linear_path_linear(node, gm) is expected


def test_keeps_a_linear_path_linear_for_functions_and_methods():
    """
    keeps_a_linear_path_linear should hold for changes of shape, but not for activations and sums.
    """
    graph = fx.Graph()
    x = graph.placeholder("x")
    linear = [graph.call_function(torch.flatten, (x, 1)), graph.call_function(torch.permute, (x, (0, 2, 1))),
              graph.call_method("view", (x, -1)), graph.call_method("transpose", (x, 1, 2))]
    not_linear = [graph.call_function(torch.relu, (x,)), graph.call_function(operator.add, (x, x)),
                  graph.call_method("tanh", (x,))]
    gm = fx.GraphModule(nn.Module(), graph)

    assert all(NodeTypeChecker.keeps_a_linear_path_linear(node, gm) for node in linear)
    assert not any(NodeTypeChecker.keeps_a_linear_path_linear(node, gm) for node in not_linear)
