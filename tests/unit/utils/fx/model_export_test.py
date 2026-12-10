"""Unit tests for capturing models with torch.export (growingnn.utils.fx.model_export)."""

import operator

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode

from growingnn.utils.fx.model_export import export_graph_module
from tests.qwen_like_model import QwenLikeForCausalLM


class _ConvNet(nn.Module):
    """Conv, batch norm, pooling, a residual sum and dropout: the layers our CNN experiments use."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(8)
        self.block = nn.Conv2d(8, 8, 3, padding=1)
        self.drop = nn.Dropout(0.5)
        self.head = nn.Linear(8, 10)

    def forward(self, x):
        x = torch.relu(self.bn(self.stem(x)))
        x = F.max_pool2d(x, 2)
        x = F.relu(x + self.block(x))
        x = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)
        return self.head(self.drop(x))


class _ValueBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 4)

    def forward(self, x):
        if x.sum() > 0:
            return self.a(x)
        return x


class _InPlaceResidual(nn.Module):
    """torchvision's ResNet writes the residual sum in place: ``out += identity``."""

    def __init__(self, reuse_overwritten: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, 3, padding=1)
        self.reuse_overwritten = reuse_overwritten

    def forward(self, x):
        out = self.conv(x)
        before = out * 1.0
        out = before
        out += x
        return out + before if self.reuse_overwritten else out


def _call_module_targets(gm: fx.GraphModule) -> list[str]:
    return [str(node.target) for node in gm.graph.nodes if node.op == "call_module"]


def test_symbolic_trace_cannot_capture_a_qwen_like_model():
    """
    fx.symbolic_trace fails on Qwen-style code, which is why models are captured with torch.export.
    """
    # Arrange
    model = QwenLikeForCausalLM()

    # Act / Assert
    with pytest.raises(fx.proxy.TraceError):
        fx.symbolic_trace(model)


def test_leaf_modules_come_back_as_call_module_nodes():
    """
    Every leaf module call should be one call_module node holding the model's own module.
    """
    # Arrange
    model = _ConvNet()

    # Act
    gm = export_graph_module(model, torch.randn(2, 3, 8, 8))

    # Assert
    assert _call_module_targets(gm) == ["stem", "bn", "block", "drop", "head"]
    assert gm.get_submodule("bn") is model.bn


def test_common_operations_get_their_torch_functions_back():
    """
    Sums, activations, pooling and flatten should use the torch functions the graph analysis knows.
    """
    # Arrange
    model = _ConvNet()

    # Act
    gm = export_graph_module(model, torch.randn(2, 3, 8, 8))

    # Assert
    targets = {node.target for node in gm.graph.nodes if node.op == "call_function"}
    assert {operator.add, torch.relu, F.max_pool2d, F.adaptive_avg_pool2d, torch.flatten} <= targets
    assert not any(isinstance(target, torch._ops.OpOverload) for target in targets)


@pytest.mark.parametrize("model,example", [
    (_ConvNet(), torch.randn(2, 3, 8, 8)),
    (QwenLikeForCausalLM(), torch.randint(0, 64, (2, 16))),
])
def test_exported_graph_computes_the_same_output(model, example):
    """
    The captured graph should match the original model exactly.
    """
    # Arrange
    model.eval()

    # Act
    gm = export_graph_module(model, example)

    # Assert
    with torch.no_grad():
        torch.testing.assert_close(gm(example), model(example))


def test_exported_graph_accepts_other_batch_and_sequence_sizes():
    """
    A language model captured with one input size should run on other batch sizes and lengths.
    """
    # Arrange
    gm = export_graph_module(QwenLikeForCausalLM(), torch.randint(0, 64, (2, 16)))

    # Act
    logits = gm(torch.randint(0, 64, (5, 7)))

    # Assert
    assert logits.shape == (5, 7, 64)


def test_train_and_eval_keep_their_meaning_after_export():
    """
    Dropout should be random only in training mode, and batch norm should update its statistics only then.
    """
    # Arrange
    model = _ConvNet()
    gm = export_graph_module(model, torch.randn(2, 3, 8, 8))
    x = torch.randn(4, 3, 8, 8)

    # Act
    gm.eval()
    eval_runs = [gm(x) for _ in range(2)]
    batches_after_eval = int(model.bn.num_batches_tracked)
    gm.train()
    train_runs = [gm(x) for _ in range(2)]

    # Assert
    torch.testing.assert_close(eval_runs[0], eval_runs[1])
    assert not torch.equal(train_runs[0], train_runs[1])
    assert batches_after_eval == 0
    assert int(model.bn.num_batches_tracked) == 2


def test_parameters_stay_shared_with_the_model():
    """
    Training the captured graph should train the user's model too, as with fx.symbolic_trace.
    """
    # Arrange
    model = _ConvNet()

    # Act
    gm = export_graph_module(model, torch.randn(2, 3, 8, 8))

    # Assert
    assert gm.get_parameter("head.weight") is model.head.weight


def test_export_keeps_the_models_training_mode():
    """
    The export runs in evaluation mode but should leave model and graph in the model's own mode.
    """
    # Arrange
    model = _ConvNet().train()

    # Act
    gm = export_graph_module(model, torch.randn(2, 3, 8, 8))

    # Assert
    assert model.training and gm.training


def test_leaf_module_with_two_inputs_stays_as_operations():
    """
    A leaf module that takes two tensors (the rotary embedding) cannot be one call_module node.
    """
    # Arrange
    model = QwenLikeForCausalLM()

    # Act
    gm = export_graph_module(model, torch.randint(0, 64, (2, 16)))

    # Assert
    targets = _call_module_targets(gm)
    assert "rotary_emb" not in targets
    assert {"embed_tokens", "layers.0.self_attn.q_proj", "layers.0.input_layernorm", "lm_head"} <= set(targets)


def test_branch_on_tensor_values_cannot_be_exported():
    """
    An if statement on tensor values has no single graph, so the export should fail.
    """
    # Arrange
    model = _ValueBranch()

    # Act / Assert
    with pytest.raises(GuardOnDataDependentSymNode):
        export_graph_module(model, torch.randn(2, 4))


def test_in_place_residual_sum_becomes_a_plain_sum():
    """
    out += identity should become operator.add, so residual blocks are found as in fx.symbolic_trace.
    """
    # Arrange
    model = _InPlaceResidual()

    # Act
    gm = export_graph_module(model, torch.randn(2, 4, 6, 6))

    # Assert
    targets = [node.target for node in gm.graph.nodes if node.op == "call_function"]
    assert operator.add in targets
    assert torch.ops.aten.add_.Tensor not in targets


def test_in_place_sum_on_a_tensor_read_elsewhere_keeps_the_models_result():
    """
    When the overwritten tensor is read again later, the graph must still see the overwritten values.
    """
    # Arrange
    model = _InPlaceResidual(reuse_overwritten=True)
    x = torch.randn(3, 4, 6, 6)

    # Act
    gm = export_graph_module(model, torch.randn(2, 4, 6, 6))

    # Assert
    with torch.no_grad():
        torch.testing.assert_close(gm(x), model(x))


def test_input_dimension_of_size_one_stays_fixed_and_others_may_change():
    """
    A one-channel input keeps one channel; batch and image size may still change.
    """
    # Arrange
    model = nn.Sequential(nn.Conv2d(1, 2, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2, 3))

    # Act
    gm = export_graph_module(model, torch.randn(2, 1, 8, 8))

    # Assert
    assert gm(torch.randn(5, 1, 12, 12)).shape == (5, 3)


class _FunctionalNet(nn.Module):
    """Activations, global pooling and dropout written as functions, with no module for them."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.head = nn.Linear(8, 10)

    def forward(self, x):
        x = F.elu(F.leaky_relu(self.conv(x), 0.1))
        x = F.dropout2d(x, 0.5, self.training)
        x = torch.flatten(F.adaptive_max_pool2d(x, 1), 1)
        return self.head(F.dropout(x, 0.5, self.training))


def test_functional_activations_and_max_pool_become_torch_functions():
    """
    The graph must call the torch functions the model called, so the actions recognize them.
    """
    # Arrange
    model = _FunctionalNet()

    # Act
    gm = export_graph_module(model, torch.randn(2, 3, 8, 8))

    # Assert
    targets = [node.target for node in gm.graph.nodes if node.op == "call_function"]
    assert {F.leaky_relu, F.elu, F.adaptive_max_pool2d} <= set(targets)
    assert operator.getitem not in targets  # the pool returns its values alone


def test_functional_dropout_follows_training_and_evaluation_mode():
    """
    The export runs in evaluation mode; a functional dropout must still drop values in training.
    """
    # Arrange
    model = _FunctionalNet()
    x = torch.randn(4, 3, 8, 8)

    # Act
    gm = export_graph_module(model, torch.randn(2, 3, 8, 8))

    # Assert
    dropouts = [type(module) for module in gm.modules() if isinstance(module, (nn.Dropout, nn.Dropout2d))]
    assert sorted(cls.__name__ for cls in dropouts) == ["Dropout", "Dropout2d"]
    gm.eval()
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(gm(x), model(x))
        gm.train()
        assert not torch.equal(gm(x), gm(x))


class _ReshapedWeights(nn.Module):
    """A depthwise convolution called as Hugging Face's LFM and Qwen3.5 call theirs
    (``w.squeeze(1)``, then ``unsqueeze(1)`` inside the helper), and a linear layer whose weight is
    read as one long vector."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(4, 4, 3, padding=1, groups=4)
        self.scale = nn.Parameter(torch.randn(2, 4))

    def forward(self, x):
        weight = self.conv.weight.squeeze(1)
        x = F.conv1d(x, weight.unsqueeze(1), self.conv.bias, padding=1, groups=4)
        return x.mean(-1) * self.scale.reshape(-1)[:4]


def test_a_parameter_reshaped_back_to_its_own_shape_is_read_directly():
    # Arrange
    torch.manual_seed(0)
    model = _ReshapedWeights().eval()
    example = torch.randn(2, 4, 6)

    # Act
    gm = export_graph_module(model, example)

    # Assert
    convolution = next(node for node in gm.graph.nodes if node.target == torch.ops.aten.conv1d.default)
    targets = [node.target for node in gm.graph.nodes if node.op == "call_function"]
    assert convolution.args[1].op == "get_attr" and convolution.args[1].target == "conv.weight"
    assert torch.squeeze not in targets and torch.unsqueeze not in targets
    assert torch.reshape in targets  # the other parameter is read in another shape: its reshape stays
    torch.testing.assert_close(gm(example), model(example))
