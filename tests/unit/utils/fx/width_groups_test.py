"""Unit tests for ``growingnn.utils.fx.width_groups``: axes that must keep the same size."""

import torch
import torch.nn as nn
from torchvision.models.resnet import BasicBlock, ResNet

from growingnn.core.traced_model import TracedModel
from tests.model_factory import ModelFactory
from tests.qwen_like_model import QwenLikeConfig, QwenLikeForCausalLM


def _names(params):
    return {param.name for param in params}


def test_residual_sum_joins_every_producer_and_reader():
    traced = TracedModel.create(ModelFactory.complex_residual_many_widths(), (1, 4))

    group = traced.layer_output_group("r4_b")

    assert group.resizable and group.size == 11
    assert _names(group.producer_params) == {"merge.weight", "merge.bias", "r4_b.weight", "r4_b.bias"}
    assert _names(group.absorbers) == {"r4_a.weight", "head.weight"}


def test_widths_at_the_model_boundary_are_pinned():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))

    assert traced.layer_output_group("l3").pinned
    assert not traced.layer_output_group("l3").resizable
    assert set(traced.resizable_layers()) == {"l1", "l2"}


def test_resnet_block_output_includes_batchnorm_downsample_and_classifier():
    traced = TracedModel.create(ResNet(BasicBlock, [1, 1, 1, 1], num_classes=10), (1, 3, 32, 32))

    group = traced.layer_output_group("layer4.0.conv2")

    assert group.resizable and group.size == 512
    assert "layer4.0.downsample.0.weight" in _names(group.producer_params)
    assert "fc.weight" in _names(group.absorbers)
    assert {"layer4.0.bn2.running_var", "layer4.0.downsample.1.running_var"} <= _names(group.features)


def test_language_model_projection_feeding_attention_heads_is_blocked():
    traced = TracedModel.create(QwenLikeForCausalLM(QwenLikeConfig(num_layers=1)), (1, 6), torch.long)

    for layer in ("layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj", "layers.0.self_attn.v_proj"):
        assert traced.layer_output_group(layer).blocked
    assert traced.layer_output_group("layers.0.mlp.gate_proj").resizable
    assert traced.layer_output_group("lm_head").pinned


def test_tied_input_and_output_embeddings_are_not_resizable():
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(20, 8)
            self.mix = nn.Linear(8, 8)
            self.out = nn.Linear(8, 20, bias=False)
            self.out.weight = self.embed.weight

        def forward(self, ids):
            return self.out(torch.relu(self.mix(self.embed(ids))))

    traced = TracedModel.create(Tied(), (1, 5), torch.long)

    group = traced.layer_output_group("embedding")  # the export reads the tied weight as out.weight
    assert group.producer_params & group.absorbers
    assert not group.resizable


class _MaxOverLength(nn.Module):
    """``torch.max`` over an axis returns values and indices: two outputs that keep the width."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(3, 8, 3, padding=1)
        self.head = nn.Linear(8, 5)

    def forward(self, x):
        values, _ = torch.max(torch.relu(self.conv(x)), dim=2)
        return self.head(values)


class _AdaptiveMaxPool(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.head = nn.Linear(8, 5)

    def forward(self, x):
        pooled = nn.functional.adaptive_max_pool2d(torch.relu(self.conv(x)), 1)
        return self.head(torch.flatten(pooled, 1))


def test_width_through_an_operation_with_values_and_indices_is_resizable():
    for model, shape in ((_MaxOverLength(), (1, 3, 12)), (_AdaptiveMaxPool(), (1, 3, 8, 8))):
        traced = TracedModel.create(model, shape)

        group = traced.layer_output_group("conv")

        assert group.resizable and group.size == 8
        assert _names(group.absorbers) == {"head.weight"}
