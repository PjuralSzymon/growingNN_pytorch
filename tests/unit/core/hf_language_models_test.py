"""Hugging Face language models, built from their configuration classes with random weights.

Tiny versions (two layers, width 32) of the architectures in Experiment 019: GPT-2, Qwen2,
Qwen3.5 (linear and full attention) and LFM3 (convolution and attention). Nothing is downloaded.
Skipped when ``transformers`` cannot be imported or does not know the architecture.
"""

import copy
import random
from collections import defaultdict

import pytest
import torch
import torch.nn as nn

from growingnn.actions.add_neurons import AddNeurons
from growingnn.actions.registry import generate_all_actions
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel

transformers = pytest.importorskip("transformers")

VOCABULARY = 64
_TINY = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
             num_key_value_heads=2, head_dim=8, vocab_size=VOCABULARY,
             pad_token_id=0, bos_token_id=1, eos_token_id=2)
CONFIGS = {
    "gpt2": dict(n_layer=2, n_embd=32, n_head=4, n_positions=64, vocab_size=VOCABULARY,
                 bos_token_id=1, eos_token_id=2),
    "qwen2": _TINY,
    "qwen3_5_text": dict(_TINY, layer_types=["linear_attention", "full_attention"],
                         linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
                         linear_value_head_dim=8, linear_conv_kernel_dim=4),
    "lfm3": dict(_TINY, layer_types=["conv", "full_attention"]),
}


class TokensToLogits(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, use_cache=False).logits


def _model(kind: str) -> nn.Module:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    if kind not in CONFIG_MAPPING_NAMES:
        pytest.skip(f"transformers {transformers.__version__} does not know {kind}")
    torch.manual_seed(0)
    config = transformers.AutoConfig.for_model(kind, **CONFIGS[kind])
    return TokensToLogits(transformers.AutoModelForCausalLM.from_config(config)).eval()


def _tokens(batch: int = 2, length: int = 12) -> torch.Tensor:
    return torch.randint(3, VOCABULARY, (batch, length), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("kind", CONFIGS)
def test_captured_graph_computes_what_the_model_computes(kind):
    model = _model(kind)

    traced = TracedModel.create(model, (1, 8), torch.long)

    with torch.no_grad():
        torch.testing.assert_close(traced.gm(_tokens()), model(_tokens()))


@pytest.mark.parametrize("kind", CONFIGS)
def test_sampled_actions_of_every_type_keep_the_network_running(kind):
    traced = TracedModel.create(_model(kind), (1, 8), torch.long)
    by_type = defaultdict(list)
    for action in generate_all_actions(traced, RunningConfig(generations=1, epochs=1)):
        by_type[type(action).__name__].append(action)
    rng = random.Random(0)

    assert by_type
    for name, actions in by_type.items():
        for action in rng.sample(actions, min(3, len(actions))):
            candidate = copy.deepcopy(traced)
            action.execute(candidate)
            candidate.gm.eval()
            assert candidate.gm(_tokens()).shape == (2, 12, VOCABULARY), str(action)


@pytest.mark.parametrize("kind", CONFIGS)
def test_widths_that_no_norm_reads_grow_without_changing_the_output(kind):
    """Growing a width keeps the output exactly unless a norm averages over that width (the
    residual stream through RMSNorm), see the function-preserving-actions skill."""
    traced = TracedModel.create(_model(kind), (1, 8), torch.long)
    traced.gm.eval()
    with torch.no_grad():
        before = traced.gm(_tokens())
    plain = {layer: group for layer, group in traced.resizable_layers().items() if not group.features}

    assert plain
    for layer in plain:
        candidate = copy.deepcopy(traced)
        AddNeurons([layer, 1.5]).execute(candidate)
        with torch.no_grad():
            torch.testing.assert_close(candidate.gm(_tokens()), before, rtol=0, atol=1e-5)


@pytest.mark.parametrize("kind,blocks", [("gpt2", 4), ("qwen2", 4), ("lfm3", 4), ("qwen3_5_text", 3)])
def test_every_attention_convolution_and_mlp_block_is_a_residual_block(kind, blocks):
    """Two layers give two mixing blocks (attention or convolution) and two MLP blocks. Qwen3.5's
    linear-attention block is not found: its reference implementation writes the recurrence
    with in-place copies, which the data-flow analysis cannot follow."""
    from growingnn.actions.residual_block import discover_residual_regions

    traced = TracedModel.create(_model(kind), (1, 8), torch.long)

    regions = [region for region in discover_residual_regions(traced) if region[3] is None]

    assert len(regions) == blocks
