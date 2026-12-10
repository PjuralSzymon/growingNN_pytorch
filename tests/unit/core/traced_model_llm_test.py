"""Graph analysis and actions on a Qwen-like language model captured by TracedModel."""

import copy

import pytest
import torch
import torch.nn.functional as F

from growingnn.actions.add_seq_linear_layer import AddSeqLinearLayer
from growingnn.actions.delete_layer import DelLayer
from growingnn.actions.registry import generate_all_actions
from growingnn.actions.residual_block import ResidualBlockAction, discover_residual_regions
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel
from tests.qwen_like_model import QwenLikeConfig, QwenLikeForCausalLM

SEQUENCE_LENGTH = 16
LINEARS_PER_LAYER = 7  # q, k, v, o, gate, up, down


def _traced(num_layers: int = 2) -> TracedModel:
    model = QwenLikeForCausalLM(QwenLikeConfig(num_layers=num_layers))
    return TracedModel.create(model, (1, SEQUENCE_LENGTH), torch.long)


def _tokens(batch: int = 3, length: int = 12) -> torch.Tensor:
    return torch.randint(0, QwenLikeConfig.vocab_size, (batch, length))


def _actions(traced: TracedModel):
    return generate_all_actions(traced, RunningConfig(generations=1, epochs=1))


def test_shapes_follow_token_input():
    """
    ShapeProp should run on token ids and report (batch, length, features) shapes.
    """
    # Arrange
    traced = _traced()

    # Act
    outputs, _ = traced.shapes()

    # Assert
    assert outputs["embed_tokens"] == (1, SEQUENCE_LENGTH, 32)
    assert outputs["layers.0.mlp.gate_proj"] == (1, SEQUENCE_LENGTH, 64)
    assert outputs["lm_head"] == (1, SEQUENCE_LENGTH, 64)


def test_graph_analysis_scales_to_a_deep_model():
    """
    Graph queries on a 24-layer model should see every layer and finish quickly
    (the path search used to grow exponentially with the number of residual sums).
    """
    # Arrange
    num_layers = 24
    traced = _traced(num_layers)

    # Act
    traced.shapes()
    hidden = traced.hidden_layers()
    regions = discover_residual_regions(traced)
    seq_linear_actions = AddSeqLinearLayer.generate_all_actions(traced)  # searches paths between layers

    # Assert
    hidden_linears = [name for name in hidden if name.startswith("layers.")]
    assert len([name for name in hidden_linears if name.endswith("_proj")]) == num_layers * LINEARS_PER_LAYER
    assert len(regions) == 2 * num_layers  # one attention and one MLP block per layer
    assert isinstance(seq_linear_actions, list)


def test_generated_actions_keep_the_network_running():
    """
    Every generated action should execute and keep the network running on new batch sizes and
    lengths.
    """
    # Arrange
    traced = _traced()
    actions = _actions(traced)

    # Act / Assert
    assert actions
    for action in actions:
        candidate = copy.deepcopy(traced)
        action.execute(candidate)
        assert candidate.gm(_tokens()).shape == (3, 12, 64), str(action)


def test_blocks_with_an_rmsnorm_are_duplicated_without_changing_the_output():
    """
    The quasi-identity does not know RMSNorm, but the copy's last layer starts at zero, so the copy
    adds nothing whatever its norm holds.
    """
    # Arrange
    traced = _traced()
    traced.gm.eval()
    tokens = _tokens()
    before = traced.gm(tokens)
    duplicates = [action for action in _actions(traced)
                  if isinstance(action, ResidualBlockAction) and action.params[0] == "duplicate"]
    assert len(duplicates) == 4  # one attention and one MLP block per layer

    # Act / Assert
    for action in duplicates:
        candidate = copy.deepcopy(traced)
        action.execute(candidate)
        assert torch.equal(candidate.gm(tokens), before), str(action)


def test_every_delete_layer_candidate_keeps_the_network_running():
    """
    Deleting a layer must not break a reshape that reads its output.
    """
    # Arrange
    traced = _traced()
    actions = [action for action in _actions(traced) if isinstance(action, DelLayer)]

    # Act / Assert
    for action in actions:
        candidate = copy.deepcopy(traced)
        action.execute(candidate)
        candidate.gm(_tokens())


def test_exported_language_model_learns():
    """
    Training the captured graph should lower the next-token loss on a fixed batch.
    """
    # Arrange
    torch.manual_seed(0)
    traced = _traced()
    traced.gm.train()
    optimizer = torch.optim.Adam(traced.gm.parameters(), lr=3e-3)
    tokens = _tokens(batch=8, length=SEQUENCE_LENGTH)

    def next_token_loss():
        logits = traced.gm(tokens)[:, :-1]
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1))

    first_loss = next_token_loss().item()

    # Act
    for _ in range(30):
        loss = next_token_loss()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Assert
    assert next_token_loss().item() < first_loss / 2


def test_delete_layer_measures_shapes_with_token_ids():
    """
    DelLayer runs ShapeProp on the model; with token ids it must use an integer probe, not floats.
    """
    # Arrange
    traced = _traced()

    # Act
    DelLayer(["layers.0.self_attn.o_proj"]).execute(traced)

    # Assert
    assert "layers.0.self_attn.o_proj" not in dict(traced.gm.named_modules())
    assert traced.gm(_tokens()).shape == (3, 12, 64)
