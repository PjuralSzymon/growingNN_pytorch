"""Models captured with torch.export must give the same actions as with fx.symbolic_trace."""

import copy
import random
import re

import pytest
import torch
import torch.fx as fx
from torchvision.models.resnet import BasicBlock, ResNet

from growingnn.actions.delete_layer import DelLayer
from growingnn.actions.registry import generate_all_actions
from growingnn.actions.residual_block import ResidualBlockAction
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel
from tests.model_factory import ModelFactory


def _small_resnet() -> ResNet:
    """torchvision's ResNet with one basic block per stage: batch norm, downsampling, ``out += identity``."""
    return ResNet(BasicBlock, [1, 1, 1, 1], num_classes=10)


MODELS = [
    pytest.param(_small_resnet, (1, 3, 32, 32), id="torchvision_resnet"),
    pytest.param(ModelFactory.complex_residual_many_widths_with_activation, (1, 4), id="residual_mlp"),
    pytest.param(ModelFactory.simple_mnist_cnn, (1, 1, 28, 28), id="mnist_cnn"),
]


def _action_names(traced: TracedModel) -> list[str]:
    """Action names without the random seed WidenConv draws, with export's in-place sum names unified."""
    random.seed(0)
    actions = generate_all_actions(traced, RunningConfig(generations=1, epochs=1))
    names = [re.sub(r", \d{6,}\]", "]", str(action)) for action in actions]
    names = [re.sub(r"'add__(\d+)'", r"'add_\1'", re.sub(r"'add_'", "'add'", name)) for name in names]
    return sorted(names)


def _both_captures(factory, input_shape) -> tuple[TracedModel, TracedModel]:
    torch.manual_seed(0)
    model = factory().eval()
    symbolic = TracedModel.create(fx.symbolic_trace(copy.deepcopy(model)), input_shape)
    exported = TracedModel.create(copy.deepcopy(model), input_shape)
    return symbolic, exported


@pytest.mark.parametrize("factory,input_shape", MODELS)
def test_export_offers_the_same_actions_as_symbolic_trace(factory, input_shape):
    """
    Every action candidate found on the symbolic_trace graph should also be found on the exported graph.
    """
    # Arrange
    symbolic, exported = _both_captures(factory, input_shape)

    # Act
    symbolic_actions, exported_actions = _action_names(symbolic), _action_names(exported)

    # Assert
    assert symbolic_actions
    assert exported_actions == symbolic_actions


@pytest.mark.parametrize("factory,input_shape", MODELS[:2])  # the MNIST CNN has no such candidates
def test_delete_and_residual_block_actions_give_the_same_network_after_export(factory, input_shape):
    """
    Executing DelLayer and ResidualBlockAction should give the same outputs on both captures.
    """
    # Arrange
    symbolic, exported = _both_captures(factory, input_shape)
    x = torch.randn(3, *input_shape[1:])
    kinds = (DelLayer, ResidualBlockAction)
    pairs = list(zip(
        (a for a in generate_all_actions(symbolic, RunningConfig(generations=1, epochs=1)) if isinstance(a, kinds)),
        (a for a in generate_all_actions(exported, RunningConfig(generations=1, epochs=1)) if isinstance(a, kinds)),
    ))

    # Act / Assert
    assert pairs
    for symbolic_action, exported_action in pairs:
        outputs = []
        for traced, action in ((symbolic, symbolic_action), (exported, exported_action)):
            candidate = copy.deepcopy(traced)
            torch.manual_seed(1)
            action.execute(candidate)
            candidate.gm.eval()
            with torch.no_grad():
                outputs.append(candidate.gm(x))
        torch.testing.assert_close(outputs[1], outputs[0], msg=str(symbolic_action))
