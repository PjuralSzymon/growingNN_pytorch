"""Next-token training and simulation sets: every selector works on text, and the old path is unchanged."""

import math

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from growingnn.simulation.simulation_sets import SIMULATION_SET_ALGORITHMS
from growingnn.training.gradient_descent import _evaluate, gradient_descent
from growingnn.training.lr_scheduler_action import ActionLearningRateScheduler, ScheduleMode
from growingnn.training.task import (
    NEXT_TOKEN_IGNORE_INDEX,
    ClassificationTask,
    NextTokenTask,
)

VOCAB = 32
LENGTH = 8


class WindowsWithStories(Dataset):
    """Token windows with the story each one came from, as a text dataset would provide them."""

    def __init__(self, count: int = 60, stories: int = 6, seed: int = 0):
        generator = torch.Generator().manual_seed(seed)
        tokens = torch.randint(0, VOCAB, (count, LENGTH + 1), generator=generator)
        self.inputs = tokens[:, :-1].clone()
        self.targets = tokens[:, 1:].clone()
        self.targets[::7, -2:] = NEXT_TOKEN_IGNORE_INDEX  # padding at the end of some windows
        self.groups = torch.arange(count) % stories

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]


class PlainWindows(Dataset):
    """Token windows without any stratum information."""

    def __init__(self, count: int = 40, seed: int = 1):
        generator = torch.Generator().manual_seed(seed)
        tokens = torch.randint(0, VOCAB, (count, LENGTH + 1), generator=generator)
        self.inputs, self.targets = tokens[:, :-1].clone(), tokens[:, 1:].clone()

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]


class TinyLanguageModel(nn.Module):
    """Embedding, one linear layer, and a vocabulary head: token ids in, logits out."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 16)
        self.mix = nn.Linear(16, 16)
        self.head = nn.Linear(16, VOCAB)

    def forward(self, ids):
        return self.head(torch.relu(self.mix(self.embed(ids))))


def test_next_token_loss_ignores_padding_and_weighs_measured_positions():
    task = NextTokenTask()
    outputs = torch.zeros(2, 3, VOCAB)
    targets = torch.tensor([[1, 2, NEXT_TOKEN_IGNORE_INDEX], [3, NEXT_TOKEN_IGNORE_INDEX, NEXT_TOKEN_IGNORE_INDEX]])

    assert task.weight(targets) == 3
    assert task.loss(outputs, targets, nn.CrossEntropyLoss()).item() == pytest.approx(math.log(VOCAB), rel=1e-5)
    assert task.correct(outputs, targets) == (0, 3)


def test_classification_task_matches_the_original_arithmetic():
    task = ClassificationTask()
    outputs = torch.tensor([[2.0, 0.0], [0.0, 3.0], [1.0, 0.0]])
    targets = torch.tensor([0, 1, 1])

    assert task.weight(targets) == 3
    assert task.correct(outputs, targets) == (2, 3)
    assert task.model_inputs(torch.tensor([1, 2])).dtype == torch.float32


def test_next_token_strata_are_the_stories_or_one_stratum_without_them():
    with_stories = WindowsWithStories()
    plain = PlainWindows()

    assert set(NextTokenTask().strata(with_stories).tolist()) == set(range(6))
    assert set(NextTokenTask().strata(plain).tolist()) == {0}
    subset = torch.utils.data.Subset(with_stories, [0, 6, 7])
    assert NextTokenTask().strata(subset).tolist() == [0, 0, 1]


def test_next_token_features_are_normalized_token_histograms():
    features = NextTokenTask().features(PlainWindows(count=5))

    assert features.shape == (5, 512)
    torch.testing.assert_close(features.sum(dim=1), torch.ones(5))


@pytest.mark.parametrize("algorithm", SIMULATION_SET_ALGORITHMS, ids=lambda a: a.name)
def test_every_simulation_set_selects_text_windows_for_next_token_training(algorithm):
    torch.manual_seed(0)
    model = TinyLanguageModel()
    train = DataLoader(WindowsWithStories(seed=0), batch_size=8)
    val = DataLoader(WindowsWithStories(count=30, seed=2), batch_size=8)
    task = NextTokenTask()

    sim_train, sim_val = algorithm().sample_loaders(train, val, 12, seed=3, task=task, model=model)

    inputs, targets = next(iter(sim_train))
    assert inputs.dtype == torch.long and targets.shape == inputs.shape
    assert 0 < len(sim_train.dataset) <= 12
    assert 0 < len(sim_val.dataset)
    loss, accuracy = _evaluate(model, sim_val, nn.CrossEntropyLoss(), torch.device("cpu"), task)
    assert math.isfinite(loss) and 0.0 <= accuracy <= 1.0


def test_el2n_needs_the_network_to_score_text():
    with pytest.raises(ValueError, match="pass the model"):
        from growingnn.simulation.simulation_sets import El2nSimulationSet

        El2nSimulationSet().sample_loaders(
            DataLoader(WindowsWithStories(), batch_size=8),
            DataLoader(WindowsWithStories(seed=4), batch_size=8),
            8, seed=0, task=NextTokenTask(), model=None,
        )


def test_next_token_example_scores_are_per_example_losses():
    torch.manual_seed(0)
    model = TinyLanguageModel()
    dataset = PlainWindows(count=10)

    scores = NextTokenTask().example_scores(model, dataset, batch_size=4)

    assert scores.shape == (10,) and torch.isfinite(scores).all()
    assert (scores > 0).all()


def test_gradient_descent_trains_a_language_model_on_text():
    torch.manual_seed(0)
    model = TinyLanguageModel()
    train = DataLoader(WindowsWithStories(count=128, seed=0), batch_size=16, shuffle=True)
    val = DataLoader(WindowsWithStories(count=32, seed=5), batch_size=16)
    scheduler = ActionLearningRateScheduler(ScheduleMode.CONSTANT, alpha=0.05)

    _model, history = gradient_descent(
        model, 6, train, val, nn.CrossEntropyLoss(), scheduler,
        quiet=True, task=NextTokenTask(),
    )

    assert history["train_loss"][-1] < history["train_loss"][0]
    assert all(math.isfinite(value) for value in history["val_loss"])


@pytest.mark.parametrize("algorithm", SIMULATION_SET_ALGORITHMS, ids=lambda a: a.name)
def test_classification_keeps_every_class_when_the_size_is_smaller_than_the_class_count(algorithm):
    """With the default size of 32 the validation split asks for 8 examples; all 10 classes must stay."""
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn(200, 6, generator=generator)
    labels = torch.arange(200) % 10
    data = torch.utils.data.TensorDataset(inputs, labels)
    loader = DataLoader(data, batch_size=16)

    sim_train, sim_val = algorithm().sample_loaders(loader, loader, 32, seed=0, task=ClassificationTask())

    val_labels = {int(sim_val.dataset[i][1]) for i in range(len(sim_val.dataset))}
    assert val_labels == set(range(10))


def test_next_token_draws_a_subset_of_documents_when_there_are_more_than_requested():
    train = DataLoader(WindowsWithStories(count=60, stories=60, seed=0), batch_size=8)

    sim_train, _ = SIMULATION_SET_ALGORITHMS[0]().sample_loaders(train, train, 12, seed=1, task=NextTokenTask())

    assert len(sim_train.dataset) == 12
