"""The user API: each setting of gnn.train_generations reaches the trainer, a short run grows a model,
and a captured model lists the actions the search could choose."""

import copy
import shutil

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import growingnn as gnn
import growingnn.core.config as project_config
from growingnn.simulation.simulation_algorithms import boltzmann_search_alg, montecarlo_alg_2


def _loaders(examples=32):
    x = torch.randn(examples, 4)
    y = torch.randint(0, 2, (examples,))
    train = DataLoader(TensorDataset(x[:24], y[:24]), batch_size=8, shuffle=True)
    val = DataLoader(TensorDataset(x[24:], y[24:]), batch_size=8)
    return train, val


class _Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(4, 6)
        self.out = nn.Linear(6, 2)

    def forward(self, x):
        return self.out(torch.relu(self.hidden(x)))


class _ThreeLayers(nn.Module):
    """One hidden layer between the first and the last, so neurons can be added and deleted."""

    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 6)
        self.hidden = nn.Linear(6, 6)
        self.out = nn.Linear(6, 2)

    def forward(self, x):
        return self.out(torch.relu(self.hidden(torch.relu(self.first(x)))))


@pytest.fixture
def received(monkeypatch):
    """Replace the trainer and record what gnn.train_generations gives it."""
    calls = {}

    def fake_trainer(model, train, val, config, *, sim_train_loader, sim_val_loader, test_loader):
        calls.update(config=config, sim_train=sim_train_loader, sim_val=sim_val_loader, test=test_loader)
        return model, {}

    monkeypatch.setattr(gnn.api.trainer, "train_generations", fake_trainer)
    return calls


def test_every_setting_reaches_the_trainers_config(received, tmp_path):
    train, val = _loaders()
    stopper = gnn.AccuracyStopper(target_accuracy=0.9)
    model = _Small()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)

    gnn.train_generations(
        model, train, val, test=val, generations=3, epochs=4,
        criterion=nn.CrossEntropyLoss(label_smoothing=0.1),
        optimizer=optimizer,
        max_grad_norm=1.0,
        learning_rate=gnn.Cosine(start=0.1, end=0.001),
        search=gnn.MonteCarlo(seconds=5, scoring_epochs=2, ucb_c=1.0, rollout_depth=0,
                              score=gnn.Score(accuracy=0.0, loss=1.0, accuracy_difference_log=0.25, parameters=0.0,
                                              average_last_epochs=2)),
        simulation_set=gnn.SimulationSet("stratified_random", size=8),
        actions=gnn.Actions(shrink=False, dropout=False),
        stop=stopper,
        board=gnn.Board(tmp_path / "board", name="API test"),
        device="cpu",
    )

    config = received["config"]
    assert (config.generations, config.epochs, config.device) == (3, 4, "cpu")
    assert config.criterion.label_smoothing == 0.1
    assert config.optimizer is optimizer
    assert config.max_grad_norm == 1.0
    assert config.lr_scheduler.alpha_scheduler(0, 4) == pytest.approx(0.1)
    assert config.simulation_alg is montecarlo_alg_2
    assert (config.simulation_scheduler.simulation_time, config.simulation_scheduler.simulation_epochs) == (5, 2)
    assert config.simulation_score.weights["weight_loss"] == 1.0
    assert config.simulation_score.weights["weight_acc_difference_log"] == 0.25
    assert config.simulation_score.weights["weight_countW"] == 0.0
    assert (config.mcts_ucb1_c, config.mcts_rollout_depth) == (1.0, 0)
    assert (config.simulation_set, config.simulation_set_size) == ("stratified_random", 8)
    assert len(received["sim_train"].dataset) == 8
    assert not config.ACTIONS_ENABLE_DEL_LAYER and not config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05
    assert config.ACTIONS_ENABLE_ADD_SEQ_LAYER
    assert config.stopper is stopper
    assert config.experiment_board.experiment_name == "API test"
    assert received["test"] is val


def test_a_short_run_trains_and_scores_candidates_with_the_sent_optimizer(monkeypatch):
    stepped = []
    real_step = torch.optim.AdamW.step

    def recording_step(optimizer, *args, **kwargs):
        stepped.append(optimizer)
        return real_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", recording_step)
    monkeypatch.setattr(torch.optim, "SGD", lambda *args, **kwargs: pytest.fail("SGD was built in an AdamW run"))
    gnn.seed_all(0)
    train, val = _loaders()
    model = _Small()

    gnn.train_generations(
        model, train, val, generations=2, epochs=1, device="cpu", quiet=True, learning_rate=0.002,
        optimizer=torch.optim.AdamW(model.parameters(), weight_decay=0.05),
        search=gnn.MonteCarlo(seconds=0.5, scoring_epochs=1, rollout_depth=0,
                              score=gnn.Score(accuracy=1.0, parameters=0.0)),
        simulation_set=gnn.SimulationSet("stratified_random", size=16),
        actions=gnn.Actions(shrink=False, dropout=False),
    )

    optimizers = {id(optimizer): optimizer for optimizer in stepped}.values()
    assert len(optimizers) > 2  # one for each generation and one for every scored candidate
    assert {optimizer.defaults["weight_decay"] for optimizer in optimizers} == {0.05}
    assert {optimizer.param_groups[0]["lr"] for optimizer in optimizers} == {0.002}


def test_boltzmann_search_is_the_default_and_every_run_gets_its_own_search(received):
    train, val = _loaders()
    searches = []
    for _ in range(2):
        gnn.train_generations(_Small(), train, val, generations=1, epochs=1, device="cpu")
        searches.append(received["config"].simulation_alg)

    first, second = searches
    assert isinstance(first, boltzmann_search_alg.BoltzmannSearchAlgorithm)
    assert (first.max_rollouts, first.rollouts_per_action) == (project_config.BS_MAX_ROLLOUTS,
                                                              project_config.BS_ROLLOUTS_PER_ACTION)
    assert (first.temperature, first.visit_patience, first.visit_decay) == (
        project_config.BS_TEMPERATURE, project_config.BS_VISIT_PATIENCE, project_config.BS_VISIT_DECAY)
    assert (first.scoring_epochs[0], first.scoring_epochs[-1]) == project_config.BS_SCORING_EPOCHS == (3, 17)
    assert first.previous_search_scores is not second.previous_search_scores  # no memory of another run


def test_boltzmann_search_settings_reach_the_trainers_config(received):
    train, val = _loaders()

    gnn.train_generations(
        _Small(), train, val, generations=1, epochs=1, device="cpu",
        search=gnn.BoltzmannSearch(max_rollouts=40, rollouts_per_action=1.5, visit_patience=2, visit_decay=0.7,
                                   scoring_epochs=(2, 5), score=gnn.Score(accuracy=1.0, parameters=0.0),
                                   temperature=0.01, explore_weight=20.0, prescore_weight=0.02))

    config = received["config"]
    search = config.simulation_alg
    assert list(search.scoring_epochs) == [2, 3, 4, 5]
    assert (search.max_rollouts, search.rollouts_per_action) == (40, 1.5)
    assert (search.visit_patience, search.visit_decay) == (2, 0.7)
    assert (search.temperature, search.explore_weight, search.prescore_weight) == (0.01, 20.0, 0.02)
    assert config.simulation_scheduler.simulation_epochs == 5
    assert config.simulation_score.weights["weight_countW"] == 0.0


def test_defaults_keep_the_librarys_settings(received):
    train, val = _loaders()

    gnn.train_generations(_Small(), train, val, generations=1, epochs=1, device="cpu")

    config = received["config"]
    assert (config.mcts_ucb1_c, config.mcts_rollout_depth) == (project_config.MCTS_UCB1_C,
                                                               project_config.MCTS_ROLLOUT_DEPTH)
    assert config.simulation_set_size == project_config.SIMULATION_SET_SIZE
    assert config.experiment_board is None
    assert isinstance(config.criterion, nn.CrossEntropyLoss)
    assert config.ACTIONS_ENABLE_DEL_LAYER and config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01


def test_simulation_set_fraction_counts_the_source_examples(received):
    train, val = _loaders()
    clean_train, _ = _loaders(examples=64)  # 24 training examples

    gnn.train_generations(_Small(), train, val, generations=1, epochs=1, device="cpu",
                          simulation_set=gnn.SimulationSet("stratified_random", fraction=0.5, source=clean_train))

    assert received["config"].simulation_set_size == 12


def test_a_constant_learning_rate_stays_the_same_every_epoch(received):
    train, val = _loaders()

    gnn.train_generations(_Small(), train, val, generations=2, epochs=2, learning_rate=0.05, device="cpu")

    scheduler = received["config"].lr_scheduler
    assert [scheduler.alpha_scheduler(epoch, 2) for epoch in range(2)] == pytest.approx([0.05, 0.05])


def test_a_short_run_grows_the_model():
    gnn.seed_all(0)
    train, val = _loaders()
    model = _Small()
    before = sum(p.numel() for p in model.parameters())

    grown, history = gnn.train_generations(
        model, train, val, test=val, generations=2, epochs=1, device="cpu", quiet=True,
        learning_rate=0.05,
        search=gnn.MonteCarlo(seconds=0.5, scoring_epochs=1, rollout_depth=0,
                              score=gnn.Score(accuracy=1.0, parameters=0.0)),
        simulation_set=gnn.SimulationSet("stratified_random", size=16),
        actions=gnn.Actions(shrink=False, dropout=False),
    )

    assert len(history["generation"]) == 2
    assert history["param_count"][-1] > before
    assert len(history["test_acc"]) == len(history["val_acc"])
    assert grown(torch.randn(3, 4)).shape == (3, 2)


def test_candidate_actions_of_a_captured_model_follow_the_action_settings():
    captured = gnn.capture_model(_ThreeLayers(), (1, 4))

    every_action = gnn.list_candidate_actions(captured)
    growth_only = gnn.list_candidate_actions(captured, gnn.Actions(shrink=False, dropout=False))

    kinds = {type(action).__name__ for action in every_action}
    assert {"AddNeurons", "DelNeurons", "AddSeqDropoutLayer"} <= kinds
    assert {type(action).__name__ for action in growth_only}.isdisjoint({"DelNeurons", "DelLayer", "AddSeqDropoutLayer"})
    assert 0 < len(growth_only) < len(every_action)


@pytest.mark.parametrize("setting, flag", [
    ("attention", "ACTIONS_ENABLE_ADD_RES_ATTENTION"),
    ("feed_forward", "ACTIONS_ENABLE_ADD_RES_FEED_FORWARD"),
])
def test_each_new_growth_action_is_off_by_default_and_has_its_own_switch(setting, flag):
    default, switched_on = (project_config.RunningConfig(generations=1, epochs=1) for _ in range(2))

    gnn.Actions().apply(default)
    gnn.Actions(**{setting: True}).apply(switched_on)

    assert getattr(default, flag) is False
    changed = {name for name, value in vars(default).items()
               if name.startswith("ACTIONS_ENABLE") and value != getattr(switched_on, name)}
    assert changed == {flag}


def test_new_growth_actions_are_candidates_only_when_asked_for():
    captured = gnn.capture_model(nn.Sequential(nn.Embedding(20, 8), nn.Linear(8, 8), nn.Linear(8, 20)), (1, 12),
                                 torch.long)
    new_kinds = {"AddResAttentionLayer", "AddResFeedForwardLayer"}

    by_default = {type(action).__name__ for action in gnn.list_candidate_actions(captured)}
    asked_for = {type(action).__name__
                 for action in gnn.list_candidate_actions(captured, gnn.Actions(attention=True, feed_forward=True))}

    assert by_default.isdisjoint(new_kinds)
    assert new_kinds <= asked_for


def test_a_candidate_action_changes_a_copy_and_keeps_the_output_shape():
    captured = gnn.capture_model(_ThreeLayers(), (1, 4))
    add_neurons = next(a for a in gnn.list_candidate_actions(captured) if type(a).__name__ == "AddNeurons")
    copy_of_captured = copy.deepcopy(captured)

    add_neurons.execute(copy_of_captured)

    parameters = lambda model: sum(p.numel() for p in model.gm.parameters())  # noqa: E731
    assert parameters(copy_of_captured) > parameters(captured)
    assert copy_of_captured.gm(torch.randn(3, 4)).shape == (3, 2)


@pytest.mark.skipif(shutil.which("dot") is None, reason="needs Graphviz's dot program")
@pytest.mark.parametrize("suffix, first_bytes", [(".pdf", b"%PDF"), (".png", b"\x89PNG")])
def test_draw_architecture_draws_a_captured_model_also_when_the_board_draws_nothing(tmp_path, monkeypatch, suffix, first_bytes):
    monkeypatch.setattr(project_config, "DRAW_ARCHITECTURE_PDFS", False)
    captured = gnn.capture_model(_ThreeLayers(), (1, 4))

    path = gnn.draw_architecture(captured, tmp_path / f"network{suffix}", colors={captured.gm.graph.find_nodes(op="call_module")[0].name: "orange"})

    assert path == tmp_path / f"network{suffix}"
    assert path.read_bytes().startswith(first_bytes)


@pytest.mark.skipif(shutil.which("dot") is None, reason="needs Graphviz's dot program")
def test_draw_architecture_reads_a_plain_module(tmp_path):
    path = gnn.draw_architecture(_ThreeLayers(), tmp_path / "network.svg")

    assert b"<svg" in path.read_bytes()


def test_the_score_passes_every_part_to_the_search_under_its_own_weight():
    score = gnn.Score(accuracy=0.0, accuracy_log=0.1, accuracy_gain_log=0.2, loss_log=0.3, loss_gain_log=0.4,
                      parameters=0.05).simulation_score()

    assert score.weights == {"weight_acc": 0.0, "weight_loss": 0.0, "weight_acc_difference_log": 0.0,
                             "weight_acc_log": 0.1, "weight_acc_gain_log": 0.2, "weight_loss_log": 0.3,
                             "weight_loss_gain_log": 0.4, "weight_time": 0.0, "weight_countW": 0.05}


def test_the_new_parts_of_the_score_are_off_by_default():
    score = gnn.Score()

    assert (score.accuracy_log, score.accuracy_gain_log, score.loss_log, score.loss_gain_log) == (0.0, 0.0, 0.0, 0.0)
