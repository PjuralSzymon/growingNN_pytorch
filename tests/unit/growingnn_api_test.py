"""The user API: each setting of gnn.train_generations reaches the trainer, a short run grows a model,
and a captured model lists the actions the search could choose."""

import copy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import growingnn as gnn
import growingnn.core.config as project_config
from growingnn.simulation.simulation_algorithms import boltzmann_tree_search_alg, montecarlo_alg_2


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
    action_filter = gnn.PlaceBanWithinTypeFilter(ban_fraction=0.4)
    model = _Small()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)

    gnn.train_generations(
        model, train, val, test=val, generations=3, epochs=4,
        criterion=nn.CrossEntropyLoss(label_smoothing=0.1),
        optimizer=optimizer,
        max_grad_norm=1.0,
        learning_rate=gnn.Cosine(start=0.1, end=0.001),
        search=gnn.MonteCarlo(seconds=5, scoring_epochs=2, ucb_c=1.0, rollout_depth=0,
                              score=gnn.Score(accuracy=0.0, loss=1.0, parameters=0.0, average_last_epochs=2),
                              action_filter=action_filter),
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
    assert config.simulation_score.weights["weight_countW"] == 0.0
    assert (config.mcts_ucb1_c, config.mcts_rollout_depth) == (1.0, 0)
    # each run gets a fresh copy of the filter, so a reused MonteCarlo setting starts with no bans
    assert isinstance(config.simulation_action_filter, gnn.PlaceBanWithinTypeFilter)
    assert config.simulation_action_filter is not action_filter
    assert config.simulation_action_filter.ban_fraction == 0.4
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


def test_defaults_keep_the_librarys_settings(received):
    train, val = _loaders()

    gnn.train_generations(_Small(), train, val, generations=1, epochs=1, device="cpu")

    config = received["config"]
    assert (config.mcts_ucb1_c, config.mcts_rollout_depth) == (project_config.MCTS_UCB1_C,
                                                               project_config.MCTS_ROLLOUT_DEPTH)
    assert config.simulation_set_size == project_config.SIMULATION_SET_SIZE
    assert config.experiment_board is None
    assert config.simulation_action_filter is None  # every search sees every action
    assert isinstance(config.criterion, nn.CrossEntropyLoss)
    assert config.ACTIONS_ENABLE_DEL_LAYER and config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01


def test_boltzmann_tree_search_settings_reach_the_trainers_config(received):
    train, val = _loaders()

    gnn.train_generations(
        _Small(), train, val, generations=1, epochs=1, device="cpu",
        search=gnn.BoltzmannTreeSearch(
            max_rollouts=40, rollouts_per_action=1.5, scoring_epochs=3, temperature=0.034,
            score=gnn.Score(accuracy=1.0, parameters=0.0),
            prescore=gnn.Prescore(action_type=0.02, layer=0.03, random=0.0, parameters=0.04),
            explore_weight=2.0, visit_patience=4, visit_decay=0.25, level_influence=0.0, child_score_weight=0.3,
            child_score_rule="best"),
    )

    config = received["config"]
    search = config.simulation_alg
    assert isinstance(search, boltzmann_tree_search_alg.BoltzmannTreeSearchAlgorithm)
    assert (search.max_rollouts, search.rollouts_per_root_action, search.temperature) == (40, 1.5, 0.034)
    assert (search.explore_weight, search.visit_patience, search.visit_decay) == (2.0, 4, 0.25)
    assert (search.level_influence, search.child_score_weight, search.child_score_rule) == (0.0, 0.3, "best")
    assert (search.prescore_action_type, search.prescore_layer, search.prescore_random,
            search.prescore_parameters) == (0.02, 0.03, 0.0, 0.04)
    assert config.simulation_scheduler.simulation_epochs == 3
    assert config.simulation_score.weights["weight_countW"] == 0.0
    assert config.simulation_action_filter is None  # this search chooses itself which actions it scores


def test_boltzmann_tree_search_defaults_come_from_the_library_and_every_run_gets_its_own_search(received):
    train, val = _loaders()
    setting = gnn.BoltzmannTreeSearch()

    gnn.train_generations(_Small(), train, val, generations=1, epochs=1, device="cpu", search=setting)
    first = received["config"].simulation_alg
    gnn.train_generations(_Small(), train, val, generations=1, epochs=1, device="cpu", search=setting)
    second = received["config"].simulation_alg

    assert (first.max_rollouts, first.temperature, first.visit_patience) == (
        project_config.BTS_MAX_ROLLOUTS, project_config.BTS_TEMPERATURE, project_config.BTS_VISIT_PATIENCE)
    assert first.prescore_layer == project_config.BTS_PRESCORE_LAYER
    assert first.child_score_rule == project_config.BTS_CHILD_SCORE_RULE
    # a reused setting starts every run with an empty memory of the previous search
    assert first is not second
    assert first.previous_search_scores is not second.previous_search_scores


def test_a_setting_of_the_boltzmann_tree_search_that_is_not_allowed_is_refused_with_a_reason():
    train, val = _loaders()

    with pytest.raises(ValueError, match="temperature"):
        gnn.train_generations(_Small(), train, val, generations=1, epochs=1, device="cpu",
                              search=gnn.BoltzmannTreeSearch(temperature=0.0))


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


def test_a_candidate_action_changes_a_copy_and_keeps_the_output_shape():
    captured = gnn.capture_model(_ThreeLayers(), (1, 4))
    add_neurons = next(a for a in gnn.list_candidate_actions(captured) if type(a).__name__ == "AddNeurons")
    copy_of_captured = copy.deepcopy(captured)

    add_neurons.execute(copy_of_captured)

    parameters = lambda model: sum(p.numel() for p in model.gm.parameters())  # noqa: E731
    assert parameters(copy_of_captured) > parameters(captured)
    assert copy_of_captured.gm(torch.randn(3, 4)).shape == (3, 2)


def _small_search():
    return gnn.BoltzmannTreeSearch(max_rollouts=3, scoring_epochs=1, score=gnn.Score(accuracy=1.0, parameters=0.0))


def test_choose_action_runs_one_search_and_leaves_the_model_as_it_is():
    train, val = _loaders()
    model = _ThreeLayers()
    weights_before = copy.deepcopy(model.state_dict())
    kinds_the_model_allows = {type(action).__name__ for action in gnn.list_candidate_actions(gnn.capture_model(model, (1, 4)))}

    gnn.seed_all(0)
    action = gnn.choose_action(model, train, val, search=_small_search(), device="cpu",
                               optimizer=torch.optim.SGD(model.parameters(), lr=0.01), learning_rate=0.01)

    assert type(action).__name__ in kinds_the_model_allows
    assert all(torch.equal(weights_before[name], weight) for name, weight in model.state_dict().items())
    captured = gnn.capture_model(model, (1, 4))
    action.execute(captured)
    assert captured.gm(torch.randn(3, 4)).shape == (3, 2)


def test_choose_action_gives_the_same_action_after_the_same_seed():
    train, val = _loaders()
    chosen = []
    for _ in range(2):
        gnn.seed_all(3)
        model = _ThreeLayers()
        chosen.append(str(gnn.choose_action(model, train, val, search=_small_search(), device="cpu", learning_rate=0.01)))

    assert chosen[0] == chosen[1]


def test_choose_action_refuses_a_cosine_without_its_length():
    train, val = _loaders()

    with pytest.raises(ValueError, match="epochs"):
        gnn.choose_action(_Small(), train, val, search=_small_search(), device="cpu",
                          learning_rate=gnn.Cosine(start=0.1))
