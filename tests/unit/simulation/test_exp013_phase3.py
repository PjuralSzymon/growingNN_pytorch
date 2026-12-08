import copy
from types import SimpleNamespace

from experiments.train_cifar10_exp013_action_replay import Phase3Board
from growingnn.core.config import RunningConfig
from growingnn.simulation.simulation_algorithms import montecarlo_alg_2 as search


class FakeScore:
    """Stands in for SimulationScore; the 'trained' model is an unchanged copy."""

    def __init__(self, score):
        self.score = score

    def score_and_train(self, gm, cfg):
        return self.score(gm, cfg), copy.deepcopy(gm)


class Model:
    def __init__(self):
        self.gm = []
        self.input_shape = (1,)
        self.input_dtype = None
        self.network_output_shapes = None

    def param_count(self):
        return 1


class Action:
    def __init__(self, name):
        self.name = name

    def execute(self, model):
        model.gm.append(self.name)

    def __str__(self):
        return self.name


def test_search_reports_candidates_to_enabled_collector(monkeypatch):
    board = Phase3Board()
    config = RunningConfig(generations=1, epochs=1, enable_experiment_board=True,
                           experiment_board=board)
    config.simulation_scheduler = SimpleNamespace(simulation_time=0)
    config.simulation_score = FakeScore(lambda model, cfg: 0.8 if model == ['b'] else 0.2)
    actions = [Action('a'), Action('b')]
    monkeypatch.setattr(search, 'generate_all_actions', lambda model, cfg: actions)
    monkeypatch.setattr(search, 'clear_reshepers_cache', lambda: None)
    monkeypatch.setattr(search.project_config, 'MCTS_ROLLOUT_DEPTH', 0)
    monkeypatch.setattr(search.project_config, 'SIMULATION_MIN_ALGORITHM_ITERATION_RUNS', 1)

    selected, _, _ = search.get_action(Model(), config)

    assert str(selected) == 'b'
    assert board.result is not None
    assert {row['action'] for row in board.result['candidates']} == {'a', 'b'}
    assert next(row for row in board.result['candidates'] if row['action'] == 'b')['chosen']


def test_heldout_validation_excludes_search_examples():
    import torch

    from experiments.train_cifar10_exp013_action_replay import heldout_validation_loader

    dataset = torch.utils.data.TensorDataset(torch.arange(10), torch.arange(10))
    val = torch.utils.data.DataLoader(dataset, batch_size=2)
    sim = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, [1, 3, 5]), batch_size=2)
    heldout = heldout_validation_loader(val, sim)
    assert set(heldout.dataset.indices) == {0, 2, 4, 6, 7, 8, 9}
