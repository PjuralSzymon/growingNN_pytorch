"""Experiment 026 runs the library's search on generated trees; these tests check that the trees are what they
claim to be, that only listing and training are replaced, and what the compared child rules do."""

import random
from types import SimpleNamespace

import numpy as np
import pytest

import experiments.exp026_tree_search_on_generated_trees as experiment
from growingnn.simulation.simulation_algorithms import boltzmann_tree_search_alg as library


def test_a_tree_does_not_depend_on_the_order_in_which_it_is_read():
    first, second = experiment.LikeCifar(7), experiment.LikeCifar(7)
    first.qualities_and_scores_below((3,))
    _quality, deep_first = first.qualities_and_scores_below((5, 2))
    _quality, deep_second = second.qualities_and_scores_below((5, 2))

    assert np.array_equal(deep_first, deep_second)
    assert first.right_root_action == second.right_root_action


def test_in_three_close_actions_only_the_children_tell_which_one_is_right():
    for seed in range(20):
        tree = experiment.ThreeCloseActions(seed)
        quality, _scores = tree.qualities_and_scores_below(())
        close = np.flatnonzero(quality > 0.5)

        assert sorted(quality[close].round(2)) == [0.59, 0.60, 0.61]
        assert tree.right_root_action in close
        assert quality[quality < 0.5].max() <= 0.3
        mean_of_children = {action: tree.qualities_and_scores_below((int(action),))[0].mean() - quality[action]
                            for action in close}
        assert max(mean_of_children, key=mean_of_children.get) == tree.right_root_action


class _Action(int):
    """An action that writes its number into the model it is applied to."""

    def execute(self, model):
        model.gm.append(int(self))


class _Model:
    def __init__(self):
        self.gm = []

    def param_count(self):
        return 1

    def layers(self):
        return ()


def test_the_bench_makes_the_same_choices_as_the_library_search(monkeypatch):
    """The library's own search, with a model and a score read from the same tree, chooses the same action."""
    tree = experiment.LikeCifar(3)
    setup = experiment.SearchSetup("library", settings={**experiment.PROPOSED, "explore_weight": 3.0})
    bench = setup.search(tree, (40,))
    bench.run(3)

    scores_of_tree = SimpleNamespace(
        weights={}, score=lambda path, config: tree.qualities_and_scores_below(tuple(path[:-1]))[1][path[-1]])
    monkeypatch.setattr(library, "generate_all_actions",
                        lambda model, config: [_Action(i) for i in range(tree.number_of_root_actions)])
    search = library.BoltzmannTreeSearchAlgorithm(
        max_rollouts=40, rollouts_per_root_action=100, prescore_action_type=0, prescore_layer=0, prescore_random=0,
        prescore_parameters=0, **setup.settings)
    random.seed(3)
    chosen, _depth, rollouts = search.get_action(
        _Model(), SimpleNamespace(simulation_score=scores_of_tree, experiment_board=None, simulation_action_filter=None))

    assert rollouts == 40
    assert int(chosen) == bench.chosen_after[40]


def test_an_ordinary_action_with_excellent_children_is_the_right_one():
    for seed in range(20):
        tree = experiment.ActionWithExcellentChildren(seed)
        quality, _scores = tree.qualities_and_scores_below(())
        right = tree.right_root_action
        differences = tree.qualities_and_scores_below((right,))[0] - quality[right]

        assert (quality > quality[right]).sum() >= 3  # not the best one by itself
        assert differences.max() > 0.07  # some children are excellent
        assert np.median(differences) < 0.02  # most are ordinary


def _score_after(rule, children, **settings):
    setup = experiment.SearchSetup("", rule, {**experiment.PROPOSED, **settings})
    return experiment.score_after_every_child(setup, 0.6, children)[-1]


def test_one_terrible_child_ruins_an_action_only_with_the_old_rule():
    children = (0.59, 0.60, 0.58, 0.59, 0.30)

    assert _score_after(experiment.NewestChildPulls, children, child_score_weight=0.5) < 0.46
    assert _score_after(experiment.SearchOnGeneratedTree, children) > 0.59


def test_an_excellent_child_counts_fully_unless_good_children_are_limited_too():
    children = (0.59, 0.60, 0.58, 0.59, 0.90)

    assert _score_after(experiment.SearchOnGeneratedTree, children) > 0.62
    assert _score_after(experiment.GoodChildrenLimitedToo, children) < 0.61


def _action_child_and_grandchild(rule):
    search = experiment.SearchSetup("", rule, {"child_score_weight": 0.5}).search(None, (1,))
    action = library.Candidate(search.root, "action")
    child = library.Candidate(action, "child")
    grandchild = library.Candidate(child, "grandchild")
    for candidate, score in ((action, 0.6), (child, 0.4), (grandchild, 0.8)):
        search.add_scored_candidate(candidate, score)
    search._update_scores_above([action, child])
    return action, child


def test_the_old_rule_lets_a_new_score_change_every_candidate_above_it_directly():
    action, child = _action_child_and_grandchild(experiment.NewestChildPulls)

    assert child.score == pytest.approx(0.6)  # halfway from 0.4 to 0.8
    assert action.score == pytest.approx(0.65)  # a quarter of the way from 0.6 to 0.8


def test_parent_by_parent_hands_the_changed_score_of_the_child_on():
    action, child = _action_child_and_grandchild(experiment.ParentByParent)

    assert child.score == pytest.approx(0.6)
    assert action.score == pytest.approx(0.6)  # halfway from 0.6 to the child's new 0.6


def test_finished_parts_are_written_at_once_and_not_run_again(tmp_path):
    folder = experiment.ExperimentFolder(tmp_path, 2)
    folder.run("first", dict, [("value", 1)])

    assert experiment.json.loads((tmp_path / "first.json").read_text()) == {"value": 1}
    progress = experiment.json.loads((tmp_path / "progress.json").read_text())
    assert (progress["status"], progress["done"], progress["total"]) == ("running", 1, 2)

    folder = experiment.ExperimentFolder(tmp_path, 1)
    folder.run("first", dict, [("value", 2)])
    assert experiment.json.loads((tmp_path / "first.json").read_text()) == {"value": 1}
    assert experiment.json.loads((tmp_path / "progress.json").read_text())["status"] == "complete"
