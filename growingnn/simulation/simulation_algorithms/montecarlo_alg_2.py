"""Monte Carlo tree search over architecture mutations."""

from __future__ import annotations

import copy
import math
import random
import time
from typing import Any

import torch

from growingnn.actions.registry import generate_all_actions
import growingnn.core.config as project_config
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel
from growingnn.core.logger import logger
from growingnn.simulation.sim_action_filters import SimActionFilter
from growingnn.utils.quaziIdentity import clear_reshepers_cache


# Keeps the finalists' training seeds apart from those of the search measurements.
FINALIST_SEED_OFFSET = 1_000_000


def _protected_divide(a: float, b: float) -> float:
    if b == 0:
        return float("inf")
    return a / b


def _group_by_type(actions: list) -> list[list]:
    groups: dict[type, list] = {}
    for action in actions:
        groups.setdefault(type(action), []).append(action)
    return list(groups.values())


def _type_interleaved(actions: list) -> list:
    """Random order that cycles through action types, so no single type fills the front."""
    groups = _group_by_type(actions)
    for group in groups:
        random.shuffle(group)
    random.shuffle(groups)
    longest = max((len(group) for group in groups), default=0)
    return [group[i] for i in range(longest) for group in groups if i < len(group)]


def _random_follow_up(actions: list):
    """Pick an action type uniformly, then an action of that type."""
    return random.choice(random.choice(_group_by_type(actions)))


class TreeNode:
    def __init__(
        self,
        parent: TreeNode | None,
        action,
        traced: TracedModel,
        running_config: RunningConfig,
    ):
        self.parent = parent
        self.action = action
        self.traced = traced
        self.running_config = running_config
        self.child_nodes: list[TreeNode] = []
        self.value = 0.0
        self.visit_counter = 0
        self._cleaned = False
        self.rollout_metrics: dict[str, Any] | None = None
        self._own_scores: list[float] = []  # one per measurement, each with a new training seed
        # This node's model after its first scoring training; children continue from it, as the
        # real run trains after each action before the next one.
        self.trained: TracedModel | None = None
        # Measurement i of every node in one search uses training seed search_seed + i, so score
        # differences come from the architectures rather than from the random training draw.
        self.search_seed: int | None = parent.search_seed if parent is not None else None
        # Actions whose child has not been built yet; None until the node is expanded.
        self._unbuilt_actions: list | None = None

    def _score(self, traced: TracedModel, measurement: int) -> tuple[float, TracedModel]:
        """Score a copy of *traced*; return the score and that copy after its scoring training."""
        cfg = self.running_config
        if self.search_seed is None:
            score, trained = cfg.simulation_score.score_and_train(traced.gm, cfg)
        else:
            with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
                torch.manual_seed(self.search_seed + measurement)
                score, trained = cfg.simulation_score.score_and_train(traced.gm, cfg)
        return score, TracedModel(trained, traced.input_shape)

    def needs_measurement(self) -> bool:
        """True until the node's own score has been measured MCTS_MEASUREMENTS_BEFORE_EXPAND times."""
        return len(self._own_scores) < project_config.MCTS_MEASUREMENTS_BEFORE_EXPAND

    def _model_for_next_actions(self) -> TracedModel:
        """The trained model when this node has been scored; the root uses the main run's model."""
        return self.trained if self.trained is not None else self.traced

    def expand(self, actions: list | None = None) -> None:
        """List this node's possible actions (or *actions*); children are built when first visited."""
        if actions is None:
            actions = generate_all_actions(self._model_for_next_actions(), self.running_config)
        self._unbuilt_actions = _type_interleaved(actions)

    def select_child(self) -> TreeNode | None:
        """Build and return the next unvisited child; once every child is built, choose by UCB."""
        if self._unbuilt_actions:
            action = self._unbuilt_actions.pop(0)
            traced_copy = copy.deepcopy(self._model_for_next_actions())
            action.execute(traced_copy)
            child = TreeNode(self, action, traced_copy, self.running_config)
            self.child_nodes.append(child)
            return child
        return self.get_best_child()

    def rollout(self) -> float:
        """Measure this node's model once more, then up to MCTS_ROLLOUT_DEPTH random follow-up actions.

        Each follow-up is applied to the model trained in the previous step. Returns the average of
        the scores weighted 1, decay, decay**2, ...
        """
        cfg = self.running_config
        measurement = len(self._own_scores)
        own_score, current = self._score(self.traced, measurement)
        self._own_scores.append(own_score)
        if self.trained is None:
            self.trained = current
        depth = project_config.MCTS_ROLLOUT_DEPTH
        weight = 1.0
        weighted_score = own_score
        total_weight = weight
        while depth > 0:
            actions = generate_all_actions(current, cfg)
            if not actions:
                break
            follow_up = copy.deepcopy(current)
            _random_follow_up(actions).execute(follow_up)
            step_score, current = self._score(follow_up, measurement)
            weight *= project_config.MCTS_ROLLOUT_WEIGHT_DECAY
            weighted_score += weight * step_score
            total_weight += weight
            depth -= 1
        composite = weighted_score / total_weight
        if cfg.experiment_board is not None:
            self.rollout_metrics = dict(cfg.experiment_board.simulation_metrics)
            self.rollout_metrics["composite_score"] = composite
        return composite

    def get_best_child(self) -> TreeNode | None:
        if not self.child_nodes:
            return None

        def ucb1(node: TreeNode) -> float:
            if node.visit_counter == 0:
                return float("inf")
            if project_config.MCTS_UCB1_USE_SQRT:
                n = node.visit_counter
                explore = math.sqrt(math.log(max(self.visit_counter, 1)) / n)
                return node.value / n + project_config.MCTS_UCB1_C * explore
            return node.value / node.visit_counter + project_config.MCTS_UCB1_C * _protected_divide(
                math.log(max(self.visit_counter, 1)),
                node.visit_counter,
            )

        return max(self.child_nodes, key=ucb1)

    def get_final_child(self) -> TreeNode | None:
        """Choose the evaluated child with the highest mean search value."""
        evaluated = (child for child in self.child_nodes if child.visit_counter > 0)
        return max(evaluated, key=lambda child: child.value / child.visit_counter, default=None)

    def is_leaf(self) -> bool:
        return self._unbuilt_actions is None and not self.child_nodes

    def kill(self) -> None:
        if self._cleaned:
            return
        for child in self.child_nodes:
            child.kill()
        self.child_nodes.clear()
        self._unbuilt_actions = None
        self.trained = None
        self.traced = None
        self.parent = None
        self._cleaned = True


def _simulate(node: TreeNode, depth: int = 0, rollouts: int = 0) -> tuple[float, int, int]:
    if node.is_leaf():
        if node.needs_measurement():
            value = node.rollout()
            node.value += value
            node.visit_counter += 1
            return value, depth, rollouts + 1
        node.expand()
    child = node.select_child()
    if child is None:
        return node.value / node.visit_counter, depth, rollouts
    value, depth, rollouts = _simulate(child, depth + 1, rollouts)
    node.value += value
    node.visit_counter += 1
    return value, depth, rollouts


def _finalist_scores(root: TreeNode, running_config: RunningConfig) -> dict[TreeNode, list[float]]:
    """Measure the best root children again, on the whole validation set, with the same new seeds for each."""
    evaluated = [child for child in root.child_nodes if child.visit_counter > 0]
    finalists = sorted(evaluated, key=lambda child: child.value / child.visit_counter,
                       reverse=True)[:project_config.MCTS_FINALISTS]
    if len(finalists) < 2 or project_config.MCTS_FINALIST_MEASUREMENTS < 1:
        return {}
    search_val_loader = getattr(running_config, "sim_val_loader", None)
    whole_val_loader = getattr(running_config, "finalist_val_loader", None)
    if whole_val_loader is not None:
        running_config.sim_val_loader = whole_val_loader
    try:
        return {child: [child._score(child.traced, FINALIST_SEED_OFFSET + i)[0]
                        for i in range(project_config.MCTS_FINALIST_MEASUREMENTS)]
                for child in finalists}
    finally:
        if whole_val_loader is not None:
            running_config.sim_val_loader = search_val_loader


def get_action(
    traced: TracedModel,
    running_config: RunningConfig,
    action_filter: SimActionFilter | None = None,
) -> tuple[object | None, int, int]:
    """Search from *traced* and return (chosen action, max depth, rollouts).

    With *action_filter*, the search uses only the root actions the filter keeps and then passes
    each measured root action's mean value to `action_filter.observe` for the next search.
    """
    actions = generate_all_actions(traced, running_config)
    if action_filter is not None:
        actions = action_filter.filter(actions, running_config)
    if not actions:
        logger.warning("No actions generated for model")
        return None, 0, 0

    board = running_config.experiment_board
    params_before = traced.param_count() if board is not None else None

    root = TreeNode(None, None, traced, running_config)
    root.search_seed = random.randrange(2**32)
    min_runs = project_config.SIMULATION_MIN_ALGORITHM_ITERATION_RUNS
    deadline = time.time() + running_config.simulation_scheduler.simulation_time
    t0 = time.time()
    max_depth = 0
    rollouts = 0
    simulate_calls = 0
    root.expand(actions)
    while (
        time.time() < deadline
        or rollouts < len(actions)
        or simulate_calls < min_runs
    ):
        prev_rollouts = rollouts
        _, max_depth, rollouts = _simulate(root, 0, rollouts)
        simulate_calls += 1
        if time.time() >= deadline:
            if rollouts >= len(actions) and simulate_calls >= min_runs:
                break
            elif rollouts <= prev_rollouts:
                logger.error("MCTS no new rollouts after deadline (rollouts=%s, actions=%s)",rollouts,len(actions),)

    best_child = root.get_final_child()
    finalist_scores = _finalist_scores(root, running_config)
    if finalist_scores:
        best_child = max(finalist_scores, key=lambda child: sum(finalist_scores[child]))
    best_action = best_child.action if best_child is not None else None
    if action_filter is not None:
        action_filter.observe(
            [(child.action, child.value / child.visit_counter)
             for child in root.child_nodes if child.visit_counter > 0],
            running_config,
        )
    if best_action is None:
        logger.warning("No best action found for MCTS simulation")
    candidates = None
    search_tree = None
    generation = getattr(board, "_current_generation", 0) if board is not None else 0
    if board is not None:
        candidates = board.mcts_candidates_from_root(root, running_config)
        for row in candidates:
            row["chosen"] = best_action is not None and row.get("action") == str(best_action)
            row["selectionScore"] = row.get("score")
            for child, scores in finalist_scores.items():
                if row.get("action") == str(child.action):
                    row["finalistScores"] = scores
        search_tree = board.mcts_search_tree_from_root(
            root, running_config, chosen_node=best_child, max_depth=max_depth
        )
    root.kill()
    clear_reshepers_cache()

    if board is not None and params_before is not None:
        board.on_simulation_finished(
            generation,
            action=best_action,
            max_depth=max_depth,
            rollouts=rollouts,
            duration_sec=time.time() - t0,
            param_count_before=params_before,
            candidates=candidates,
            search_tree=search_tree,
            action_filter=action_filter.describe() if action_filter is not None else None,
        )

    return best_action, max_depth, rollouts
