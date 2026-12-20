# BTS: detailed design

How to implement the search described in [BTS_Analysis.md](BTS_Analysis.md). The analysis says what the
search does and why (decisions 1 to 15). This document says where the code goes, how it is split, and in
which order to write it.

BTS is used only when the user asks for it. The default search is the Boltzmann search since 19 December 2026: it
chooses in the same way, but measures good actions again and tries no children
(`growingnn/simulation/simulation_algorithms/boltzmann_search_alg.py`, [[Boltzmann Search]] in the vault).


# 1. Files

| File | Change |
| --- | --- |
| `growingnn/simulation/simulation_algorithms/boltzmann_tree_search_alg.py` | New. The whole search: tree, choice, scoring, memory. |
| `growingnn/core/config.py` | New default values `BTS_*`. The class `RunningConfig` does not change. |
| `growingnn/api.py` | New settings classes `BoltzmannTreeSearch` and `Prescore`. `train_generations` accepts either search. |
| `growingnn/__init__.py` | Exports `BoltzmannTreeSearch` and `Prescore`. |
| `growingnn/board/experiment_board.py` | The name of the search, and the candidates and tree of a BTS search. |
| `tests/unit/simulation/test_boltzmann_tree_search_alg.py` | New. Unit tests of the search. |
| `tests/unit/growingnn_api_test.py` | Tests of the new settings classes. |
| `tests/integration/test_simulation_algorithms.py` | One case that runs BTS on a tiny network. |

Not changed: `growingnn/training/trainer.py`, `montecarlo_alg_2.py`, the action filters.


# 2. What the user writes

```python
model, history = gnn.train_generations(
    model, train_loader, val_loader, generations=20, epochs=20,
    search=gnn.BoltzmannTreeSearch(max_rollouts=100, scoring_epochs=5, temperature=0.034,
                                   score=gnn.Score(accuracy=1.0, parameters=0.0)),
)
```

`search=` is the argument that already takes `gnn.MonteCarlo(...)`. It now takes either class, so there
is still one way to choose the search.

## `gnn.BoltzmannTreeSearch`

A frozen dataclass next to `MonteCarlo` in `growingnn/api.py`. `None` keeps the library default from
`growingnn/core/config.py`.

| Field | Default | Meaning for the user |
| --- | --- | --- |
| `max_rollouts` | `None` (100) | The most candidates one search trains and scores. One rollout is one candidate. |
| `rollouts_per_action` | `None` (1.0) | For a short list of actions: rollouts as a multiple of the number of actions, up to `max_rollouts`. |
| `scoring_epochs` | 20 | How long each candidate trains on the simulation set. Same field as in `MonteCarlo`. |
| `score` | `Score()` | How a trained candidate is scored. Same field as in `MonteCarlo`. |
| `temperature` | `None` | How strongly a better candidate is preferred. Set it to the size of the score differences of the task. |
| `prescore` | `Prescore()` | How strongly the previous search steers which new candidates are tried. |
| `explore_weight` | `None` (3) | How often the search tries a new candidate instead of returning to a scored one. |
| `visit_patience` | `None` (3) | Visits a scored candidate gets at its full chance. |
| `visit_decay` | `None` (0.5) | Every visit past `visit_patience` multiplies the candidate's chance by this. |
| `level_influence` | `None` (2) | Higher: fewer new candidates when scores are high. Use 0 when the score is not an accuracy alone. |
| `child_score_weight` | `None` (0.25) | How much one child counts in the action's score; the own score counts 1. |
| `bad_child_limit` | `None` (3) | One bad child counts at most as this many typical differences between children. |

There is no `seconds` and no `action_filter`: the budget is counted in rollouts, and the search does the
job of a filter itself.

## `gnn.Prescore`

A frozen dataclass like `Score`. Each weight is `None` (library default 0.05) or a number of 0 or more.

| Field | Meaning |
| --- | --- |
| `action_type` | Weight of how the action's type scored in the previous search. |
| `layer` | Weight of how actions on the same layers scored in the previous search. |
| `random` | Weight of a random number, so the choice does not repeat itself. |
| `parameters` | Weight of how many parameters the action adds. It counts only when `Score.parameters` is above 0. |

`Prescore(action_type=0, layer=0, parameters=0)` gives a search without memory; the experiment needs it.

## Inside `api.py`

- Each search settings class gets one method, `running_config_settings()`, that returns the arguments it
  stands for in `RunningConfig` (`simulation_alg`, `simulation_scheduler`, `simulation_score`, and for
  `MonteCarlo` also `mcts_ucb1_c`, `mcts_rollout_depth`, `simulation_action_filter`). `train_generations`
  passes `**search.running_config_settings()`. This follows `Score.simulation_score()` and
  `Board.create()` and avoids a branch on the class.
- `BoltzmannTreeSearch.running_config_settings()` builds a new search object for every call of
  `train_generations`, so every run starts with an empty memory.
- The scheduler is `AlwaysSimulationScheduler(0.0, scoring_epochs)`; BTS does not read the time.
- The docstring of `BoltzmannTreeSearch` says in two sentences what differs from `MonteCarlo`: it scores
  only a part of the actions, and it remembers the previous search.


# 3. The module `boltzmann_tree_search_alg.py`

## 3.1 How it follows the folder

What the search modules in `simulation_algorithms/` share:

- One search per file, named `<name>_alg.py`.
- `get_action(traced, running_config)` returns `(chosen action or None, max depth, rollouts)`.
- Root actions come from `generate_all_actions(traced, running_config)`; no actions returns `(None, 0, 0)`.
- Limits are read from `growingnn/core/config.py`.
- The search reports to `running_config.experiment_board` and calls `clear_reshepers_cache()` at the end.

BTS keeps all of this. The one difference: BTS has to remember the previous search, and a module function
has no place for that. So the file holds a class, `BoltzmannTreeSearchAlgorithm`, and `RunningConfig.simulation_alg`
holds one object of it for the whole run. Its `get_action` has the same arguments and result as the module
functions, so the trainer calls it unchanged. This exception was agreed in the analysis (decision 10).

The analysis calls the class `BoltzmannTreeSearch`. Here it is `BoltzmannTreeSearchAlgorithm`, so that
`BoltzmannTreeSearch` can be the name the user sees.

## 3.2 Classes

```python
"""Boltzmann tree search (BTS): trains a small part of the possible actions and returns the best.

Words used in this module:
- candidate: one action applied below its parent (a root action, or an action after other actions);
- scored: the candidate was trained and measured; this happens once per candidate;
- visits: 1 when a candidate is scored, plus 1 for every later rollout that goes through it;
- closed: nothing below the candidate can be scored any more;
- prescore: what the previous search says about an action that is not scored yet.
"""

class Candidate:
    """One place in the search tree: the root, or one action applied below its parent."""

class PreviousSearchScores:
    """How the action types and the layers ranked in the previous search."""

class BoltzmannTreeSearchAlgorithm:
    """The search of one training run. It keeps the scores of the previous search."""
    def get_action(self, traced, running_config): ...
```

### `Candidate`

It holds no model. A model is built from the root model when it is needed and dropped afterwards.

| Field | Meaning |
| --- | --- |
| `parent`, `action`, `depth` | Its place in the tree. The root has no action and depth 0. |
| `score` | `S` of the analysis; `None` until scored. Changed later by scores below it. |
| `own_score` | The measured score, never changed. For the board and the log. |
| `visits` | 1 when scored, plus 1 for every later rollout through it. |
| `is_closed` | Nothing below it can be scored any more. |
| `scored_candidates` | Its candidates that are scored. |
| `actions_not_scored`, `prescores_not_scored` | Its other possible actions and their prescores. `None` until the candidate is opened. |
| `parameter_count`, `metrics_for_board` | Recorded when scored. |

A `Candidate` object is made only when an action is scored. The actions that are not scored stay plain
action objects in a list, so a list of 100,000 actions costs one list and one array of prescores.

Methods: `actions_from_root()` (the actions on the path, first one first) and
`mean_score_of_scored_candidates()`.

### `PreviousSearchScores`

| Member | Meaning |
| --- | --- |
| `rank_of_action_type`, `rank_of_layer` | Two dictionaries, name to rank between 0 and 1. |
| `remember(scored_root_actions, layer_names)` | Replaces both dictionaries with the ranks of the search that just ended. |
| `rank_for_action_type(action)` | The rank of the action's type; 0.5 when unknown. |
| `rank_for_layers(action, layer_names)` | The mean rank of the layers the action names; 0.5 when none is known. |

- **Rank.** The groups are sorted by mean score, and the rank is `(position + 0.5) / number of groups`.
  This is the formula of `ActionBudgetFilter.observe`. The worst group is near 0, the best near 1, and a
  single group gets 0.5.
- **Reused code.** `action_type` and `mean_score_of_each_group` from
  `growingnn/simulation/simulation_action_filters/base.py`.
- **Layers of an action.** Its leading text parameters that are layer names of the model
  (`TracedModel.layers()`). Some actions also carry a word for the kind of change there; it is not a
  layer and is left out.
- **Comment in the class.** If BTS proves itself, the better home for this class is next to the action
  filters, held by `RunningConfig` like `simulation_action_filter`, so other searches and the board can
  read it.

### `BoltzmannTreeSearchAlgorithm`

The constructor takes every setting as a keyword, `None` meaning the value in `config.py`, and checks
them. A wrong value raises an error that says what is allowed.

| Method | Part of the pseudocode |
| --- | --- |
| `get_action(traced, running_config)` | Main |
| `_number_of_rollouts(number_of_root_actions)` | the budget |
| `_run_one_rollout(root)` | lines 2 to 13 |
| `_select_candidate(node)` | `SelectCandidate` |
| `_open(node)` | the first lines of `SelectCandidate`: list the actions and their prescores |
| `_prescore(action, ...)` | `Prescore` |
| `_build_model(candidate)` | the first line of `ScoreCandidate` |
| `_score_candidate(candidate)` | `ScoreCandidate` |
| `_update_scores_above(candidates_above)` | lines 11 to 13 |
| `_close(node)` | lines 5 and 6 |
| `_report_to_board(...)` | the board, as in the other searches |

The numbers of the choice are plain functions of the module, so they can be tested without a tree:

| Function | Returns |
| --- | --- |
| `log_strength_of_scored_candidate(score, mean_score, visits, ...)` | the logarithm of what a scored candidate counts: its score above the mean, lowered by `penalty(c)` |
| `weight_of_new_candidates(mean_score, explore_weight, level_influence)` | `explore_now` |
| `probability_of_a_new_candidate(...)` | the chance that the rollout tries a candidate that is not scored |
| `index_drawn_by_softmax(values, temperature)` | the position of one drawn value |

## 3.3 One search, step by step

`get_action(traced, running_config)`:

1. Raise an error when `running_config.simulation_action_filter` is set: BTS cannot honour it, and it must
   not be dropped silently.
2. Make the root candidate and open it. No actions: return `(None, 0, 0)`.
3. Draw the training seed of this search: `random.randrange(2**32)`, as Monte Carlo 2 does.
4. Repeat `_run_one_rollout(root)` until the budget is used or the root is closed.
5. Choose the scored root action with the highest `score`. On a tie the one scored first wins.
6. `remember` the scored root actions with their final scores.
7. Report to the board, call `clear_reshepers_cache()`, return `(action, max depth, rollouts done)`.

`_run_one_rollout(root)`:

1. Start at the root with an empty path.
2. `_select_candidate(node)`. When nothing can be chosen: `_close(node)` and start again at the root. This
   does not use up the budget. When the root itself is closed, the search ends.
3. When the chosen candidate is new: `_score_candidate` it, then `_update_scores_above` it. Done.
4. When it is already scored: add it to the path, open it if needed, and go on from step 2 inside it.

## 3.4 Choosing a candidate

The analysis gives one formula for all candidates of a node. The code computes the same probabilities in
two steps, because the candidates that are not scored always count `explore_now` together. So the long
list is touched only when a new candidate is really drawn.

```text
open_scored = the scored candidates of node that are not closed
mean_S      = mean score of all scored candidates of node

log_strength(c) = (S(c) - mean_S) / temperature
                  + max(0, visits(c) - visit_patience) * ln(visit_decay)        # for c in open_scored
strength        = sum of exp(log_strength(c))

explore_now     = explore_weight * (2 * max(0, 1 - mean_S)) ^ level_influence
P_new           = explore_now / (explore_now + strength)

with probability P_new:  draw a not scored action with probability softmax(prescore / temperature)
otherwise:               draw c from open_scored with probability exp(log_strength(c)) / strength
```

Special cases:

| Situation | What happens |
| --- | --- |
| Nothing is scored yet | A new action is drawn. |
| No open scored candidate, but actions that are not scored | A new action is drawn, whatever `explore_now` is. |
| Every action is scored | A scored candidate is drawn. |
| No action left to score and no open scored candidate | Nothing can be chosen; the node is closed. |

Numbers: everything is computed with logarithms (subtract the largest value before `exp`). With a
temperature like 0.0004 a plain `exp` overflows.

Drawing uses Python's `random`, as the other searches do, so `gnn.seed_all` makes a run repeatable.

## 3.5 Building and scoring a candidate

```python
with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
    torch.manual_seed(search_seed)
    model = copy.deepcopy(root_model)
    for action in candidate.actions_from_root():
        copy.deepcopy(action).execute(model)
with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
    torch.manual_seed(search_seed)
    score = running_config.simulation_score.score(model.gm, running_config)
```

- **A copy of each action is applied** (found during the implementation). An action holds the new
  layer object itself and puts that very object into the model. Applying the same action to several
  copies of the model made them share that layer, and a later action that resized it broke the others
  and the action. With a copy, models never share a layer, and the action the search returns is
  untouched when the trainer applies it to the real network.

- **A child is scored exactly like a root action** (decision 15): its actions on a copy of the root model,
  then one scoring training. `SimulationScore.score` trains its own copy and returns only the score, so
  nothing trained is kept.
- **The seed is set twice.** Before building, so the new weights of an action are the same every time
  its model is built, in the parent and in every child. Before scoring, so every candidate of the search
  trains with the same random draws, as in Monte Carlo 2.
- **After scoring** the candidate gets `score`, `own_score`, `visits = 1`, its parameter count and a copy
  of `board.simulation_metrics`. The model is dropped.
- **Opening a candidate** builds its model once more, lists its actions with `generate_all_actions`,
  computes their prescores and drops the model.

## 3.6 Updating the scores above

For the new candidate at depth `d` and every candidate `a` on the path at depth `k`:

```text
visits(a) = visits(a) + 1
```

Then the scores of all scored candidates are calculated again from their children, the deepest first, with the
formula in BTS_Analysis.md, "What the backup does".

## 3.7 Closed candidates

- `_close(node)` marks the node. When all scored candidates of its parent are closed and the parent has
  no action left to score, the parent is closed too, and so on upwards.
- A closed candidate is never drawn again, but it keeps its score. A closed root action can be the final choice.

## 3.8 Prescore

```text
prescore = prescore_action_type * T + prescore_layer * L + prescore_random * R
           - prescore_parameters * weight_countW * G
```

| Part | Where it comes from |
| --- | --- |
| `T` | `PreviousSearchScores.rank_for_action_type(action)` |
| `L` | `PreviousSearchScores.rank_for_layers(action, layer names of the node's model)` |
| `R` | `random.random()` |
| `G` | `parameters after / parameters before - 1`, cut to 0 to 1 |

- `weight_countW` is `running_config.simulation_score.weights["weight_countW"]`. When it is 0 or less, or
  `prescore_parameters` is 0, the last part is 0 and no action is applied for it.
- `G` needs every action applied to a copy. It is computed only when the node has at most
  `BTS_PARAMETER_PRESCORE_MAX_CANDIDATES` actions. Above that the part is 0 and one warning is logged
  per search.
- Children use the same memory as root actions.

## 3.9 Budget

```text
rollouts = min(max_rollouts, ceil(rollouts_per_root_action * number of root actions))
```

Every rollout that counts trains exactly one candidate.


# 4. Default values in `config.py`

A block `# Boltzmann tree search (BTS)` after the Monte Carlo block.

| Name | Value | From |
| --- | ---: | --- |
| `BTS_MAX_ROLLOUTS` | 100 | analysis, "Amount of rollouts" |
| `BTS_ROLLOUTS_PER_ROOT_ACTION` | 1.0 | analysis, "Amount of rollouts" |
| `BTS_TEMPERATURE` | 0.045 | the CIFAR-10 example of the analysis; a placeholder until the experiment |
| `BTS_CHILD_SCORE_WEIGHT` | 0.25 | decision 8, report 024 |
| `BTS_BAD_CHILD_LIMIT` | 3.0 | decision 8, report 024 |
| `BTS_VISIT_PATIENCE` | 3 | decision 12 |
| `BTS_VISIT_DECAY` | 0.5 | decision 12 |
| `BTS_EXPLORE_WEIGHT` | 3.0 | decision 12 |
| `BTS_LEVEL_INFLUENCE` | 2.0 | decision 12 |
| `BTS_PRESCORE_ACTION_TYPE` | 0.05 | decision 3: four weights that sum to 0.2 |
| `BTS_PRESCORE_LAYER` | 0.05 | decision 3 |
| `BTS_PRESCORE_RANDOM` | 0.05 | decision 3 |
| `BTS_PRESCORE_PARAMETERS` | 0.05 | decision 3 |
| `BTS_PARAMETER_PRESCORE_MAX_CANDIDATES` | 500 | a first guess; the cost has to be measured |

The search reads a default when it is created, not when the module is imported, so a test can change it
with `monkeypatch`, as the Monte Carlo 2 tests do.


# 5. Board

The board is where the experiment reads how a search went, so BTS needs it before the experiment.

- **Name of the search.** `bind_config` reads `__name__`, which an object does not have. Change the line
  to fall back to the class name.
- **Candidates.** A new method `boltzmann_candidates_from_root(root, config, chosen)` next to
  `mcts_candidates_from_root`. One row per scored root action through `format_candidate_row`, with
  `score`, `visits`, the metrics and the parameter count. `ucbScore` holds the score, as the greedy
  search does, so the existing table and its sorting keep working. New keys: `prescore`, `ownScore`, `closed`.
- **Tree.** A new method `boltzmann_search_tree_from_root(root, chosen_node, max_depth)` next to
  `mcts_search_tree_from_root`, with the same keys per node and `ucbScore` empty, plus the three new keys.
- **Report.** `board.on_simulation_finished(...)` with the same arguments the other searches pass.

From these files the experiment can count, for every search, the scored root actions, the visits of each
and the depth of every scored candidate.


# 6. Tests

`tests/unit/simulation/test_boltzmann_tree_search_alg.py`, written like `test_montecarlo_alg_2.py`: a
fake model that records the applied actions, fake actions, a fake score, and `generate_all_actions`
replaced with `monkeypatch`.

The choice:

1. Nothing scored: the probabilities are the softmax of the prescores.
2. A scored candidate counts fully up to `visit_patience` visits and falls by `visit_decay` per visit
   after it; very many visits do not break the number.
3. `weight_of_new_candidates` is `explore_weight` at a mean score of 0.5, larger below and smaller above;
   with `level_influence` 0 it is always `explore_weight`.
4. `P_new` equals `explore_now / (explore_now + strength)` for a hand-computed case.
5. The number of not scored actions does not change `P_new`.
6. A temperature of 0.0004 gives finite probabilities that sum to 1.
7. With a fixed seed, 1,000 fake actions, equal scores and `level_influence` 0, searches of 100 rollouts
   score about 26 root actions on average, as in the analysis. One search varies between about 19 and 34,
   so the test takes the mean of several searches.

The search:

8. Every rollout scores exactly one candidate.
9. A child's model is the root model with both actions applied, built without any trained copy.
10. Building the same candidate twice gives the same layers and the same weights.
11. A new score changes the actions above it from parent to parent: a good child fully, a bad one up to the
    limit. It adds one visit to every candidate on the path.
12. A scored candidate without actions is closed, the rollout starts again, and the budget is not used.
13. A closed root action can still be chosen; a closed root ends the search.
14. The result is the scored root action with the highest score.
15. The budget is `min(max_rollouts, ceil(rollouts_per_root_action * actions))`.
16. An action filter in the config raises an error.
17. All scorings of one search set the same training seed.

Prescore and memory:

18. In the first search `T` and `L` are 0.5 for every action.
19. After a search the ranks follow the mean scores per type and per layer; unknown names give 0.5.
20. A second search replaces the ranks of the first.
21. The parameter part is 0 when `weight_countW` is 0, and when the list is longer than the limit.

API, in `tests/unit/growingnn_api_test.py`:

22. `gnn.BoltzmannTreeSearch(...)` gives a config whose search is a `BoltzmannTreeSearchAlgorithm` with these settings.
23. Two calls of `train_generations` get two search objects.
24. `gnn.MonteCarlo()` still gives the same config as before.

Integration, in `tests/integration/test_simulation_algorithms.py`:

25. BTS on the tiny network returns an action that can be applied, through the public API.


# 7. Order of work

Each step ends with its tests passing.

1. **Defaults.** The `BTS_*` block in `config.py`.
2. **The choice.** The four plain functions of section 3.2 with tests 1 to 6.
3. **The tree and one search.** `Candidate` and `BoltzmannTreeSearchAlgorithm` without memory (every `T`
   and `L` is 0.5), with tests 7 to 17.
4. **Prescore and memory.** `PreviousSearchScores` and `_prescore`, with tests 18 to 21.
5. **Board.** The three changes of section 5.
6. **Public API.** The two settings classes, `running_config_settings()`, the exports, tests 22 to 25.


# 8. After the implementation

- **Experiment.** As planned in the analysis: Monte Carlo 2, Monte Carlo 2 with `ActionBudgetFilter`, BTS
  without memory, BTS with memory. The script goes in `experiments/` with the next free number and uses
  only the public API.
- **Regression.** Before the branch is merged: `tests/regression/training/cifar10_growth_regression.py`
  against its reference results.
- **Chart script.** `documentation/website/scripts/generate_bts_analysis_charts.py` still holds an earlier
  choice rule. It should use the real class.
- **User documentation.** A page in the Obsidian vault only after the experiment shows BTS is worth using.


# 9. Implementation status

Implemented on 2026-12-15, steps 1 to 6. What differs from the sections above:

- **A copy of each action is applied** when a model is built (section 3.5). This was not in the design.
- **Names.** `_prescores_of_actions` gives the prescores of a whole list at once, in place of `_prescore`
  for one action. `log_strength_of_scored_candidate` replaces `visit_penalty`: the penalty is applied as
  a logarithm, so many visits cannot round it to zero, and a separate `visit_penalty` function was not
  used by anything. `index_drawn_by_log_weights` is one more plain function, and a new candidate is
  drawn in `_new_candidate_drawn_by_prescore`.
- **Prescores without a memory.** When the previous search has no ranks, the list of actions is not
  walked for them; every rank is 0.5.
- **Tests.** 28 unit tests of the search (two of them with the real actions, two with the board), 3 tests
  of the public API and 1 run through the public API on a tiny network.

Not done: the experiment, the regression run, the chart script and the user documentation (section 8).


# 10. Assumptions and open points

- **Decision 15** (a child is scored like a root action) is still marked "to be confirmed" in the
  analysis. Section 3.5 depends on it.
- **Applying the same actions again gives the same model.** Checked by two tests with the real actions
  on a small network: the same layers and weights every time, and no layer shared between two models.
  It holds only because a copy of each action is applied (section 3.5). The tests cover the action types
  that small network allows, not every action on every architecture.
- **`level_influence` when the score is not an accuracy alone.** No rule in the code; the user sets it to
  0 (proposed in the analysis, not yet confirmed).
- **Start values.** The temperature, the prescore weights and the four choice parameters are start values
  until the experiment.
- **The limit for the parameter part** (500 actions) is a guess.
