[[Simulation]]

The default search of `gnn.train_generations` since December 2026: `gnn.BoltzmannSearch`, in `growingnn/simulation/simulation_algorithms/boltzmann_search_alg.py`. It measures a part of the possible actions, the good ones several times, and returns the best one. It does not look further ahead than one action.

## Why measure an action again

The score of an action comes from a short training, and another training seed gives another score. On CIFAR-10 the scores of one action differ by as much as the scores of a good and a bad action. A search that measures every action once and takes the highest score often takes the luckiest action. The mean of several measurements is closer to the truth.

## Algorithm

1. List the possible actions once (`generate_all_actions` in `growingnn/actions/registry.py`).
2. Draw one action at random and measure it: apply it to a copy of the model, train it shortly and score it.
   - A measured action has the weight `exp((its mean score - average of all mean scores) / temperature)`, so better ones are measured again more often. After `visit_patience` measurements every further one multiplies this weight by `visit_decay`. So the search moves on to other actions, but there is no limit: a good action can always be measured again.
   - All actions without a measurement share the weight `explore_weight`. Those whose type and layers ranked high in the previous search get more of it (`prescore_weight`).
3. Repeat step 2. A search does `rollouts_per_action` times as many rollouts as there are possible actions, at most `max_rollouts`.
4. Return the action with the highest mean score. One that was measured only once can win only when no action was measured again.

## Settings

| Setting | Default | Meaning |
|---------|--------:|---------|
| `max_rollouts` | 100 | Most measurements in one search |
| `rollouts_per_action` | 1.0 | Measurements in one search, as a multiple of the number of possible actions |
| `visit_patience` | 3 | Measurements of one action at its full chance |
| `visit_decay` | 0.5 | Every further measurement multiplies the chance of the action by this; 1 switches it off |
| `temperature` | 0.005 | The lower, the more strongly a better action is preferred; well below the score differences of the task |
| `explore_weight` | 30 | How often a new action is tried instead of a measured one |
| `prescore_weight` | 0.004 | How much the previous search decides which new actions come first; 0 switches it off |

The defaults are `BS_*` in `growingnn/core/config.py`. They fit accuracies that differ by 0.02 to 0.03, as on CIFAR-10. For a task with smaller score differences the temperature and `prescore_weight` have to be smaller too.

## The Boltzmann tree search

`gnn.BoltzmannTreeSearch` (`boltzmann_tree_search_alg.py`) chooses in the same way, but measures every action once and then tries further actions after it.
