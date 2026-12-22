[[Simulation]]

The default search of `gnn.train_generations`: `gnn.BoltzmannSearch`, in `growingnn/simulation/simulation_algorithms/boltzmann_search_alg.py`. It measures the possible actions, the good ones several times, and returns the best one. It does not look further ahead than one action. How it came to be, and how it grew CIFAR-10 networks: report 023 (Boltzmann search).

## Use

```python
import growingnn as gnn

model, history = gnn.train_generations(model, train, val, generations=10, epochs=30)  # the Boltzmann search
model, history = gnn.train_generations(model, train, val, generations=10, epochs=30,
                                       search=gnn.BoltzmannSearch(rollouts_per_action=4, temperature=0.005))
model, history = gnn.train_generations(model, train, val, generations=10, epochs=30,
                                       search=gnn.MonteCarlo(seconds=25 * 60))  # the earlier search
```

## Why measure an action again

The score of an action comes from a short training, and another training seed gives another score. On CIFAR-10 the scores of one action under two seeds differ more than the scores of different actions (Experiment 029 in report 023). A search that measures every action once and takes the highest score often takes the luckiest action. The mean of several measurements is closer to the truth.

## Algorithm

1. List the possible actions once (`generate_all_actions` in `growingnn/actions/registry.py`).
2. Draw one action at random and measure it: apply it to a copy of the model, train it shortly on the simulation set and score it.
   - A measured action has the weight `exp((its mean score - average of all mean scores) / temperature)`, so better ones are measured again more often. After `visit_patience` measurements every further one multiplies this weight by `visit_decay`. So the search moves on to other actions, but there is no limit: a good action can always be measured again.
   - All actions without a measurement share the weight `explore_weight`. Those whose type and layers ranked high in the previous search get more of it (`prescore_weight`).
   - The first measurement of every action uses the same training seed, the second one the next seed, and so on, so actions are compared on the same random draws.
3. Repeat step 2. A search does `rollouts_per_action` times as many rollouts as there are possible actions, at most `max_rollouts`.
4. Return the action with the highest mean score. One that was measured only once can win only when no action was measured again.

## Settings

| Setting | Default | Meaning |
|---------|--------:|---------|
| `rollouts_per_action` | 7 | Measurements in one search, as a multiple of the number of possible actions |
| `max_rollouts` | 1000 | Most measurements in one search |
| `visit_patience` | 3 | Measurements of one action at its full chance |
| `visit_decay` | 0.5 | Every further measurement multiplies the chance of the action by this; 1 switches it off |
| `temperature` | 0.0025 | The lower, the more strongly a better action is preferred; well below the score differences of the task |
| `explore_weight` | 30 | How often a new action is tried instead of a measured one |
| `prescore_weight` | 0.004 | How much the previous search decides which new actions come first; 0 switches it off |
| `scoring_epochs` | 10 | Epochs an action trains on the simulation set before it is scored; several rising numbers train longer in later rollouts (below) |
| `final_choice` | `"mean"` | How the winner is found among the actions measured more than once: by the mean or the `"maximum"` of their scores |
| `score` | `Score()` | How a trained action is scored |

The defaults are `BS_*` in `growingnn/core/config.py`: the settings of the best CIFAR-10 growth so far, where the mean scores of the best actions of a search lie within about 0.01. For a task with smaller score differences the temperature and `prescore_weight` have to be smaller too.

Two of these settings are being tested in Experiment 037 and are not known to help yet:

- `final_choice="maximum"` changes only step 4. The draws in step 2 always use the mean.
- `scoring_epochs=(5, 10, 15, 20)` splits the rollouts of a search into four equal parts, and each part trains longer than the one before. A longer training gives a higher score. So before the search compares scores, in step 2 and in step 4, it moves them to one scale: it estimates the typical score of every length together with how good every action is.

The search has no time budget. It takes as long as its measurements, so it gets longer as the network grows: on CIFAR-10, with the defaults, from minutes for a small network to more than two hours for a network of a million parameters.
