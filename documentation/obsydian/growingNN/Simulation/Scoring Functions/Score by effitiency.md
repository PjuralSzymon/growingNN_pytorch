Efficiency terms in `growingnn/simulation/score_functions/score_efficiency.py`. Used by [[Scoring function]] when `weight_time` or `weight_countW` is greater than 0.

- `score_time` runs one quiet `gradient_descent` (same epoch count and loaders as learning terms), measures wall time, then returns `1 / (TIME_EFFICIENCY_WEIGHT * elapsed + 1)`. `TIME_EFFICIENCY_WEIGHT` is `1.0` in `growingnn/core/config.py`. Faster rollouts score closer to 1.

- `score_count_weights` counts parameters with `GraphStructureQuery.get_amount_of_parameters` and returns `1 / (1 + log2(parameters after the action / parameters before the search))`: 1 for a candidate that adds nothing, 0.5 for one twice as large, 0.33 for four times as large, the same at every size of the network. The trainer stores the parameters before the search in `RunningConfig.parameters_before_search`. No training step.

Comparison with the original growingNN paper: the paper combined accuracy with a size or cost term. Here size is parameter count; time is an extra optional term.