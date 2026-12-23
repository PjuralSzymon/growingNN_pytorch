Efficiency terms in `growingnn/simulation/score_functions/score_efficiency.py`. Used by [[Scoring function]] when `weight_time` or `weight_countW` is greater than 0.

- `score_time` runs one quiet `gradient_descent` (same epoch count and loaders as learning terms), measures wall time, then returns `1 / (TIME_EFFICIENCY_WEIGHT * elapsed + 1)`. `TIME_EFFICIENCY_WEIGHT` is `1.0` in `growingnn/core/config.py`. Faster rollouts score closer to 1.

- `score_count_weights` counts the candidate's parameters with `GraphStructureQuery.get_amount_of_parameters` and compares them with the parameters of the network the search starts from (`RunningConfig.parameters_before_search`, set by the trainer before every search): `1 / (1 + log2(parameters after / parameters before))`. A candidate of the same size scores 1, one twice as large 0.5, four times as large 0.33; 1,000 to 2,000 parameters scores the same as 100,000 to 200,000. A candidate with fewer parameters scores 1. No training step.

Comparison with the original growingNN paper: the paper combined accuracy with a size or cost term. Here size is parameter count; time is an extra optional term.