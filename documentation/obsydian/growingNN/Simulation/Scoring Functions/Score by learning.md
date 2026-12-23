Learning terms in `growingnn/simulation/score_functions/score_by_learning.py`. Used by [[Scoring function]] when `weight_acc`, `weight_loss`, `weight_acc_difference` or `weight_acc_difference_log` is greater than 0.

Both call `gradient_descent` for `simulation_scheduler.simulation_epochs` on `RunningConfig.sim_train_loader` and `sim_val_loader` (sampled by `sample_loaders` in `train_generations`). LR comes from `RunningConfig.lr_scheduler`.

- `score_acc` returns the last `val_acc` from the history (higher is better).
- `score_loss` returns `min(1 / (max(val_loss, 1e-8) + 1), 1.0)` so lower loss scores higher.
- `score_accuracy_difference` and `score_accuracy_difference_log` measure the accuracy right before the scoring training and after it (on the same images, the same training for both) and turn their difference d into a score between 0 and 1. `score_accuracy_difference` uses a straight line, `0.5 + 0.5 * d`: no change scores 0.5, a rise of 10 points 0.55. `score_accuracy_difference_log` smooths d with a logarithm: `0.5 + 0.5 * sign(d) * log(1 + S * |d|) / log(1 + S)`, with S = `ACCURACY_DIFFERENCE_LOGARITHM_SCALE` (100): a rise of 1 point scores 0.575, 5 points 0.694, 10 points 0.760, so the small changes most candidates have lie further apart.

Comparison with the original growingNN paper: the paper used training-set metrics after simulation steps. This code uses validation metrics (`val_acc`, `val_loss`).