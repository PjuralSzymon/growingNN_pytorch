Learning terms in `growingnn/simulation/score_functions/score_by_learning.py`. Used by [[Scoring function]] when the weight of one of them is greater than 0.

All of them call `gradient_descent` for `simulation_scheduler.simulation_epochs` on `RunningConfig.sim_train_loader` and `sim_val_loader` (sampled by `sample_loaders` in `train_generations`). LR comes from `RunningConfig.lr_scheduler`.

- `score_acc` returns the last `val_acc` from the history (higher is better).
- `score_loss` returns `min(1 / (max(val_loss, 1e-8) + 1), 1.0)` so lower loss scores higher.
- `score_accuracy_log` (`weight_acc_log`) returns `log(1 + 100 * val_acc) / log(101)`: the accuracy on a logarithmic scale. 0% gives 0, 10% gives 0.52, 50% gives 0.85, 100% gives 1. Same order of candidates as `score_acc`; low accuracies are spread, high ones pulled together.
- `score_loss_log` (`weight_loss_log`) returns `1 / (1 + log2(1 + val_loss))`: the formula of the parameter score with the loss. A loss of 0 gives 1, 1 gives 0.5, 3 gives 0.33. Same order of candidates as `score_loss`.
- `score_accuracy_difference_log` (`weight_acc_difference_log`) returns how much the accuracy changes during the scoring training, as `0.5 + 0.5 * sign(d) * log(1 + 100 * |d|) / log(101)`: 0.5 for no change, 0.575 for a rise of 1 point. It counts from the accuracy right after the action, so an action that lowers the accuracy first gets its way back counted as a rise (report 026).
- `score_accuracy_gain_log` (`weight_acc_gain_log`) uses the same formula, but d is the accuracy after the scoring training minus the accuracy of the network the search started from. Every candidate of a search is compared with the same accuracy.
- `score_loss_gain_log` (`weight_loss_gain_log`) returns `0.5 + 0.5 * log2(loss of the network before the search / val_loss)`, kept between 0 and 1: 0.5 for the same loss, 1 for half the loss, 0 for twice the loss. The same relative change counts the same at every loss.

The two gain scores need the network the search starts from. The trainer measures its loss and accuracy on the simulation examples before every search (`loss_and_accuracy_on_scored_examples`, stored in `RunningConfig.simulation_loss_before_search` and `simulation_accuracy_before_search`), and only when one of the two has a weight.

Comparison with the original growingNN paper: the paper used training-set metrics after simulation steps. This code uses validation metrics (`val_acc`, `val_loss`).