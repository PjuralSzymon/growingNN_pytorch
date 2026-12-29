# Old and new experiment numbers

Until 29 December 2026 scripts and reports were numbered separately, so script 021 belonged to report 018. Now a report and its scripts share one number. This page is for finding an old number that still stands in a commit message, on a branch, in a chart or in the name of a results folder.

## Reports that moved

| Report | Number now | Number before |
| --- | --- | --- |
| An attention action and a feed-forward action | 020 | 044 |
| Five searches on the same task | 024 | 027 |
| How good are the networks we grow, from MNIST to CIFAR-100? | 025 | 020 |

All other reports kept their number.

## Scripts that got another number

The folders in `experiments/output/` are not in git and keep their old names. The scripts still write there and the report generators still read from there, so finished runs are found and are not trained again.

| Script now | Script before | Results folder |
| --- | --- | --- |
| `exp000_lr_schedulers.py` | `train_mnist_lr_schedulers.py` | `train_mnist/runs/lr_scheduler_slope_angle_experiment` |
| `exp000_1_simulation_schedulers.py` (no report) | `train_mnist_schedulers.py` | `train_mnist/runs/scheduler_experiment` |
| `exp017_tinystories_lfm_growth.py` | `exp020_tinystories_lfm_growth.py` | `llm/runs/exp020_tinystories_lfm_growth` |
| `exp018_tinystories_growth_settings.py` | `exp021_tinystories_growth_settings.py` | `llm/runs/exp021_tinystories_growth_settings` |
| `exp020_tinystories_attention_and_feed_forward_actions.py` | `exp044_tinystories_attention_and_feed_forward_actions.py` | `llm/runs/exp044_tinystories_attention_and_feed_forward_actions` |
| `exp020_1_cifar10_regression.py` | `exp044_1_cifar10_regression.py` | `train_cifar10/runs/exp044_1_cifar10_regression` |
| `exp021_tinystories_fixed_action_lists.py` | `exp024_tinystories_fixed_action_lists.py` | `llm/runs/exp024_tinystories_fixed_action_lists` |
| `exp022_difference_of_copied_neurons.py` | `exp024_1_difference_of_copied_neurons.py` | `exp024_1_difference_of_copied_neurons` |
| `exp026_score_normalization_probe.py` | `exp046_score_normalization_probe.py` | `exp046_score_normalization_probe` |
| `exp022_1_add_neurons_regression.py` | `train_cifar10_exp036_add_neurons_regression.py` | `train_cifar10/runs/exp036_add_neurons_regression` |

The scripts of Experiments 001 to 016 kept their number and only lost the words before it: `train_mnist_exp001_slope_model_depth.py` is now `exp001_slope_model_depth.py`. The scripts `exp025_*` kept their names.

## Numbers without a script in this repository

These experiments keep their old numbers in the text of the reports.

| Experiments | Report | Where the scripts are |
| --- | --- | --- |
| 024 to 034 | 023 | branch `work/filtering-prescore` |
| 024.1 to 024.6 | 022 | commit `c88ebf4` |
| 028 (calculated difference on CIFAR-10) | 022 | taken off the branch, see `core-changes-without-an-experiment.md` |
| 035 and 037 | 024 | commit `d542638` |
| 045 | 024 | commit `c5b66d4` |
| 038 (size weight in the score, CIFAR-10) | 026 | branch `work/score-normalization` |
