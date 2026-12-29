# Experiment 044.1: launch commands for Eden

Written on 28 December 2026. It ran on 28 December 2026 at commit `30f0622`, all three seeds finished, and the branch passed: 74.9% on average (63.0%, 80.0% and 81.7%). The result is in section 6 of report 044.

Experiment 044.1 asks whether growingnn still grows a CIFAR-10 network as well with the code of the branch `work/new-attention-actions` (main merged in at `f7b7e4d`). It is main's CIFAR-10 growth regression, unchanged: the Boltzmann search with scoring epochs growing from 3 to 17, on seeds 1, 2 and 3. The script is `experiments/exp044_1_cifar10_regression.py`; its docstring holds the rule fixed before the first run.

## Before the long jobs

1. **The code.** Eden needs this branch with everything committed. Every job writes its commit and uncommitted changes into `code_version_<time>.txt`, so start from a clean checkout.
2. **The data.** The regression reads CIFAR-10 from `experiments/data/cifar10` and downloads it when it is missing. Start one job alone then, and the others once `cifar-10-batches-py` is there.
3. **The quick check.** Seed 1 for 3 generations of one epoch, with a simulation set of 1% of the images, into `<output>/quick_check`:

```bash
python -u -m experiments.exp044_1_cifar10_regression --quick-check
```

It is fine when it ends with a `DONE seed 1` line and `quick_check/summary.json` lists seed 1.

## The jobs

From the repository root, one job per seed, each on its own GPU. Each job writes into its own folder `experiments/output/train_cifar10/runs/exp044_1_cifar10_regression/<job>`. A stopped job continues with the same command.

```bash
python -u -m experiments.exp044_1_cifar10_regression --job seed1 --seeds 1
```

```bash
python -u -m experiments.exp044_1_cifar10_regression --job seed2 --seeds 2
```

```bash
python -u -m experiments.exp044_1_cifar10_regression --job seed3 --seeds 3
```

How long: the searches of Experiment 045 took about 1 hour per seed on an H200 with the images in memory. The regression's own loaders are slower, so a seed will take longer; by how much was not measured.

## While it runs and after

- `exp044_1_cifar10_regression/summary.json` is rewritten after every finished seed of every job: each seed's validation accuracy (mean of the last 10 epochs), its difference to the same seed in Experiment 045, and `branch_passes` (null until all three seeds are there).
- `<job>/seed_<n>/board` is the experiment board of a running seed.

## What the result decides

- The branch passes when the mean of its three seeds is at least 72.4%: the mean of Experiment 045 (78.6%) minus twice the standard error of a difference of two means of three runs (one run varies by 3.8 points).
- So three seeds can only show a loss of about 6 points or more. A single seed far below its reference says little: in report 027 the same search on the same seed ended 11 points apart once.
