# Experiment 016: simulation-set methods on CIFAR-100

## Context

This experiment checks whether the way the simulation set is built (Moderate, CCS or EL2N) changes how well Monte Carlo 2 grows a network on CIFAR-100, with three seeds per method.

## Part 1: setup

The search scores every candidate action by a short training on a small simulation set. Experiment 011 compared five ways to build that set on CIFAR-10 and MNIST and kept CCS and Moderate. Experiment 014 then used CCS on CIFAR-100. Here the whole growth run is repeated with only the simulation-set method changed.

| Method | How it picks the 4,500 examples |
| --- | --- |
| Moderate | Selects examples whose distance from their class mean is closest to the class's median distance. |
| CCS | Estimates difficulty with a linear classifier, removes the hardest 30% and samples evenly across the remaining difficulty range. |
| EL2N | Keeps the examples on which a linear classifier makes the largest errors. |

> [!CAPTION] Table 1. The three simulation-set methods. All keep classes balanced and use 10% of the training set (4,500 of 45,000). See Experiment 011 for details.

| Setting | Value |
| --- | --- |
| Dataset | CIFAR-100: 45,000 training, 5,000 validation, 10,000 test images |
| Starter | 8 channels, BatchNorm and one residual block (1.6 thousand parameters) |
| Schedule | 10 generations × 30 epochs, learning rate on a cosine to almost zero |
| Search | Monte Carlo 2, 8 searches of 75 s per candidate, 10 scoring epochs |
| Seeds | 1, 2 and 3 for every method |

> [!CAPTION] Table 2. The fixed setup, the same as CIFAR-100 in Experiment 014 version 2. Seed 1 CCS is the Experiment 014 version 2 run; seed 1 Moderate and EL2N are Experiment 016 version 1; seeds 2 and 3 are version 2. The code did not change between them.

## Part 2: training per seed

The first figure pools the three seeds of each method; the next three show the methods one seed at a time, so they start from the same weights and the same data order.

![Mean training history over three seeds](/assets/experiments/016-history-all-seeds.png)

> [!CAPTION] Figure 0. Training accuracy (top, solid) and validation accuracy (bottom, dotted) per epoch, the mean of seeds 1–3 for each method. The shaded band spans the lowest to the highest seed. Gray lines are generation boundaries (30 epochs).

On average Moderate and CCS stay together until generation 5, then Moderate pulls ahead (validation 55.5% against 52.3% at the end). EL2N falls behind already in generation 1 and ends at 49.1%. The bands overlap almost everywhere, because one seed of each method grows much faster than the others.

**What we check: does one method lead in every seed?**

![Seed 1 training history](/assets/experiments/016-history-seed1.png)

> [!CAPTION] Figure 1. Seed 1: training (bold solid) and validation (thin dotted) accuracy per epoch (top) and parameters in thousands, log scale (bottom). Gray lines are generation boundaries (30 epochs).

![Seed 2 training history](/assets/experiments/016-history-seed2.png)

> [!CAPTION] Figure 2. Seed 2: the same measures as Figure 1.

![Seed 3 training history](/assets/experiments/016-history-seed3.png)

> [!CAPTION] Figure 3. Seed 3: the same measures as Figure 1.

**Answer: no.** Moderate leads on seeds 1 and 2, CCS on seed 3. In every seed the leader pulls away after generation 1 or 2, when it widens, and the gap then stays to the end. EL2N is last on seed 2; it spent its first action on a convolution of 0.6 thousand parameters and was flat at about 14% for the whole of generation 1.

Two runs overfit: seed 1 Moderate (training 80.5%, validation 62.2%) and seed 3 CCS (75.4% and 58.9%), the two largest networks. Seed 1 EL2N has a 10.0 pp gap (61.2% and 51.2%); the other six stay within 4.1 pp.

## Part 3: final results

**What we check: which method has the best mean test accuracy, and is the difference larger than the spread between seeds?**

![Final test accuracy and parameters per seed](/assets/experiments/016-results.png)

> [!CAPTION] Figure 4. Final test accuracy (left) and final parameters in thousands (right). Lighter to darker bars are seeds 1 to 3 (S1–S3); the hatched bar is the mean over the three seeds with ±1 standard deviation. Test set 10,000 images.

| Method | Seed 1 | Seed 2 | Seed 3 | Mean ± std | Mean parameters (thousands) | Vs CCS, same seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Moderate** | **60.9%** | **53.4%** | 51.5% | **55.3% ± 5.0** | 486.7 | +2.9 pp |
| CCS | 47.9% | 50.0% | **59.4%** | 52.4% ± 6.1 | 265.3 | — |
| EL2N | 51.0% | 42.7% | 52.9% | 48.8% ± 5.4 | 210.5 | −3.6 pp |

> [!CAPTION] Table 3. Final test accuracy after the last generation, not the best one. "Vs CCS" is the mean of the same-seed differences (Moderate: +13.1, +3.4 and −7.9 pp; EL2N: +3.1, −7.4 and −6.5 pp).

**Answer: Moderate has the best mean, 55.3%, but the lead is smaller than the spread.** It is 2.9 pp ahead of CCS and 6.5 pp ahead of EL2N, while each method varies by 5.0–6.1 pp between seeds, and the same-seed differences change sign. Moderate also grew the largest networks on average (486.7 thousand parameters against 265.3 for CCS).

## Part 4: what decides the result?

The per-seed charts suggest that the timing of the first large widening matters more than the method. This part checks that directly from the actions the search chose.

**What we check: does widening early to 64 channels go with a higher final accuracy?**

![First widening to 64 channels against final test accuracy](/assets/experiments/016-widening.png)

> [!CAPTION] Figure 5. For every run: the generation after which the search first widened a convolution to 64 or more channels (x) and the final test accuracy (y). The marker size grows with the final number of parameters. "Never" means the network stayed at 32 channels or less.

**Answer: yes. The best run of every seed is one that widened to 64 channels right after generation 1.** The three runs that did so (seed 1 Moderate, seed 3 CCS, seed 2 Moderate) reached 60.9%, 59.4% and 53.4%. The three runs that widened late or never (seed 1 CCS after generation 7, seed 2 CCS never, seed 2 EL2N after generation 4) ended at 47.9%, 50.0% and 42.7%.

| Run | Actions chosen after generations 0–7 |
| --- | --- |
| Seed 1 Moderate (60.9%) | widen 32, **widen 64**, duplicate block, widen 128, duplicate block, seq. conv, seq. conv, res. conv |
| Seed 3 CCS (59.4%) | widen 32, **widen 64**, seq. conv, seq. conv, widen 128, seq. conv, duplicate block, seq. conv |
| Seed 1 CCS (47.9%) | widen 32, seq. conv, seq. conv, seq. linear, res. conv, res. conv, seq. conv, **widen 128** |
| Seed 2 EL2N (42.7%) | seq. conv, widen 32, BatchNorm, res. conv, **widen 64**, res. conv, seq. conv, seq. conv |

> [!CAPTION] Table 4. The actions of the two best and two worst runs, in order. Bold marks the first widening to 64 or more channels.

Moderate widened to 64 channels after generation 1 in two of three seeds, CCS in one and EL2N in none. That may be how the method affects the result: through which candidate scores best early on. With three seeds per method this is a pattern, not a proof.

## Summary

![Final test accuracy and parameters per seed](/assets/experiments/016-results.png)

> [!CAPTION] Final figure. The same as Figure 4: test accuracy per seed with the mean ± std, and the final network sizes.

**The main result: Moderate has the best mean test accuracy on CIFAR-100, 55.3% against 52.4% for CCS and 48.8% for EL2N, but the gap is within the spread between seeds.**

- **Moderate is the best default for now.** It is first on two of three seeds and first on average, as on CIFAR-10 in Experiment 011, where it also beat CCS and EL2N.
- **EL2N is the weakest.** It is last on average and was never the best on a seed, which matches its low ranking in Experiment 011.
- **Early width decides most of the result.** The best run of every seed widened to 64 channels right after generation 1; the method seems to matter mainly through that first choice.

**Room for improvement:** three seeds per method cannot separate a 2.9 pp difference from 5–6 pp seed variation. The search is limited by time, so the same seed and method does not repeat exactly, and the EL2N seeds 2 and 3 ran while other jobs shared the GPU, so they had fewer rollouts per search. Seed 1 CCS comes from an earlier run of the same code. Next: switch the default simulation set to Moderate, run more seeds of Moderate against CCS, and test whether forcing an early widening to 64 channels removes most of the gap between methods.

**Data:** runs in `experiments/output/train_cifar10/runs/exp016_simulation_set_methods` (`v1` for seed 1, `v2` for seeds 2 and 3, `v2/summary.json` for all nine runs) and `exp014_bigger_datasets/v2/mc2/cifar100/seed_1` for seed 1 CCS; scripts `experiments/queued/train_cifar100_exp016_simulation_set_methods.py` and `experiments/queued/train_cifar100_exp016_v2_seeds.py`; snapshot `documentation/website/data/experiments/experiment-016-simulation-set-methods.json`; charts `documentation/website/scripts/generate_experiment_016_charts.py`.
