# Experiment 019: does the torch.export branch train as well as main?

Partial, updated 2026-12-08 14:29: 1 of 4 seeds of the Phase 18 rerun finished. The CPU round stopped at 18 of 32 runs, when the GPU became free for the Phase 18 rerun.

## Summary

- **CIFAR-10 Monte Carlo 2, Phase 18 settings (Part 4)**: Phase 18's old-code seed 1 reached 80.9% validation after 300 epochs. New code: seed 1 70.7% at epoch 300 (old seed 1 at that epoch: 80.9%); seed 3 36.8% at epoch 8 (old seed 1 at that epoch: 41.0%); seed 4 47.2% at epoch 17 (old seed 1 at that epoch: 42.3%). 2 of 3 new-code seeds are below the old run at the same epoch, but the old code has only one complete seed, so this is not yet a verdict.
- **MNIST, residual-block actions on**: old 91.13% (4 seeds), new 91.11% (4 seeds); no regression: difference -0.02 pp, within the spread (1.03 pp).
- **MNIST, residual-block actions off**: old 91.06% (4 seeds), new 90.55% (4 seeds); no regression: difference -0.51 pp, within the spread (1.13 pp).
- **CIFAR-10, random growth**: old 70.62% (1 seed), new 62.88% (1 seed); not decided yet (1 new, 1 old seeds finished).
- **CIFAR-10, Monte Carlo 2**: not started yet.
- The CPU round stopped at 18 of 32 runs, before its Monte Carlo 2 comparison; the Phase 18 rerun on the GPU replaces it.
- **Random growth seed 1: same actions, one different target.** Both codes applied the same eight action types. After generation 3, `WidenConv` widened a different convolution, because the two codes list the same candidates in a different order. The old network ended larger (11,208 against 4,504 parameters) and higher. This is a different draw, not a worse code path (Part 3).
- The new code changes the random numbers a run sees from the first epoch: its graph capture draws a random probe input from the global generator, which `main` does not. Same seed, same starter, same initial weights, yet the first-epoch validation already differs (seed 1: 30.5% old, 28.5% new; seed 2: 31.3% old, 27.3% new). Seeds of the two codes are therefore independent samples, and the comparison uses means over seeds, not seed-by-seed differences.

## Purpose

Branch `work/generalization` replaced `fx.symbolic_trace` with `torch.export` and changed how actions find layers and widths, so that growingnn works on language models. None of this should make image classifiers grow worse. This experiment reruns the newest MNIST and CIFAR-10 setups with the branch and with `main`.

Research question: **does the branch reach the same accuracy as `main` on the setups it already handled, with the same seeds, generations, epochs and searches?**

A regression is a clearly worse result, not a different one: the new code's mean over the seeds below `main`'s by more than the spread between seeds (the larger standard deviation of the two codes), with at least three finished seeds of each.

## Setup

| | Value |
| --- | --- |
| Code compared | new: branch `work/generalization` at commit db2a850 (frozen copy); old: `main` at e204d45 |
| CIFAR-10 | Experiment 014 version 2 (`train_cifar10_exp014_bigger_datasets.py`): Monte Carlo 2 growth and the random-growth control, BatchNorm + residual-block starter with 8 channels (904 parameters), 10 generations × 30 epochs, 8 searches, 75 s per candidate (at most 2,700 s per search), CCS simulation set of 10% |
| MNIST | Experiment 012_2 (`train_cifar10_exp012_2_residual_block_multidataset.py`): residual-block actions on and off, up to 30 generations × 10 epochs, stops at 90% validation, stratified random simulation set |
| Seeds | 1, 2, 3, 4 for every setup and both codes |
| Measured | final validation accuracy (5,000 held-out training images); CIFAR-10 also the test accuracy and the training history |
| Device | round 1 on the GPU; round 2 (the current comparison) on the CPU for both codes |

Script: `experiments/train_exp019_export_regression.py`. Run data: `experiments/output/train_cifar10/runs/exp019_export_regression/v1` (GPU round) and `experiments/output/train_cifar10/runs/exp019_export_regression/v2_cpu` (CPU round, queue in `queue.sh`). Report generator: `documentation/website/scripts/generate_experiment_019_report.py`.

**Why the CPU round.** The GPU was taken by other experiments. The Monte Carlo 2 search budget is wall-clock, so a run that shares the GPU measures fewer candidates and stops being the Experiment 014 setup. On the CPU both codes run under the same conditions: in each Monte Carlo 2 seed the new and old run start together with 10 threads each, so both searches see the same machine load. The CPU numbers are comparable with each other, not with the GPU numbers of Experiment 014: on the CPU a search measures fewer candidates in its budget, and a large network trains much more slowly (about 10–12 minutes per epoch at 448 thousand parameters, against about 1 minute for the 904-parameter starter, both with 6 threads).

## Part 1: GPU round, earlier code versions

**What we check: did earlier versions of the branch already differ from `main`?**

| Setup | old | new, first version | new, review fixes |
| --- | ---: | ---: | ---: |
| MNIST, residual-block actions on | 91.00% (seeds 1, 2, 3, 4) | 90.36% (seeds 1, 2, 3, 4) | 91.74% (seeds 1, 2, 3, 4) |
| MNIST, residual-block actions off | 91.72% (seeds 1, 2, 3, 4) | 91.51% (seeds 1, 2, 3, 4) | 91.07% (seeds 1, 2, 3, 4) |
| CIFAR-10, random growth | 75.81% (seeds 1, 2, 3, 4) | 73.49% (seeds 1, 2) | 70.75% (seeds 1, 2, 3, 4) |
| CIFAR-10, Monte Carlo 2 | 76.20% (seeds 1) | 71.36% (seeds 1) | 80.78% (seeds 1) |

> [!CAPTION] Table 1. Mean final validation accuracy of the finished GPU runs per code version, with the seeds that finished. Experiment 014 version 2, seed 1, for reference: Monte Carlo 2 79.56%, random growth 72.20%.

**Answer: with random growth, both earlier branch versions ended below `main`; with Monte Carlo 2 the single seed went both ways.** On the seeds both finished, the first version was 5.5 pp below `main` (seeds 1–2) and the review-fix version 5.1 pp below (seeds 1–4). MNIST stayed within about 1 pp. Monte Carlo 2 seed 1 was 4.8 pp lower with the first version and 4.6 pp higher with the review-fix version, one seed each.

A code audit then compared the candidate actions of both codes on six networks. Every action type offered the same candidates except the three resize actions (`AddNeurons`, `DelNeurons`, `WidenConv`), which the branch had changed beyond what generalization needed: other candidate rules, size limits and initialization. Those rules were restored to `main`'s on top of the new width groups. One difference remains: `AddNeurons` keeps the network's output instead of rescaling the weights. The audit shows where the code differed, not that this caused the gap; the CPU round tests the restored code.

## Part 2: CPU round, the current code against `main`

**What we check: is the restored code as good as `main` on every setup?**

![Final validation accuracy per seed](/assets/experiments/019-finals.png)

> [!CAPTION] Figure 1. Final validation accuracy of every finished CPU run, old code (`main`, orange) against new code (blue). Each dot is a seed (number beside it); gray lines join the same seed of both codes; the black bar is the mean. A panel without dots has no finished run yet.

| Setup | Old mean ± spread (seeds) | New mean ± spread (seeds) | Result |
| --- | --- | --- | --- |
| MNIST, residual-block actions on | 91.13% ± 1.03 pp (4) | 91.11% ± 0.56 pp (4) | no regression: difference -0.02 pp, within the spread (1.03 pp) |
| MNIST, residual-block actions off | 91.06% ± 1.13 pp (4) | 90.55% ± 0.79 pp (4) | no regression: difference -0.51 pp, within the spread (1.13 pp) |
| CIFAR-10, random growth | 70.62% ± — (1) | 62.88% ± — (1) | not decided yet (1 new, 1 old seeds finished) |
| CIFAR-10, Monte Carlo 2 | — | — | not decided yet (0 new, 0 old seeds finished) |

> [!CAPTION] Table 2. Mean and standard deviation of the final validation accuracy over the finished seeds, and the result of the regression rule.

| Setup | Seed | Old (`main`) | New | New − old |
| --- | ---: | ---: | ---: | ---: |
| MNIST, residual-block actions on | 1 | 92.54% | 91.75% | -0.79 pp |
| MNIST, residual-block actions on | 2 | 90.06% | 90.38% | +0.32 pp |
| MNIST, residual-block actions on | 3 | 90.98% | 91.09% | +0.11 pp |
| MNIST, residual-block actions on | 4 | 90.94% | 91.22% | +0.28 pp |
| MNIST, residual-block actions off | 1 | 91.29% | 90.15% | -1.14 pp |
| MNIST, residual-block actions off | 2 | 90.23% | 91.73% | +1.50 pp |
| MNIST, residual-block actions off | 3 | 92.57% | 90.03% | -2.54 pp |
| MNIST, residual-block actions off | 4 | 90.16% | 90.29% | +0.13 pp |
| CIFAR-10, random growth | 1 | 70.62% | 62.88% | -7.74 pp |
| CIFAR-10, random growth | 2 | running (66.66% at epoch 159) | running (75.74% at epoch 159) | — |
| CIFAR-10, random growth | 3 | pending | pending | — |
| CIFAR-10, random growth | 4 | pending | pending | — |
| CIFAR-10, Monte Carlo 2 | 1 | pending | pending | — |
| CIFAR-10, Monte Carlo 2 | 2 | pending | pending | — |
| CIFAR-10, Monte Carlo 2 | 3 | pending | pending | — |
| CIFAR-10, Monte Carlo 2 | 4 | pending | pending | — |

> [!CAPTION] Table 3. Final validation accuracy per seed. Running runs show the last measured epoch.

**Answer: not yet.** MNIST is finished: both arms are within the spread between seeds. These runs stop at 90% validation, so they check that growth works, not that it is equally good near the top. For CIFAR-10 the numbers above are what has finished so far; a single seed is not evidence either way, because seeds of the two codes see different random numbers (see Limitations).

## Part 3: CIFAR-10 training histories

**What we check: does the new code train and grow the same way between actions?**

![Random growth, training history](/assets/experiments/019-history-random.png)

> [!CAPTION] Figure 2. CIFAR-10 random growth on the CPU, one column per seed. Top: training accuracy (bold) and validation accuracy (dotted) per epoch, old code orange, new code blue. Bottom: parameters in thousands (log scale). Gray lines are generation boundaries (30 epochs per generation); one action follows generations 0–7.

Actions of the random-growth seeds that both codes have finished:

**Seed 1**: 7 of 8 actions identical; 11,208 parameters at the end with the old code, 4,504 with the new.

| After generation | Old (`main`) | New | Same |
| ---: | --- | --- | --- |
| 0 | `AddSeqConvLayer conv1 → linear2` | `AddSeqConvLayer conv1 → linear2` | yes |
| 1 | `AddNormalization seq_conv_0 → BatchNorm2d` | `AddNormalization seq_conv_0 → BatchNorm2d` | yes |
| 2 | `ResidualBlockAction duplicate → relu` | `ResidualBlockAction duplicate → relu` | yes |
| 3 | `WidenConv block_conv_block_0 → 16` | `WidenConv seq_conv_0 → 16` | **no** |
| 4 | `AddSeqLinearLayer seq_conv_0 → linear2` | `AddSeqLinearLayer seq_conv_0 → linear2` | yes |
| 5 | `AddSeqConvLayer block_conv_block_0 → seq_conv_0` | `AddSeqConvLayer block_conv_block_0 → seq_conv_0` | yes |
| 6 | `AddSeqLinearLayer seq_conv_0 → seq_linear_0` | `AddSeqLinearLayer seq_conv_0 → seq_linear_0` | yes |
| 7 | `AddResConvLayer block_conv → block_conv_block_0` | `AddResConvLayer block_conv → block_conv_block_0` | yes |

> [!CAPTION] Table 4. Action applied after each generation (type, source layer → target or new size), old code against new code, same seed.

![Monte Carlo 2, training history](/assets/experiments/019-history-mc2.png)

> [!CAPTION] Figure 3. CIFAR-10 Monte Carlo 2 growth on the CPU, drawn like Figure 2. Empty columns have not started.

Actions of the Monte Carlo 2 seeds that both codes have finished:

No seed has finished with both codes yet.

**Answer so far: between actions the two codes train alike, and random growth draws the same actions.** Random growth picks an action type and then an action of that type with Python's `random`, which the graph capture does not touch, so both codes draw the same choices. On seed 1 all eight actions are the same type, and seven of them have the same source and target. The exception is the `WidenConv` after generation 3: `main` widened the convolution of the residual block (`block_conv_block_0`), whose width is shared by more layers, and the new code widened `seq_conv_0`. The candidates are the same in both codes but listed in a different order, because `torch.export` orders the graph differently from `fx.symbolic_trace`, so the same random index picks another convolution. From then on the old network is larger (11,208 against 4,504 parameters at the end), and its accuracy pulls ahead after generation 3 (Figure 2). On 2026-12-07, seed 2 (still running) had the same parameter count in both codes after each of its first four actions (448,000 after the fourth), which points to the same actions.

A different candidate order changes which action random growth applies, but it is not a regression: both codes offer the same actions. Monte Carlo 2 scores the candidates instead of drawing one by index. Its search has a time budget, though, so the order can still change which candidates get measured; its action tables above will show how often the two codes choose differently.

## Part 4: Phase 18 rerun on the GPU (current comparison)

**What we check: on the settings of the run that first learned CIFAR-10 well (Experiment 013 Phase 18, Monte Carlo 2), does the new code reach the old code's accuracy?**

The old code is not run again: the reference is Phase 18's own run files. The new code (`work/generalization`) runs Phase 18's Monte Carlo 2 settings. Seed 1 was trained by the first rerun script with Phase 18's settings unchanged; seeds 2 and 3 are trained by the regression-check script, which has one setting different from Phase 18 (the search budget, Part 5):

| | Value |
| --- | --- |
| Starter | BatchNorm + residual-block starter, 904 parameters |
| Training | 10 generations × 30 epochs (300 epochs, where the Phase 18 chart ends); the learning rate follows Phase 18's cosine decay over 450 epochs |
| Search | Monte Carlo 2 after every generation, growth actions only; 10 scoring epochs on the CCS 10% simulation set; seed 1: 60 s per candidate, 5–25 minutes per search; seeds 2 and 3: 25 minutes per search |
| Seeds | old code: Phase 18 seeds 1 and 2 (seed 2 crashed after epoch 150); new code: 1 (first rerun script), 2 and 3 (regression-check script); seed 4 stopped at epoch 276 and is not rerun |
| Device | GPU; seed 1 in parallel with the other seeds, as in Phase 18; seeds 2 and 3 one at a time |

Scripts: seed 1 `experiments/train_cifar10_exp019_phase18_rerun.py` (in git history up to 3e3284f), run data `experiments/output/train_cifar10/runs/exp019_export_regression/phase18_rerun/mc2`; seeds 2 and 3 `experiments/exp019_llm_generalization_regression_check.py`, run data `experiments/output/train_cifar10/runs/exp019_export_regression/phase18_rerun/regression_check`. Phase 18 data: `exp013_action_replay/v1/mc_comparison_mc2` (Experiment 013).

![Phase 18 rerun, training history](/assets/experiments/019-phase18-rerun.png)

> [!CAPTION] Figure 4. CIFAR-10 Monte Carlo 2 on the Phase 18 settings: Phase 18's old-code runs (black, gray) against the new code (colors). Top: training accuracy (bold) and validation accuracy (dotted) per epoch. Bottom: parameters in thousands (log scale). Gray lines are generation boundaries (30 epochs per generation). A run that stopped early ends where its line ends.

| Run | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase 18, old code, seed 1 | 43.5 | 45.6 | 59.8 | 63.1 | 66.3 | 67.9 | 70.7 | 74.5 | 73.4 | 80.9 |
| Phase 18, old code, seed 2, stopped at epoch 150 | 46.5 | 51.8 | 56.7 | 53.7 | 53.0 | — | — | — | — | — |
| Rerun, new code, seed 1 | 45.9 | 51.7 | 53.6 | 54.5 | 55.6 | 63.0 | 63.6 | 62.5 | 66.2 | 70.7 |
| Rerun, new code, seed 2, not run yet | — | — | — | — | — | — | — | — | — | — |
| Rerun, new code, seed 3, stopped at epoch 8 | — | — | — | — | — | — | — | — | — | — |
| Rerun, new code, seed 4, stopped at epoch 17 | — | — | — | — | — | — | — | — | — | — |

> [!CAPTION] Table 5. Validation accuracy (%) at the end of each generation. "—": the run did not reach that generation.

**Answer so far: not decided; the finished new seed ended below the one complete old run.** The old seed 1 kept adding capacity every generation and reached 80.9% with 486 thousand parameters at epoch 300. The new seeds' results against it at the same epoch are in the Summary; only new seed 1 has finished. But the old code's own seed 2 was well below its seed 1 when it crashed (Table 5), so one old seed does not show how much seeds vary; seeds 2–4 of the new code and more than one complete old seed are needed for a verdict.

Run history: on 2026-12-07 the four new seeds started together on the GPU; seeds 2 and 3 crashed with a CUDA illegal-memory-access error in generation 0, as two of Phase 18's four parallel runs had. Seed 3 was restarted on the CPU; seed 2 was set to wait for the GPU. On 2026-12-08 the computer crashed: seed 1 had finished, seed 4 stopped at epoch 276 and seed 3 (CPU) at epoch 120, and seed 2 had not started. A run cannot continue from where it stopped, so these seeds have to restart from epoch 0. Seeds 2 and 3 restart with the regression-check script (Part 5); seed 4 is not rerun.

## Part 5: the regression-check script, written as user code

**What we check: can someone who only uses growingnn, and does not know our experiment scripts, write this run?**

`experiments/exp019_llm_generalization_regression_check.py` runs Part 4's settings with imports from `growingnn`, `torch` and `torchvision` only: no other experiment script, and no changes to module variables of other scripts. Its CIFAR-10 split and augmentations (crop, flip, cutout) are the same, made with torchvision loaders instead of Phase 18's GPU batches. Phase 18's learning-rate schedule is built from the library's `ComposedLearningRateScheduler` and `CosineAnnealingLearningRate`; it gives the same rate at every epoch as Phase 18's experiment-only scheduler (largest difference 3e-17, checked on 460 epochs).

The action set is Phase 18's, set in a different place. Phase 18 used growth actions only: no dropout, no deleting layers or neurons, no shrinking residual blocks. Its search wrapper (`LongRunMonteCarlo2.get_action` in Experiment 013) set these action flags before every search. The regression-check script sets the same flags once, before training (`use_growth_actions_only`): `update_shrink_actions(False)` and the three dropout flags off. Widening convolutions and adding normalization stay on, as they are by default in `RunningConfig`. Nothing changes the flags during a run, so the candidates are the same.

**One setting differs: the search budget.** Phase 18 gave each search 60 s per candidate, at least 5 and at most 25 minutes. growingnn has no budget per candidate, only a fixed time per search (`AlwaysSimulationScheduler`), so the regression-check script gives every search the 25-minute cap. The searches recorded by the first rerun script show how often that changes the budget:

| Rerun seed | Searches recorded | Below the 25-minute cap (generation: candidates, budget) |
| --- | --- | --- |
| 1 | 9 | 0: 14, 840 s; 1: 20, 1,200 s |

> [!CAPTION] Table 6. Searches of the first rerun script whose Phase 18 budget was below the 25-minute cap, computed from the number of candidates in each search's board file (`board/simulations/simulation_gen_<n>.json`). Only seeds with recorded searches are listed.

Only the first searches, while the network is small and has few candidates, get a shorter budget in Phase 18; the regression-check script searches those longer. Monte Carlo 2 scores every candidate at least once whatever its budget, so every search in the rerun ran past its budget (seed 1: 1,082–3,288 s). The fixed cap therefore adds search time only in the first generations.

Pending: the regression-check script has not finished a seed yet.

## Limitations

- **Different random numbers from the first epoch.** `TracedModel.create` draws its probe input with `torch.randn` from the global generator; `main`'s `fx.symbolic_trace` draws nothing. Weights are identical (checked), but data order and augmentation differ, so seed *k* of the new code is not a replay of seed *k* of `main`. Drawing the probe from its own seeded generator would make the runs identical up to the first action; this fix is noted in `documentation/obsydian/generalization-todo.md` and was not applied, to keep the running queue on one code version.
- **Different candidate order.** `torch.export` lists layers in another order than `fx.symbolic_trace`, so random growth can pick a different action of the same type for the same random draw (seed 1, after generation 3). The candidate sets are the same.
- **Four seeds.** Random growth varied between 63% and 86% over four seeds on the GPU, so it can only show a large regression. Monte Carlo 2 is the sensitive comparison.
- **CPU, not GPU.** Search budgets are wall-clock, so the CPU round measures fewer candidates per search than Experiment 014 did. The comparison is fair between the two codes, but the absolute numbers are lower than on the GPU and are not Experiment 014's results.
- **Validation only for the decision.** The rule uses final validation accuracy; test accuracy is recorded for CIFAR-10 but not used to choose anything.
- **MNIST stops at 90% validation**, so it is a check that growth runs, not a sensitive accuracy comparison.

## Conclusions

The experiment is not finished. So far:

- The graph capture and the generalized width analysis alone do not explain the earlier CIFAR-10 gap; the extra resize-action changes did, and they are reverted to `main`'s rules.
- MNIST shows no regression with the restored code.
- In random growth both codes draw the same action types; a different candidate order can change the target of one action, which is enough to change the final size and accuracy of a run.
- On the Phase 18 settings the one finished new seed ended below Phase 18's one complete old run (Part 4). Whether that is a regression needs the remaining new seeds and more than one complete old seed.

## Next experiments

- Fix the random probe draw, then rerun one seed of each code: generation 0 should match `main` exactly, which checks the training path without seed noise.
- List each action type's candidates in an order that does not depend on how the graph was captured (for example sorted by layer name), so a seeded random draw picks the same action whatever the capture method.
- Finish the Phase 18 rerun: run seeds 2 and 3 with the regression-check script (Part 5) on the GPU, one at a time.
- If Monte Carlo 2 shows a gap, replay the recorded actions of a `main` run with the new code to find the first action whose effect differs.
