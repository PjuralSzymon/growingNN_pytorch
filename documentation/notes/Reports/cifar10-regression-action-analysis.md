# CIFAR-10 regression: which actions the searches chose (2026-12-10)

Question: in today's regression run (final code `cf72d0a`), both seeds stayed tiny (6.2k and 5.1k parameters) and ended low (64.1% and, after 7 of 10 generations, 61.4% validation). Is something broken? This note compares the action every search chose, and the candidates it chose from, in three groups of runs.

## Runs compared

| Group | Run | Code | Search budget | Data |
| --- | --- | --- | --- | --- |
| old | Experiment 013 Phase 18, seed 1 | before the generalization work | 60 s per candidate, 5–25 min, but each candidate is measured at least once, so later searches ran up to 4 h | `growingNN_pytorch-2/experiments/output/train_cifar10/runs/exp013_action_replay/v1/mc_comparison_mc2/seed_1` |
| pre | Phase 18 rerun (Experiment 017, Part 2), seed 1 | generalization, before the review (Dec 7–8) | as old (18–54 min) | `experiments/output/train_cifar10/runs/exp019_export_regression/phase18_rerun/mc2/seed_1` |
| pre | regression check, seeds 2 and 3 | `3d61edd` (Dec 8) | 25 min wall clock | `.../phase18_rerun/regression_check/seed_2`, `seed_3` |
| today | regression script, seeds 1 and 2 | `cf72d0a` (Dec 9) | 25 min wall clock | `D:/repos/growingNN_pytorch-regression/testResults/regression/cifar10_growth/seed_1`, `seed_2` |

All runs use the same 904-parameter starter, 30 epochs per generation, Monte Carlo 2 with accuracy as the only score, 10 scoring epochs per measurement on a 10% CCS simulation set. Old planned 15 generations (the learning rate decays over 450 epochs); the others use the same 450-epoch cosine but stop after 10. Data read from each run's `board/simulations/simulation_gen_*.json` and `board/metrics/training.json`.

## The chosen action in every generation

Action, its place, and the parameters after it.

| Gen | old s1 | pre s1 | pre s2 | pre s3 | today s1 | today s2 |
|---|---|---|---|---|---|---|
| 0 | SeqConv block_conv->linear2 → 1.5k | SeqConv conv1->block_conv → 1.5k | SeqConv conv1->block_conv → 1.5k | **Widen conv1 → 10.5k** | SeqConv block_conv->linear2 → 1.5k | SeqConv block_conv->linear2 → 1.5k |
| 1 | **Widen block_conv → 12.6k** | SeqConv conv1->seq_conv_0 → 2.1k | SeqConv conv1->linear2 → 2.1k | SeqConv block_conv->linear2 → 19.8k | SeqConv conv1->seq_conv_0 → 2.1k | SeqConv seq_conv_0->linear2 → 2.1k |
| 2 | **Widen seq_conv_0 → 19.8k** | ResConv conv1->block_conv → 2.7k | ResConv conv1->block_conv → 2.7k | **Widen block_conv → 57.7k** | ResConv conv1->seq_conv_0 → 2.7k | ResConv conv1->seq_conv_1 → 2.7k |
| 3 | **Widen seq_conv_0 → 48.7k** | **Widen res_conv__0 → 5.9k** | ResConv res_conv__0->seq_conv_1 → 3.3k | SeqConv conv1->block_conv → 94.8k | SeqConv res_conv__0->linear2 → 3.3k | SeqConv seq_conv_1->linear2 → 3.3k |
| 4 | **Widen block_conv → 114.2k** | **Widen conv1 → 15.8k** | **Widen res_conv__1 → 4.5k** | **Widen seq_conv_0 → 113.6k** | ResConv seq_conv_1->seq_conv_2 → 3.9k | SeqConv conv1->seq_conv_0 → 3.9k |
| 5 | **Widen seq_conv_0 → 189.6k** | ResConv conv1->block_conv → 25.0k | ResConv conv1->block_conv → 5.1k | SeqConv seq_conv_1->block_conv → 150.7k | ResConv conv1->seq_conv_0 → 4.5k | ResConv res_conv__0->seq_conv_2 → 4.5k |
| 6 | SeqConv conv1->block_conv → 226.7k | **Widen conv1 → 86.3k** | SeqConv conv1->res_conv__2 → 5.7k | SeqConv seq_conv_1->seq_conv_2 → 187.7k | ResConv conv1->res_conv__0 → 5.0k | ResConv res_conv__0->seq_conv_2 → 5.1k |
| 7 | SeqConv conv1->seq_conv_1 → 263.7k | ResConv seq_conv_1->seq_conv_0 → 86.9k | SeqConv conv1->seq_conv_2 → 6.3k | **Widen seq_conv_0 → 225.4k** | ResConv res_conv__0->seq_conv_2 → 5.6k | running |
| 8 | **Widen seq_conv_2 → 485.5k** | SeqConv res_conv__0->linear2 → 124.0k | **Widen res_conv__0 → 12.9k** | **Widen seq_conv_3 → 447.2k** | SeqConv conv1->res_conv__3 → 6.2k | |
| 9 | Widen seq_conv_1 → 1.04M (after training ended) | | | | | |

| Run | Widen | SeqConv | ResConv | First widen | Validation after 10 generations | Parameters |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| old s1 | 7 | 3 | 0 | generation 1 | 80.9% | 486k |
| pre s1 | 3 | 3 | 3 | generation 3 | 70.7% | 124k |
| pre s2 | 2 | 4 | 3 | generation 4 | 62.3% | 13k |
| pre s3 | 5 | 4 | 0 | generation 0 | 81.6% | 447k |
| today s1 | 0 | 4 | 5 | never | 64.1% | 6.2k |
| today s2 (7 of 10) | 0 | 4 | 3 | never so far | 61.4% after 7 | 5.1k |

The final accuracy follows the number of widenings: only widening adds many parameters (×2 or ×4 channels); a new conv layer adds about 600.

## How many candidates each search had

Candidates / measurements (rollouts) / search minutes.

| Gen | old s1 | pre s1 | pre s2 | pre s3 | today s1 | today s2 |
|---|---|---|---|---|---|---|
| 0 | 14 / 20 / 14 | 14 / 24 / 18 | 14 / 129 / 26 | 14 / 179 / 25 | 16 / 108 / 26 | 16 / 109 / 26 |
| 1 | 19 / 24 / 19 | 20 / 35 / 24 | 20 / 126 / 26 | 14 / 136 / 26 | 22 / 114 / 26 | 22 / 118 / 26 |
| 2 | 17 / 20 / 17 | 27 / 44 / 29 | 26 / 125 / 26 | 19 / 88 / 27 | 30 / 107 / 27 | 30 / 120 / 26 |
| 3 | 19 / 20 / 19 | 35 / 43 / 29 | 34 / 195 / 25 | 17 / 88 / 27 | 40 / 107 / 27 | 40 / 119 / 26 |
| 4 | 16 / 16 / 25 | 31 / 36 / 30 | 45 / 228 / 26 | 23 / 84 / 27 | 49 / 113 / 27 | 49 / 117 / 26 |
| 5 | 16 / 16 / 110 | 31 / 32 / 30 | 38 / 214 / 26 | 26 / 85 / 27 | 60 / 111 / 27 | 59 / 116 / 26 |
| 6 | 15 / 15 / 62 | 39 / 39 / 38 | 45 / 205 / 26 | 34 / 78 / 28 | 69 / 112 / 27 | 70 / 114 / 27 |
| 7 | 21 / 21 / 87 | 39 / 39 / 48 | 51 / 177 / 26 | 43 / 73 / 28 | 78 / 102 / 28 | — |
| 8 | 28 / 28 / 112 | 47 / 47 / 54 | 59 / 180 / 26 | 37 / 67 / 29 | 88 / 91 / 27 | — |

## Findings

1. **Today's searches never chose a widening; that is the whole difference in size.** Old widened in 7 of 10 generations from generation 1; pre s3 in 5 of 9 from generation 0. Today's seeds made 16 small layer insertions and no widening.

2. **The same pattern already happened before the review.** Pre s2 is almost identical to today's seeds (small layers until generation 4, 12.9k parameters, 62.3%), and pre s1 stayed below 6k parameters until generation 3. Before the review, 1 of 3 seeds grew large early; today 0 of 2. The problem is older than the review commits; the review may have made it more likely, but two seeds cannot show that.

3. **The candidate list grows much faster now, and most new candidates are small layers.** Old had 14–28 candidates in every search, because widening adds no new insertion places. A run that inserts layers gets more places with every insertion: today's searches went from 16 to 88 candidates (pre s2: 14 to 59). Since `d9808b4` (Dec 9) WidenConv also offers larger kernels (5×5, 7×7) and group changes, so 6 widen candidates at generation 0 instead of 4, and only 2 of them (channels ×2, ×4) add many parameters.

4. **Fewer measurements per candidate as the list grows.** The 25-minute budget gives 100–120 measurements: 7 per candidate at generation 0, 1–2 at generation 8 (85 of 88 candidates measured once). Today's searches also measured only about half as often as pre s2 in the same 25 minutes at the same network size (107–120 against 125–228). The slowdown is not explained yet.

5. **Scores of all candidate types lie within 1–3 points.** Example, generation 1: old scored "widen block_conv to 32 channels" 0.510 against 0.499 for the best residual conv layer and chose it; today the same widening scored 0.443–0.461 against 0.489 for a new conv layer. With 10-epoch measurements on 4,500 images the differences are about the size of the measurement noise, so the pick among types is close to a draw; with more small-layer candidates in the list, a small layer is the likely winner, and every small layer adds more small-layer candidates.

6. **A broken candidate: the exact block duplicate around `conv1`** (`Residual Block: duplicate conv1 nary_add`, new in `cf72d0a`) scores exactly 0.100, chance level, in every search from generation 3 on. The copy's last layers start at zero, so this candidate apparently cannot learn at all (both sides of its new units zero, or a dead gradient path). It was never chosen, but it is a bug in the new duplicate.

## What changed in growingnn between the pre-review runs and today

`git diff 3d61edd cf72d0a -- growingnn` (43 files). Changes that can affect what the CIFAR-10 search chooses:

- `d9808b4`: WidenConv also offers larger kernels and fewer groups (more widen candidates, most of them small).
- `06af924`: AddNeurons and WidenConv grow with the quasi-identity again, as the old code did; the pre-review runs used the default initialization with zero outgoing weights.
- `cf72d0a`: exact block duplicates (the 0.100 candidate above); more DelLayer candidates (not offered here: shrinking is off).
- The Monte Carlo 2 search itself only got renamed settings (`mcts_rollout_depth`, `mcts_ucb1_c`); the scoring did not change.

## Limitations

- One old seed, three pre-review seeds, two today. Seed variation is large (pre seeds end between 62% and 82%).
- The groups do not have identical search budgets (see the first table), so the old run measured each candidate fewer times but searched for much longer on large networks.
- Today's seed 2 is still running (7 of 10 generations).

## Follow-up (same day): the widening breaks the network

**Candidates.** Mean candidates per search: old 18.9; pre 31.4, 36.9, 25.2; today 50.2 and 40.9. Widen-channels candidates are generated in every search (4 at generation 0, up to 20), plus 5–6 kernel/group widenings per search today.

**Scores.** Best widen-channels score minus best new-layer score, mean over generations: old +0.02 points (widening best in 7 of 10 searches); pre −0.29, −0.29, −0.92 (best in 3, 2, 3 of 9); today −1.47 and −1.15 (best in 0 of 9 and 1 of 7).

**Probe** (`scratchpad/actions/widen_probe_any.py`, CPU, the same starter trained 4 epochs on 3,000 images, each version's own candidates):

| Code | Widen channels: output change | Accuracy right after widening | New conv layer: output change |
| --- | --- | --- | --- |
| old (`growingNN_pytorch-2`, main) | 0.000 | 26.0% → 26.0% | 0.000 |
| pre-review (`3d61edd`) | 0.000 | 28.6% → 28.6% | 0.000 |
| today (`cf72d0a`) | 1.062 (mean absolute logit change) | 27.1% → **12.4%** | 0.000 |

Today's WidenConv (`06af924`, "grow layer outputs with the quasi-identity, as main did") throws away what the network learned: right after the action it is near chance level. Old and pre-review widenings kept the output exactly. Every widen candidate therefore starts its 10 scoring epochs from a broken network and scores 1–3 points lower than the new layers, so the search no longer chooses it. This is a bug we introduced, not only a harder choice among more candidates. `AddNeurons` was changed in the same commit and should be checked the same way.

**Block duplicate around `conv1`** (`scratchpad/actions/duplicate_bug.py`): on the rebuilt generation-3 network it changes the output by up to 7.3 (it is not exact for a region that ends in an `nary_add`), and its first five new parameters get zero gradient. In the search it scores exactly 0.100: consistent with a non-finite loss, which `gradient_descent` skips batch by batch, so the candidate never trains (not confirmed on the GPU run's weights).

## Fix (same day): conv channel widening keeps the output again

**Root cause.** `06af924` says "grow layer outputs with the quasi-identity, as main did". On main only the linear layers (`AddNeurons`, `DelNeurons`) used the quasi-identity. Main's `WidenConv` rescaled first and then overwrote the result (`_keep_old_weights_and_zero_new_inputs` in `layer_resize.py`): old weights kept, new channels with the default initialization, zero weights where they are read. `06af924` put the quasi-identity on conv widening too. Two things go wrong there:

1. **The network's output breaks in evaluation mode.** For 8 → 16 channels `get_reshsper(8, 16)` has two entries of 0.5 per old channel, and the same matrix is used on the layer's output side and on the readers' input side. Every new channel is half an old one, while BatchNorm keeps the statistics of the full-size channel. In training mode BatchNorm uses the batch statistics, so the output is unchanged (measured change 0.000); in evaluation mode it is wrong (mean logit change 1.0–1.7, accuracy 34.8% → 11.5%). Without BatchNorm the readers get half the signal (2 copies × 0.5 × 0.5).
2. **The new channels are copies and stay copies.** Growing by a whole factor, each pair of new channels has the same incoming and the same outgoing weights, so both get the same gradient. After 10 epochs the pairs are still bit-identical (largest difference 0.0): 16 channels, 8 different features. Growing 4 times, half of the new channels start with zero weights on both sides.

**Probe** (`scratchpad/widen_fix/variants.py`, CPU, the starter trained 30 epochs on 10,000 images, then each candidate trained 10 epochs on 4,000 images as the search does; mean of 5 data orders; validation accuracy on 2,000 images):

| Initialization | Output change (eval) | Accuracy right after | 8 → 16: mean of last 2 epochs | 8 → 32: mean of last 2 epochs |
| --- | --- | --- | --- | --- |
| no action | | 34.8% | 37.8% | 37.8% |
| quasi-identity as in `cf72d0a` | 1.669 | 11.5% | 36.9% | 38.2% |
| quasi-identity, output side averaged (exact copies, readers split) | 0.000 | 34.8% | 39.5% | 42.2% |
| old weights kept, new channels default, zero readers (main, and the fix) | 0.000 | 34.8% | 40.1% | 41.2% |

With 5 data orders the two exact rows are not different from each other; the `cf72d0a` row is 1–4 points below them, the same size as the gap in the regression searches (−1.2 and −1.5 points).

**A whole generation after widening 8 → 16** (`scratchpad/widen_fix/long.py`, 40 epochs on the 10,000 images, mean of 3 data orders):

| Initialization | Training accuracy | Validation accuracy |
| --- | --- | --- |
| no action | 48.1% | 46.1% |
| quasi-identity as in `cf72d0a` | 48.8% | 46.6% |
| quasi-identity, output side averaged (exact copies, readers split) | 48.5% | 46.3% |
| old weights kept, new channels default, zero readers (main, and the fix) | 51.9% | 49.4% |

The copies add nothing: both quasi-identity rows end where the network without the action ends, with 3.3 times the parameters (2,960 against 904). The fix gains 3.3 points. The 10-epoch score above does not show this; the difference appears with longer training.

**Fix** (not committed yet): `WidenConv` with `channels` calls the new `add_features_to_layer_output` (`LayerOutputResizer.add_features`): old weights kept, new channels from the convolution's default initialization, zero weights where they are read, BatchNorm values 1, 0, 0, 1. This is the growth code removed in `06af924`, back beside the quasi-identity rescaling, which `AddNeurons` and `DelNeurons` still use. The seed for the new channels' random weights is back as the fourth parameter, so replaying an action gives the same weights. One addition: per-feature weights on the way (a depthwise convolution's kernels) also get their layer's default initialization; with zero kernels and zero readers the new channels could never learn.

Checked on CPU: output change 0.000 in evaluation and training mode (unit tests through BatchNorm, residual sums, dropout, a depthwise convolution and the classifier); in the first probe (`widen_probe_any.py`) accuracy right after widening is 27.1% → 27.1% (was 27.1% → 12.4%); unit suite 766 passed, 5 skipped. Not checked yet: the regression on the GPU, which is the proof that the searches choose widening again.

**GPU check of the fix** (2026-12-10 20:01–21:03, `scratchpad/widen_fix/gpu_check.py`: the regression script's seed 1 with 3 generations instead of 10, run from the working tree with the uncommitted fix; not a regression result):

| Search 0 (904-parameter starter, the same 16 candidates) | `cf72d0a` seed 1 | with the fix |
| --- | ---: | ---: |
| best widening to 32 channels | 0.431 | 0.462 |
| best widening to 16 channels | 0.428 | 0.448 |
| best new conv layer | 0.451 | 0.452 |
| chosen | new conv layer → 1.5k | widen `conv1` to 32 channels → 10.5k |

Search 1 (the 10.5k network) chose a new conv layer (0.560; best widening 0.535) → 19.8k. Pre-review seed 3, the best pre-review run, made the same two choices (widen `conv1` → 10.5k, then a conv layer → 19.8k; its search 1: best layer 0.556, best widening 0.515).

| Validation accuracy after generation | 0 | 1 | 2 |
| --- | ---: | ---: | ---: |
| with the fix, seed 1 | 43.9% (0.9k) | 49.0% (10.5k) | 61.0% (19.8k) |
| `cf72d0a`, seed 1 | 44.4% (0.9k) | 49.8% (1.5k) | 48.5% (2.1k) |
| `cf72d0a`, seed 2 | 47.4% (0.9k) | 45.7% (1.5k) | 45.1% (2.1k) |
| pre-review, seed 3 | 44.5% (0.9k) | 52.4% (10.5k) | 62.3% (19.8k) |
| old code, seed 1 | 43.5% (0.9k) | 45.6% (1.5k) | 59.8% (12.6k) |

One seed and three generations: the search chooses widening again and the run follows the good pre-review run so far. The full regression (10 generations, seeds 1, 2 and 3) was started on 2026-12-10 at 22:47 (Task Scheduler task "growingnn CIFAR-10 regression fix"; two earlier starts at 21:44 and 21:52 ended early, the second when the Claude app restarted) from the frozen copy `D:/repos/growingNN_pytorch-regression`, now at `2eeaa63` plus the uncommitted fix; results, logs and the applied diff (`fix_on_2eeaa63.diff`) are in its `testResults/regression_fix/`. The runs with the bug stay in `testResults/regression/`.

## AddNeurons: the quasi-identity stays (measured 2026-12-10, CPU, nothing changed)

`AddNeurons` still rescales with the quasi-identity, as main did. The CIFAR-10 regression offers no `AddNeurons` candidate (0 of 452 in seed 1), so it does not affect that result; on TinyStories it is the main action (14 of 19 in Experiment 017). Two initializations compared: the quasi-identity, and the growth `WidenConv` now uses (old weights kept, new neurons default, zero readers).

**TinyStories starting network of Experiment 017** (width 8, conv + mlp, 16,880 parameters, trained 3,000 steps to validation loss 3.788; `scratchpad/add_neurons/lm_probe.py`; "scoring" is 78 steps on 5,000 windows as a search does, "600 steps" is 76,800 windows; mean of 2 data orders; no action: 3.784 and 3.780):

| Width that grows | Ratio | Initialization | Loss right after | After scoring | After 600 steps |
| --- | ---: | --- | ---: | ---: | ---: |
| conv mixer (inner) | 1.5 | quasi-identity | 3.901 | 3.790 | 3.777 |
| | 1.5 | zero readers | 3.788 | 3.784 | 3.779 |
| | 2.0 | quasi-identity | 3.967 | 3.785 | 3.773 |
| | 2.0 | zero readers | 3.788 | 3.781 | 3.761 |
| mlp (inner) | 1.5 | quasi-identity | 4.259 | 3.786 | 3.776 |
| | 1.5 | zero readers | 3.788 | 3.783 | 3.779 |
| | 2.0 | quasi-identity | 4.740 | 3.788 | 3.777 |
| | 2.0 | zero readers | 3.788 | 3.785 | 3.779 |
| residual stream (17k → 25k / 34k parameters) | 1.5 | quasi-identity | 3.858 | 3.806 | **3.603** |
| | 1.5 | zero readers | 4.685 | 3.886 | 3.798 |
| | 2.0 | quasi-identity | 3.788 | 3.807 | **3.623** |
| | 2.0 | zero readers | 4.912 | 3.888 | 3.792 |

- **Residual stream: the quasi-identity is much better** (3.60–3.62 against 3.79–3.80, which is no better than no action). RMSNorm averages over the stream, so new features with zero readers still change every old feature: the loss jumps to 4.7–4.9. The quasi-identity keeps the stream's statistics (doubling is exact: 3.788).
- The gain is real capacity, not a larger effective learning rate: no action with the learning rate doubled ends at 3.811 (`lm_controls.py`). After doubling, the copies separate here: the embedding has 8 different directions right after and 12 after 600 steps.
- **Inner widths: no difference after training** (within 0.01). The quasi-identity raises the loss right after (3.90–4.74); the 78 scoring steps bring it back.

**Plain dense network** (Fashion-MNIST, 784-12-12-10, no norm, 84.3%; `dense_probe.py`; mean of 3 data orders; no action after 20 epochs: 84.4%):

| Layer | Ratio | Initialization | Right after | After 20 epochs | Pairs still exact copies |
| --- | ---: | --- | ---: | ---: | ---: |
| first | 1.5 | quasi-identity | 84.1% | 85.1% | |
| first | 1.5 | zero readers | 84.3% | 85.2% | |
| first | 2.0 | quasi-identity | 83.5% | 84.9% | 12 of 12 |
| first | 2.0 | zero readers | 84.3% | 85.7% | 0 |
| second | 1.5 | quasi-identity | 84.0% | 84.6% | |
| second | 1.5 | zero readers | 84.3% | 84.6% | |
| second | 2.0 | quasi-identity | 84.1% | 84.4% | 12 of 12 |
| second | 2.0 | zero readers | 84.3% | 84.6% | 0 |

- Ratio 1.5: the same result either way. Ratio 2.0 on a width with no norm across it: the quasi-identity leaves every pair an exact copy after 20 epochs, as with the convolutions, and gains less.

**Conclusion.** Which initialization is right depends on what reads the width. Where a norm averages over the grown width (the residual stream of a language model), the quasi-identity is clearly better. Where nothing or only a per-feature norm (BatchNorm) reads it, zero readers keep the output exactly and avoid copies; the difference shows only when growing by a whole factor. `AddNeurons` is not changed. Open: the whole-factor case of `AddNeurons` (ratio 2.0) on widths without a norm across them, and four language-model tests (`test_widths_that_no_norm_reads_grow_without_changing_the_output`) that still expect the pre-`06af924` exact output from `AddNeurons` (they need `transformers`, so CI skips them). The same limit applies the other way to the `WidenConv` fix: a convolution whose channels a LayerNorm or RMSNorm averages over would not keep its output exactly.

## Next checks

1. Rerun the regression with `ACTIONS_ENABLE_WIDEN_CONV_KERNEL` and `ACTIONS_ENABLE_WIDEN_CONV_GROUPS` off: if the seeds widen again, the new candidates are the cause.
2. Find why a measurement now takes about twice as long as on Dec 8 (the py-spy profile of today's run will show it).
3. Fix the exact block duplicate around `conv1` so it can learn (and add a test that its new units get gradients).
4. Look at the noise: measure one generation's candidates several times each and compare the spread with the score differences between types.
