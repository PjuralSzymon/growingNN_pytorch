# Experiment 022 design: do the action changes make growth better?

Status: **design only, nothing run** (2026-11-27). Compares branch `work/new-action-LORA` (the new code) with `main` at `92c7b97` (the old code). Sections 1–10 are the full design (about 47–76 GPU hours); **section 11 is the 24-hour version to run**.

## 1. Question

Does the new action code make Algorithm 1 (train, search, apply the chosen action, repeat) end with a better network than the old code? And for each changed action: is the new version better than the old one, and how much of the overall difference does it explain?

## 2. What changed

| Action | Old (`main`) | New (branch) | Evidence so far |
| --- | --- | --- | --- |
| `LowRankFactorize` | did not exist | splits a layer in two; data-aware split; rank set by a KL limit of 0.005 nats | Experiment 021: much smaller immediate damage than its own first version (SVD split, 5% loss rule). **Never compared with the old shrink actions after training, and never used in a growth run.** |
| `DelNeurons` | 3 candidates per layer: keep 90%, 50% or 10%, by blending neighbouring neurons | 1 candidate per layer: removes the least important neurons up to the KL limit; their mean moves into the next layer's bias | Only exploration outside a recorded run. In Experiment 012 the old version was picked 6 times and lowered validation accuracy every time (mean −7.18 pp). |
| `AddNeurons` | 3 candidates per layer: ×1.1, ×1.5, ×2.0; old weights rescaled | 1 candidate per layer, sized by how "full" the layer is (none when the layer has room); old weights kept, new outgoing weights zero | Experiment 019: keeping the weights ended **worse** than rescaling at ×1.1 (−0.67 pp) and ×1.5 (−1.33 pp, 10 of 10 seeds), better at ×2.0 (+0.44 pp). The size rule has not been checked against accuracy. |
| `WidenConv` | 2 candidates per convolution: ×2 and ×4 | 1 candidate, sized by how full the convolution is (none when it has room) | Not checked. In Experiment 018 Phase 17a, widening (×2 or ×4) was 4 of the search's 9 choices. |
| All of the above | candidates listed in about 0.01 s | about 1–3 s per candidate list, because amounts are measured on 1,000 training images; this runs at every expanded search node | Probe below |

## 3. What a first probe showed (2026-11-27)

Five decision checkpoints from one real growth run (the Experiment 017 family search, seed 1, saved before generations 1, 3, 4, 6 and 8), candidate lists built by `main` and by the branch with all actions on (script: scratchpad `probe_candidates.py`):

| Before generation | Parameters | Candidates, old | Candidates, new | Widening, old → new | Neuron growth, old → new | Shrinking, old → new | Seconds to list, old → new |
| ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| 1 | 592 | 6 | 5 | 2 → 1 | — | — | 0.001 → 0.73 |
| 3 | 2,368 | 6 | 5 | 2 → 0 | — | 0 → 1 low-rank | 0.004 → 0.89 |
| 4 | 39,424 | 14 | 12 | 4 → 0 | — | 0 → 2 low-rank | 0.003 → 2.42 |
| 6 | 44,034 | 27 | 22 | 4 → 1 (64 → 76 channels) | 3 → 0 | 3 → 1 delete + 3 low-rank | 0.009 → 2.75 |
| 8 | 43,959 | 27 | 20 | 4 → 1 (64 → 78 channels) | 3 → 0 | 3 → 1 delete + 1 low-rank | 0.009 → 2.35 |

The new size rule withholds most growth: the 64-channel `conv1` has fullness 0.21–0.29 against the target 0.5, so it is never widened, and the 70-neuron `seq_linear_0` has fullness 0.11, so it never gets more neurons. Whether those layers would have gained from growing is exactly what Stage 1 measures. **With accuracy-only scoring, the branch removes the growth candidates the search used most and adds shrink candidates it should rarely pick. The new code could make the algorithm worse, not better; the design has to be able to show that.**

## 4. Why one old-against-new growth run is not enough

- **Runs differ a lot between seeds.** In Experiment 018 Phase 17b, the same random-growth recipe ended at 72.6% and 85.7% on two seeds. Phase 12 saw about 3 pp between seeds.
- **The search's ranking only loosely matches real training.** It matched with a rank correlation of −0.15 in Phase 13, and at best 0.46 in Phase 15a. A better candidate is often not the one picked, so better actions show up only weakly in final accuracy.
- **Detecting a 2 pp difference from whole runs alone would take about 18 seeds per arm**, assuming the per-seed difference has a 3 pp spread (n ≈ (2.8 · 3 / 2)²).

So certainty is built from the bottom up. Stages 1 and 2 compare old and new on the **same network and the same training seed**, which removes most of the noise. Stage 3 then checks that the whole algorithm moves the same way. Stage 4 tests the shrink actions where they matter: when a smaller network is worth something.

## 5. Stages

All stages use CIFAR-10. 5,000 training images are held out for validation; decisions and conclusions use validation, and test accuracy is reported only. Training data stays on the GPU, through a loader with the interface `gradient_descent` expects. A 20-epoch generation of a 44k-parameter network took about 1.5 minutes in the probe, on the GPU shared with the two runs in other checkouts.

### Stage 0: fidelity and pilot (about 1 hour)

- **Fidelity check.** The old actions are rebuilt inside the experiment script from current code; `resize_layer_output` and the ratio paths are unchanged since `main`. On the five checkpoints, the old candidate list must equal `main`'s list exactly, as strings, and every candidate executed must give identical weights. `main` is run from a temporary worktree for the check. The run refuses to start if any candidate differs.
- **Pilot.** One short growth run each with old and new code, to time the Stage 3 recipe and check logging.

### Stage 1: what each action does to the same network (about 9 hours)

**Question:** applied to the same network and trained for one real generation with the same seed, does the new version leave a better network than the old one?

- **Growth states:** the five Experiment 017 checkpoints. Optionally, checkpoints saved by the Stage 3 runs as they appear.
- **Shrink states:** Experiment 017 generations 6 and 8, plus three trained Experiment 021 networks (`vgg_s1`, `top01`, `top05`).
- **Arms per layer the action can change, plus one unchanged control per state:**

| Action | Arms |
| --- | --- |
| `AddNeurons` | {×1.1, ×1.5, ×2.0, new rule's size} × {rescale, keep weights}: 2×2 separation of the two changes (size, initialization) |
| `WidenConv` | ×2, ×4, new rule's size |
| `DelNeurons` | old keep 90/50/10% (blend); new (importance + mean into bias); new without the mean step; old blend at the new rule's kept count (separates *how much* from *how*) |
| `LowRankFactorize` | new (data-aware, KL); first version (SVD, 5% loss); SVD at the new rank (separates the split from the rule); compared on the same chart with `DelNeurons` and `DelLayer` |

- **Seeds:** 3 training seeds for growth states, 2 for shrink states. A seed is shared by all arms of a state.
- **Measured per arm:** parameter count, validation and test accuracy right after the action, after 1 epoch, and after the full generation (20 epochs with the run's learning-rate schedule, restored from the checkpoint).
- **Unit:** one state, layer, arm and seed. Each unit is written as soon as it finishes, so a partial report is always available.

### Stage 2: what the search picks at the same state (about 6.5 hours)

**Question:** starting from the same network, does Monte Carlo 2 with the new candidate list pick an action that trains to a better network?

- On each growth state, 3 searches with the old list and 3 with the new list, with the Stage 3 search budget. The action each search picks is then trained for one generation.
- **Oracle:** every candidate in either list is trained once for one generation. Stage 1 results are reused where they exist. This gives the best action available and each search's regret: best available minus what was picked.
- Also recorded: candidates per type, measurements per candidate, and seconds spent listing candidates per search.

### Stage 3: the whole algorithm (3a about 19 hours; 3b about 29 hours more)

**Question:** run end to end, does the new code end with a better network?

- **Recipe** (fixed after the pilot):
  - starter: `ResidualStemStarter`;
  - 10 generations of 15 epochs, searching after generations 0–7;
  - search: Monte Carlo 2, 10 scoring epochs on a 10% CCS (class-coverage) simulation set, 15 s per candidate (90–450 s per search);
  - accuracy-only score;
  - all actions on, as the library ships them.
  
  Each run saves a checkpoint before every decision.
- **3a: old against new, 8 paired seeds** (16 runs). Seed `s` gives both arms the same starter weights and data order.
- **3b: which change matters** (optional, after 3a). A 2⁴⁻¹ fractional factorial over four factors: A `LowRankFactorize` off/on, B `DelNeurons` old/new, C `AddNeurons` old/new, D `WidenConv` sizing old/new. It has 8 arms with A·B·C·D = +, which include all-old and all-new, so 3a's runs are reused. 4 seeds per arm, so 24 more runs. Every main effect is estimated from all 32 runs, half against half; two-factor interactions are confounded in pairs.

### Stage 4: shrinking a trained network (about 11 hours)

**Question:** when a smaller network is worth something, do the new shrink actions give a better accuracy for the size than the old ones?

- **Start networks:** four trained networks: two Stage 3a NEW final networks and two Experiment 021 networks.
- **Procedure:** 6 rounds, each a search over shrink actions only, followed by 3 epochs of training. The score adds a size term (`weight_countW > 0`); its weight is fixed in the pilot so that halving the network is worth about 2 pp of accuracy.
- **Arms:** a 2×2 of {old `DelNeurons`, new `DelNeurons`} × {without, with `LowRankFactorize`}, 2 seeds each (32 runs).

## 6. Charts

Each chart has labelled axes and a caption below it in the report.

| # | Stage | Chart | Answers |
| ---: | --- | --- | --- |
| 1 | 1 | `AddNeurons`: gain over the unchanged network after one generation (pp) against parameters added (%), marker shape = size rule, colour = initialization | is the new `AddNeurons` better |
| 2 | 1 | `WidenConv`: the same axes, ×2 / ×4 / new size | is the new widening better |
| 3 | 1 | **Size-rule check:** fullness of the layer (x) against the real gain of ×2 growth (y); shaded where the rule refuses to grow | does the rule withhold growth that would have helped |
| 4 | 1 | `DelNeurons`: accuracy change after one generation against parameters removed, old / new / new without mean step | is the new `DelNeurons` better |
| 5 | 1 | **Shrink frontier:** accuracy after one generation against parameters removed, `LowRankFactorize` (new and first version) against `DelNeurons` and `DelLayer` | is the new action a better way to shrink than what we had |
| 6 | 1 | Forest plot: new minus old after one generation, 95% interval, one row per change (and per half of `AddNeurons` and `DelNeurons`) | every change on one page |
| 7 | 2 | Real gain of the picked action, old list against new list, per state; best available as a line | does the search pick better |
| 8 | 2 | Candidates per type and measurements per candidate, old against new | what the new lists cost the search |
| 9 | 3a | **Headline:** test accuracy by epoch, old against new, mean with thin per-seed lines | does the algorithm end better |
| 10 | 3a | Final test accuracy, one line per seed from old to new | is it better on most seeds |
| 11 | 3a | Final test accuracy against parameter count, one point per run | better, or just bigger |
| 12 | 3b | Effect of each change on final test accuracy, 95% interval | which change helps or hurts |
| 13 | 3 | Actions picked, by type and arm | how the search used the new actions |
| 14 | 4 | Test accuracy against parameters through the 6 shrink rounds, per network and arm | does the new shrinking keep more accuracy for its size |

## 7. Decision rules, fixed before running

- **Per change (Stage 1).** New is better if the mean paired difference after one generation is above 0 and its 95% interval (bootstrap over states, then seeds) excludes 0. It is worse if the interval is entirely below 0. A change that is worse is fixed or reverted before Stage 3, so Stage 3 does not spend a day measuring a known loss.
- **Size rule.** If ×2 growth of layers the rule refuses gains at least +0.5 pp on average (interval above 0), the rule is costing accuracy. Then `GROW_TARGET_FULLNESS` is recalibrated, or the old sizes are restored, before Stage 3.
- **Algorithm (Stage 3a).** "The new code makes the algorithm better" only if the mean paired final test difference over 8 seeds is above 0 with a 95% interval excluding 0. "No worse" if the lower end is above −1 pp. Anything else is reported as no difference shown.
- **Shrinking (Stage 4).** The new shrink actions are better if test accuracy at half the starting parameter count, read from the trajectory, is higher on at least 3 of 4 networks, with the mean difference's interval above 0.

## 8. Cost and order

| Stage | GPU hours, estimated | Can start |
| --- | ---: | --- |
| 0 | 1 | now: Experiment 020 finished and Experiment 014 was stopped on 2026-11-27 |
| 1 | 9 | after 0 |
| 2 | 6.5 | after 1 (reuses its training results) |
| 3a | 19 | after 1, with any fixes it calls for |
| 3b | 29 | after 3a, only if per-change attribution is still needed |
| 4 | 11 | after 3a (uses its final networks) |

That is about 47 hours without 3b and 76 with it. The estimates come from one timing probe; Stage 0 measures them again. Every stage writes unit files, `progress.json` and the summary after each unit, and the report generator renders partial results.

## 9. What it cannot show

- One dataset (CIFAR-10) and one starter in Stage 3; one growth lineage for most Stage 1 states unless Stage 3 checkpoints are added.
- Stage 3a detects a final-accuracy difference of about 2–3 pp. A smaller real effect will show as "no difference shown", and the per-action conclusions then rest on Stages 1 and 2.
- With accuracy-only scoring, shrink actions matter in Stage 3 only when the search picks them by mistake. Their value is measured in Stage 4, with a size term chosen by us.

## 10. Files to write

- `experiments/train_cifar10_exp022_action_changes.py`: stages 0–4, old variants and the fidelity check, live results.
- `documentation/website/scripts/generate_experiment_022_report.py`: charts 1–14, tables, partial-run lines.
- Report page and data snapshot under `documentation/website/content/experiments/` and `documentation/website/data/experiments/`.

## 11. 24-hour version (the one to run)

**How it fits.** Two worker processes run side by side on the GPU, each in its own lane, with a hard deadline 24 hours after the start:
- **Order.** Each lane runs its units in priority order, and seeds are interleaved (old seed 1, new seed 1, old seed 2, …). Stopping at any point therefore leaves complete comparisons, not half of each.
- **Deadline.** No unit starts if its estimated duration would pass the deadline, so every unit that ran finished.
- **GPU memory.** Each worker keeps CIFAR-10 on the GPU (about 1.5 GB) and waits while free memory is below 1.5 GB, so it does not starve other runs on the GPU.

Writing and testing the script comes first; the 24 hours start when it launches.

| Part | Full design | 24-hour version |
| --- | --- | --- |
| Stage 0 | fidelity check and pilot | fidelity check against `main` only (about 15 minutes); timing comes from the first units |
| Stage 1, growth | 5 states, 3 seeds | 5 states (Experiment 017 checkpoints), 2 seeds. `AddNeurons` {×1.1, ×1.5, ×2.0} × {rescale, keep weights} plus the new rule; `WidenConv` ×2, ×4 plus the new rule. Where the new rule grows nothing, its outcome is the unchanged network, because that is what the new code does there. |
| Stage 1, shrink | 5 states, 2 seeds | 4 states (Experiment 017 generations 6 and 8, `vgg_s1`, `top05`), 2 seeds. `DelNeurons` keep 90/50/10% (old), new, new without the mean step; `LowRankFactorize` new and first version on the 2 largest layers; `DelLayer` |
| Stage 2 | 3 searches per list per state, plus every candidate trained (regret) | 3 searches per list per state, the picked action trained; no regret |
| Stage 3a | 10 generations × 15 epochs, 8 pairs | 8 generations × 15 epochs, searching after generations 0–6, 15 s per candidate (90–360 s per search); 8 pairs, more while time is left |
| Stage 3b | 32-run factorial | dropped |
| Stage 4 | 4 networks, 2 seeds, 6 rounds | 2 networks (`vgg_s1`, `top05`), 1 seed, 5 rounds; the score counts halving the network as worth 2 pp |

"One generation" in Stage 1 and Stage 2 is the Stage 3a generation: 15 epochs with its learning-rate schedule.

| Lane | Work, in order | Estimated hours, one process alone |
| --- | --- | ---: |
| A | Stage 3a pairs 1–8 | 10.7 (16 runs of about 40 minutes) |
| B | Stage 0 → Stage 1 growth → Stage 1 shrink → Stage 2 → Stage 4 | 0.25 + 1.5 + 3 + 2.5 + 2.7 ≈ 10 |
| A and B | further Stage 3a pairs until the deadline | what is left |

Two processes sharing the GPU each run slower than alone. If each takes about 1.4 times as long, both lanes finish their own work after about 15 hours, and the remaining time adds about 4 pairs to Stage 3a, 12 in total. The estimates come from one timing probe; the run records real unit times, and the report states how many pairs finished.

**What it can conclude:**
- **Each changed action (Stage 1):** old against new on the same networks and seeds, after one generation of training. These are the per-action charts 1–6 and the main per-action evidence.
- **Whether the search picks better from the new lists (Stage 2):** chart 7, plus chart 8 on what the new lists cost.
- **Whether the whole algorithm ends better (Stage 3a):** charts 9–11 and 13. 8 pairs detect a difference of about 3–4 pp and 12 pairs about 3 pp, assuming the per-seed difference has a 3 pp spread. A smaller real effect shows as "no difference shown".
- **Whether the new shrink actions keep more accuracy for their size (Stage 4):** chart 14, on two networks and one seed, so it is an indication rather than proof.

**What it gives up:** chart 12 (each change's share of the whole-algorithm difference), the regret in Stage 2, and the gate in section 7. Stage 1 and Stage 3a run at the same time, so Stage 3a tests the branch as it is now. A change that loses in Stage 1 is reported and fixed afterwards, and a later run confirms the fix.
