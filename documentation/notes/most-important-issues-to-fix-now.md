# The most important issues to fix now

Started on 11 December 2026 from the discussion about Experiment 021 (TinyStories growth settings); issues 2 to 6 added on 12 December. This is a plan and an analysis: nothing here is implemented yet. Issue 1 has a proposed solution we agreed on. Issues 2 to 6 are descriptions only, no solution is decided for them.

## Goals

1. **Progress in every generation.** Today the loss falls sharply in the first two or three generations and then almost stops. After each growth step the result should get better.
2. **Growth to a good size.** Start from a very small network (8,328 parameters) and grow to about 300,000 to 500,000 parameters on TinyStories.

## Where the evidence comes from

Runs A, B and C have the same start (width 4, one block, 8,328 parameters), seed 1, AdamW at 0.01, generations of 10 epochs, a 5-minute search, and scoring of 2 epochs on 5,000 windows. "Loss" is the validation loss.

| Name | What it is | Records |
| --- | --- | --- |
| Run A | First try of the stage 3 growth run (300-epoch cosine). Died after 110 epochs. | Only its log, `run.log`, with the accuracy before and after every action. |
| Run B | The same run started again. We stopped it at 260 of 300 epochs: 20,171 parameters, loss 3.530. | 25 search records in `width4_adamw_lr0.01_300ep_cosine_weight0_seed1/board/`. |
| Run C | The 100-epoch run going now. At generation 7: 27,794 parameters, loss 3.378. | `width4_adamw_lr0.01_100ep_cosine_weight0_seed1/board/`. |
| Experiment 020 | Older TinyStories growth runs: SGD at 0.3, generations of 30 epochs, a 20-minute search, scoring of 2 epochs on 20,000 windows. `v3` starts at width 8 (16,880 parameters) and ends after 19 actions at 79,169 and loss 2.778. `v1` starts at width 64 (106,880) and ends after 9 actions at 388,152 and loss 2.515. | `experiments/output/llm/runs/exp020_tinystories_lfm_growth/`. |

The folders of runs A to C are in `experiments/output/llm/runs/exp021_tinystories_growth_settings/` (local, not in git).

Two words used below. The **main width** is the size of each token's vector, the width every block reads and writes. The **widening** is the action `AddNeurons` with ratio 1.5 on the main width.

## Not in this list

- **Too many candidates**, copies among them, and the search time that grows with them (5 minutes became 22): the action filter on branch `work/filtering` takes care of this.
- **No action adds attention**: a future task in `documentation/notes/Reports/TODO.md`.

## How the issues work together

The widening is the only action that adds real size here (issue 5). It makes the network worse at the moment it is applied (issue 3). The score is too short to see the gain that comes after (issue 2), and late in a run it trains every candidate at a learning rate the run no longer uses (issue 4). What is left between the candidates is smaller than the measurement noise (issue 1). So the widening is chosen two or three times and then never again, and the network stays small. What is added late also trains at a low learning rate (issue 6).

## Issue 1: the search's scores are too close to choose by

### What we see

- **All good candidates get almost the same score.** In run B, from generation 3 on, the best and the median candidate of a search differ by 0.003 to 0.012 in loss. As scores that is 0.0001 to 0.0006.
- **The search cannot use such scores.** Monte Carlo 2 decides which candidate to measure again by "score + exploration". The exploration part is about 5.7 for a candidate measured once (305 measurements, constant 1.0). Against score differences of 0.0006 the score has no say, so every candidate is visited in turn.
- **The final choice is inside the noise.** The search measures its 4 best candidates twice more on the whole validation set. Two measurements of the same candidate differ by 0.002 in loss (median), up to 0.012. The winner led the next different finalist by 0.109 and 0.042 in the first two searches, and by at most 0.004 in every search after that.
- **One measurement each.** From generation 4 on there are 313 to 773 candidates, more than 5 minutes can measure twice, so each is measured once.
- **The same run can go either way** (added 12 December). Runs A, B and C came to the third search with the same network (18,723 parameters). In A and B the search chose a block duplicate; in B the widening lost the final re-check by 0.0018. In C the widening won it by 0.0002. Ten epochs later the loss was 3.636 in B and 3.466 in C; after 80 epochs 3.595 and 3.378. Run B after 260 epochs (3.530) was still worse than run C after 40. A choice worth 0.17 in loss was decided by a difference of 0.0002, ten times smaller than the noise.

### Why: how the score is built today

- Loss score: `1 / (loss + 1)` (`score_loss` in `growingnn/simulation/score_functions/score_by_learning.py`). Loss 3.63 gives 0.2160, loss 3.61 gives 0.2169.
- Parameter score: `1 / (parameters × 0.000001 + 1)` (`score_count_weights`, `WEIGHT_COUNT_WEIGHT` in `growingnn/core/config.py`). A network of 20,000 parameters gives 0.980, the same network after the big widening gives 0.973.
- Both are fixed formulas with a fixed scale. Late in training all candidates differ only a little in absolute loss, so any fixed formula squeezes them together. The two terms are also on different scales, so a weight between them does not mean what it says.

### Proposed solution: score by rank among the candidates of the same search

The search only ever compares candidates that come from the same network. So the score of a candidate is its place among them, not a fixed formula of its loss.

- Sort the candidates by the raw value (loss: lower is better). The best gets 1, the worst gets 0, the rest are spread evenly: `score = 1 − (place − 1) / (candidates − 1)`.
- The size of the numbers does not matter:

| Losses | Scores |
| --- | --- |
| 25, 30, 1245 | 1, 0.5, 0 |
| 3.551, 3.553, 3.579 | 1, 0.5, 0 |

- Equal values share the same score. A loss that is infinite or not a number goes to the last place.
- Every term is ranked the same way (loss, accuracy, parameter count, time), then the terms are mixed with the existing weights. A weight then means what it says.
- The raw values stay stored in each candidate. The ranks are computed each time the search compares, so they stay right as new candidates are measured.
- Rank and not min-to-max: a few very bad candidates (some extra linear layers and normalization layers, with a loss of 3.8 to 4.4 against 3.55) would stretch a min-to-max range and squeeze the good ones together again.

**A baseline for reading the results.** Subtracting the same number from every candidate does not change the order, so the choice needs no baseline. To see whether an action helped at all, measure the unchanged network once per search with the same scoring epochs on the same simulation set, and report each candidate's gain over it. The root's last loss before the search is not a fair baseline: candidates train 2 more epochs and are measured on the small simulation set.

**What rank does not fix: the noise.** Rank gives the scores a usable scale. It does not make two candidates that differ by less than the measurement noise different. That needs repeated measurements of the leading candidates (today: 4 finalists, 2 measurements each).

### What to implement

1. [ ] **The score returns raw values.** A measurement of a candidate holds its loss or accuracy after the scoring epochs, its parameter count and its time, instead of one 0..1 number (`growingnn/simulation/score_functions/`).
2. [ ] **One ranking function.** It takes the measurements of the candidates of one node and returns a 0..1 score for each: rank per term in the right direction (lower is better for loss, parameters and time; higher for accuracy), then the weighted mean with the existing weights.
3. [ ] **Monte Carlo 2 uses the ranks** (`growingnn/simulation/simulation_algorithms/montecarlo_alg_2.py`). A node keeps the mean of its raw measurements. The ranks are used where the search compares: choosing which candidate to measure again, choosing the finalists, and the final choice among them.
4. [ ] **The baseline measurement** of the unchanged network, once per search, written to the board with each candidate's gain over it. For reports only, not for the choice.
5. [ ] **The board shows the raw loss, the parameter count and the rank score** of every candidate, so reports do not have to turn `1 / (loss + 1)` back into a loss.
6. [ ] **Unit tests.** The ranking: order, equal values, infinite values, direction of each term, weights. Monte Carlo 2 with fixed made-up measurements: it picks the lowest loss whatever the size of the numbers (25 and 1245; 3.551 and 3.553).

The public API does not change: `gnn.Score(accuracy=..., loss=..., parameters=...)` keeps its three weights.

### How we check it

- [ ] The same start and seed as run B, 100 epochs, old score against rank score. Report what the search chooses, the final parameter count and the final loss as they are.
- [ ] The CIFAR-10 growth regression against its reference results, because every search changes.

### Open points

- **The default parameter weight.** With ranks the parameter term becomes strong. At the default 0.5 against loss 1.0 a third of the score would reward the smallest candidates, which pushes against growth. Today the term hardly moves. The default must be decided again.
- **The exploration constant.** With scores from 0 to 1 the constant and the form of the exploration part must be looked at again (to-do item 7 says: use the square-root form and tune the constant on the new scale).
- **Rank gives up the size of the gap.** 25 against 30 looks the same as 25 against 26. The alternative is min-to-max with a cut at the median. We start with rank.
- **Deeper levels of the search.** A node with children mixes its own measurements with its children's, which are measured after more training. That stays as it is here (to-do item 9).
- **"Do nothing" as a candidate.** A relative score cannot say "no action here is worth it". Letting the search choose no action changes the algorithm, so it is not part of this plan.
- **The other search algorithms** (greedy, beam, best first and others) still call the old score. Decide whether they move to the ranks too.

Related to-do items in `documentation/notes/Reports/TODO.md`: 7 (the search cannot tell candidates apart), 8 (too few measurements per candidate), 9 (depth is unfair to shallow nodes).

## Issue 2: the score is too short to see what an action is worth

### What we see

- **The score looks at 1% of the training an action gets.** Scoring is 2 epochs on 5,000 windows: 78 training steps. The generation that follows the action is 10 epochs on 100,000 windows: 7,810 steps.
- **The real gain of the widening is much larger than its scored gain, and the scored gain goes to zero first.** Run C chose the widening three times. "Scored" is the loss in the final re-check minus the loss before the search:

| Search | Scored gain | Real gain after 1 epoch | Real gain after the generation |
| --- | ---: | ---: | ---: |
| Generation 0 (width 4 → 6) | −0.097 | −0.248 | −0.283 |
| Generation 1 (6 → 9) | −0.044 | −0.188 | −0.246 |
| Generation 2 (9 → 13) | +0.002 | −0.117 | −0.196 |

- **The third widening was scored as no gain at all and was worth 0.20 in loss.** It was chosen only because of a tie (issue 1).
- **After that the next widening is far down the list.** In run C the widening from 13 to 19 ranks 34 of 88, then 155 of 185, 275 of 317 and 444 of 484. In run B it is in the bottom quarter of the list in every search from generation 3 to the end (at best place 231 of 313).
- **A score four times longer helps, but not enough.** In Experiment 020 scoring was 312 steps. There the third widening of the main width had ranks 1, 2, 6, 14, 5 and 8 in the six searches after the second one, so it stayed near the top. It was still never chosen again.

### Why it blocks the goals

New capacity pays back over hundreds of steps. An action that changes nothing looks the same or better after 78 steps. So growth stops as soon as an action's gain takes longer to show than the score lasts, and that happens after two or three widenings.

### What we do not know yet

- How many steps the score needs. For the third widening it is somewhere between 78 (no gain seen) and 781 (one real epoch, gain 0.12).
- Whether that number grows as the network grows.

## Issue 3: the action that adds capacity damages the network when it is applied

### What we see

- **The widening does not keep the output.** `AddNeurons` rescales the old weights with the quasi-identity (`resize_layer_output` in `growingnn/actions/utils/layer_output_resize.py`). The trainer logs the validation accuracy right before and right after every action, with no training between:

| Run | Action | Accuracy before → after |
| --- | --- | --- |
| A, generation 0 | main width × 1.5 | 0.188 → 0.156 |
| A, generation 1 | main width × 1.5 | 0.220 → 0.183 |
| A, generation 8 | an inner width × 1.5 | 0.259 → 0.231 |
| A, the other 7 actions | block duplicate, extra linear layers | unchanged (for example 0.2465 → 0.2465) |
| 020 `v3`, generation 0 | main width × 1.5 | 0.247 → 0.219 |
| 020 `v3`, generation 2 | an inner width × 2 | 0.305 → 0.204 |
| 020 `v3`, generation 12 | an inner width × 1.5 | 0.373 → 0.228 |

- **The better the network is trained, the more it loses.** In Experiment 020 `v3`, 13 of the 14 `AddNeurons` actions lost between 0.028 and 0.145 of accuracy at once; the drop grew from 0.028 in generation 0 to 0.145 in generation 12. Some extra linear layers lost accuracy there too (0.387 → 0.242).
- **So the widening starts every scoring from a worse network** than the candidates that change nothing, and it has 78 steps to win that back (issue 2).
- **The × 2 widening adds parameters the network cannot use.** (Fixed on 16 December: `tell_copies_apart` in `layer_output_resize.py`.) A check on the experiment's own width-4 network (CPU, random tokens): `AddNeurons` with ratio 2.0 on the main width takes it from 8,328 to 16,644 parameters; the 8 columns of the embedding are 4 pairs of exact copies; after 200 training steps they are still 4 pairs of exact copies. With ratio 1.5 the 6 columns hold 4 independent directions right after the action and 6 after 200 steps. This agrees with the measurements of 10 December in the to-do list ("growing by a whole factor leaves exact copies that never separate").
- **In the records the × 2 widening behaves that way.** On the main width it was never chosen in 51 searches (runs B and C, Experiment 020 `v3`). In Experiment 020 `v3` an inner width was widened × 2 three times, and the generations after those gained the least: 0.017, 0.013 and 0.015 in loss, against 0.032 to 0.060 after the eight × 1.5 widenings of inner widths in generations 3 to 12. In Experiment 020 `v1` two × 2 widenings added 126,140 parameters, a third of its final 388,152.

### Why it blocks the goals

The only way to add real capacity costs accuracy first. The short score sees that cost and not the gain. And one of the step sizes on offer adds size without capacity, so it can reach the size goal on paper without helping the loss.

### What we do not know yet

- The size of the damage in loss: the log has only the accuracy.
- How the damage of the main-width widening grows with the network. We have it only at widths 4 to 9.
- What the other way of widening would give here (old weights kept, new features read with zero weights, as `WidenConv` does). The measurements of 10 December found the quasi-identity better after training on a width read through RMSNorm (loss 3.60 against 3.80). This is already the to-do section "Quasi-identity: experiments and a possible switch"; changing how an action initializes its weights is a decision of its own.

## Issue 4: scoring trains at the starting learning rate, not the current one

### What we see

- **In the code.** Every scoring run uses `lr_scheduler.restarted()` (`run_simulation_scoring_gradient_descent` in `growingnn/simulation/score_functions/simulation_training.py`): the schedule from epoch 0. So every candidate in every generation trains at the starting rate (0.01), with a new optimizer. The real training after the action uses the current rate.
- **Late in a run, scoring makes every candidate worse.** The table shows the loss of the best finalist on the whole validation set minus the loss before the search. Above zero means: after its two scoring epochs the best candidate is worse than the network was before the search.

| Run | Generation (learning rate at that time) | Best finalist minus loss before |
| --- | --- | ---: |
| B | 3 (0.0096) | −0.007 |
| B | 9 (0.0076) | +0.003 |
| B | 15 (0.0046) | +0.011 |
| B | 19 (0.0026) | +0.018 |
| B | 22 (0.0014) | +0.029 |
| C | 4 (0.005) | +0.010 |
| C | 6 (0.002) | +0.024 |
| 020 `v3` | 9 (0.15 of 0.3) | +0.020 |
| 020 `v3` | 17 (0.010 of 0.3) | +0.079 |

- **The real training does not do that.** In run B, generations 9 to 24, the first real epoch after the action is within 0.003 of the loss before it.

### Why it blocks the goals

From the middle of a run on, the score measures how well a candidate stands a jump back to the starting rate, on top of what the action does. The widening's distance to the best candidate grows as the rate falls (run C: 0.006 at rate 0.007, 0.023 at rate 0.002). So the later the generation, the less the score says about what the real training will do with the action.

### What we do not know yet

- How much of the late ranking comes from the restarted rate and how much from issue 2. The two cannot be separated in these records.
- The restart is deliberate (the code says each candidate is trained "the way the main run starts"). We do not know what it was meant to protect.

## Issue 5: the size goal depends on one action, chosen many times

### What we see

- **Almost all parameters depend on the main width.** The embedding and the output layer hold 2 × 1,024 × main width parameters. Sizes of the network, counted by building it:

| Main width | Embedding + output | With 1 block | With 6 blocks |
| ---: | ---: | ---: | ---: |
| 4 (the start) | 8,192 | 8,328 | 8,988 |
| 9 | 18,432 | 19,053 | 22,113 |
| 13 | 26,624 | 27,885 | 34,125 |
| 28 | 57,344 | 63,000 | 91,140 |
| 64 | 131,072 | 160,128 | 305,088 |
| 94 | 192,512 | 254,928 | 566,538 |

  The hand-made network of stages 1 and 2 is width 64 with six blocks and an inner width of 128: 378,816 parameters.
- **Nothing else adds size while the main width is small.** At width 9, five more blocks add 3,060 parameters. In runs B and C no candidate other than a main-width widening adds more than about 800 parameters; most add 20 to 233.
- **The path is long.** With steps of × 1.5 the main width goes 4, 6, 9, 13, 19, 28, 42, 63. A network of 300,000 to 500,000 parameters needs width 63 with six blocks (7 widenings and 5 block duplicates: 12 actions) or width 94 with two or three blocks (8 widenings and 1 or 2 duplicates).
- **What the search did.** Run B: 2 widenings in 25 searches. Run C: 3 in 7. Experiment 020 `v3`: 2 in 19.
- **A run has few searches.** A 100-epoch run has 9. The final runs of 550 epochs have 54.
- **Nothing in the search aims at size.** The score is the loss after scoring. The only term about size (`parameters`, tested in stage 5) scores a candidate higher the fewer parameters it has.

### Why it blocks the goals

The size goal is reached only if the search picks the same action in most generations, while issues 1 to 4 each push that action down. In a 100-epoch run even a perfect search cannot reach the shape of the hand-made network: it needs 12 actions and has 9 searches.

### What we do not know yet

- Whether the order matters: widen first and add blocks later, or mixed.
- Which shape is good at 300,000 to 500,000 parameters for a grown network. The size alone is not enough: Experiment 020 `v1` grew to 388,152 parameters (one block, sees 3 tokens, a third of the parameters from × 2 widenings) and ended at loss 2.515. The hand-made network of 378,816 parameters (six blocks) reached 2.186 with the same optimizer in a tenth of the epochs.

## Issue 6: the learning rate falls with the epoch count, whatever the network is doing

### What we see

- **One cosine over the whole run.** In a 100-epoch run the rate is half its start at epoch 50 and at its minimum from about epoch 80. What the search adds in the second half of a run trains at less than half the rate.
- **Gains fade together with the rate.** Run C after its third widening gained 0.196, then 0.041, 0.023, 0.018 and 0.007 per generation, while the rate fell from 0.008 to 0.001. In Experiment 020 `v3` the gain per generation fell from 0.047 at a rate of 0.10 to 0.002 at a rate under 0.005. In Experiment 020 `v1` the two largest additions (90,160 parameters each) came at a third and a fifth of the starting rate and gained 0.017 and 0.016, while smaller additions at a high rate gained 0.03. In each case other things changed too (small actions, a × 2 widening, a later point in training), so the rate is not proven to be the cause.
- **A hidden minimum.** `MIN_LEARNING_RATE = 0.001` in `growingnn/training/lr_scheduler_action.py` cuts every schedule off at 0.001. Experiment 021 sets each cosine to end at a hundredth of its start. The rates recorded in stage 1:

| Setting | Planned end | Recorded |
| --- | ---: | --- |
| AdamW at 0.001 | 0.00001 | 0.001 in all 30 epochs: no decay at all |
| AdamW at 0.003 | 0.00003 | fell to 0.001 and stayed there |
| AdamW at 0.01 | 0.0001 | fell to 0.001 and stayed there |
| SGD at 0.1, 0.3, 1.0 | 0.001, 0.003, 0.01 | as planned |

- **It was not the cause of the stall in run B.** At epoch 40, when growth had already stopped, the rate was still 96% of its start.

### Why it blocks the goals

Even when the search chooses well, what it adds late cannot train much. So the progress per generation must fade toward the end of every run, by the way the schedule is built. The hidden minimum also means the three AdamW settings of stage 1 were not compared on the schedule the experiment describes.

### What we do not know yet

- How much of the late fading is the rate and how much the small actions.
- Stage 4 of the running experiment compares the cosine with "constant, then one final cosine". That gives one answer, with the limit described below.

## What this means for the experiment that is running

- **Stages 3 to 5 compare single runs with a rule of 0.02 in loss.** Runs B and C differ by 0.17 after 40 epochs and by 0.22 after 80, because of one near-tie in the third search. A stage can be decided by such a tie and not by the setting it tests.
- **Stage 5 tests parameter weights 0.1 and 0.5.** Both reward fewer parameters, so they can only push away from goal 2.
- **The 100-epoch runs have 9 searches.** The shape of the hand-made network is out of reach in them whatever the search does.
