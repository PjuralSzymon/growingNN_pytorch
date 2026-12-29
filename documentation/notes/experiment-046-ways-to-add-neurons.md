# Experiment 046: other ways to add neurons, next to our copies

Started on 28 December 2026, branch `work/action-analysis`. The first test has run, and its results are in report 045 (best formula that needs no data). The full experiment is only a design and waits for the user's yes.

> **WARNING.** In the first test, random new neurons with outgoing weights 0 learned about three times as much as our copies with the calculated difference, forgot nothing, and needed no calculation. They were also better than copies with the best of 20 differences. `AddNeurons` in growingnn makes copies with a calculated difference by default. If the full experiment confirms the first test, this default is the wrong one.

## The question

A layer gets n new neurons, and n is given. How should they start, so that the network learns the most and forgets the least? And what does the calculation cost?

## The first test (done)

`experiments/exp046_ways_to_add_neurons.py` doubles every layer of the networks that Experiment 041 saved, in seven ways, and trains all of them on with the same batches: our copies (with the formula of report 045, L02 with F10 and the D through all layers; the first run of 28 December used L02 with F08 by mistake and is kept in `experiments/output/exp046_ways_to_add_neurons_ours_was_L02F08`), Net2Net exact and with a little noise, random neurons with output 0, opposite pairs (the idea of Variance Transfer), GradMax, and random neurons. The versions are our own short ones, not the authors' code. The exact copies end with the same loss as those that Experiment 041 saved (checked on 12 networks).

```powershell
$env:PYTHONPATH = "."; python experiments\exp046_ways_to_add_neurons.py --datasets made_up mnist fashion_mnist text
```

CIFAR-10 is for Eden, from the repository root there. It needs the networks of Experiment 041 in `experiments/output/exp041_formula_sets_for_new_neurons/runs/cifar10`:

```bash
PYTHONPATH=. python experiments/exp046_ways_to_add_neurons.py --datasets cifar10
```

Copy `experiments/output/exp046_ways_to_add_neurons/runs/cifar10` back, then rewrite the summary with `--only-summary`.

## The fair comparison (parts 1 and 2 are built, 28 December 2026)

Two questions: is our way already better at something than the other ways, and how should it be adjusted to be better?

| File | What it does |
| --- | --- |
| `experiments/exp046_ways_to_add_neurons.py` | The ways, for any number of new neurons, and the first test |
| `experiments/exp046_fair_comparison_of_the_ways.py` | The experiment: trains new networks, grows them in every way, trains on with every learning rate |
| `experiments/exp046_grades_of_the_ways.py` | The grades of every way and the comparison with ours, from the saved networks |
| `tests/unit/experiments/test_exp046_fair_comparison_of_the_ways.py` | Tests of the three files |

**What is the same for every way:** the trained network, the number of new neurons, the batches, and a new optimizer after the growth (as growingnn starts one after every action). The zero of every grade is the same network without new neurons at the same step.

**The learning rate** after the growth decided more than the way in the first test. So every way trains on with three rates (1, 0.3 and 0.1 times the rate before). The grades give every rate, and "tuned": every way with the rate that was best for it on the seeds 5 and 6, judged on the seeds 7 to 11.

| Part | Hidden layers | New neurons | Added | Training after | State |
| --- | --- | --- | --- | --- | --- |
| `main` | 1, 2 and 4 layers of 8 and 32 neurons | N/4, N and 4N | at the end of the training | a third of the training before | made-up numbers run on this PC |
| `long` | the same | N | at the end | as long as the training before | not run |
| `early` | the same | N | after 30% of the training | a third | not run |
| `wide` | layers of 128 neurons | N | at the end | a third | not run |

Ways: our copies, copies with the fixed difference 0.3, Net2Net (exact and with noise 0.01), random neurons with output 0, opposite pairs, GradMax, random neurons, and a network that has the bigger layer from the start. With the usual ReLU the new neurons of GradMax never change (a test shows it), so all ways run with a ReLU whose slope at exactly 0 is 1.

Grades: the Change and the jump of the loss at adding, the worst extra loss during the training (dip), when a way starts to stay better (break-even), learning after a tenth of the training and at the end, against the network that was big from the start, what the new neurons became (unused, similar to another neuron), and the time. Rule fixed before the run: a way is better than ours in a grade when the 95% range of its lead is on the better side in all datasets but at most one, and on the worse side in none.

```powershell
$env:PYTHONPATH = "."; python experiments\exp046_fair_comparison_of_the_ways.py --part main --datasets made_up mnist fashion_mnist text
$env:PYTHONPATH = "."; python experiments\exp046_fair_comparison_of_the_ways.py --part main --only-summary
```

CIFAR-10 is for Eden, from the repository root there:

```bash
PYTHONPATH=. python experiments/exp046_fair_comparison_of_the_ways.py --part main --datasets cifar10
```

Results: `experiments/output/exp046_fair_comparison_of_the_ways/<part>/` with one file for every network, `progress.json` and `summary.json`. A finished network is not trained again.

**Not built yet:** part 3 (adjusting our way: corrected steps for copies, random neurons with a small calculated output, a mix), part 4 (several growths in a row), part 5 (`AddNeurons` variants in growingnn, fixed action lists and the search, CIFAR-10 on Eden and text), a part with SGD, and the report.

## Forgetting during the training, and the learning rate (scratch check, 28 December 2026)

The first test counts forgetting only at the moment of adding. Ways whose new neurons start with outgoing weights 0 (or in pairs that cancel out) leave the answers unchanged, so their forgetting is 0 **by construction**. This says nothing about what they lose while the network trains on. A scratch check measured the loss at 17 moments of the training after the growth (72 networks of Experiment 041, 3 seeds, four datasets, n = N, end of the training; not in the repository). Everything is in % of the loss before, against the same network without new neurons at the same step:

| Way | Loss at adding | Worst extra loss during the training (middle layer; Fashion-MNIST / MNIST / text) | Steps until it stays better than no new neurons (of 550 to 750) | Learning at the end |
| --- | --- | --- | --- | --- |
| Our copies (L02 with F10) | +1.6 | 1.5 / 2.3 / 1.7 | 381 | 0.80 |
| Net2Net, exact copies | 0 | 1.3 / 2.0 / 1.1 | 488 | -0.71 |
| Random neurons, output 0 | 0 | 0.6 / 1.1 / 0.9 | 247 | 2.52 |
| Opposite pairs | 0 | 4.1 / 7.1 / 2.5 | 427 | 0.38 |
| GradMax | 0 | 1.3 / 2.3 / 1.2 | 342 | 0.68 |

- **Every way gets worse than no new neurons for a while**, also the ones with "forgetting 0". The dip is about as deep as with our copies; opposite pairs dip 2 to 4 times deeper.
- **GradMax cannot give every new neuron a direction.** It has at most as many as the smaller side of the gradient matrix. In layers of 32 neurons before 10 outputs, 22 of the 32 new neurons got none; they start with 0 on both sides and never learn.
- **The learning rate decides more than the way.** With a 10 times lower rate after the growth (24 networks, seed 0), the dips shrink to 0.2 to 0.3%, all sensible ways end within 1 point of each other (opposite pairs 0.64, random with output 0 0.39, GradMax 0.34, Net2Net -0.10, our copies -0.36), and the lower rate alone makes the network **without** new neurons 4.4% better. So the first test is not yet a fair ranking.

**What a fair comparison needs, in addition to the design above:** (1) forgetting as two numbers, the Change at adding and the worst extra loss during the training; (2) the learning rate after the growth chosen for every way on separate seeds, with "no new neurons" getting the same choice; (3) GradMax with standard ReLU as well, and its neurons without a direction counted; (4) the deciding test inside growingnn: `AddNeurons` variants (copies with calculated d, random neurons with output 0, GradMax) in the same growing runs.

## Rounds 2 to 7, growing several times, and report 046 (night of 28 to 29 December 2026)

The experiment was run in rounds: after every round the result was read, our way or the experiment was changed, and the next round ran. Report 046 (how to add neurons, our way next to GradMax and other published ways) keeps every round and has a table of what was changed. The text of this section is a working note; the numbers are in the report.

| Round | Script and option | What it has | Seeds | Folder under `experiments/output/exp046_fair_comparison_of_the_ways/` |
| --- | --- | --- | --- | --- |
| 1 | fair comparison, `--round 1` | the published ways, our copies, a network that is big from the start | 5 to 11 (made-up), 5 to 9 | `round1/main` |
| 2 | `--round 2` | relatives with output 0: the incoming weights of an old neuron, turned away by d = 0 to ∞ | as round 1 | `round2/main` |
| 3 | `--round 3` | output 0 with incoming weights calculated from the weights (half active, where the layer listens, mirror, mix), and other lengths | 5, 6 | `round3/main` |
| 4 | `--round 4` | which end is 0: "Random, input 0", both kinds with shorter weights, "GradMax, then random" | 5, 6 | `round4/main` |
| 5 | `--round 5` | both kinds in one layer, more lengths, outgoing weights at right angles | 5, 6 | `round5/main` |
| 6 | `--round 6` | our copies, the main published ways, both kinds, half and half, on six datasets | 5 to 9 (made-up 5 to 11) | `round6/main` |
| 7 | `--round 7` | the ways of round 6 and "GradMax, then input 0", with plain SGD | 5 to 9 | `round7/main` |
| Growing, 1 | growing several times, `--round 1` | the published ways and our copies grow a network from 4 to 32 neurons | 5 to 9 | `growing_several_times/round1` |
| Growing, 2 | `--round 2` | the kinds of the rounds 2 to 5 on the same networks | 5 to 9 | `growing_several_times/round2` |
| Growing, 1 and 2 | `--round all` | no training: one summary of the networks that both rounds have | | `growing_several_times/all_rounds` |
| Growing, 3 | `--round 3` | the ways of round 7, with plain SGD | 5 to 9 | `growing_several_times/round3` |

**Datasets that this experiment adds** (in `TASKS` of the fair comparison): `fashion_mnist_sgd` and `mnist_sgd` (SGD with a momentum of 0.9, rate 0.01, 6,000 steps; the second one came after round 5), `fashion_mnist_plain_sgd` and `mnist_plain_sgd` (SGD without momentum, rate 0.1, 6,000 steps; only in round 7). Plain SGD is what growingnn trains with when the user sends no optimizer.

**The way that is not trained:** `one_end_at_zero` ("One end at zero" in the report). The grades add it to every round that has both kinds: the numbers of `random_without_output` where the task trains with Adam, of `random_without_input` where it trains with SGD (`WAY_OF_THE_OPTIMIZER` in the grades). It was written down after round 5, on the seeds 5 and 6 of MNIST, Fashion-MNIST and Fashion-MNIST with SGD. Made-up numbers, text, MNIST with SGD and both datasets with plain SGD had no part in it.

**The rule of the comparison** did not change: a way is better than another in a grade when the range of 95% of its lead is on the better side in all datasets but at most one and on the worse side in none. The summaries compare every way with our copies (`against_ours`) and with GradMax, "GradMax, then random", "GradMax, then input 0" and "Random, output 0" (`against`).

**Main view of the report:** the same learning rate after a growth (1 ×), which is what growingnn does. "Best rate" (chosen on the seeds 5 and 6 for every way and dataset) is the second view.

Commands, from the repository root (every run goes on where it stopped; `--only-summary` rewrites a summary from the saved networks):

```powershell
$env:PYTHONPATH = "."; python experiments\exp046_fair_comparison_of_the_ways.py --round 6 --part main --datasets mnist fashion_mnist fashion_mnist_sgd mnist_sgd --seeds 5 6 7 8 9 --widths 8
$env:PYTHONPATH = "."; python experiments\exp046_fair_comparison_of_the_ways.py --round 6 --part main --datasets made_up
$env:PYTHONPATH = "."; python experiments\exp046_fair_comparison_of_the_ways.py --round 7 --part main --datasets mnist_plain_sgd fashion_mnist_plain_sgd --seeds 5 6 7 8 9 --widths 8
$env:PYTHONPATH = "."; python experiments\exp046_growing_several_times.py --round 1 --datasets made_up mnist fashion_mnist fashion_mnist_sgd mnist_sgd text
$env:PYTHONPATH = "."; python experiments\exp046_growing_several_times.py --round 2 --datasets made_up mnist fashion_mnist fashion_mnist_sgd mnist_sgd text
$env:PYTHONPATH = "."; python experiments\exp046_growing_several_times.py --round 3 --datasets mnist_plain_sgd fashion_mnist_plain_sgd
$env:PYTHONPATH = "."; python experiments\exp046_growing_several_times.py --round all
$env:PYTHONPATH = "."; python documentation\website\scripts\generate_experiment_046_report.py --collect
```

CIFAR-10 is for Eden, from the repository root there (not run yet; the images need more memory and time than this PC should give them):

```bash
PYTHONPATH=. python experiments/exp046_fair_comparison_of_the_ways.py --round 6 --part main --datasets cifar10 --seeds 5 6 7 8 9 --widths 8
PYTHONPATH=. python experiments/exp046_growing_several_times.py --round 1 --datasets cifar10
PYTHONPATH=. python experiments/exp046_growing_several_times.py --round 2 --datasets cifar10
```

Copy the folders `runs/cifar10` of the three output folders back, then rewrite the summaries and the report as above.

**What changed in the code between rounds** (the report has the same list with what each change did): the ways of every round were added to `exp046_ways_to_add_neurons.py` (`WAYS_OF_ROUND_2` to `WAYS_OF_ROUND_7`); "GradMax, then random" and the dataset with SGD came with round 3 and 4; the second dataset with SGD after round 5; the summaries got the comparison with GradMax and the other references and the way `one_end_at_zero` after round 5; plain SGD and "GradMax, then input 0" with round 7. A check showed that a network without new neurons trains to the same numbers in every round, and a way that two rounds share differs by at most 0.05% of the loss between them, so rounds can stand side by side.

**Not done:** the library is not changed. What the report recommends for `AddNeurons` needs its own experiment with growingnn itself (the CIFAR-10 growth regression in `tests/regression/training/`), as every change of the core does.

## State at 21:10 on 28 December 2026: all runs stopped, to be continued at 22:40

All background runs were stopped (the session reached its limits). Every finished network is saved; all scripts resume and skip finished networks.

**Interim results** (judged seeds only partly in):

- Growing three times, same rate, Adam and SGD (5 datasets, 19 networks in the tables): random output 0 41.8%, One end at zero 40.7%, our copies 40.1%, GradMax then random 37.9%, GradMax 34.9% below the network that never grows. By the rule: One end at zero is better than both kinds of GradMax; **our copies against GradMax: no clear difference**.
- Growing three times with plain SGD (2 datasets, 9 networks): output 0 45.4, One end at zero 43.1, our copies 42.3, GradMax then random 39.9, GradMax 36.9. One end at zero is better than our copies and than all kinds of GradMax.
- One growth, round 6: One end at zero 7.7, GradMax then random 6.5, our copies 5.1, GradMax 4.4.
- The report text still says our copies are "better" than GradMax when growing; the generator stops on `check_round_7` / `check_growing` until the headline is rewritten to what the data says.

**Not finished** (restart commands, at most about 18 workers in total: at 25 every worker waited for memory and nothing moved):

- Round 6 chain: `--round 6 --part main` with (a) `--datasets mnist fashion_mnist fashion_mnist_sgd --seeds 5 6 7 8 9 --widths 8`, (b) `--datasets made_up --seeds 5 6 7 8 9 10 11`, (c) `--datasets text --seeds 5 6 7 8 9 --widths 8 --depths 1 2`; width 32 is optional.
- Round 7: `--round 7 --part main --datasets mnist_plain_sgd fashion_mnist_plain_sgd made_up_plain_sgd text_plain_sgd --seeds 5 6 7 8 9 --widths 8` (text with `--depths 1 2` in its own call).
- Growing: `--round 1` and `--round 2` with `--datasets made_up mnist fashion_mnist fashion_mnist_sgd text`; `--round 3 --datasets mnist_plain_sgd fashion_mnist_plain_sgd made_up_plain_sgd text_plain_sgd`; `--round 4` (five growths, new, not started) with `--datasets mnist fashion_mnist mnist_plain_sgd fashion_mnist_plain_sgd`.
- Then `bash D:/dev/temp/claude/s/246937295001/scratchpad/dev/finish.sh` (if the scratch folder is gone: `--only-summary` for every round, `--round all`, generator with `--collect`, `generate_content.py`).

**New since the last section:** `experiments/exp046_learning_rate_for_plain_sgd.py` (rates 0.03 for made-up numbers, 1.0 for text; text was almost a tie with 0.3), tasks `made_up_plain_sgd` and `text_plain_sgd`, growing round 4, the group by hidden layers and `highest_loss_without_new_neurons` in the summaries, 5 new unit tests (all pass).

**What the user asked for at 21:10 (the goal for the rest of the night):** work iteratively, without subagents: analyse, short plan, experiment, look, again. The goal is a method of our own: functions for learning and forgetting from the state of the network only (weights, structure, recorded loss, n, N; no data, no forward or backward run), from them the best difference d, and then the comparison of that method with the published ways, saying where ours is better and where another is. Today's finding to build on: forgetting can be made zero with one end at 0, and then the largest difference (a random direction) learned most; our copies share the output of their parent, which costs forgetting and needs the full learning rate.

## Round 8: our adjusted way (rules written at 22:45 on 28 December 2026, before its first result)

The schedule for 22:40 was deleted on the user's word; the work went on at 22:30 in the same session.

**What the saved rounds say** (read at 22:30 to 22:45): every start that says nothing at first (one end of the new neuron is 0) forgets nothing, and those starts lead everywhere. Our copies are behind them. Directions and lengths of the random end change little (rounds 2 to 5). What changes a lot is *which* end is 0, and by layer (rounds 4 and 5, seeds 5 and 6; round 7 with all its seeds): incoming weights 0 learn more only in the first layer (784 inputs, 8 neurons) and only when learning is slow (SGD, or a lower rate); in the later layers (8 inputs, 8 neurons) they learn less than outgoing weights 0 in every dataset, and with plain SGD they made the loss higher.

**The adjusted way** (`WAYS_OF_ROUND_8` in `exp046_ways_to_add_neurons.py`), from the shape of the weights alone:

- `input_0_where_there_is_room`: a layer that has more inputs than neurons, also after the growth, gets new neurons with incoming weights 0 and random outgoing weights; every other layer gets random incoming weights and outgoing weights 0.
- `both_kinds_where_there_is_room`: the same, with half of each kind in the layers that have room.

**Rules fixed now:**

1. `ours_adjusted` (not trained, as `one_end_at_zero`): for each kind of optimizer (Adam; SGD with or without momentum) it repeats one of `random_without_output`, `input_0_where_there_is_room`, `both_kinds_where_there_is_room`: the one with the highest mean learning at the same rate (1 x) on the seeds 5 and 6 of growing round 4, mean over the datasets of that optimizer.
2. The verdicts use the seeds 7, 8 and 9 of growing round 4 and the rule of every round before (better: the range of 95% of the lead on the better side in all datasets but at most one, on the worse side in none).
3. Growing round 5 (five growths, 4 to 128 neurons) has the same ways and no part in any choice.
4. For one growth nothing new is trained: in a single layer the two new ways are exactly one of the three trained kinds, so the grades repeat their numbers for every case. The by-layer look at round 7 used all its seeds, so for one growth with plain SGD there is no seed left that did not help to write the rule. That is said in the report.

Growing round 4 as it was at 21:10 (five growths with the ways of round 7) was never run; it is now round 5, with the ways of round 8.

**Added at 23:08 on 28 December 2026, before growing round 6 has trained its first network.** Rule 1 gets two more candidates, the quiet versions of the two new ways (`WAYS_OF_ROUND_9`, growing round 6, the same start networks as growing round 4): `input_0_quiet_where_there_is_room` and `both_kinds_quiet_where_there_is_room`. They are the same ways with shorter weights at the end that is not 0 in the layers that have room (outgoing 0.3 and incoming 0.5 times the length of an old neuron, the lengths of `both_kinds_quiet` in round 5). So `ours_adjusted` repeats, for each kind of optimizer, the best of five candidates on the seeds 5 and 6, read from the rounds 4 and 6 together (`--round 4+6`). Nothing of the judged seeds 7, 8 and 9 was read before the choice; the choice and its numbers are written below when it is made.

Why the quiet versions: in the rounds 3 to 5 the best length of the end that is not 0 moved with the optimizer and the rate (with Adam and the same rate about 0.1 to 0.3 times the length of an old neuron for input 0; with SGD about 0.3 to 1). The length is for these neurons what the difference d is for copies: a longer end makes the first steps bigger, and the dip after the growth with them. A formula for it from the weights is not found yet; the quiet versions test one fixed shorter length.

**State at 23:48 on 28 December 2026.**

- Runs going: growing round 4 on the seeds 5, 6 (main folder) and on the seeds 7, 8, 9 (`growing_judged_seeds`), growing round 6 (shorter weights) on the seeds 5, 6, round 6 of one growth (MNIST with SGD, then made-up numbers, then text), round 7 of one growth on text with plain SGD. Finished since 22:55: growing round 1 (75 of 75), growing round 3 (30 of 30), round 6 of one growth for MNIST, Fashion-MNIST and Fashion-MNIST with SGD.
- **A failure, found and fixed at 23:55:** in the run of growing round 4 on the tuning seeds one network was lost: text with plain SGD, 4 hidden layers, seed 5, about five minutes after its start, at its second growth (the other text networks were only slow, 26 to 45 minutes each). The cause: every way grows its own network, and when the network of one way has left the range of the numbers (a weight or the loss is not a finite number), GradMax and our copies stop with an error at the next growth, because their decomposition of a matrix cannot work on such numbers. The error ended the record of all ways of that start network, and it stopped the DONE lines and the summaries of the run (the other networks still train and are saved; progress has to be read from the saved files). **The fix** (`grown_in_every_layer` in `exp046_growing_several_times.py`): a network that left the range of the numbers only gets the new size, with random neurons with output 0, and stays what it is. Its loss stays "not a number", the summary counts it (`not_a_number`), and the other ways go on. Nothing changes for a network with finite numbers, so the networks saved before stay valid. The lost network is trained again with the fix. The same error can still end single networks of the runs that started before the fix (growing round 4 judged seeds, growing round 6); they are found by comparing the START lines with the saved files and trained again.
- **Networks that end with a loss that is not a number:** with plain SGD, "Opposite pairs" ended that way in 9 of the 30 networks of growing round 3 at the same rate (5 on Fashion-MNIST, 4 on MNIST) and in 3 at 0.3 times the rate. The means leave such networks out. The summary now counts them (`not_a_number`) and the caption of the table says it. No other round and no other way has one so far.
- New in the code since 22:45: growing summaries hold `our_adjusted_way`, `on_the_tuning_seeds` (the table that makes the choice) and `not_a_number`; the references of the verdicts also include the two ways of round 8; `--round 1+4` puts the published ways of growing round 1 and the ways of growing round 4 side by side on the same networks (five datasets), which replaces `--round all` in the report, because growing round 2 stopped at 40 of 75 networks.
- The report generator and the text have the new sections (round 8, growing five times, what happened to the difference d); the answers that need the judged seeds are marked TODO in the text.

**00:10 on 29 December 2026, before any network of growing round 5 (five growths) is trained:** round 5 gets the nine ways of round 8 and the two ways with shorter weights of round 9, eleven in all. So it holds all five candidates of our adjusted way and can start before the choice is made. It has no part in the choice: its networks grow five times, and the choice reads only the growing rounds 4 and 6 (three growths) on the seeds 5 and 6. Datasets of round 5, fixed now: MNIST and Fashion-MNIST with Adam and with plain SGD; judged seeds 7, 8, 9 first, then 5 and 6.

**A look at the tuning seeds at 00:08** (17 networks that both growing rounds 4 and 6 have, almost all of seed 5, no text yet), learning with the same rate: with Adam "Random, output 0" 51.1, input 0 with shorter weights where there is room 50.6, half and half where there is room 50.3; with SGD our copies 35.9 (they lead on the made-up numbers: 38.7 against 26.4 of every candidate), input 0 with shorter weights where there is room 35.1, half and half where there is room 34.8, "Random, output 0" 33.1, "GradMax, then random" 31.9, GradMax 26.7. The candidates are within two points of each other. The choice waits for all networks of the seeds 5 and 6.

**00:40:** growing round 5 (five growths) started for MNIST with Adam, with the workers that round 7 of one growth freed. Every dataset of round 5 is trained by its own run in its own folder (`growing_five_parts/<dataset>`), because workers become free at different times and two runs must not write to one folder; the networks are put together in `growing_several_times/round5` at the end. Nothing of round 5 is read before our adjusted way is chosen.

**00:50: how a network counts that ends with a loss that is not a number. Decided before our adjusted way is chosen and before any mean of the judged seeds of growing round 4 is read.**

- What was seen: the retrained network (text with plain SGD, 4 hidden layers, seed 5) shows what happened in the lost run. With the same rate every way but our copies left the range of the numbers after the second growth (losses up to 1e25, then not a number); with 0.3 times the rate five of nine ways did, with 0.1 times the rate the three kinds of GradMax. Our copies stayed finite at every rate and learned almost nothing there. A count over all saved files (it reads only whether an end is a number): 17 such ends in the tuning folder of growing round 4 and 9 in the judged folder, all in text with plain SGD; none in growing round 6 so far; "Opposite pairs" in growing round 3 as noted above.
- The problem: the means left such networks out. So a way looked better the more often it failed, and the choice of the best rate could even pick a rate at which a way fails.
- The rule from now on, for every growing round (`growing_capped_at_the_untrained_network` in `exp046_grades_of_the_ways.py`): a network that ends with a loss that is not a number counts as a network that has learned nothing. Its loss is that of the untrained start network, and so is every loss on the way that is not a number or higher than that. The summary still counts how often it happened (`not_a_number`), and the report shows the count.
- What it changes in results already read: "Opposite pairs" with plain SGD in growing round 3 gets worse (5 of 18 judged networks at the same rate). Nothing else in the rounds that were read before.
- The choice of our adjusted way keeps its rule (the best candidate on the seeds 5 and 6 with the same rate); the means it reads now hold the failed networks in this way.
- The single growth (rounds 1 to 7) had no such end when counted at 23:47; it is counted again at the end.

**01:10:** the tuning run of growing round 4 ended. Its error text confirms the cause: `linalg.svd: The algorithm failed to converge because the input matrix contained non-finite values`, twice (text with plain SGD, 4 hidden layers, seeds 5 and 6). Seed 5 is retrained (00:36), seed 6 is being retrained with the fix. Workers that became free: a helper trains the last networks of seed 6 of growing round 6 from the end of its queue into the same folder (only network files, no summary; a saved network is skipped by both), and growing round 5 started for Fashion-MNIST with Adam.

**A look at the tuning seeds of growing round 4 alone at 01:10** (53 of 54 networks, failed networks counted as networks that learned nothing), learning with the same rate. With Adam: "Random, output 0" 45.0, half and half where there is room 44.1, half and half 43.0, our copies 42.9, input 0 where there is room 41.2, "GradMax, then random" 39.6, GradMax 34.8. With SGD: half and half where there is room 31.3, our copies 31.2, half and half 30.8, "Random, output 0" 30.3, input 0 where there is room 29.8, "GradMax, then random" 27.3, GradMax 24.3, "GradMax, then input 0" 23.8. The two candidates with shorter weights are still training.

**The choice of our adjusted way, 01:57 on 29 December 2026.** All 54 networks of the seeds 5 and 6 of the growing rounds 4 and 6 are saved. Learning with the same rate after every growth, the mean of the datasets of the optimizer, failed networks counted as networks that learned nothing. No mean of the judged seeds 7, 8, 9 had been read.

| Candidate | With Adam (4 datasets) | With SGD (5 datasets) |
| --- | ---: | ---: |
| Random, output 0 | **44.96** | 31.32 |
| Input 0 where there is room | 41.20 | 28.84 |
| Half and half where there is room | 44.12 | 30.34 |
| Input 0 where there is room, shorter weights | 44.02 | **31.79** |
| Half and half where there is room, shorter weights | 44.71 | 30.15 |
| *not candidates:* our copies | 42.86 | 31.87 |
| "GradMax, then random" | 39.63 | 26.46 |
| GradMax | 34.81 | 23.45 |
| "GradMax, then input 0" | 36.50 | 22.95 |

- **With Adam: "Random, output 0".** **With SGD (with or without momentum): "Input 0 where there is room, shorter weights"**: a layer that has more inputs than neurons, also after the growth, gets random neurons with incoming weights and bias 0 and outgoing weights 0.3 times as long as those of the old neurons; every other layer gets "Random, output 0".
- The candidates are close: with Adam the first four are within one point, with SGD the first two are half a point apart. On these two seeds our copies are level with the chosen way with SGD (31.87 against 31.79).
- With 0.3 and 0.1 times the rate the order is different (with SGD "Half and half where there is room" and "Input 0 where there is room" lead), and our copies fall far behind (21.3 and 9.1 with SGD). The rule reads only the same rate.
- Consequences: (1) the way for SGD was trained in growing round 6, so the judged seeds 7, 8, 9 of growing round 6 are now trained for the five datasets with SGD; our adjusted way takes its numbers for SGD from there. Both rounds train the same start networks with the same seeds and batches: for the two ways that both rounds train (our copies, "Random, output 0") the ends agree (970 ends compared; the largest difference is 4.5% of the loss after the first generation in one network with 4 layers and plain SGD, where tiny differences of the arithmetic grow). (2) No round of the single growth trained neurons with shorter outgoing weights on the judged seeds, so one growth has no numbers for our adjusted way with SGD. (3) Growing round 5 holds all candidates, so it needs no change.

**Round 8, final (03:10 on 29 December 2026).** All networks are saved: growing round 4 with 135 networks (54 of the tuning seeds, 81 judged), growing round 6 with 99 (54 tuning, 45 judged for the five datasets with SGD). Three networks were lost to the error on numbers that are not finite and trained again with the fix (text with plain SGD, 4 hidden layers, seeds 5, 6 and 9). Growing three times, the judged seeds 7, 8, 9, 81 networks, nine datasets, learning with the same rate:

| Way | Learning | Failed trainings |
| --- | ---: | ---: |
| Random, output 0 | 40.42 | 0 |
| **Our adjusted way** | 39.85 | 1 |
| Half and half where there is room | 39.40 | 1 |
| Our copies | 38.68 | 0 |
| Half and half | 38.22 | 2 |
| Input 0 where there is room | 36.27 | 2 |
| GradMax, then random | 33.88 | 3 |
| Random, input 0 | 33.45 | 2 |
| GradMax, then input 0 | 30.72 | 3 |
| GradMax | 30.47 | 3 |
| *Big from the start* | 47.81 | |

- By the rule, with the same rate and with the best rate of every way: our adjusted way is **better** than GradMax, than "GradMax, then random" and than "GradMax, then input 0". It is not clearly different from our copies (+1.17 points) and from "Random, output 0" (−0.57 points).
- Our copies with the same rate: better than GradMax and than "GradMax, then input 0", not clearly different from "GradMax, then random". With the best rate of every way: no clear difference to any kind of GradMax.
- **The part of our adjusted way that is ours brought no clear gain.** With SGD it was ahead of "Random, output 0" by 0.35, 0.60 and 0.68 points in three datasets and lost 6.77 points on the text with plain SGD, where one of its trainings failed. On the tuning seeds it had been ahead by 0.47 points. The candidates differ by less than the seeds.
- With lower rates: 0.3 times the rate our adjusted way 36.68, our copies 30.13; 0.1 times 29.49 against 18.44, and "Input 0 where there is room" is then the highest (32.55), with "GradMax, then random" (29.72) level with our adjusted way. No verdict of the rule is clear at these rates, except that our copies are worse than "Random, output 0" and the two room ways at 0.1 times the rate.
- By depth (same rate): the lead over "GradMax, then random" is 2.9 points with 1 hidden layer, 4.3 with 2 and 10.8 with 4.
- All failed trainings were on the text with plain SGD.
- The whole unit test file passed at 02:45 (189 tests), before the last changes of the report generator; the experiment code did not change after it.

**04:02:** round 1 of the single growth (the published ways) had real datasets only on the tuning seed 5, because its run was stopped on 28 December when the memory ran out. Its judged seeds are now trained: MNIST and Fashion-MNIST (seeds 7, 8, 9, then 6; layers of 8 neurons; 1, 2 and 4 hidden layers) into `round1/main`, the text (same seeds; 1 and 2 hidden layers) into `extra_round1`, put together at the end. This changes no way and no rule; round 1 only gets the seeds that the other rounds have.

**Growing five times, the judged seeds complete at 03:58 (36 networks, four datasets).** With the same rate: our adjusted way 41.2, "Random, output 0" 41.1, our copies 42.3, "GradMax, then random" 29.5, GradMax 27.0, "GradMax, then input 0" 26.0; no verdict of the rule is clear. The kinds of GradMax failed in 2 of 36 networks each (Fashion-MNIST and MNIST with plain SGD), our adjusted way and our copies in none. With a third of the rate every way but our copies ends lower (our adjusted way 47.4, copies 38.7). With a tenth of the rate "Input 0 where there is room" is the highest (48.7) and our adjusted way (44.9) is worse by the rule than "GradMax, then random" (47.5) and "GradMax, then input 0" (48.1). So the clear lead of round 8 does not hold when the network grows to 128 neurons.

**Growing five times, final (04:48 on 29 December 2026): all 60 networks.** Learning with the same rate, the 36 judged networks: our adjusted way 41.2, "Random, output 0" 41.1, our copies 42.3, "GradMax, then random" 29.5, GradMax 27.0, "GradMax, then input 0" 26.0, big from the start 45.8; no verdict of the rule is clear. With the best rate of every way (chosen on the seeds 5 and 6): our adjusted way 47.5, "Random, output 0" 47.6, "GradMax, then random" 47.5, "GradMax, then input 0" 48.1, GradMax 45.8, our copies 43.1; our adjusted way is better than our copies and level with every kind of GradMax. With a tenth of the rate it is worse than "GradMax, then random" and "GradMax, then input 0". On Fashion-MNIST with Adam the network that has 128 neurons from the start ends higher than every way that grows (its validation loss rises from the second generation on; the reason was not tested). The runs that only repeated saved networks were stopped at 04:48.

**Report 046 at 04:51:** no open marker is left in the text. Every sentence that names a result in words is held by a check in the generator (`check_claims`: rounds 1 to 8, growing, five growths, "the copies were never better by the rule than random neurons with one end at 0"). The page was opened in the browser at 03:20: 12 figures, 34 numbered tables, formulas rendered.

**Round 9 of the report (in the code: single growth, `--round 10`): a little forgetting on purpose. Design written at 05:12 on 29 December 2026, before any of its networks is trained.**

- **Question.** Every way that won so far forgets exactly nothing at the moment of adding. Is that the best amount? A neuron with output 0 gets no gradient for its incoming weights at the first step, because that gradient passes through its outgoing weights. With a little output it learns from the first step, and a little is forgotten. Where is learning minus forgetting largest?
- **Ways.** Random neurons with the same random numbers, whose outgoing weights are s = 0, 0.03, 0.1, 0.3 and 1 times as long as those of the old neurons (s = 0 is "Random, output 0", s = 1 is "Random neurons"); next to them our copies and "Random, input 0".
- **The forgetting function, from the structure alone (no data, no run of the network), fixed now:** what the next layer hears from the new neurons, against what it heard before, is (n / N) · s², because the new neurons have incoming weights as long as the old ones and outgoing weights s times as long. So the forgetting at the moment of adding should rise with the square of s and in proportion to n / N. What one unit of this costs in loss differs from network to network and is not calculated here (Experiment 045 has such a form for copies). The test of the shape: the measured jump of s = 0.3 against s = 0.1 against s = 0.03 should stand as 100 : 11 : 1, and n = 4N against N against N/4 as 16 : 4 : 1.
- **Networks.** One growth, layers of 8 neurons, 1, 2 and 4 hidden layers, N/4, N and 4N new neurons, seeds 5 to 9, three learning rates after the growth. Datasets: made-up numbers, MNIST and Fashion-MNIST with Adam; Fashion-MNIST and MNIST with SGD and momentum; MNIST and Fashion-MNIST with plain SGD.
- **What is reported.** Learning and forgetting against s, with Adam and with SGD, on the seeds 7, 8, 9; the s with the highest learning for each kind of optimizer and each rate; and whether it is clearly better than s = 0 by the rule. No choice is made from it that another run would have to judge. Whatever comes out is reported.

**Round 9 of the report (single growth `--round 10`), the judged seeds complete at 05:34 (63 networks, seven datasets).**

- Forgetting at the moment of adding, in % of the loss before, the mean of the datasets: 1.23 for s = 0.03, 16.40 for s = 0.1, 180.67 for s = 0.3, 1432 for s = 1. Against s = 0.1: 0.075 and 11.0 times, where the shape s² that was written down before the run says 0.09 and 9; at s = 1 87 times against 100. By the number of new neurons (N/4 : N : 4N) 0.32 : 1 : 4.64 against 0.25 : 1 : 4. So over all datasets every ratio is within 30% of the calculated one. Apart by optimizer the fit is less even: at s = 0.3 with SGD 88% measured against 56% calculated, with Adam 304% against 269%.
- Learning at the end with the same rate, Adam / SGD: s = 0 13.13 / 4.65, s = 0.03 13.04 / 4.61, s = 0.1 12.67 / 4.70, s = 0.3 11.48 / 5.15, s = 1 6.82 / −0.01; our copies 10.35 / 3.81; "Random, input 0" 4.79 / 5.21. With Adam learning falls with s. With SGD s = 0.3 learns half a point more than s = 0 (clearly ahead in one of four datasets, behind in none), which is the effect that was expected, and "Random, input 0" reaches the same without any forgetting.
- Learning minus forgetting, the measure of the Experiments 022 to 045, is highest at s = 0 with both kinds of optimizer.
- **Answer: for a random neuron the best amount of forgetting is none.** Our way is not changed by this round.
- Round 1 on its judged seeds (since 05:05, 54 networks): random neurons with output 0 10.92, copies with d = 0.3 8.98, our copies 8.65, Net2Net with a little noise 6.94, opposite pairs 6.04, random neurons 5.35, GradMax 3.50, exact copies −0.88; our copies are now better than GradMax by the rule in one growth too. The caption of Figure 4 said that random neurons end below zero with their best rate; on the judged seeds they end 5.35% above zero with the same rate, and the sentence was corrected.

**Finished at 05:40 on 29 December 2026.** No run of this experiment is going any more.

- All networks are saved and every summary was rewritten from them at 05:39 (`finish.sh` of the scratch folder of the session: it puts the networks of the side folders into the main folders, then `--only-summary` for every round, then the merged views `--round all`, `--round 1+4`, `--round 4+6`). Single growth: rounds 1 to 7 and the round with a little output (`--round 10`, 105 networks). Growing: round 1 (75), round 2 (40 of 75, stopped, not in the report), round 3 (30), round 4 (135), round 5 (60), round 6 (99).
- The report page was generated with `generate_experiment_046_report.py --collect` and `generate_content.py`; every sentence that names a result in words is held by `check_claims`. Opened in the browser at 05:40: 13 figures, 36 numbered tables, formulas rendered, no open marker.
- The whole unit test file passed at 05:39 on the final code (201 tests).
- The side folders under `experiments/output/exp046_fair_comparison_of_the_ways/` (`growing_judged_seeds`, `growing_five_parts`, `extra_round1`, `extra_round1b`, `extra_mnist_sgd`) hold copies of networks that are also in the main folders; they can be deleted.
- Not done, on purpose: no change of the library, no CIFAR-10 (only on Eden), no growing run of growingnn itself. Round 8 on CIFAR-10 would be, from the repository root on Eden (not tried): `PYTHONPATH=. python experiments/exp046_growing_several_times.py --round 4 --datasets cifar10 --seeds 5 6 7 8 9`, then `--round 4 --only-summary`.
- Nothing is committed. Suggested message: `feat(R5): Experiment 046 compares our way to add neurons with GradMax and other published ways (report 046)`.

### 29 December, 08:55: the answer now shows the loss as it is (asked by the user)

- The user could not read the result: the figures showed the loss in % of the loss after the first generation, and the first answer was about our adjusted way. Asked for: the loss itself, GradMax, two other ways and our way, a few datasets, several seeds.
- New top of the report: Figure 1 (validation loss at the end, one picture for every dataset and one for the mean), Table 1 (its numbers), Figure 2 (the loss through all generations). Four ways: GradMax, Net2Net with a little noise, our copies, "Random, output 0". Seven datasets (the five of growing round 1 and the two with plain SGD of growing round 3, the rounds that trained all four), 9 networks each (seeds 7, 8, 9 for 1, 2 and 4 hidden layers), the same learning rate after every growth. No new training.
- Result: our copies end lower than GradMax and than Net2Net in all seven datasets (mean of the datasets 0.767 against 0.839 and 0.798). "Random, output 0" ends lower than our copies in six of the seven (0.747); our copies are lowest on the made-up numbers. With all five seeds the order is the same.
- The summaries of the growing rounds now also hold `loss_itself` and `history_of_the_loss_itself` for every rate (`exp046_grades_of_the_ways.py`). The old Figure 1 (our adjusted way, in %) is now Figure 3; all figures moved by two and all tables by one.
- The report now says in words that "Random, output 0" reaches more validation accuracy than our copies when a network grows three times, and is better there by the rule.
- Checked: generator with all checks (new: `check_the_plain_result`), 202 unit tests, page in the browser (15 figures, 37 numbered tables).
- Open: the user asked for many seeds; there are three judged ones. More seeds for these four ways need a new run of hours (growing round 1 took about four hours for 75 networks next to other runs).

### 29 December, 09:30: the spikes at a growth, and the essence in the Summary (asked by the user)

- The user marked the spikes of the loss at the gray lines of Figure 2 and asked whether they are the forgetting we count, why "Never grows" and "Big from the start" also have them, whether "Random, output 0" is a known way, for a colour of Net2Net that is not close to our copies, and for the essence in the Summary.
- Measured from the saved networks (no new training), with the same learning rate, 63 networks, three growths each, in % of the loss right before a growth:
  - right when the neurons are added, before any step: our copies +2.5%, GradMax, Net2Net and "Random, output 0" 0.0% (they keep the answers);
  - highest record of the first 100 steps after a growth: GradMax 48%, "Random, output 0" 29%, Net2Net 22%, our copies 21%, the network that never grows 6%.
  - Our copies have the lowest spike with plain SGD (MNIST 56, Fashion-MNIST 29; "Random, output 0" 93 and 55). With Adam and with momentum "Random, output 0" has the lowest.
- So the spikes are not the forgetting of our formulas (the change at the moment of adding). They come in the first training steps, for every way. Why was not tested.
- "Never grows" and "Big from the start" move at the gray lines because every network gets a new optimizer and a new order of the examples there (`train_with_records`), as growingnn makes a new optimizer after every action.
- New in the report: Figure 3 and Table 2 (the spikes), the first part of the Summary with Table 38 (the four ways side by side). Net2Net with a little noise is now blue, and our copies are the thick line of every history. Summaries hold `spikes` for every rate.
- Sources checked on the web for "Random, output 0": GradMax (arXiv 2201.05125) sets the incoming weights to 0; Maile et al. 2022 (arXiv 2202.08539); LoRA (Hu et al. 2021) starts with A random and B = 0, and Hayou et al. (NeurIPS 2024) find that order better than the reverse.
- Checked: generator with all checks, 203 unit tests.

### 29 December, 10:35: Firefly, NORTH* and growingnn's old way in the figures 1 to 3 (asked by the user)

- The user asked to compare with ways that have a paper (Firefly, NORTH; by citations or both), to drop "Random, output 0" because it had no paper and no name, and to add the old way of growingnn (the quasi-identity).
- **"Random, output 0" has a name after all**: Maile et al. (2022) call it RandomInit and use it as their baseline (NORTH-Random). My answer before ("no name, no paper") was wrong. It stays in the figures, under that name; the user's reason to drop it no longer holds. Told to the user, who can still have it removed.
- Citation counts could not be read (Semantic Scholar and OpenAlex refused the requests), so both papers are in.
- New ways in `exp046_ways_to_add_neurons.py`, all our own short versions:
  - `firefly` (Wu et al., 2020): splits of all old neurons and n new neurons as candidates, 20 Adam steps on them on 512 examples, integrated gradient with 3 points, the n largest kept with a step of 0.01. The step, the number of steps and of candidates are ours; the paper names no step.
  - `north_select` (Maile et al., 2022): four random candidates for every new neuron, kept by the effective dimension of the answers on 512 examples, ties by the sum of the singular values; outgoing weights 0.
  - `north_weight`: random incoming weights projected onto the kernel of the layer's weights; outgoing weights 0; no examples. Where there is no kernel the random weights stay.
  - `quasi_identity`: growingnn's AddNeurons right before the copies with a calculated difference (commit a3e21a5, 21 December): quasi-identity on every axis, and at a doubling the two halves told apart by 0.1 of the next neuron (weights and biases of the layer).
  - `quasi_identity_of_main`: the same without the difference, as on the branch main.
- Growing round 7: these ways and our copies, seeds 7, 8, 9, the seven datasets of the plain result, only the same learning rate (`RATES_OF_THE_ROUND`). 63 networks in about 7 minutes with 12 workers. Our copies of round 7 end within 3% of those of the rounds 1 and 3 in every dataset (checked by the generator).
- Result, validation loss at the end, mean of seven datasets: NORTH-Select 0.745, RandomInit 0.747, NORTH-Weight 0.754, old way 0.762, **our copies 0.767**, Firefly 0.783, Net2Net 0.798, GradMax 0.839. Our copies are the fifth of eight.
  - Against the old way: our copies end higher in five of the seven datasets, clearly in four, 4% higher on average. The copies with a calculated difference are not better than what they replaced, in this setting. Why was not tested.
  - The quasi-identity without the difference ends at 1.184 (never grows 1.221): at a doubling it makes equal halves that stay equal. With the default of 1.5 times it mixes neighbours; that was not run.
  - Firefly: one of nine networks on MNIST with plain SGD ended at 2.03.
- Spikes: right at adding the old way raises the loss by 209% (it halves what the next layer hears), our copies by 2.5%, Firefly lowers it by 1.0%, the others keep it. Highest loss in the first 100 steps: NORTH-Weight 19%, our copies 21%, Net2Net 22%, RandomInit 29%, GradMax 48%, NORTH-Select 81%, Firefly 162%, old way 209%.
- Report: figures 1 to 3 and tables 1 to 3 with eight ways, a new table of our copies against every other way, the summary table with eight rows, six new rows in the table of the ways, one more sentence in the warning box. 16 figures, 40 numbered tables.
- Checked: generator with all checks, 225 unit tests, page in the browser.
- Open: three seeds only. A round like this one takes minutes, so more seeds for all eight ways in one round are cheap.

### 29 December, 11:40: a line for our copies, a critical difference diagram, best first in every table (asked by the user)

- Figure 1 has a third line, dotted, at the level of our copies in every picture. Its bars stand from the lowest mean loss to the highest.
- New Figure 2: two critical difference diagrams (Demšar, 2006; Nemenyi at 5%) of the loss at the end of the eight ways.
  - Ranked in each of the 63 networks (critical difference 1.32): NORTH-Select 3.13, RandomInit 3.13, NORTH-Weight 3.24, Firefly 3.68, old way 3.79 form one group; our copies 5.14 stand alone, clearly behind these five and clearly ahead of Net2Net 6.75 and GradMax 7.14.
  - Ranked in each of the seven datasets, the usual form (critical difference 3.97): our copies 4.86, not clearly apart from any way. Only RandomInit, NORTH-Select and NORTH-Weight against GradMax, and the first two against Net2Net, are apart.
  - The 63 networks are not 63 separate tasks (nine share a dataset), which the caption says. Friedman statistic 199 and 29, limit 14.1.
  - The networks of the rounds stand in the same order (our copies of both rounds agree one by one within 2%; checked by the generator).
- Figures 3 and 4 (the loss while growing, the spikes) no longer draw the old way and the network that never grows; the captions and Table 3 keep their numbers.
- Every table that compares ways now has the best way first, by the mean with the same learning rate: top row, or left column where the ways are columns. Reference rows and columns ("Big from the start", "Never grows") stand where their mean puts them. Tables that go through a setting (Table 35, 36) keep the order of the setting. A sentence in "What we count" says so.
- Checked: generator with all checks, 225 unit tests, page in the browser (17 figures, 40 numbered tables).

### 29 December, 11:55: why the old way is high in the diagram, and a critical difference diagram of the spikes (asked by the user)

- The user found it odd that the old way (quasi-identity) stands high in the critical difference diagram. It is no contradiction: that diagram ranks the loss at the end, where the old way is the fourth of eight by the mean (0.762) and ends lower than our copies in 43 of the 63 networks. What is bad about it is the spike after a growth (the eighth of eight), and the variant without a difference, which hardly learns and is not in the diagram. The report says this under Figure 2.
- New Figure 5: the same two diagrams for the spikes (the highest loss in the first 100 steps after a growth, the mean of the three growths of a network), with all eight ways.
  - Over the 63 networks (critical difference 1.32), mean ranks from the lowest spike: NORTH-Weight 2.51, RandomInit 2.84, Net2Net 3.63, our copies 3.94, NORTH-Select 4.89, GradMax 5.13, Firefly 5.51, old way 7.56. Our copies: clearly higher spikes than NORTH-Weight, clearly lower than Firefly and the old way, within the critical difference of the others.
  - Over the seven datasets (critical difference 3.97): our copies 3.00, the third; clearly lower spikes than the old way only.
- The summaries hold the spike of every network (`highest_of_networks`). Ranks now share the mean rank when values are equal.
- Checked: generator with all checks, 225 unit tests.

### 29 December, 12:35: the recommendation at the end of the report, and a shorter report (asked by the user)

- The Summary now has a highlighted box "What do we recommend?": stop refining the difference d of the copies; start new neurons with random incoming weights and outgoing weights of 0, with NORTH-Weight as the first choice for growingnn; use the formulas for learning and forgetting for where and how much to grow. The warning box at the top and the first lines of "The answer" point to it.
  - Why stop with d: the old way forgets about 83 times as much as our copies right at adding and still ends lower; for random neurons the best amount of forgetting was none (round 9).
  - Which start: NORTH-Select 0.745, RandomInit 0.747 and NORTH-Weight 0.754 are the three lowest, all with outgoing weights of 0, and their ranks do not tell them apart.
  - Why NORTH-Weight for growingnn: no examples (AddNeurons gets only the network), the lowest spikes, and where a layer has no free direction it is RandomInit, which WidenConv already uses for new channels. NORTH-Select needs examples.
- "Where to go from here?": (1) NORTH-Weight in AddNeurons and the CIFAR-10 growth regression against its reference, plus one language model; (2) more seeds; (3) how much a layer gains from n new neurons, to judge an action without training it, measured again with the new start (Experiment 025 measured it with copies); (4) the spikes.
- Shorter: the part of the top about our adjusted way is one paragraph and three limits (its figure with both rates is gone); the Summary lost five sub-sections that repeated the rounds; the table of the situations moved to the end of round 8. The template went from about 17,000 to about 15,000 words. The rounds are unchanged. The text before the cut is kept in the scratchpad of this session.
- These are recommendations of the report. Nothing in growingnn/ is changed, and the regression has not run.
- Checked: generator with all checks (new: the three best ways and NORTH-Weight's spikes), 225 unit tests, page in the browser (17 figures, 40 numbered tables, the box and its links).
