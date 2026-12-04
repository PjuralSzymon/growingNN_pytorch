# Experiment 015: does the search score see the long-term value of an action?

## Context

This experiment replays one decision of the Monte Carlo 2 search on CIFAR-100 and checks whether the score it uses to rank candidates predicts how good each candidate really is after full training.

## Part 1: the decision that was replayed

Experiment 014 grew the same CIFAR-100 network twice with seed 1. Both versions kept pace until generation 4. There version 1 widened a convolution to 128 channels and ended at 57.9% test with 746 thousand parameters; version 2 added a residual convolution and ended at 47.9% with 116 thousand. The same widening was offered to version 2, but the search ranked it 15th of 35 candidates.

So either the widening was not really better, and version 1 was lucky, or the search score could not see its value. This experiment takes that one decision and measures every option both ways: with the short score the search uses, and with real training to the end of the run.

| Step | What was done |
| --- | --- |
| Rebuild | The generation-4 model of Experiment 014 version 2: the starter grown with the run's recorded actions and training recipe (33.1 thousand parameters). The run saved no weights, so the architecture and recipe match, the weights do not. |
| Arms | 13 candidates of the recorded search plus the unchanged model (control): the search's 4 finalists, all 8 widenings and the residual-block duplicate. |
| Score | Each arm scored 3 times in 4 settings: 10, 20 and 30 scoring epochs on the simulation set (10 is what the run used), and 10 epochs judged on the whole validation set (as the finalist step does). |
| Real training | Each arm trained once for 150 epochs on the full training set: the rest of the run's learning-rate schedule (generations 5–9), with no further action. |

> [!CAPTION] Table 1. The setup. Simulation set: CCS, 10% of the training set (4,500 of 45,000). Validation set 5,000 images. 70 units in total, about 11.4 hours.

## Part 2: what happens with real training

The real training answers the first question: which action was actually the best?

**What we check: was the widening really better than the action the search chose?**

![Validation accuracy of every arm during 150 epochs of real training](/assets/experiments/015-real-curves.png)

> [!CAPTION] Figure 1. Validation accuracy per epoch of the 14 arms trained for real. Red is the action the search chose, black the unchanged model, blue the widenings, gray the other actions. Gray vertical lines are generation boundaries (30 epochs), numbered as in the original run.

**Answer: yes. The chosen action was the worst of all 14 arms, 47.7%, even below doing nothing (48.1%).** The two widenings to 128 channels were the best: widening `conv1` reached 52.0% and widening `block_conv` (the version 1 choice) 51.7%, 4.3 and 4.0 pp above the chosen action. Every widening ended above the chosen action. The arms are close for the first 60 epochs and separate in generations 7–9, when the learning rate is low.

## Part 3: does the score predict the real result?

The search scores a candidate by training it briefly on the simulation set and taking the mean validation accuracy of the last 2 scoring epochs. A useful score should rank the candidates in the same order as real training.

**What we check: do higher-scoring candidates end higher after real training, and does a longer or larger score help?**

![Score against real validation accuracy for every scoring setting](/assets/experiments/015-score-vs-real.png)

> [!CAPTION] Figure 2. Each point is one arm: its score (x, mean of 3 measurements) and its real validation accuracy after 150 epochs (y). Spearman ρ is the rank correlation over the 13 candidates (the control has no recorded search score). The last panel shows the number of parameters after the action instead of a score. Colors as in Figure 1.

**Answer: no, the order is reversed in every setting.** The higher a candidate scores, the worse it ends after real training.

| Scoring setting | ρ with real validation after 30 epochs | ρ with real validation after 150 epochs |
| --- | ---: | ---: |
| Recorded search score (from the run) | −0.58 | −0.59 |
| 10 scoring epochs (as in the run) | −0.81 | **−0.85** |
| 20 scoring epochs | −0.57 | −0.65 |
| 30 scoring epochs | −0.70 | −0.79 |
| 10 epochs on the whole validation set | −0.64 | −0.80 |

> [!CAPTION] Table 2. Spearman rank correlation between the score and the real validation accuracy, 13 candidates. 1 would be a perfect ranking, 0 no relation, −1 a reversed ranking. With 13 candidates, |ρ| above about 0.56 is unlikely by chance (p < 0.05).

Neither more scoring epochs nor a larger validation set fixes it: all settings stay between −0.57 and −0.85. The size of the network after the action predicts the result much better than any score (last panel of Figure 2): the two 119-thousand-parameter widenings are first, the control and the small convolutions last.

![Rank by score against rank by real training](/assets/experiments/015-ranks.png)

> [!CAPTION] Figure 3. Each candidate's rank by the 10-epoch score (left, as the search sees it) and by real validation after 150 epochs (right). Lines that cross mean the score ordered the pair wrongly. Colors as in Figure 1.

The two residual convolutions, ranked first and second by the score, end last and second to last. The best real candidate, widening `conv1` to 128, is ranked 8th of 13 here and was 23rd of 35 in the recorded search.

| Action | Parameters (thousands) | Search rank (of 35) | 10-epoch score | Real after 30 epochs | Real after 150 epochs | Training after 150 epochs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Widen `conv1` to 128 | 119.0 | 23 | 37.3% | 45.4% | **52.0%** | 58.4% |
| Widen `block_conv` to 128 (version 1's choice) | 119.0 | 15 | 37.0% | 45.2% | 51.7% | 58.5% |
| Duplicate block | 51.7 | 6 | 36.8% | **46.2%** | 51.4% | 54.5% |
| Widen `seq_conv_1` to 128 | 88.7 | 32 | 36.9% | 44.9% | 51.0% | 56.2% |
| Seq. conv `conv1`→`seq_conv_0` (finalist) | 42.4 | 4 | 36.8% | 44.9% | 50.6% | 52.2% |
| Widen `conv1` to 64 | 61.7 | 8 | 37.0% | 44.0% | 50.1% | 53.6% |
| Widen `block_conv` to 64 | 61.7 | 25 | 37.4% | 45.1% | 49.9% | 53.3% |
| Widen `seq_conv_0` to 128 | 64.1 | 5 | 37.4% | 44.0% | 49.8% | 51.3% |
| Widen `seq_conv_1` to 64 | 51.6 | 16 | 38.1% | 43.6% | 49.3% | 52.2% |
| Seq. conv `conv1`→`seq_conv_1` (finalist) | 42.4 | 3 | 38.3% | 43.9% | 49.0% | 51.3% |
| Widen `seq_conv_0` to 64 | 43.4 | 9 | 37.7% | 44.1% | 49.0% | 50.3% |
| No action (control) | 33.1 | — | 37.1% | 43.0% | 48.1% | 49.0% |
| Res. conv `conv1`→`block_conv` (finalist) | 42.3 | 2 | **39.3%** | 41.9% | 48.1% | 49.1% |
| **Res. conv `conv1`→`seq_conv_1` (chosen)** | 42.3 | **1** | 38.7% | 43.1% | 47.7% | 48.7% |

> [!CAPTION] Table 3. All 14 arms, sorted by real validation accuracy after 150 epochs. Search rank is the position in the recorded Experiment 014 search; the 10-epoch score is the mean of the 3 new measurements, on the simulation set. "Real" columns are validation accuracy from the real training.

The scores lie within 2.5 pp of each other (36.8–39.3%), and each is the mean of only 3 short trainings; the real results spread over 4.3 pp. The arms with large new layers start from a less trained state and learn more slowly in the first epochs, which is all the score sees. They pay off only after many epochs.

## Summary

![Score against real validation accuracy for every scoring setting](/assets/experiments/015-score-vs-real.png)

> [!CAPTION] Final figure. The same as Figure 2: every scoring setting ranks the candidates in reverse order of their real result.

**The main result: at this decision the search score is not just noisy but reversed. It ranks candidates opposite to their real value (ρ = −0.85 for the setting the run used), and the action it chose was the worst of 14, below doing nothing.**

- **The widening was really better.** Widening to 128 channels ended 4.0–4.3 pp above the chosen residual convolution, so version 1 of Experiment 014 was not just lucky.
- **Longer or larger scoring does not help.** 20 or 30 scoring epochs and the whole validation set all stay strongly negative (−0.65 to −0.80).
- **Size predicts better than the score.** Real accuracy rises with the number of parameters after the action; the score favors the small actions that learn fastest at first.
- **This explains Experiments 014 and 016.** The search grows slowly and the final result depends on whether it happened to pick an early widening.

**Room for improvement:** this is one decision of one run on one dataset, with weights rebuilt from the recipe rather than the original ones, and each arm was trained for real only once, so differences below about 1 pp between arms are uncertain. Next: replay decisions from other generations and from CIFAR-10, and test a score that takes the long-term value into account, for example one that rewards added capacity or extrapolates the learning curve, against the real ranking measured here.

**Data:** results in `experiments/output/train_cifar10/runs/exp015_decision_replay/v1/gen_4` (`summary.json`, one file per unit), source run `experiments/output/train_cifar10/runs/exp014_bigger_datasets/v2/mc2/cifar100/seed_1`, script `experiments/queued/train_cifar100_exp015_decision_replay.py`, snapshot `documentation/website/data/experiments/experiment-015-decision-replay.json`, charts `documentation/website/scripts/generate_experiment_015_charts.py`.
