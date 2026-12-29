# Experiment 026: how much should the size of a network count in the score of a search?

## Context

growingnn grows a small network step by step. After every generation of training, a **simulation algorithm** tries the possible changes (actions) for a short time, gives every changed network (a **candidate**) a **score**, and applies the best action; one such round is a **search**. We want a network that is as small as possible and still learns its task, so the score has a part for how well a candidate learns and a part for how small it is, joined by a weight. Experiment 038 tests a new size part and two new learning parts on CIFAR-10. A short probe on six datasets (Experiment 026) looks at where to go next.

> [!NOTE] **Result.** Without a size weight the accuracy is still the best: 78.3% with 224,259 parameters (means of six runs), against 76.4% with 84,556 for the log accuracy difference and 69.0% with 97,409 for the accuracy difference. With a size weight the log accuracy difference is the best: 59.3% with 7,645 parameters at the weight 0.25, against 51.2% with 1,487 for the accuracy. But every tested size weight was too high: the weights to test next lie between 0 and 0.1.

## Setup

### What we check

**The score.** A simulation algorithm trains every candidate for a short time on a small part of the training data (the **scoring training**) and then scores it:

`score = (learning part + w × size part) / (1 + w)`

w is the **size weight**. Both parts lie between 0 and 1, and a higher score is better. One setting of the parts and the weight is a **scoring**.

| Part of the score | What it is | Examples |
| --- | --- | --- |
| **accuracy** | $\text{accuracy}_{\text{after}}$: the validation accuracy of the candidate after its scoring training | 0.47 for 47% |
| **accuracy difference** | $0.5 + 0.5 \times (\text{accuracy}_{\text{after}} - \text{accuracy}_{\text{before}})$, where $\text{accuracy}_{\text{before}}$ is the accuracy of the candidate right after the action, before its scoring training | no change 0.5; a rise of 1 point 0.505; 5 points 0.525 |
| **log accuracy difference** | the same difference of the two accuracies, smoothed by a logarithm: $0.5 + 0.5 \times \log(1 + 100 \times (\text{accuracy}_{\text{after}} - \text{accuracy}_{\text{before}})) \,/\, \log(101)$ for a rise; a fall of the same size lies as far below 0.5. The logarithm spreads the small differences and flattens the large ones | no change 0.5; a rise of 1 point 0.575; 5 points 0.694; 10 points 0.760; a fall of 1 point 0.425 |
| **size part** | $1 \,/\, (1 + \log_2(\text{parameters}_{\text{after}} \,/\, \text{parameters}_{\text{before}}))$: the parameters of the candidate after the action, and of the network before the search | a candidate that adds nothing 1; twice as large 0.5; four times as large 0.33 |
| :r[**Not part of this experiment**]: | :r[The rows below were not tested. After the results of Section 5 they are worth testing.]: |  |
| :r[**log accuracy**]: | :r[$\log(1 + 100 \times \text{accuracy}_{\text{after}}) \,/\, \log(101)$: the accuracy itself, with no difference, smoothed by the same logarithm. It lies between 0 and 1, spreads the low accuracies and pulls the high ones together]: | :r[0% gives 0; 10%, 0.52; 47%, 0.84; 80%, 0.95]: |
| :r[**accuracy difference from the root**]: | :r[$0.5 + 0.5 \times (\text{accuracy}_{\text{after}} - \text{accuracy}_{\text{root}})$, where $\text{accuracy}_{\text{root}}$ is the accuracy of the network before the action (the root of the search). The two differences above count from the accuracy right after the action, so they see only the scoring training. Within one search this one orders the candidates as the accuracy does]: | :r[network at 60%: a candidate that ends at 61% gets 0.505; at 54%, 0.47]: |
| :r[**log accuracy difference from the root**]: | :r[the same difference from the root, smoothed by the logarithm of the log accuracy difference. It spreads the candidates that end close to the network]: | :r[network at 60%: a candidate that ends at 61% gets 0.575; at 54%, 0.289]: |
| :r[**log loss**]: | :r[$1 \,/\, (1 + \log_2(1 + \text{loss}_{\text{after}}))$: the formula of the size part with the loss of the candidate after its scoring training. No accuracy]: | :r[loss 0 gives 1; loss 1, 0.5; loss 3, 0.33; loss 7, 0.25]: |
| :r[**log loss difference**]: | :r[$0.5 + 0.5 \times (\log_2(\text{loss}_{\text{root}}) - \log_2(\text{loss}_{\text{after}}))$, kept between 0 and 1: the loss of the network before the action against the loss of the candidate after its scoring training. The same relative change counts the same at every loss, as the size part does for the parameters. No accuracy]: | :r[the same loss 0.5; 10% lower 0.576; half the loss 1; twice the loss 0]: |

> [!CAPTION] Table 1. The parts of the score. Each scoring uses one of the three learning parts with the weight 1. The size part and the two difference parts are new. The red rows are not part of this experiment: the results of Section 5 make them worth testing.

![Example candidates of one network in each of the three learning parts](/assets/experiments/026-learning-parts.png)

> [!CAPTION] Figure 1. An example, not a measurement: a network with 60% accuracy and its candidates, which end the scoring training at 54% on average. Each panel shows how many candidates get which score in one learning part; the bracket spans the middle 90%. The diamond is one more candidate: its action lowers the accuracy to 35% first, and it ends at 53%.

The accuracy is the old score: a candidate that reaches 56% gets 0.56. The accuracy difference gives 0.5 for no change and pulls the candidates together (0.06 wide instead of 0.12); the log accuracy difference spreads them apart (0.25 wide). Both differences count from the accuracy right after the action, so the candidate with the diamond is in the middle by accuracy and first by both differences (Section 5).

![The accuracy a candidate must gain to make up for its size, for four size weights](/assets/experiments/026-size-part-and-weight.png)

> [!CAPTION] Figure 2. What the size weight asks. Across: the size of a candidate, as a multiple of the network before the search (log scale). Up: how many points of accuracy the candidate must gain to make up for its size, when the learning part is the accuracy. The numbers are the points for a candidate twice as large.

For example, with the size weight 0.1 a candidate twice as large as the network must gain 5 points of accuracy to make up for its size, and a candidate four times as large 6.7 points. With the size weight 1 it is 50 and 66.7 points.

### Analyzed metaparameters

**Experiment 038** trains 66 runs on CIFAR-10:

`66 runs = (5 + 3 + 3) scorings × 2 simulation algorithms × 3 seeds`

The accuracy is tested with five size weights and each of the two difference parts with three (Table 2). Every scoring ran with both simulation algorithms, the Boltzmann search and Monte Carlo 2, and with the seeds 1, 2 and 3. So every scoring has three seeds with each algorithm.

| Learning part (weight 1) | Size weights | Scorings |
| --- | --- | ---: |
| accuracy | 0, 0.1, 0.25, 0.5, 1 | 5 |
| accuracy difference | 0, 0.25, 1 | 3 |
| log accuracy difference | 0, 0.25, 1 | 3 |

> [!CAPTION] Table 2. The 11 scorings of Experiment 038. The accuracy with the size weight 0 is the score that growingnn used on CIFAR-10 before. Only the size weights 0, 0.25 and 1 ran with all three learning parts.

**The probe (Experiment 026)** trains the log accuracy difference with four small size weights, and the old score of each dataset, on six datasets with one seed. It was made to show a direction, not to decide anything.

| Setting | Experiment 038 | Probe (Experiment 026) |
| --- | --- | --- |
| Data | CIFAR-10: 45,000 training images (random crop, flip, random erasing), 5,000 validation images | CIFAR-10, CIFAR-100, TinyStories and three time series (Strawberry, ECG5000, Epilepsy) |
| Start network | one convolution and one residual block, 8 channels: 904 parameters | 904 (CIFAR-10), 1,624 (CIFAR-100), 8,328 (TinyStories), 3,646 to 3,736 (time series) |
| Training | 10 generations of 30 epochs, SGD with momentum, one cosine learning rate from 0.1 | images as in Experiment 038; TinyStories 10 generations of 10 epochs, AdamW; time series 10 generations of 15 epochs, SGD at 0.025 |
| Scorings | the 11 of Table 2 | the old score of the dataset (accuracy on the images, 1 / (loss + 1) on the others, no size weight), and the log accuracy difference with the size weights 0, 0.05, 0.1 and 0.15 |
| Simulation algorithms | **Boltzmann search**: 7 measurements for every possible action, temperature 0.0025, 10 scoring epochs. **Monte Carlo 2**: 25 minutes a search, 10 scoring epochs, then its best 4 candidates are measured twice more | the Boltzmann search of the current library: its scoring trainings grow from 3 to 17 epochs during a search (TinyStories: 2 epochs, at most 400 measurements) |
| Scoring training | on a simulation set of 4,500 training images; the accuracy is the mean of its last 2 epochs | as each dataset was scored before |
| Seeds | 1, 2 and 3 | 1 |
| Runs | 66, all finished | 30 started, 28 finished |
| How a run counts | validation accuracy as the mean of the last 10 epochs, and the parameters at the end | the same; on TinyStories the validation loss |
| Code | branch `work/score-normalization`, commit `1c5b002` | branch `work/new-year-exp-probe`, commit `1c1de6a`, with the attention and feed-forward actions on (offered on TinyStories only) |

> [!CAPTION] Table 3. Settings of the two experiments.

**The rule, fixed before the runs:** a scoring makes the networks smaller when they are smaller with every seed. It costs (or gains) accuracy when the mean difference of the seeds is larger than twice its standard error.

## Part 1: eleven scorings on CIFAR-10 (Experiment 038)

### 1. Which learning part grows the best networks, without and with a size weight?

The three learning parts can be compared at the size weights 0, 0.25 and 1: only these ran with all three. The size weights 0.1 and 0.5 ran with the accuracy alone and come in Section 2.

![The three learning parts at the size weights 0, 0.25 and 1: accuracy, parameters and time](/assets/experiments/026-learning-parts-by-size-weight.png)

> [!CAPTION] Figure 3. The three learning parts at the size weights 0, 0.25 and 1, with the Boltzmann search (left) and Monte Carlo 2 (right). Top: validation accuracy as the mean of the last 10 epochs. Middle: parameters at the end (log scale). Bottom: the time of the whole run in hours, on the same kind of GPU; each search of Monte Carlo 2 has a fixed time of 25 minutes. Dots are the three seeds; the line with the number is their mean.

![Validation accuracy against parameters of every run with the size weight 0, 0.25 or 1, and the mean of each learning part](/assets/experiments/026-accuracy-and-size.png)

> [!CAPTION] Figure 4. The same runs in one picture: validation accuracy against parameters at the end. A small mark is a run. A large mark is the mean of the six runs of one learning part at one size weight (both simulation algorithms). The shape is the size weight. The best place is the upper left: high accuracy with few parameters.

**Answer: without a size weight the accuracy, with a size weight the log accuracy difference.**

- **Size weight 0:** the two difference parts grow smaller networks and end lower. Section 5 shows why.
- **Size weight 0.25:** only the log accuracy difference still grows. At the weight 1 all three stay near the start network: 49.9% to 52.0%, where the start network alone reaches 42.9%.
- **By the rule fixed before the runs,** only Monte Carlo 2 shows a difference to the accuracy: the log accuracy difference costs 4.6 ± 1.6 points without a size weight and gains 9.3 ± 1.1 with 0.25. With the Boltzmann search both are within chance.
- **The middle is almost empty** (Figure 4): only the log accuracy difference with the size weight 0.25 lies between the two ends. The networks we look for lie there and above.

### 2. How does the size weight change each of the three?

![Validation accuracy and parameters against the size weight, for each learning part](/assets/experiments/026-effect-of-the-size-weight.png)

> [!CAPTION] Figure 5. Each learning part against its size weight, with the Boltzmann search (left) and Monte Carlo 2 (right). Top: validation accuracy as the mean of the last 10 epochs. Bottom: parameters at the end (log scale). Small dots are the three seeds, a line joins their means. The accuracy ran with five size weights, the two difference parts with three. The gray band marks the size weights between 0 and 0.1, which were not tested.

**Answer: every tested size weight was too high. The accuracy has already stopped growing at 0.1, the lowest weight that was tested, so the size weights that matter lie between 0 and 0.1.**

With the weight 0.1 the accuracy ends at 52.0% and 55.2% instead of 76.6% and 79.9%, with 1,805 and 2,419 parameters. The two difference parts were not tested between 0 and 0.25 at all.

![Training accuracy and parameters of every epoch for four scorings](/assets/experiments/026-training.png)

> [!CAPTION] Figure 6. Training accuracy (top) and parameters (bottom, log scale) of every epoch, for the accuracy and the log accuracy difference without a size weight (solid) and with the size weight 0.25 (dashed), as the mean of three seeds (for the parameters the geometric mean), with the Boltzmann search (left) and Monte Carlo 2 (right). Gray vertical lines are the generation boundaries (30 epochs a generation); one action is applied at each of them.

With the size weight 0.25 the accuracy stops growing at the first search: the network takes nine small actions and stays close to its start size. The log accuracy difference still grows a little with the same weight.

### 3. How are the scores of the candidates distributed, generation by generation?

**What we check.** A simulation algorithm only compares the candidates of one search with each other. So what counts is how far apart they lie: the **spread** of a score is its standard deviation over the candidates of one search. The two figures show the measured version of Figure 1 for the search after every generation.

![The scores of the candidates for every generation, Boltzmann search](/assets/experiments/026-scores-by-generation-boltzmann.png)

> [!CAPTION] Figure 7. Boltzmann search: how many candidates get which score, for each learning part (columns) in the search after each generation (rows), in the runs without a size weight, the three seeds together. The number in a panel is the **spread**: the standard deviation of the scores of the candidates of one search (the median of the three seeds). A larger spread means that the candidates lie further apart. The dashed line at 0.5 is a candidate whose accuracy does not change.

![The scores of the candidates for every generation, Monte Carlo 2](/assets/experiments/026-scores-by-generation-monte-carlo-2.png)

> [!CAPTION] Figure 8. The same with Monte Carlo 2.

| Learning part | Spread of the candidates | Noise of one measurement | Real differences | Spread of the size part | Size weight of equal say |
| --- | ---: | ---: | ---: | ---: | ---: |
| accuracy | 0.020 | 0.024 | 0.008 | 0.196 | **0.10** |
| accuracy difference | 0.013 | 0.013 | 0.007 | 0.175 | **0.08** |
| log accuracy difference | 0.053 | 0.060 | 0.026 | 0.171 | **0.31** |

> [!CAPTION] Table 4. The Boltzmann search, medians over all its searches (135 with the accuracy, 81 with each difference part). Noise of one measurement: how much the measurements of the same candidate differ. Real differences: the spread of the candidates with the noise taken out. Size weight of equal say: the weight at which the size part spreads the candidates as far as the learning part does.

**Answer: the accuracy and the accuracy difference stay narrow in every generation, and the log accuracy difference is the widest. The size part is about ten times wider than the accuracy (0.196 against 0.020), so a size weight counts ten times more than its number says.**

- **The scores are mostly noise:** measuring the same candidate again changes its accuracy by 2.4 points, and the candidates really differ by 0.8.
- **Wider is not more exact:** the logarithm spreads the candidates 3.9 times further and the noise 4.7 times. It only moves the balance against the size, which is why the log accuracy difference still grew at 0.25.

### 4. Which size weights should be tested next?

**What we check.** A size weight is a price for size: next to the accuracy, a candidate twice as large as the network must gain 100 × w × 0.5 points of accuracy to win against a candidate that adds nothing. Figure 9 compares this price with what the candidates of the simulations show.

![The candidates of the searches scored by accuracy alone, and what two size weights ask of them](/assets/experiments/026-price-of-a-doubling.png)

> [!CAPTION] Figure 9. The candidates of the searches that were scored by the accuracy alone (Boltzmann search, three seeds; the 24 of 27 searches that have a candidate adding under 10%; 650 candidates). Across: how many times larger the candidate is than the network before the search. Up: its accuracy after the scoring training (the mean of its measurements), in points above the best candidate of the same search that adds under 10% (pale dots). A candidate must lie above the green line of a size weight to win.

| Size weight next to the accuracy | Accuracy a candidate twice as large must gain (points) | Larger candidates that can still win | Size of the chosen action | Growth of a run of 9 such actions |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 51% | ×1.61 | ×148 |
| **0.005** | 0.25 | 48% | ×1.47 | ×81 |
| **0.01** | 0.5 | 45% | ×1.45 | ×46 |
| **0.02** | 1 | 39% | ×1.39 | ×21 |
| **0.05** | 2.5 | 22% | ×1.19 | ×9 |
| 0.1 | 5 | 8% | ×1.14 | ×5 |
| 0.25 | 12.5 | 0% | ×1.08 | ×2 |

> [!CAPTION] Table 5. Size weights next to the accuracy; the proposed ones are bold. Can still win: of the 598 candidates of Figure 9 that add more than 10%, the share above the line of the weight. The last two columns replay the recorded searches with the weight; nothing is trained again. The real runs with the weight 0.1 grew 1.7 to 2.3 times, less than the replay says, so the replay shows only the direction.

**Answer: next to the accuracy, the size weights 0.005, 0.01, 0.02 and 0.05. They ask 0.25 to 2.5 points of accuracy from a candidate twice as large, and 22% to 48% of the larger candidates can still win. The tested weight 0.1 asks 5 points, and only 8% can win.**

- **What a larger candidate shows:** twice as large gives 0.36 points more accuracy after the scoring training (median of 130 searches), but 4.1 points at the end of a run. So a size weight has to be judged by the networks it grows.
- **Next to the log accuracy difference** the same range is about 3 times as high, because the size counts that much less next to it (Table 4).

### 5. Do the two difference parts reward the right actions?

**What we check.** Both difference parts count the rise during the scoring training from the accuracy right after the action. So an action that lowers the accuracy first gets its way back counted as a rise. Figure 10 counts how many of the chosen actions lowered the accuracy, and by how much, in the runs without a size weight. Figure 11 does the same for the runs with a size weight.

![How many chosen actions lowered the accuracy by more than 1, 2, 3 and more points, for each learning part, without a size weight](/assets/experiments/026-actions-that-break-the-network.png)

> [!CAPTION] Figure 10. The runs with the size weight 0 only. Measured on the actions that the simulations chose: 54 with each learning part (both simulation algorithms, three seeds, 9 actions a run). A dot is how many of them lowered the validation accuracy by more than the number of points across, at the moment the action was applied, before any training. The number above the first dot of a line is its count for more than 1 point.

![The same counts for the runs with the size weights 0.25 and 1](/assets/experiments/026-actions-that-break-the-network-with-a-size-weight.png)

> [!CAPTION] Figure 11. The same for the runs with a size weight: 0.25 and 1, the two that ran with all three learning parts (54 chosen actions with each learning part and weight). The accuracy also ran with the size weights 0.1 and 0.5: 0 and 1 of its chosen actions lowered the accuracy by more than 1 point.

**Answer: no, with and without a size weight. Without one the accuracy chose an action that lowers the accuracy in 1 of 54 cases, the accuracy difference in 31 and the log accuracy difference in 18. At the size weights 0.25 and 1 the accuracy chose none, the accuracy difference 10 and 10 and the log accuracy difference 18 and 10. The difference parts count the way back from such a fall as a large rise.**

- **A rise is mostly a way back:** 86% of the 12,379 candidates that the two difference parts scored ended the scoring training below where they started, and the rise that the score saw follows the fall almost exactly (correlation 0.97 and 0.93).
- **These actions bring less:** in the runs without a size weight, the generation after them raised the accuracy by 1.9 points, against 4.3 to 4.8 after the others. They are also smaller (1.20 times the network against 1.47, median), which is why the two difference parts grow smaller networks even without a size weight.
- **How to repair it:** count the rise from the accuracy of the network before the action. Then the difference orders the candidates exactly as the accuracy does.

## Part 2: the probe on six datasets (Experiment 026)

### 6. Do small size weights next to the log accuracy difference grow small networks that are still good?

**What we check.** The probe tries smaller size weights next to the log accuracy difference (0, 0.05, 0.1 and 0.15) on six datasets: two image sets, a language model (TinyStories) and three time series. On every dataset one more run uses the old score of that dataset. Every run has one seed, so the probe shows a direction and decides nothing. A good result ends with fewer parameters than the old score and the same accuracy.

![Parameters at the end of every run of the probe](/assets/experiments/026-probe-on-six-datasets.png)

> [!CAPTION] Figure 12. The probe: parameters at the end of every run (log scale), one panel for each dataset. Blue: the old score. Orange: the log accuracy difference with the size weight written below. The number at a dot is the validation accuracy (on TinyStories the validation loss, where lower is better). Hollow dots are the runs that were still training: CIFAR-100 with 0.05 after 270 of 300 epochs, Strawberry with 0.15 after 105 of 150 epochs. Dashed line: the start network.

| Dataset | Old score | Log accuracy difference, size weight 0 | 0.05 | 0.1 | 0.15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **CIFAR-10** | 78.1% · 80,448 | 80.4% · 527,080 | 59.9% · 6,280 | 62.5% · 8,280 | 77.2% · 91,328 |
| **CIFAR-100** | 52.1% · 508,288 | 45.7% · 111,296 | *48.6% · 162,272 after 270 of 300 epochs* | 52.2% · 347,645 | 42.2% · 87,776 |
| **TinyStories** | 2.67 · 78,312 | 4.22 · 8,496 | 4.17 · 8,508 | 4.20 · 8,496 | 4.17 · 8,508 |
| **Strawberry** | 98.2% · 54,514 | 96.9% · 27,882 | 97.6% · 6,270 | 97.1% · 18,834 | *96.1% · 6,446 after 105 of 150 epochs* |
| **ECG5000** | 94.0% · 32,465 | 94.0% · 51,045 | 93.9% · 27,333 | 94.0% · 4,657 | 93.7% · 5,229 |
| **Epilepsy** | 97.8% · 602,412 | 97.8% · 14,068 | 97.8% · 17,028 | 97.8% · 4,828 | 98.0% · 5,964 |

> [!CAPTION] Table 6. The runs of Figure 12: validation accuracy (on TinyStories validation loss) and parameters at the end. In italics the runs that were still training, with their latest epoch.

**Answer: on the time series yes, but these tasks hardly needed growth. On CIFAR-10 and CIFAR-100 the size weights have no order. On TinyStories nothing grew (Section 7).**

- **Time series:** the same accuracy with far smaller networks, for example on Epilepsy 4,828 parameters instead of 602,412, both at 97.8%. But on ECG5000 the start network reached 93.4% to 93.8% before any action.
- **CIFAR:** on CIFAR-10 the size weights 0.05 and 0.1 stayed at 6,280 and 8,280 parameters, and the larger weight 0.15 grew to 91,328. One seed cannot put the weights in an order.
- **The fault of Section 5 decides more than the weight:** the two CIFAR runs whose simulations chose no action that breaks the network grew largest and ended best.

### 7. Why did TinyStories not grow?

![TinyStories in the probe: training accuracy and parameters of every epoch, for all five runs](/assets/experiments/026-probe-tinystories-histories.png)

> [!CAPTION] Figure 13. TinyStories in the probe: training accuracy (top) and parameters (bottom, log scale) of every epoch, one line for each of the five runs: the old score (blue) and the log accuracy difference with the size weights 0, 0.05, 0.1 and 0.15 (orange, one line style each). Gray vertical lines are the generation boundaries (10 epochs a generation); one action is applied at each of them.

With the old score the training accuracy rises from 15.7% to 41.0% and the network grows to 78,312 parameters. With the log accuracy difference the four runs stay at 18.8% or below and at 8,496 to 8,508 parameters, and the first epoch after an action is a little worse than the one before it (-1.0 points on average).

**What we check.** First whether the search could tell the candidates apart and which ones it chose (Figure 14), then what the chosen actions did to the network (Figure 15).

![The scores of the TinyStories candidates for every generation, with the old score and with the log accuracy difference, and the chosen candidates](/assets/experiments/026-probe-tinystories-scores.png)

> [!CAPTION] Figure 14. TinyStories in the probe, drawn like Figure 7: how many candidates get which value of the learning part, with the old score (left, one run) and with the log accuracy difference (right, its four runs together), in the search after each generation (rows). A black triangle is a candidate that the search chose. The dashed line at 0.5 is a candidate whose accuracy does not change. The number in a panel is the spread: the standard deviation over the candidates of one search (the median of the searches in the panel).

- **The log accuracy difference tells the candidates apart:** they lie 0.11 apart, against about 0.0011 with the old score.
- **The search chose the top of the distribution every time:** all 36 chosen candidates lie between 0.73 and 0.80, in the upper of the two groups.
- **But the upper group is not a group of good actions.** A value of 0.73 to 0.80 is a rise of 7.0 to 14.8 points of accuracy within the 78 training steps of a scoring training. For comparison, with the old score the largest gain in the whole first epoch after an action was 4.0 points of training accuracy.

![TinyStories in the probe: validation accuracy of every epoch and right after every action](/assets/experiments/026-probe-tinystories.png)

> [!CAPTION] Figure 15. TinyStories in the probe: validation accuracy of every epoch with the old score (blue) and with the log accuracy difference (orange, the mean of its four runs with the size weights 0 to 0.15). A triangle is the accuracy right after an action was applied, before any training; a thin line joins it to the accuracy before the action. Gray vertical lines are the generation boundaries (10 epochs a generation).

**Answer: the search worked, the score did not. Every one of the 36 chosen actions broke the network: the validation accuracy fell from 18.4% to 5.3% on average when the action was applied, the scoring training brought it back, and the score counted the way back as a rise of 12.2 points.**

- **A candidate that keeps what the network learned cannot win:** in its scoring training it rose by 0.2 points (median of all candidates), the chosen ones by 12.2.
- **The chosen actions added almost nothing:** 34 of the 36 were `AddResLinearLayer`, a small linear layer on a side path, and 2 a normalization. A whole run added 168 to 180 parameters.

### 8. A side question: does one temperature of the Boltzmann search fit every score?

**What we check.** This is not why TinyStories did not grow. The Boltzmann search prefers better candidates by a fixed temperature, 0.0025, which was chosen for accuracies on CIFAR-10. How strongly it prefers them depends on how many temperatures apart the scores lie, so Figure 16 counts the scores in temperatures.

![How far the scores of the candidates lie from the middle of their search, in temperatures, for every generation](/assets/experiments/026-scores-in-temperatures.png)

> [!CAPTION] Figure 16. How far the score of every candidate lies from the middle candidate (the median) of its search, counted in temperatures of the Boltzmann search (0.0025), in the search after each generation (rows). Left: the accuracy on CIFAR-10 (Experiment 038, three seeds). Middle and right: the TinyStories searches of Figure 14. The gray band reaches 10 temperatures to each side. The number in a panel is the spread, counted in temperatures. The right column has a wider axis; candidates beyond an axis are counted at its end.

**Answer: no. The same temperature gives a different search with every score. No result here shows that this did harm, so it is a setting to test and not a finding.**

- **Left, about 10 temperatures apart:** the search can tell the candidates apart and still measured every possible action.
- **Middle, 0.4:** the search draws almost evenly: it spread the 400 measurements of a search over 92 to 147 candidates. TinyStories still grew with this score.
- **Right, 42 to 44:** the search stays with the few best candidates: the same number of measurements went to 10 to 21 candidates.

A temperature that follows the spread of the scores would remove this, but that is a change to the algorithm and is not made now. The temperature is a setting of `gnn.BoltzmannSearch`, so the next experiments can run the same 4 temperatures for every dataset and every score: 0.0001, 0.0005, 0.0025 and 0.01; 0.0025 is the default.

| Dataset | Score | Scores lie apart by | at 0.0001 | at 0.0005 | at 0.0025 (default) | at 0.01 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CIFAR-10 | accuracy | 0.035 | 349 | 70 | **14** | 3.5 |
| CIFAR-10 | log accuracy difference | 0.067 | 671 | 134 | 27 | **6.7** |
| CIFAR-100 | accuracy | 0.026 | 257 | 51 | **10** | 2.6 |
| CIFAR-100 | log accuracy difference | 0.069 | 688 | 138 | 28 | **6.9** |
| TinyStories | 1 / (loss + 1) | 0.0011 | **11** | 2.2 | 0.4 | 0.1 |
| TinyStories | log accuracy difference | 0.11 | 1058 | 212 | 42 | **11** |
| Strawberry | 1 / (loss + 1) | 0.035 | 350 | 70 | **14** | 3.5 |
| Strawberry | log accuracy difference | 0.07 | 702 | 140 | 28 | **7.0** |
| ECG5000 | 1 / (loss + 1) | 0.0076 | 76 | **15** | 3.0 | 0.8 |
| ECG5000 | log accuracy difference | 0.044 | 440 | 88 | **18** | 4.4 |
| Epilepsy | 1 / (loss + 1) | 0.0046 | 46 | **9.2** | 1.8 | 0.5 |
| Epilepsy | log accuracy difference | 0.031 | 313 | 63 | **13** | 3.1 |

> [!CAPTION] Table 7. How many temperatures apart the scores of one search lie at each proposed temperature, for every dataset of the probe and both of its scores. About 10 is where the search still measured every action; the temperature that comes closest is bold. Scores lie apart by: the standard deviation of the scores of one search, as the median over the recorded searches.

Every dataset and score has a temperature at which its scores lie 6.7 to 18 temperatures apart. The lowest one, 0.0001, is needed for TinyStories with the old score only. Run every temperature with the same seeds, so that two temperatures can be compared seed by seed.

## Part 3: how should the parts of the score be put on one scale?

**What we check.** Five ways to bring the learning part and the size part to one scale, tried on the 27 recorded searches that were scored by the accuracy alone (Boltzmann search). Nothing is trained again: each search chooses again among the candidates it measured. Without a weight these runs grew 148 times; for each way we look for the weight at which they grow 12 times.

| Way | How it scales a part | Weight that halves the growth | What speaks against it |
| --- | --- | ---: | --- |
| **1. A fixed formula for every part** (what growingnn does) | its own formula between 0 and 1 | 0.04 | one weight means something else for every part and every task |
| **2. A logarithm of the difference** | spreads the small differences | not replayed | spreads the noise as much |
| **3. The rank within the search** | the best candidate 1, the worst 0 | 0.63 | loses how large a difference is; grew worse networks in [Experiment 019](/experiments/experiment-019-score-by-loss-rank) (one seed) |
| **4. Dividing by the spread of the search** | each part divided by its spread | 0.19 | scales the noise up like a real difference |
| **5. One unit: a price** | the size is paid in accuracy: `accuracy − p × log2(size ratio)` | 2.0 points for twice the size | keeps the noise; not trained yet |

> [!CAPTION] Table 8. Five ways to put the learning part and the size part on one scale, replayed on recorded searches. A replay cannot show how a network would have gone on after another choice.

**Answer: every way can halve the growth, with weights from 0.04 to 0.63, so a weight means nothing without its scale. The results speak for the fifth way: both parts in the unit of the accuracy.** None of the five was trained here, so this is a direction and not a result.

For a score that gives the smallest network that still learns, the results ask for three things: the same starting value for every candidate of a search (Section 5), both parts in one unit, and a size weight that the candidates can pay (Table 5).

## Summary

- **Without a size weight the accuracy is still the best** (78.3% with 224,259 parameters). **With a size weight the log accuracy difference is the best** (59.3% with 7,645 at the weight 0.25).
- **Every tested size weight, 0.1 to 1, stopped the growth** (48.2% to 57.1% at 1,202 to 2,701 parameters). The weights to test lie between 0 and 0.1.
- **The size part spreads the candidates about ten times further than the accuracy,** so a size weight counts ten times more than its number says. The new size part costs the same at every size of the network, as intended.
- **The two difference parts reward actions that break the network.** The log accuracy difference stays an option that is off by default; as it is, it should not be used.
- **The probe** (one seed) decides nothing: fewer parameters at the same accuracy on the time series, no order on CIFAR, no growth on TinyStories.

**Direction of the next experiment.** The goal stays a network that grows from very small to the size its task needs and no further. Table 9 lists what to run; nothing in it needs a change to the algorithm.

| Setting | Next experiment | Why |
| --- | --- | --- |
| Learning part | the accuracy | the two difference parts reward actions that break the network (Section 5) |
| Size weight | 0, 0.005, 0.01, 0.02, 0.05 | every tested weight, 0.1 to 1, stopped the growth (Table 5) |
| Temperature of the Boltzmann search | 0.0001, 0.0005, 0.0025, 0.01 | the same temperature gives a different search with every score; not known whether that matters (Section 8) |
| Seeds | at least 5, the same for every setting | two seeds of one scoring ended up to 17.5 points apart |
| Tasks | CIFAR-10, and a time series from a start network that is clearly too small | one task where growth pays, one where the right size is small |
| Generations | more than 10 | to see whether the growth stops by itself |
| How to judge | accuracy and parameters together | we look for the upper left of Figure 4 |

> [!CAPTION] Table 9. The next experiment. Every size weight is compared with the size weight 0, the accuracy alone.

If no size weight gives small and good networks, the next thing to change is the scoring training: it shows a small part of what size is worth at the end of a run. Two changes to the algorithm are left for later: counting the rise from the network before the action, and a temperature that follows the spread of the scores.

> [!WARNING] **Core change, not proven yet: the new size part, with the default size weight 0 instead of 0.5.** We wanted to show that a size weight gives smaller networks that are still good. This is not shown: every tested weight, 0.1 to 1, stopped the growth. Still to check: size weights between 0 and 0.1.
