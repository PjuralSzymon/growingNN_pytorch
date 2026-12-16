# Experiment 021: how changing copied neurons affects learning and forgetting

## Context

Doubling a layer makes two copies of every neuron. Experiment 020 showed that exact copies learn nothing new: they get the same correction in every training step, so they stay the same forever. With a small difference between the copies, the same doubling did help. This is where we start: how does the size of that difference affect what the network learns, and how does it affect what it forgets?

> [!NOTE] In short: with no difference the network learns almost nothing from the doubling. When the difference grows, the learning first grows with it, reaches its best at a difference of about 0.3, and then falls. Forgetting also grows, but much later. So there is a good range in between (Figure 5 shows it in one picture): a difference of 0.1 already gives 65 to 92% of the best learning with very little forgetting.

## Setup

In every run the same thing happens: a small network with one hidden layer of 4 neurons is trained, the layer is doubled to 8 neurons, and the network trains again. There are no other actions. The only thing that changes between the runs is the **difference d**: how much the copies are changed, as a part of the neuron's own size. With d = 0.1 the change is 10% of the neuron. There are three ways to make it:

- **Opposite changes:** a random change is added to one copy and taken away from the other. Growingnn does it this way, so all results are about this way unless the text says otherwise.
- **One copy changed:** one copy stays as it was, and the other gets the whole change.
- **Outgoing weights changed:** both copies stay exactly as the neuron was. What changes is how strongly the next layer listens to them: a bit more to one copy, and as much less to the other.

Two things are measured:

- **Learning:** how much the loss improved since the doubling, which is the loss right before the doubling minus the loss now. 0 means that the doubling brought nothing.
- **Forgetting:** how far the answers of the network are from its old answers, right after the doubling and before any training. 0 means exactly the same answers.

There are four tasks:

- **Made-up data:** copy the numbers that a bigger random network gives (tanh, trained with Adam).
- **Images, Adam** and **Images, SGD:** say which of 10 kinds of clothes is in a Fashion-MNIST picture (ReLU). The same data, trained with two different optimizers.
- **Text:** guess the next token of a TinyStories text from the two tokens before it (GELU, trained with Adam).

The experiment has two parts:

| | Part 1 | Part 2 |
| --- | --- | --- |
| Question | How long should the network train after the doubling? | How does the difference affect learning and forgetting? |
| Small networks | 10 for each task, 8 for text: 38 in total | 40 for each image task, 20 for the others: 120 in total |
| Differences | 20, from 0 to 3.2 | 69, from 0 to 3, most of them below 0.1 |
| Training after the doubling | 3,000 to 9,000 steps | 50 to 750 steps |

> [!CAPTION] Table 1. The two parts. The networks have the same size in both. Each one starts from other random weights, and every number in this report is a mean over the networks of a task.

## How long should the network train after the doubling?

**Background.** In part 1 we took each of the 38 small networks and doubled it 20 times, every time with another difference. Then all of them trained for a long time, and we kept measuring how much the loss had improved since the doubling.

![The improvement of the loss during the training after the doubling](/assets/experiments/021-improvement-during-training.png)

> [!CAPTION] Figure 1. How the loss improves after the doubling. Each line is one difference, averaged over the 10 networks of the task (8 for text). Only 5 of the 20 tested differences are drawn. Higher is better. The dashed line is the amount of training we use in the rest of the report. With d = 3.2 the loss first gets much worse than before the doubling; that part of the orange line is below the picture.

**Answer: short enough to still see the differences.** After a long training almost every difference ends at the same place: from d = 0.000001 to 0.56, every one reached at least 94% of the best improvement. A bigger difference does not make the network better in the end, it makes the improvement start earlier. Only exact copies (gray) never start. So the difference matters when the training after an action is limited, as it always is in growingnn.

From now on every task therefore trains for one fixed number of steps. We take the moment when the best difference has brought a third of the improvement it brings in the end, rounded to 50 steps.

| Task | Training steps from now on | Learning by then | Learning after the long training |
| --- | ---: | ---: | ---: |
| Made-up data | **50** | 0.29 | 0.86 |
| Images, Adam | **550** | 0.03 | 0.10 |
| Images, SGD | **400** | 0.03 | 0.10 |
| Text | **750** | 0.13 | 0.37 |

> [!CAPTION] Table 2. The training after the doubling that is used from here on, and the learning with the best difference at that moment and at the end of the long training.

## How does the difference affect learning?

**Background.** In part 2 we trained 120 other small networks of the same size, doubled each of them with 69 differences, and trained every one for the number of steps in Table 2. This gives 8,280 trainings. After each one we measured the learning: how much the loss had improved since the doubling. Most of the differences are close to 0, because that is where the learning starts.

![The improvement of the loss for every difference](/assets/experiments/021-improvement-for-every-difference.png)

> [!CAPTION] Figure 2. Learning for every difference up to d = 1, where the change is as big as the neuron itself. Each dot is one difference, averaged over the networks of the task: 40 for images, 20 for the others. The dotted line is what exact copies reach (d = 0). The dashed line is the best difference.

**Answer: learning first grows with the difference, and then falls.** With d = 0 the doubling brings almost nothing; on text the loss was even a little worse than before it. The best difference is around 0.3 on every task. The top is flat, so a bit more or less changes little. With a much bigger change the network learns less, and for d above 1 it falls further.

Now the first part, where learning grows:

![The rising part of the improvement](/assets/experiments/021-rise-of-the-improvement.png)

> [!CAPTION] Figure 3. The rising part of Figure 2, with the S-curve formula that is explained below. Each dot is again the mean of all networks for one difference. For images most of the rise is so close to 0 that it looks like a vertical line, so the small picture inside stretches the part up to d = 0.01.

There are two kinds of rise:

- **Made-up data and text** follow a smooth S-curve: almost nothing happens at first, then the learning grows quickly, then it slows down. At d = 0.01 they have only 4 to 13% of the best learning.
- **Images** start much earlier. At d = 0.01 they already have 63 to 67% of the best learning, and then grow slowly. Single image networks start to learn at very different differences (last column of Table 5), so their average is a wide, slow rise.

Which formula describes this rise? We tried five. Each one was fitted to all differences but one, and then had to predict the one left out.

| Formula and its shape | Made-up data | Images, Adam | Images, SGD | Text |
| --- | ---: | ---: | ---: | ---: |
| **S-curve:** starts slowly, then grows fast, then flat | **0.3%** | 3.6% | **1.2%** | **0.6%** |
| **Ceiling:** grows fast from the start, then flat | 2.2% | 13.0% | 14.5% | 1.0% |
| **Logarithm:** fast at first, then slower and slower, but never flat | 3.8% | **2.3%** | 2.0% | 3.9% |
| **Power:** like a square root | 6.4% | 6.4% | 4.5% | 7.5% |
| **Straight line:** twice the difference, twice the learning | 12.4% | 37.6% | 41.8% | 17.0% |

> [!CAPTION] Table 3. How far each formula is from a difference it has not seen, as a part of the best learning. Smaller is better; the best one for each task is bold.

**The S-curve is the best formula on three of the four tasks.** For made-up data and text it is almost exact, with an error of only 0.3 to 0.6%. For images with Adam the logarithm, which was our first guess, is a bit better (2.3% against 3.6%). The straight line is the worst one on every task, so learning does not simply grow in step with the difference. This is the S-curve:

- `learning = E + M / (1 + (h / d)^s)`

| Letter | What it means |
| --- | --- |
| d | the difference between the copies, chosen by us |
| E | the learning of exact copies |
| M | the most that a difference can add to it |
| h | the difference that gives half of M |
| s | how sudden the rise is: above 1 it starts slowly, like an S; below 1, as for images, it starts at once and then slows down |

> [!CAPTION] Table 4. The letters of the learning formula.

| Task | E | M | h | s | h on single networks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Made-up data | 0.002 | 0.252 | 0.08 | 1.5 | 0.048 to 0.099 |
| Images, Adam | 0.000 | 0.030 | 0.0064 | 0.4 | 0.00026 to 0.16 |
| Images, SGD | 0.002 | 0.063 | 0.0093 | 0.3 | 0.000088 to 0.036 |
| Text | -0.014 | 0.166 | 0.051 | 1.3 | 0.033 to 0.053 |

> [!CAPTION] Table 5. The measured letters for every task. The last column shows how much single networks differ: 80% of them reach half of their learning in this range.

For text this gives `learning = -0.014 + 0.166 / (1 + (0.051 / d)^1.3)`.

**The shape holds, but its place depends on the training.** With more training a smaller difference is enough. For text, the difference needed for half of the best learning was 3 times smaller after 750 steps than after 375.

## How does the difference affect forgetting?

**Background.** We took the same 120 small networks and the same 69 differences, and measured right after the doubling, before any training. Each difference was tried with 16 random changes, in all three ways. We compared the answers on validation data with the answers of the small network.

![Forgetting for every difference](/assets/experiments/021-forgetting.png)

> [!CAPTION] Figure 4. Forgetting right after the doubling. Each dot is one difference, averaged over the networks of the task and 16 random changes. 0 means that the network still gives its old answers. The panels have different vertical scales, because the tasks measure the distance between answers differently.

**Answer: forgetting starts very slowly and then grows faster and faster.** It looks like an exponential, but it is a power of the difference:

- `forgetting = C × d^p`

C sets the height of the curve, and p says how fast it grows. For text, with opposite changes, this gives `forgetting = 1.0 × d^3.9`. From d = 0.01 to the best difference it is at most 24% off. After that the real curve bends, and at d = 1 the formula gives more than twice the measured forgetting.

How do we know that it is a power? An exponential would forget about 10 times less with a 10 times smaller change. But from d = 0.01 to d = 0.001 we measured:

- about 100 times less when one copy is changed, which is d²;
- about 10,000 times less with opposite changes for tanh and GELU, which is d⁴;
- about 900 to 1,000 times less with opposite changes for ReLU, which is close to d³.

Opposite changes forget much less than changing one copy, because the two errors mostly cancel: 63 to 219 times less at d = 0.1.

## How are learning and forgetting related?

**Background.** We now have learning and forgetting for the same networks and the same differences. No new trainings were needed. To put both in one picture, each is shown as a part of its value at the best difference.

![Learning and forgetting in one picture](/assets/experiments/021-learning-and-forgetting.png)

> [!CAPTION] Figure 5. Learning and forgetting from d = 0 to the best difference of each task. Each dot is a mean for one difference: over 40 networks for images and 20 for the others, and for forgetting also over 16 random changes. The lines only connect the dots. 100% is the mean at the best difference, where the learning is highest. For learning, 0% is what exact copies reach.

**Answer: learning comes first and forgetting comes later.** At d = 0.1 the network already has 65 to 92% of the best learning, and only 2 to 5% of the forgetting. Going from 0.1 to the best difference adds only the last 8 to 35% of the learning, but almost all of the forgetting. This is true for single networks too, not only for the means: at d = 0.1 every one of the 120 networks had a bigger part of its learning than of its forgetting.

Both formulas contain d, so learning can be calculated from forgetting alone. This is the formula that links them, with the same letters as above:

- `learning = E + M / (1 + (C × h^p / forgetting)^(s / p))`

For text this gives `learning = -0.014 + 0.166 / (1 + (0.00001 / forgetting)^0.34)`. On the four tasks the calculated learning was typically 1 to 3% of the best learning away from the measured one. This works up to the best difference, and only for changes that make the network forget.

## Does it matter how the copies are changed?

**Background.** The same networks were also doubled in the other two ways, with the same differences and the same training. This is 24,840 trainings in all.

![Learning for the three ways of changing the copies](/assets/experiments/021-three-ways.png)

> [!CAPTION] Figure 6. Learning for the three ways of changing the copies. Each dot is one difference, averaged over the networks of the task. Where a line leaves the picture at the bottom, the loss is much worse than before the doubling.

| Task | One copy changed | Opposite changes | Outgoing weights changed |
| --- | ---: | ---: | ---: |
| Made-up data | 0.143, at d = 0.18 | 0.225, at d = 0.32 | 0.242, at d = 0.6 |
| Images, Adam | 0.024, at d = 0.22 | 0.027, at d = 0.38 | 0.053, at d = 0.6 |
| Images, SGD | 0.049, at d = 0.24 | 0.049, at d = 0.26 | 0.065, at d = 0.7 |
| Text | 0.129, at d = 0.24 | 0.133, at d = 0.28 | 0.152, at d = 0.2 |

> [!CAPTION] Table 6. The best learning of each way, and the difference that gave it.

**Answer: yes. Changing the outgoing weights is the best way.** It forgets nothing, because the sum of the outgoing weights stays the same, and on images and text it also learned clearly more: when each way used its best difference, it was better than opposite changes in 40 and 36 of the 40 image networks, and in 17 of the 20 text networks. On made-up data the two learned about the same (11 of 20). The two copies still get different corrections from the first step, because the next layer listens to them differently.

It also answers why a big difference is bad. This way forgets nothing, and its learning still falls when the difference gets too big. So forgetting is only one part of the reason. We did not test what the other part is.

## What was already known

We compared the results with the papers we found.

- **Identical copies stay identical** in any training with SGD ([Chen et al., 2023](https://arxiv.org/abs/2306.04251)).
- **Opposite changes** are the best small way to split a neuron in two ([Liu et al., 2019](https://arxiv.org/abs/1910.02366)).
- **A smaller difference delays the learning.** The delay grows like a logarithm, which was found in 1996 for networks whose neurons start almost alike (Biehl, Riegler and Wöhler, quoted by [Worschech and Rosenow, 2024](https://arxiv.org/abs/2410.09005)).
- **Changing the outgoing weights** comes from LEMON, a method for growing networks without losing anything ([Wang et al., 2023](https://arxiv.org/abs/2310.07999)).

In these papers we did not find how learning after a fixed training, or forgetting, depends on the size of the difference, or a formula that links the two.

## Summary

- **No difference, no learning.** Exact copies brought almost nothing on any task.
- **Learning grows with the difference, is best around 0.3, and then falls.** The rise follows an S-curve almost exactly for made-up data and text. For images it starts much earlier and is wider, and the formulas are less exact.
- **Forgetting grows as a power of the difference.** It stays close to 0 for a long time and then grows quickly.
- **In between there is a good range.** A difference of 0.1, which is about what growingnn uses, gives 65 to 92% of the best learning with little forgetting.
- **Changing the outgoing weights is better still:** it forgot nothing, and learned more on images and text. Growingnn does not do this yet.
- **Only small networks with one hidden layer were tested.** Bigger networks are the next step.
