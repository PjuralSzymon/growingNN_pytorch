# Experiment 025: adding neurons, their learning and their forgetting

## Context

growingnn makes a layer bigger with the action `AddNeurons`. The new neurons are copies of old ones, and every copy is changed by a small difference d. [Experiment 022](/experiments/experiment-022-learn-more-and-forget-less) found which d is the best for a given number of new neurons. This report brings together what we found after it about the **number** of new neurons: how much a network learns and forgets when a layer of $N$ neurons gets $n$ new ones, and why adding neurons sometimes makes a network worse.

> [!WARNING] **growingnn already adds neurons with the calculated difference of Experiment 022 by default, but it is not proven that this is better.** It was compared with the earlier way only on CIFAR-10, and not on text. This report uses that way and does not compare it with the earlier one.

We count two things, both in % of the loss before the neurons are added:

- **Learning** is the loss of the same network trained on without new neurons, minus the loss of the network with new neurons, after the same training: the same batches and the same number of steps. Above zero means that adding the neurons paid.
- **Forgetting** is the squared Change of the answers right after the neurons are added, before any training, as in [Experiment 022](/experiments/experiment-022-learn-more-and-forget-less#learning-and-forgetting). A Change of 10% counts as $0.1^2 = 0.01$.

## What we measured

We trained the small networks of Experiment 022: one hidden layer of 4, 8, 16, 32 or 64 neurons. Then every network got 1, 2, 3, 4, 6, 8, ... new neurons in this layer, up to four times as many as it has, each number in its own copy of the network. Every copy got the difference d that the formula of Experiment 022 calculates, as growingnn does. All copies, and the network without new neurons, trained on in the same way. 230 networks in all.

| Task | What the network does | Activation | Trained with | Steps after adding | Networks for each layer |
| --- | --- | --- | --- | --- | --- |
| Made-up data | learns to give the same numbers as a bigger random network | tanh | Adam | 100 | 20 |
| Images, Adam | says which kind of clothes is in a picture | ReLU | Adam | 550 | 10 |
| Images, SGD | the same | ReLU | SGD | 400 | 10 |
| Text | guesses the next piece of a text | GELU | Adam | 750 | 6 |

> [!CAPTION] Table 1. The four tasks of Experiment 022. The pictures are Fashion-MNIST, the texts are TinyStories. The loss is always measured on data that the network does not train on.

## What is learning compared with?

**Background.** Experiment 022 counted learning against exact copies, the new neurons with d = 0. Its saved networks were also trained without new neurons, so we could count it both ways there.

**Answer: against no new neurons, because exact copies are already worse.** Exact copies end worse than no new neurons in 120 of the 140 layers of Experiment 022, by up to 4.5% of the loss. This takes the same amount from every difference, so the best d of Experiment 022 stays the same. But at this best d, only 116 of the 140 layers end better than no new neurons ([Figure 11 of Experiment 022](/experiments/experiment-022-learn-more-and-forget-less#are-our-choices-right)). In this report learning is always counted against no new neurons.

## How do learning and forgetting change with the number of new neurons?

![Learning and forgetting against the number of new neurons, for five layer sizes in four tasks](/assets/experiments/025-learning-and-forgetting-by-number.png)

> [!CAPTION] Figure 1. Learning (blue) and forgetting (orange) against the number of new neurons n, at the end of the training, in % of the loss before. Rows: the four tasks. Columns: layers of 4 to 64 neurons. Every dot is the mean over the networks of the layer (Table 1); the short lines are the standard errors of the learning. Black line: no new neurons. Grey line: as many new neurons as the layer has. Every picture has its own scale.

| Task | Neurons $N$ | Learning, 1 new neuron | Learning, $n = N$ | Learning, $n = 4N$ | Forgetting, $n = 4N$ | Best number |
| --- | --- | --- | --- | --- | --- | --- |
| Made-up data | 4 | +2.5 | +10.4 | +24.7 | 0.50 | 16 |
| Made-up data | 8 | +1.5 | +10.3 | +26.3 | 0.48 | 32 |
| Made-up data | 16 | +0.8 | +11.3 | +28.8 | 0.49 | 64 |
| Made-up data | 32 | +0.4 | +10.7 | +25.9 | 0.52 | 128 |
| Made-up data | 64 | +0.1 | +6.5 | +13.6 | 0.59 | 256 |
| Images, Adam | 4 | +1.0 | +3.4 | +8.0 | 0.17 | 16 |
| Images, Adam | 8 | +0.1 | +1.0 | +2.0 | 0.17 | 32 |
| Images, Adam | 16 | +0.0 | +0.5 | +0.8 | 0.21 | 64 |
| Images, Adam | 32 | +0.0 | −0.1 | −1.2 | 0.21 | 6 |
| Images, Adam | 64 | −0.2 | −0.8 | −3.9 | 0.23 | 8 |
| Images, SGD | 4 | +3.2 | +7.0 | +6.2 | 0.17 | 8 |
| Images, SGD | 8 | −0.0 | +1.3 | +0.7 | 0.16 | 8 |
| Images, SGD | 16 | +0.1 | +1.4 | −0.5 | 0.17 | 16 |
| Images, SGD | 32 | +0.2 | +1.3 | −0.7 | 0.18 | 32 |
| Images, SGD | 64 | −0.1 | +1.5 | −1.2 | 0.18 | 64 |
| Text | 4 | +1.0 | +3.2 | +9.6 | 0.44 | 16 |
| Text | 8 | +0.3 | +1.9 | +6.4 | 0.42 | 32 |
| Text | 16 | +0.1 | +0.7 | +2.7 | 0.48 | 64 |
| Text | 32 | +0.0 | −0.4 | −0.6 | 0.52 | 1 |
| Text | 64 | −0.0 | −1.3 | −3.9 | 0.55 | 0 |

> [!CAPTION] Table 2. Learning and forgetting in % of the loss before, as the means of Figure 1. The best number is the one with the highest learning minus forgetting, and 0 means that adding nothing was the best.

**Answer: forgetting always grows in a straight line and stays small. Learning rises with the number in small layers and falls in big layers of images and text.**

- **Forgetting** grows in proportion to $n$ in every layer and stays below 0.6% of the loss, also with four times as many new neurons.
- **Learning rises with the number, first fast and then more slowly,** in 11 of the 20 layers: on made-up data in every layer, and in the smaller layers of images and text. There the most new neurons were the best. On made-up data even one new neuron brings 0.1 to 2.5%.
- **With images and SGD there is a best number,** one copy for every neuron in the layers of 16 to 64. More neurons than that bring less, and four times as many end worse than no new neurons.
- **Learning falls with the number** in 4 layers: in the layers of 32 and 64 neurons of images with Adam and of text. A few new neurons change little, and then every further neuron makes the network worse, down to −3.9% in text and −3.9% in images with 256 new neurons in a layer of 64.

## Can the forgetting be calculated before?

**Background.** The formula of Experiment 022 chooses d so that the network forgets $n \cdot \text{loss} / (600 \cdot N)$, where the loss is the one before the neurons are added. If this holds, forgetting is known before the action. For every case (one number of new neurons in one network) we divide the measured forgetting by it, so 1 is exactly right.

| Task | Cases | Measured divided by the formula, middle case | Cases within 2 times |
| --- | --- | --- | --- |
| Made-up data | 1200 | 0.90 | 100% |
| Images, Adam | 600 | 0.44 | 33% |
| Images, SGD | 600 | 0.39 | 16% |
| Text | 360 | 0.85 | 100% |

> [!CAPTION] Table 3. The forgetting formula against all cases of Figure 1. The middle case is the median: half of the cases are above it, half below.

**Answer: yes on made-up data and in text. With images the networks forget less than the formula says.** The middle case is 0.90 times the formula on made-up data and 0.85 in text, and almost every case is within 2 times. With images the middle case is 0.44 (Adam) and 0.39 (SGD), and 80% of the cases are 0.3 to 0.6 times the formula. No case forgets more than 2 times what the formula says. The formula holds only for copies with the calculated d, and calculating d needs a small test: growingnn compares the answers to 100 examples with and without a difference.

## Why does learning fall in big layers?

**Background.** A neuron with c copies is read by the next layer through c weights instead of one. Adam moves every weight by about the same step, so the sum of the c weights moves c times as far as the old one would. With SGD the next layer also moves c times as far, and the copies c times less. We tested this on 3 networks for each layer of Experiment 039 (number of neurons, two hidden layers, the second one grows, the same tasks): the same networks trained on once as usual and once with steps that are corrected for the copies.

| Task | Layer and new neurons | Exact copies | Exact copies, corrected steps | Calculated d | Calculated d, corrected steps |
| --- | --- | --- | --- | --- | --- |
| Images, Adam | 16 + 16 | −1.89 | −0.06 | −1.14 | −0.20 |
| Images, Adam | 16 + 64 | −3.95 | −0.04 | −4.14 | −0.13 |
| Images, Adam | 50 + 50 | −0.89 | +0.70 | −0.49 | −0.60 |
| Images, Adam | 50 + 200 | −5.09 | +0.47 | −4.15 | +1.33 |
| Images, SGD | 16 + 16 | −0.81 | −0.15 | −1.33 | −0.43 |
| Images, SGD | 16 + 64 | −2.31 | −0.18 | −2.13 | +0.07 |
| Images, SGD | 50 + 50 | −0.48 | +0.03 | −0.37 | −0.07 |
| Images, SGD | 50 + 200 | −2.66 | +0.08 | −2.24 | +0.07 |
| Text | 16 + 16 | −0.81 | +0.00 | +0.85 | +1.21 |
| Text | 16 + 64 | −1.87 | +0.00 | +2.47 | +2.56 |
| Text | 50 + 50 | −1.43 | +0.00 | −0.52 | +0.67 |
| Text | 50 + 200 | −3.89 | +0.00 | −1.31 | +1.42 |
| Made-up data | 16 + 16 | −0.36 | +0.00 | +6.81 | +6.71 |
| Made-up data | 16 + 64 | −0.76 | +0.00 | +19.12 | +17.58 |

> [!CAPTION] Table 4. Learning against no new neurons, in % of the loss before, as the mean over the networks. With corrected steps the weights of the layer and of the next layer get their own learning rate: with Adam the next layer gets the rate divided by c, with SGD the layer gets it times c and the next layer divided by c.

**Answer: very likely the step size of the copies.** With corrected steps exact copies train like no new neurons (−0.18 to +0.70% of the loss). With the calculated d, 10 cases ended worse than no new neurons. With corrected steps 9 of them lose less, and 5 of them now gain. This was a test outside growingnn, with 3 networks per layer. Building it into growingnn would be a core change of how a grown network trains, and it needs its own experiment.

## Summary

- **Learning has to be counted against no new neurons.** Exact copies are not the zero: they end worse than no new neurons in 120 of the 140 layers of Experiment 022. The best d of Experiment 022 does not change.
- **Forgetting grows in proportion to the number of new neurons and stays small.** The formula $n \cdot \text{loss} / (600 \cdot N)$ calculates it before the action on made-up data and in text. With images the networks forget less than it says.
- **Learning rises with the number in small layers,** first fast and then more slowly, so there more new neurons are better in the whole measured range.
- **In big layers of images and text, adding neurons makes the network worse,** and more so the more neurons are added. The likely reason is the step size of copied neurons: with corrected steps 9 of 10 such losses shrink, and 5 become gains.
- **Still open:** how much a layer will learn can not be calculated before the action yet, so there is no rule for how many neurons to add. The correction of the steps is not in growingnn, and nothing here was measured on CIFAR-10.
