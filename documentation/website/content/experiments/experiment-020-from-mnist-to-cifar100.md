# Experiment 020: how good are the networks we grow, from MNIST to CIFAR-100?

## Context

This experiment does two things:

- **It measures how good growingnn is today.** The growing algorithm is not changed. It runs at full length on 22 datasets, from easy to hard: small images, time series and CIFAR-100. The Summary says what works, what stands out and what to improve, with numbers that later versions can be compared with.
- **It tests one addition after the growing: the finish.** The learning rate schedule is reset, and the grown network trains on with a structure that no longer changes.

> [!IMPORTANT] **These runs started too big, and their generations were too short, to show what growing does.** The idea of growingnn is to grow a small network into a big one. On CIFAR-10 our start network already had 0.29M parameters, about as many as ResNet-20. It reached 77.2% test accuracy in the first 10 epochs, before anything had grown; the final networks reach 93.5%. In 55 of 178 time series runs the start network reached the target alone and never grew. The final accuracies in this report hold, but they say little about what growing adds. **The next experiments must start with a small network, and train every generation until the accuracy levels off** (Figure 5).

## Setup

Every run has two phases:

1. **Growing.** After every generation the search picks one action that makes the network bigger.
2. **The finish.** Training continues from the structure and the weights the network has after the last generation. The network no longer grows, and the learning rate schedule is reset (Table 1). Nothing else changes, except on time series.

> [!NOTE] **On time series the finish also trains on the validation series.** While the network grows, a third of the training series is kept for validation; the finish adds it to the training data. So this phase has no validation set, and its gain comes from longer training and more data together. The test series were never trained on or used for a choice, so the test accuracies hold.

| | Part 1: easy images | Part 2: time series | Part 3: hard images |
| --- | --- | --- | --- |
| Datasets | MNIST, Fashion-MNIST, CIFAR-10 | 12 with one variable (UCR archive), 6 with several (UEA archive) | CIFAR-100 |
| Why these | tasks we know: does everything work at full length? | very little data, next to a method that is hard to beat | 100 classes, and twice as many generations as CIFAR-10 |
| Training examples | 55,000, 55,000 and 45,000 | 16 to 613 | 45,000 |
| Parameters at the start | 0.02M, 0.07M and 0.29M | 0.22M to 0.24M | 0.30M |
| Growing | up to 6, 10 and 15 generations of 10 epochs | up to 6 generations of 15 epochs | 30 generations of 10 epochs |
| Growing ends early at | 99.5%, 95% and 93% validation accuracy | 100% | 90% (never reached) |
| Learning rate while growing | 0.1 → about 0.03 | 0.025 → about 0.007 | 0.1 → about 0.03 |
| Finish | 30, 60 and 100 epochs | 150 epochs | 100 epochs |
| Learning rate in the finish | 0.05 → 0.001 | 0.0125 → 0.001 | 0.05 → 0.001 |
| Seeds | 3 | 10 | 2 |

> [!CAPTION] Table 1. The three parts. Every start network is a residual network with two convolutions in each of its two or three stages. All accuracies are test accuracies after the last epoch, unless a figure says otherwise. 178 of 180 time series runs finished. Tiny ImageNet and ImageNet were planned for Part 3 but have no results.

**How the simulation was set up**

| | MNIST, Fashion-MNIST | CIFAR-10 | Time series | CIFAR-100 |
| --- | --- | --- | --- | --- |
| Search algorithm | Monte Carlo 2 | Monte Carlo 2 | Monte Carlo 2 | Monte Carlo 2 |
| Training of every candidate | 10 epochs | 10 epochs | 5 epochs | 5 epochs |
| Training data for it | 10% of the images | 10% of the images | all series | 10% of the images |
| How the data is picked | CCS | Moderate | stratified random | Moderate |
| Scoring function | validation accuracy | validation accuracy | validation loss: 1 / (loss + 1) | validation accuracy |
| Time for one search | 5 and 10 minutes | 20 minutes | 2 minutes | 20 minutes |

> [!CAPTION] Table 2. The simulation: how the search tests an action before one is chosen. Every dataset has one fixed setting, taken from earlier experiments. The score does not count the size of the network. A search takes longer than its time when it has not measured every candidate once by then.

## Part 1: easy images

**What we check: how accurate are the grown networks?**

![MNIST: training accuracy, validation accuracy and parameters](/assets/experiments/020-mnist-history.png)

> [!CAPTION] Figure 1. MNIST, one color per seed. A gray line is the end of a generation (10 epochs), where an action is applied; the shaded part is the finish. Seeds 2 and 3 reached their target early, so their lines have a gap. The legend gives the final test accuracy and the number of parameters. Low values are cut off.

![Fashion-MNIST: training accuracy, validation accuracy and parameters](/assets/experiments/020-fashion-mnist-history.png)

> [!CAPTION] Figure 2. Fashion-MNIST, drawn like Figure 1. The deep drop of seed 1 in the finish lasted one epoch.

![CIFAR-10: training accuracy, validation accuracy and parameters](/assets/experiments/020-cifar10-history.png)

> [!CAPTION] Figure 3. CIFAR-10, drawn like Figure 1.

| Dataset | After 10 epochs | After growing | After the finish | Parameters at the start | Parameters at the end, per seed |
| --- | ---: | ---: | ---: | ---: | --- |
| MNIST | 98.00% | 99.60% | 99.65% | 0.02M | 0.11M, 0.11M, 0.06M |
| Fashion-MNIST | 88.87% | 94.29% | 95.01% | 0.07M | 0.21M, 0.39M, 1.24M |
| CIFAR-10 | 77.20% | 91.59% | 93.54% | 0.29M | 2.62M, 6.28M, 2.64M |

> [!CAPTION] Table 3. Mean test accuracy of three seeds, and the size of the networks.

**Answer: good, at the level of a small standard network.** Accuracy rises while the network grows and again in the finish. For comparison: [ResNet-20 has 0.27M and ResNet-110 has 1.7M parameters](https://arxiv.org/abs/1512.03385). [They reach](https://arxiv.org/abs/1708.04896) 95.98% and 95.99% on Fashion-MNIST, 93.27% and 95.39% on CIFAR-10.

**What we check: which actions did the search choose, and what followed?**

![Change of training and validation accuracy after every type of action](/assets/experiments/020-action-types.png)

> [!CAPTION] Figure 4. All 83 actions of the nine runs. Bars are means, dots are single actions. The change is measured from the end of the generation that chose the action to the end of the next one.

**Answer: mostly widening and new convolutions, and nothing broke.** Widening a layer was chosen most (37 of 83). New sequential convolutions were followed by the largest gain, +1.6 pp validation accuracy against +0.5 pp for widening, but 16 of the 25 were chosen in the first three generations, when every action is followed by a larger gain. Over the whole experiment, 697 of 713 actions left the validation accuracy exactly as it was at the moment they were applied, and 4 cost more than 1 pp.

**What we check: does training speed up after an action?**

![CIFAR-10 accuracy per epoch in the older setup and in this experiment](/assets/experiments/020-older-setup-and-this-one.png)

> [!CAPTION] Figure 5. CIFAR-10 while the network grows: training accuracy (solid) and validation accuracy (dotted), one color per seed. Top: two runs of our older setup. Bottom: this experiment. Gray lines are the ends of the generations, where an action is applied; the numbers above count the generations. Growing code, search algorithm and training recipe are the same. Besides the start network and the generations, only the length of a search (25 against 20 minutes) and the way its images are picked differ.

**Answer: not here, because the start network was too big and the generations were too short.** In [Experiment 013](/experiments/experiment-013-monte-carlo-2) every action was followed by a visible jump, and the older setup still shows this today: the training accuracy rose by 0.4 pp in the five epochs before an action and by 1.6 pp in the five after it. In this experiment it was 1.2 pp before and 0.7 pp after. So the algorithm did not get worse; the setup hides what it does:

- **The start network was too big.** It had 77% training accuracy before the first action, against 42% and 46% in the older setup. The less there is left to learn, the less an action can add: in the older setup an action brought 3.2 pp while the accuracy was below 60%, but only 0.6 pp above 80%.
- **The actions were small for the network.** A typical action made it 1.2 times larger, against 1.7 times in the older setup.
- **The generations were too short.** After 10 epochs the network was still improving by itself, so the effect of an action is lost in that improvement. After 30 epochs the curve is almost flat, and a jump stands out.

The start size and the generation length changed together, so we do not know how much each one did. A small start also has a price: the older runs ended growing at 77% and 82% validation accuracy, ours at 92 to 93%.

## Part 2: time series

**What we check: how do the networks learn, and what do they look like?**

![Training and validation accuracy on time series](/assets/experiments/020-time-series-history.png)

> [!CAPTION] Figure 6. Seed 1 of the 12 datasets where that run got at least one action. Gray lines are the ends of the generations (15 epochs), the shaded part is the finish, which has no validation data. Values below 40% are cut off.

**The data.** A series goes into the network like an image of height 1: one channel per variable, as wide as the series is long, normalized with the mean and deviation of the training series. We use the official training and test series of the archives. In every epoch the network sees about 512 series, each changed at random: scaled, and (except for the three spectra Coffee, OliveOil and Strawberry) stretched or squeezed in a short window.

**Earthquakes:** 79.1% test accuracy, 0.22M → 0.70M parameters

:wide[![The grown network for Earthquakes](/assets/experiments/020-network-earthquakes.svg)]:

**ToeSegmentation2:** 93.8% test accuracy, 0.22M parameters, it never grew

:wide[![The grown network for ToeSegmentation2](/assets/experiments/020-network-toesegmentation2.svg)]:

**Strawberry:** 98.6% test accuracy, 0.22M → 0.64M parameters

:wide[![The grown network for Strawberry](/assets/experiments/020-network-strawberry.svg)]:

> [!CAPTION] Figure 7. The most accurate of our ten networks on three datasets where growingnn is on average better than ROCKET (seeds 9, 1 and 3), from input to output; scroll a picture sideways to see all of it. Gray: layer of the start network. Orange: start layer that was widened. Blue: layer added while growing. "weight (32, 1, 1, 7)" is a convolution with 32 output channels, 1 input channel and a 1 × 7 kernel, so it reads 7 time steps.

**Answer: small networks already learn these datasets completely.** 173 of 178 final networks classify every training series correctly, so a bigger network has little left to learn. Growing stops when all held-out series are right, and on five datasets that happened before the first action in 48 of 50 runs. ToeSegmentation2 is one of them, so its best network is simply the start network.

**What we check: how does growingnn compare with other known methods?**

| Dataset | FCN | ResNet | Encoder | ROCKET | growingnn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coffee | 100.0 | 100.0 | 97.9 | 100.0 | 99.3 |
| Computers | 82.2 | 81.5 | 57.4 | 77.2 | 76.3 |
| DiatomSizeReduction | 31.3 | 30.1 | 91.3 | 96.8 | 88.7 |
| DistalPhalanxTW | 69.0 | 66.5 | 68.8 | 69.4 | 65.0 |
| Earthquakes | 72.7 | 71.2 | 74.8 | 75.5 | :g[76.4]: |
| ECG5000 | 94.0 | 93.4 | 94.0 | 94.7 | 94.0 |
| GunPoint | 100.0 | 99.1 | 93.6 | 100.0 | 99.9 |
| MiddlePhalanxOutlineCorrect | 80.1 | 80.9 | 76.1 | 83.0 | 79.3 |
| OliveOil | 72.3 | 83.0 | 40.0 | 92.3 | 86.7 |
| Plane | 100.0 | 100.0 | 97.6 | 100.0 | :g[100.0]: |
| Strawberry | 97.2 | 98.1 | 94.6 | 98.2 | :g[98.4]: |
| ToeSegmentation2 | 88.0 | 90.6 | 79.5 | 92.0 | :g[92.5]: |
| **Mean accuracy** | **82.2** | **82.9** | **80.5** | **89.9** | **88.0** |
| **Mean rank** (1 is best) | **2.92** | **3.38** | **4.17** | **1.67** | **2.88** |

> [!CAPTION] Table 4. Test accuracy in percent on the 12 datasets with one variable. Green: no method is better than growingnn. growingnn and ROCKET are our runs; FCN, ResNet and Encoder are published means of ten runs on the same series ([paper](https://arxiv.org/abs/1809.04356), [results](https://github.com/hfawaz/dl-4-tsc)).

![Critical difference diagram of five methods](/assets/experiments/020-critical-difference.png)

> [!CAPTION] Figure 8. Critical difference diagram: every method at its mean rank from Table 4, the best on the left. A thick bar joins methods that do not differ clearly (Nemenyi test, 5% level). The Friedman test says that the methods are not all equal (p = 0.002).

**Answer: behind ROCKET, and level with the known neural networks.** Our mean accuracy is higher than that of FCN and ResNet mostly because both fail on DiatomSizeReduction. Without that dataset it is 88.0% against 87.7% for ResNet, and FCN is better than growingnn on 6 datasets and worse on 5. The only clear difference in the diagram is ROCKET against the Encoder. Our highest score on Earthquakes means little: always guessing the larger class already gives [74.8%](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/).

![Difference to ROCKET on 18 time series datasets](/assets/experiments/020-time-series-against-rocket.png)

> [!CAPTION] Figure 9. All 18 datasets: test accuracy of growingnn minus that of ROCKET, which trains a linear classifier on 10,000 random convolutions. Small dots are seeds, large dots are means. Gray: the seeds do not decide who is better (95% confidence interval).

**Answer: ROCKET is still ahead.** growingnn is clearly better on 3 datasets (Strawberry, Epilepsy, NATOPS) and clearly worse on 8. The largest win is NATOPS, where all ten seeds beat ROCKET, by 6.3 pp on average. That one dataset is why the two are equal on the six with several variables (90.9% and 91.0%).

**What we check: how does the simulation choose?**

![Every action the search tried in one run](/assets/experiments/020-searches-of-one-run.png)

> [!CAPTION] Figure 10. The five searches of one run (Strawberry, seed 3, the network in Figure 7). Every dot is one action the search tried, further right is better. The best four (blue and green) are measured twice more, and the winner of these new measurements is chosen, so it is not always the dot furthest right.

**Answer: it sorts out bad actions, but it does not focus.** A tree search should spend its time on the promising actions. Here every action gets the same: in 693 of all 713 searches no candidate was measured more than once more often than another. The likely reason is the exploration weight (1.0), which is large next to scores that differ by only 0.07 between the best and the worst. The last step is close to a draw: the leader of the search was chosen in 26% of the time series searches, and a blind pick from four would give 25%.

## Part 3: hard images

**What we check: how accurate are the networks after 30 generations?**

![CIFAR-100: training accuracy, validation accuracy and parameters](/assets/experiments/020-cifar100-history.png)

> [!CAPTION] Figure 11. CIFAR-100, drawn like Figure 1.

| | After 10 epochs | After growing | After the finish | Parameters at the start | Parameters at the end |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seed 1 | 32.89% | 72.43% | 76.86% | 0.30M | 3.05M |
| Seed 2 | 34.97% | 66.01% | 70.07% | 0.30M | 0.96M |

> [!CAPTION] Table 5. Test accuracy and size of both CIFAR-100 networks.

For comparison: [ResNet-20 has 0.27M and ResNet-110 has 1.7M parameters](https://arxiv.org/abs/1512.03385), and they reach 70.03% and 77.90%.

**Answer: good, but it depends on where the network grows.** Seed 1 put 24 of its 26 new convolutions into the later parts of the network, which have more channels and work on smaller images, and came close to ResNet-110. Seed 2 put all 21 into the first part and ended 7 pp lower. These are only two seeds, so this is a likely reason, not a proven one.

## How good is the finish?

**What we check: how much better is a network after the finish than at the end of growing?** The end of growing is the last epoch of the last generation. In the finish the network only trains and no longer grows. Every row is one run.

**Training accuracy**

:scroll-table:
| Dataset | Seed | End of growing | After the finish | Gain, pp |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 1 | 99.56% | 99.77% | :g[+0.21]: |
| MNIST | 2 | 99.37% | 99.81% | :g[+0.44]: |
| MNIST | 3 | 99.43% | 99.76% | :g[+0.34]: |
| **MNIST** | **mean** | **99.45%** | **99.78%** | :g[+0.33]: |
| Fashion-MNIST | 1 | 94.13% | 96.03% | :g[+1.91]: |
| Fashion-MNIST | 2 | 94.32% | 96.70% | :g[+2.39]: |
| Fashion-MNIST | 3 | 95.05% | 97.88% | :g[+2.83]: |
| **Fashion-MNIST** | **mean** | **94.50%** | **96.87%** | :g[+2.38]: |
| CIFAR-10 | 1 | 96.05% | 98.38% | :g[+2.33]: |
| CIFAR-10 | 2 | 96.82% | 98.87% | :g[+2.05]: |
| CIFAR-10 | 3 | 95.89% | 98.51% | :g[+2.62]: |
| **CIFAR-10** | **mean** | **96.25%** | **98.58%** | :g[+2.33]: |
| CIFAR-100 | 1 | 71.76% | 80.98% | :g[+9.22]: |
| CIFAR-100 | 2 | 58.06% | 64.15% | :g[+6.09]: |
| **CIFAR-100** | **mean** | **64.91%** | **72.56%** | :g[+7.65]: |
| Coffee | 1 | 100.00% | 100.00% | 0.00 |
| Coffee | 2 | 100.00% | 100.00% | 0.00 |
| Coffee | 3 | 100.00% | 100.00% | 0.00 |
| Coffee | 4 | 99.43% | 100.00% | :g[+0.57]: |
| Coffee | 5 | 99.62% | 100.00% | :g[+0.38]: |
| Coffee | 6 | 100.00% | 100.00% | 0.00 |
| Coffee | 7 | 99.81% | 100.00% | :g[+0.19]: |
| Coffee | 8 | 99.81% | 100.00% | :g[+0.19]: |
| Coffee | 9 | 99.23% | 100.00% | :g[+0.77]: |
| Coffee | 10 | 100.00% | 100.00% | 0.00 |
| **Coffee** | **mean** | **99.79%** | **100.00%** | :g[+0.21]: |
| Computers | 1 | 99.10% | 99.73% | :g[+0.64]: |
| Computers | 2 | 99.70% | 99.87% | :g[+0.17]: |
| Computers | 3 | 99.55% | 99.87% | :g[+0.32]: |
| Computers | 4 | 99.70% | 99.73% | :g[+0.03]: |
| Computers | 5 | 99.85% | 100.00% | :g[+0.15]: |
| Computers | 6 | 98.64% | 100.00% | :g[+1.36]: |
| Computers | 7 | 99.10% | 99.87% | :g[+0.77]: |
| Computers | 8 | 99.70% | 99.87% | :g[+0.17]: |
| Computers | 9 | 99.40% | 100.00% | :g[+0.60]: |
| Computers | 10 | 98.95% | 100.00% | :g[+1.05]: |
| **Computers** | **mean** | **99.37%** | **99.89%** | :g[+0.53]: |
| DiatomSizeReduction | 1 | 94.97% | 100.00% | :g[+5.03]: |
| DiatomSizeReduction | 2 | 96.52% | 100.00% | :g[+3.48]: |
| DiatomSizeReduction | 3 | 95.16% | 100.00% | :g[+4.84]: |
| DiatomSizeReduction | 4 | 85.11% | 100.00% | :g[+14.89]: |
| DiatomSizeReduction | 5 | 79.88% | 100.00% | :g[+20.12]: |
| DiatomSizeReduction | 6 | 95.94% | 100.00% | :g[+4.06]: |
| DiatomSizeReduction | 7 | 95.74% | 100.00% | :g[+4.26]: |
| DiatomSizeReduction | 8 | 68.47% | 100.00% | :g[+31.53]: |
| DiatomSizeReduction | 9 | 94.58% | 100.00% | :g[+5.42]: |
| DiatomSizeReduction | 10 | 91.49% | 100.00% | :g[+8.51]: |
| **DiatomSizeReduction** | **mean** | **89.79%** | **100.00%** | :g[+10.21]: |
| DistalPhalanxTW | 1 | 97.75% | 100.00% | :g[+2.25]: |
| DistalPhalanxTW | 2 | 96.82% | 100.00% | :g[+3.18]: |
| DistalPhalanxTW | 3 | 96.82% | 99.88% | :g[+3.06]: |
| DistalPhalanxTW | 4 | 96.44% | 100.00% | :g[+3.56]: |
| DistalPhalanxTW | 5 | 98.69% | 100.00% | :g[+1.31]: |
| DistalPhalanxTW | 6 | 97.94% | 100.00% | :g[+2.06]: |
| DistalPhalanxTW | 7 | 98.31% | 100.00% | :g[+1.69]: |
| DistalPhalanxTW | 8 | 98.50% | 99.75% | :g[+1.25]: |
| DistalPhalanxTW | 9 | 99.25% | 99.88% | :g[+0.62]: |
| DistalPhalanxTW | 10 | 98.13% | 100.00% | :g[+1.87]: |
| **DistalPhalanxTW** | **mean** | **97.87%** | **99.95%** | :g[+2.08]: |
| Earthquakes | 1 | 99.84% | 100.00% | :g[+0.16]: |
| Earthquakes | 2 | 100.00% | 100.00% | 0.00 |
| Earthquakes | 3 | 100.00% | 100.00% | 0.00 |
| Earthquakes | 4 | 100.00% | 100.00% | 0.00 |
| Earthquakes | 5 | 100.00% | 100.00% | 0.00 |
| Earthquakes | 6 | 100.00% | 100.00% | 0.00 |
| Earthquakes | 7 | 100.00% | 100.00% | 0.00 |
| Earthquakes | 8 | 100.00% | 100.00% | 0.00 |
| Earthquakes | 9 | 100.00% | 100.00% | 0.00 |
| Earthquakes | 10 | 100.00% | 100.00% | 0.00 |
| **Earthquakes** | **mean** | **99.98%** | **100.00%** | :g[+0.02]: |
| ECG5000 | 1 | 100.00% | 100.00% | 0.00 |
| ECG5000 | 2 | 100.00% | 100.00% | 0.00 |
| ECG5000 | 3 | 99.85% | 99.90% | :g[+0.05]: |
| ECG5000 | 4 | 100.00% | 100.00% | 0.00 |
| ECG5000 | 5 | 100.00% | 100.00% | 0.00 |
| ECG5000 | 6 | 99.85% | 100.00% | :g[+0.15]: |
| ECG5000 | 7 | 99.85% | 99.90% | :g[+0.05]: |
| ECG5000 | 8 | 100.00% | 100.00% | 0.00 |
| ECG5000 | 9 | 100.00% | 100.00% | 0.00 |
| ECG5000 | 10 | 100.00% | 100.00% | 0.00 |
| **ECG5000** | **mean** | **99.96%** | **99.98%** | :g[+0.02]: |
| GunPoint | 1 | 98.48% | 100.00% | :g[+1.52]: |
| GunPoint | 2 | 99.05% | 100.00% | :g[+0.95]: |
| GunPoint | 3 | 100.00% | 100.00% | 0.00 |
| GunPoint | 4 | 99.24% | 100.00% | :g[+0.76]: |
| GunPoint | 5 | 99.24% | 100.00% | :g[+0.76]: |
| GunPoint | 6 | 96.40% | 100.00% | :g[+3.60]: |
| GunPoint | 7 | 100.00% | 100.00% | 0.00 |
| GunPoint | 8 | 96.40% | 100.00% | :g[+3.60]: |
| GunPoint | 9 | 96.21% | 100.00% | :g[+3.79]: |
| GunPoint | 10 | 99.81% | 100.00% | :g[+0.19]: |
| **GunPoint** | **mean** | **98.48%** | **100.00%** | :g[+1.52]: |
| MiddlePhalanxOutlineCorrect | 1 | 97.25% | 99.33% | :g[+2.08]: |
| MiddlePhalanxOutlineCorrect | 2 | 97.00% | 98.83% | :g[+1.83]: |
| MiddlePhalanxOutlineCorrect | 3 | 96.62% | 98.67% | :g[+2.04]: |
| MiddlePhalanxOutlineCorrect | 4 | 95.75% | 99.67% | :g[+3.92]: |
| MiddlePhalanxOutlineCorrect | 5 | 96.50% | 99.67% | :g[+3.17]: |
| MiddlePhalanxOutlineCorrect | 6 | 96.88% | 99.00% | :g[+2.12]: |
| MiddlePhalanxOutlineCorrect | 7 | 96.38% | 98.67% | :g[+2.29]: |
| MiddlePhalanxOutlineCorrect | 8 | 95.25% | 99.17% | :g[+3.92]: |
| MiddlePhalanxOutlineCorrect | 9 | 96.12% | 98.83% | :g[+2.71]: |
| MiddlePhalanxOutlineCorrect | 10 | 96.12% | 99.67% | :g[+3.54]: |
| **MiddlePhalanxOutlineCorrect** | **mean** | **96.39%** | **99.15%** | :g[+2.76]: |
| OliveOil | 1 | 94.23% | 100.00% | :g[+5.77]: |
| OliveOil | 2 | 93.65% | 100.00% | :g[+6.35]: |
| OliveOil | 3 | 80.00% | 99.63% | :g[+19.63]: |
| OliveOil | 4 | 96.92% | 100.00% | :g[+3.08]: |
| OliveOil | 5 | 94.81% | 100.00% | :g[+5.19]: |
| OliveOil | 6 | 92.31% | 100.00% | :g[+7.69]: |
| OliveOil | 7 | 99.62% | 100.00% | :g[+0.38]: |
| OliveOil | 8 | 84.23% | 100.00% | :g[+15.77]: |
| OliveOil | 9 | 84.42% | 99.81% | :g[+15.39]: |
| OliveOil | 10 | 89.81% | 100.00% | :g[+10.19]: |
| **OliveOil** | **mean** | **91.00%** | **99.94%** | :g[+8.94]: |
| Plane | 1 | 91.43% | 100.00% | :g[+8.57]: |
| Plane | 2 | 99.29% | 100.00% | :g[+0.71]: |
| Plane | 3 | 98.04% | 100.00% | :g[+1.96]: |
| Plane | 4 | 99.11% | 100.00% | :g[+0.89]: |
| Plane | 5 | 99.11% | 100.00% | :g[+0.89]: |
| Plane | 6 | 99.64% | 100.00% | :g[+0.36]: |
| Plane | 7 | 99.29% | 100.00% | :g[+0.71]: |
| Plane | 8 | 98.39% | 99.81% | :g[+1.42]: |
| Plane | 9 | 98.93% | 100.00% | :g[+1.07]: |
| Plane | 10 | 99.46% | 100.00% | :g[+0.54]: |
| **Plane** | **mean** | **98.27%** | **99.98%** | :g[+1.71]: |
| Strawberry | 1 | 99.63% | 100.00% | :g[+0.37]: |
| Strawberry | 2 | 100.00% | 100.00% | 0.00 |
| Strawberry | 3 | 99.88% | 100.00% | :g[+0.12]: |
| Strawberry | 4 | 100.00% | 100.00% | 0.00 |
| Strawberry | 5 | 99.76% | 100.00% | :g[+0.24]: |
| Strawberry | 6 | 99.88% | 100.00% | :g[+0.12]: |
| Strawberry | 7 | 99.88% | 100.00% | :g[+0.12]: |
| Strawberry | 8 | 99.76% | 100.00% | :g[+0.24]: |
| Strawberry | 9 | 99.88% | 100.00% | :g[+0.12]: |
| Strawberry | 10 | 99.63% | 100.00% | :g[+0.37]: |
| **Strawberry** | **mean** | **99.83%** | **100.00%** | :g[+0.17]: |
| ToeSegmentation2 | 1 | 99.62% | 100.00% | :g[+0.38]: |
| ToeSegmentation2 | 2 | 100.00% | 100.00% | 0.00 |
| ToeSegmentation2 | 3 | 98.11% | 100.00% | :g[+1.89]: |
| ToeSegmentation2 | 4 | 100.00% | 100.00% | 0.00 |
| ToeSegmentation2 | 5 | 99.24% | 100.00% | :g[+0.76]: |
| ToeSegmentation2 | 6 | 87.31% | 99.81% | :g[+12.50]: |
| ToeSegmentation2 | 7 | 99.62% | 100.00% | :g[+0.38]: |
| ToeSegmentation2 | 8 | 97.73% | 100.00% | :g[+2.27]: |
| ToeSegmentation2 | 9 | 99.24% | 100.00% | :g[+0.76]: |
| ToeSegmentation2 | 10 | 99.43% | 100.00% | :g[+0.57]: |
| **ToeSegmentation2** | **mean** | **98.03%** | **99.98%** | :g[+1.95]: |
| ArticularyWordRecognition | 1 | 100.00% | 100.00% | 0.00 |
| ArticularyWordRecognition | 2 | 100.00% | 100.00% | 0.00 |
| ArticularyWordRecognition | 3 | 100.00% | 100.00% | 0.00 |
| ArticularyWordRecognition | 4 | 100.00% | 100.00% | 0.00 |
| ArticularyWordRecognition | 5 | 100.00% | 100.00% | 0.00 |
| ArticularyWordRecognition | 6 | 100.00% | 100.00% | 0.00 |
| ArticularyWordRecognition | 7 | 100.00% | 100.00% | 0.00 |
| ArticularyWordRecognition | 8 | 100.00% | 100.00% | 0.00 |
| ArticularyWordRecognition | 9 | 100.00% | 100.00% | 0.00 |
| ArticularyWordRecognition | 10 | 100.00% | 100.00% | 0.00 |
| **ArticularyWordRecognition** | **mean** | **100.00%** | **100.00%** | 0.00 |
| Epilepsy | 1 | 99.28% | 100.00% | :g[+0.72]: |
| Epilepsy | 2 | 100.00% | 100.00% | 0.00 |
| Epilepsy | 3 | 99.28% | 100.00% | :g[+0.72]: |
| Epilepsy | 4 | 98.73% | 100.00% | :g[+1.27]: |
| Epilepsy | 5 | 99.64% | 100.00% | :g[+0.36]: |
| Epilepsy | 6 | 100.00% | 100.00% | 0.00 |
| Epilepsy | 7 | 99.82% | 100.00% | :g[+0.18]: |
| Epilepsy | 8 | 96.56% | 99.82% | :g[+3.26]: |
| Epilepsy | 9 | 96.20% | 100.00% | :g[+3.80]: |
| Epilepsy | 10 | 99.82% | 99.64% | -0.18 |
| **Epilepsy** | **mean** | **98.93%** | **99.95%** | :g[+1.01]: |
| Heartbeat | 1 | 100.00% | 100.00% | 0.00 |
| Heartbeat | 2 | 100.00% | 100.00% | 0.00 |
| Heartbeat | 3 | 99.82% | 99.84% | :g[+0.02]: |
| Heartbeat | 4 | 100.00% | 100.00% | 0.00 |
| Heartbeat | 5 | 100.00% | 100.00% | 0.00 |
| Heartbeat | 6 | 100.00% | 100.00% | 0.00 |
| Heartbeat | 7 | 100.00% | 99.51% | -0.49 |
| Heartbeat | 8 | 100.00% | 100.00% | 0.00 |
| Heartbeat | 9 | 99.45% | 100.00% | :g[+0.55]: |
| Heartbeat | 10 | 100.00% | 100.00% | 0.00 |
| **Heartbeat** | **mean** | **99.93%** | **99.93%** | :g[+0.01]: |
| NATOPS | 1 | 100.00% | 100.00% | 0.00 |
| NATOPS | 2 | 95.33% | 99.81% | :g[+4.48]: |
| NATOPS | 3 | 100.00% | 100.00% | 0.00 |
| NATOPS | 4 | 99.83% | 100.00% | :g[+0.17]: |
| NATOPS | 5 | 99.83% | 100.00% | :g[+0.17]: |
| NATOPS | 6 | 99.17% | 100.00% | :g[+0.83]: |
| NATOPS | 7 | 100.00% | 100.00% | 0.00 |
| NATOPS | 8 | 100.00% | 100.00% | 0.00 |
| NATOPS | 9 | 100.00% | 100.00% | 0.00 |
| NATOPS | 10 | 100.00% | 100.00% | 0.00 |
| **NATOPS** | **mean** | **99.42%** | **99.98%** | :g[+0.56]: |
| RacketSports | 1 | 100.00% | 100.00% | 0.00 |
| RacketSports | 2 | 100.00% | 100.00% | 0.00 |
| RacketSports | 3 | 100.00% | 100.00% | 0.00 |
| RacketSports | 4 | 100.00% | 100.00% | 0.00 |
| RacketSports | 5 | 100.00% | 100.00% | 0.00 |
| RacketSports | 6 | 100.00% | 100.00% | 0.00 |
| RacketSports | 7 | 100.00% | 100.00% | 0.00 |
| RacketSports | 8 | 100.00% | 100.00% | 0.00 |
| RacketSports | 9 | 100.00% | 100.00% | 0.00 |
| **RacketSports** | **mean** | **100.00%** | **100.00%** | 0.00 |
| UWaveGestureLibrary | 1 | 100.00% | 100.00% | 0.00 |
| UWaveGestureLibrary | 2 | 100.00% | 100.00% | 0.00 |
| UWaveGestureLibrary | 3 | 100.00% | 100.00% | 0.00 |
| UWaveGestureLibrary | 4 | 100.00% | 100.00% | 0.00 |
| UWaveGestureLibrary | 5 | 100.00% | 100.00% | 0.00 |
| UWaveGestureLibrary | 6 | 100.00% | 100.00% | 0.00 |
| UWaveGestureLibrary | 7 | 100.00% | 100.00% | 0.00 |
| UWaveGestureLibrary | 8 | 100.00% | 100.00% | 0.00 |
| UWaveGestureLibrary | 9 | 100.00% | 100.00% | 0.00 |
| **UWaveGestureLibrary** | **mean** | **100.00%** | **100.00%** | 0.00 |

> [!CAPTION] Table 6. Training accuracy of all 189 runs, with the mean of every dataset; scroll inside the table to see them all. Green: higher after the finish. It is measured while the network trains, on images and series that are changed at random, so it can be lower than the test accuracy. On time series the finish also trains on the validation series.

**Test accuracy**

:scroll-table:
| Dataset | Seed | End of growing | After the finish | Gain, pp |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 1 | 99.64% | 99.67% | :g[+0.03]: |
| MNIST | 2 | 99.52% | 99.66% | :g[+0.14]: |
| MNIST | 3 | 99.64% | 99.62% | -0.02 |
| **MNIST** | **mean** | **99.60%** | **99.65%** | :g[+0.05]: |
| Fashion-MNIST | 1 | 94.08% | 94.73% | :g[+0.65]: |
| Fashion-MNIST | 2 | 94.08% | 95.16% | :g[+1.08]: |
| Fashion-MNIST | 3 | 94.71% | 95.15% | :g[+0.44]: |
| **Fashion-MNIST** | **mean** | **94.29%** | **95.01%** | :g[+0.72]: |
| CIFAR-10 | 1 | 91.03% | 92.77% | :g[+1.74]: |
| CIFAR-10 | 2 | 91.90% | 93.83% | :g[+1.93]: |
| CIFAR-10 | 3 | 91.83% | 94.01% | :g[+2.18]: |
| **CIFAR-10** | **mean** | **91.59%** | **93.54%** | :g[+1.95]: |
| CIFAR-100 | 1 | 72.43% | 76.86% | :g[+4.43]: |
| CIFAR-100 | 2 | 66.01% | 70.07% | :g[+4.06]: |
| **CIFAR-100** | **mean** | **69.22%** | **73.47%** | :g[+4.25]: |
| Coffee | 1 | 100.00% | 96.43% | -3.57 |
| Coffee | 2 | 89.29% | 100.00% | :g[+10.71]: |
| Coffee | 3 | 100.00% | 100.00% | 0.00 |
| Coffee | 4 | 100.00% | 100.00% | 0.00 |
| Coffee | 5 | 92.86% | 100.00% | :g[+7.14]: |
| Coffee | 6 | 100.00% | 100.00% | 0.00 |
| Coffee | 7 | 100.00% | 100.00% | 0.00 |
| Coffee | 8 | 96.43% | 100.00% | :g[+3.57]: |
| Coffee | 9 | 100.00% | 96.43% | -3.57 |
| Coffee | 10 | 96.43% | 100.00% | :g[+3.57]: |
| **Coffee** | **mean** | **97.50%** | **99.29%** | :g[+1.79]: |
| Computers | 1 | 76.00% | 76.80% | :g[+0.80]: |
| Computers | 2 | 76.00% | 77.20% | :g[+1.20]: |
| Computers | 3 | 69.60% | 78.40% | :g[+8.80]: |
| Computers | 4 | 77.60% | 77.60% | 0.00 |
| Computers | 5 | 73.20% | 74.00% | :g[+0.80]: |
| Computers | 6 | 73.60% | 76.40% | :g[+2.80]: |
| Computers | 7 | 80.80% | 76.40% | -4.40 |
| Computers | 8 | 72.80% | 76.80% | :g[+4.00]: |
| Computers | 9 | 72.80% | 74.40% | :g[+1.60]: |
| Computers | 10 | 75.20% | 75.20% | 0.00 |
| **Computers** | **mean** | **74.76%** | **76.32%** | :g[+1.56]: |
| DiatomSizeReduction | 1 | 79.74% | 89.22% | :g[+9.48]: |
| DiatomSizeReduction | 2 | 94.12% | 88.24% | -5.88 |
| DiatomSizeReduction | 3 | 53.92% | 89.22% | :g[+35.29]: |
| DiatomSizeReduction | 4 | 75.49% | 88.89% | :g[+13.40]: |
| DiatomSizeReduction | 5 | 69.61% | 87.91% | :g[+18.30]: |
| DiatomSizeReduction | 6 | 88.56% | 88.89% | :g[+0.33]: |
| DiatomSizeReduction | 7 | 77.45% | 88.24% | :g[+10.78]: |
| DiatomSizeReduction | 8 | 73.86% | 87.91% | :g[+14.05]: |
| DiatomSizeReduction | 9 | 75.82% | 88.89% | :g[+13.07]: |
| DiatomSizeReduction | 10 | 87.25% | 89.22% | :g[+1.96]: |
| **DiatomSizeReduction** | **mean** | **77.58%** | **88.66%** | :g[+11.08]: |
| DistalPhalanxTW | 1 | 61.15% | 66.19% | :g[+5.04]: |
| DistalPhalanxTW | 2 | 61.87% | 64.03% | :g[+2.16]: |
| DistalPhalanxTW | 3 | 71.22% | 67.63% | -3.60 |
| DistalPhalanxTW | 4 | 65.47% | 60.43% | -5.04 |
| DistalPhalanxTW | 5 | 66.19% | 66.91% | :g[+0.72]: |
| DistalPhalanxTW | 6 | 67.63% | 63.31% | -4.32 |
| DistalPhalanxTW | 7 | 69.78% | 67.63% | -2.16 |
| DistalPhalanxTW | 8 | 65.47% | 66.19% | :g[+0.72]: |
| DistalPhalanxTW | 9 | 64.75% | 60.43% | -4.32 |
| DistalPhalanxTW | 10 | 61.87% | 66.91% | :g[+5.04]: |
| **DistalPhalanxTW** | **mean** | **65.54%** | **64.96%** | -0.58 |
| Earthquakes | 1 | 76.98% | 75.54% | -1.44 |
| Earthquakes | 2 | 76.98% | 77.70% | :g[+0.72]: |
| Earthquakes | 3 | 78.42% | 74.10% | -4.32 |
| Earthquakes | 4 | 79.14% | 74.82% | -4.32 |
| Earthquakes | 5 | 75.54% | 77.70% | :g[+2.16]: |
| Earthquakes | 6 | 69.78% | 75.54% | :g[+5.76]: |
| Earthquakes | 7 | 74.10% | 77.70% | :g[+3.60]: |
| Earthquakes | 8 | 75.54% | 74.82% | -0.72 |
| Earthquakes | 9 | 76.26% | 79.14% | :g[+2.88]: |
| Earthquakes | 10 | 76.98% | 76.98% | 0.00 |
| **Earthquakes** | **mean** | **75.97%** | **76.40%** | :g[+0.43]: |
| ECG5000 | 1 | 93.93% | 94.20% | :g[+0.27]: |
| ECG5000 | 2 | 93.22% | 93.76% | :g[+0.53]: |
| ECG5000 | 3 | 93.38% | 94.07% | :g[+0.69]: |
| ECG5000 | 4 | 93.31% | 93.87% | :g[+0.56]: |
| ECG5000 | 5 | 93.82% | 94.13% | :g[+0.31]: |
| ECG5000 | 6 | 93.47% | 94.16% | :g[+0.69]: |
| ECG5000 | 7 | 93.89% | 93.89% | 0.00 |
| ECG5000 | 8 | 93.76% | 94.22% | :g[+0.47]: |
| ECG5000 | 9 | 93.69% | 93.73% | :g[+0.04]: |
| ECG5000 | 10 | 93.84% | 93.76% | -0.09 |
| **ECG5000** | **mean** | **93.63%** | **93.98%** | :g[+0.35]: |
| GunPoint | 1 | 98.67% | 99.33% | :g[+0.67]: |
| GunPoint | 2 | 98.67% | 100.00% | :g[+1.33]: |
| GunPoint | 3 | 97.33% | 100.00% | :g[+2.67]: |
| GunPoint | 4 | 98.67% | 100.00% | :g[+1.33]: |
| GunPoint | 5 | 97.33% | 100.00% | :g[+2.67]: |
| GunPoint | 6 | 93.33% | 100.00% | :g[+6.67]: |
| GunPoint | 7 | 100.00% | 100.00% | 0.00 |
| GunPoint | 8 | 97.33% | 100.00% | :g[+2.67]: |
| GunPoint | 9 | 98.00% | 100.00% | :g[+2.00]: |
| GunPoint | 10 | 98.67% | 100.00% | :g[+1.33]: |
| **GunPoint** | **mean** | **97.80%** | **99.93%** | :g[+2.13]: |
| MiddlePhalanxOutlineCorrect | 1 | 78.35% | 79.73% | :g[+1.37]: |
| MiddlePhalanxOutlineCorrect | 2 | 82.13% | 77.32% | -4.81 |
| MiddlePhalanxOutlineCorrect | 3 | 78.69% | 82.13% | :g[+3.44]: |
| MiddlePhalanxOutlineCorrect | 4 | 79.04% | 77.66% | -1.37 |
| MiddlePhalanxOutlineCorrect | 5 | 78.01% | 77.66% | -0.34 |
| MiddlePhalanxOutlineCorrect | 6 | 78.35% | 79.73% | :g[+1.37]: |
| MiddlePhalanxOutlineCorrect | 7 | 81.79% | 80.07% | -1.72 |
| MiddlePhalanxOutlineCorrect | 8 | 80.76% | 80.41% | -0.34 |
| MiddlePhalanxOutlineCorrect | 9 | 80.41% | 79.73% | -0.69 |
| MiddlePhalanxOutlineCorrect | 10 | 81.79% | 79.04% | -2.75 |
| **MiddlePhalanxOutlineCorrect** | **mean** | **79.93%** | **79.35%** | -0.58 |
| OliveOil | 1 | 73.33% | 90.00% | :g[+16.67]: |
| OliveOil | 2 | 50.00% | 90.00% | :g[+40.00]: |
| OliveOil | 3 | 73.33% | 86.67% | :g[+13.33]: |
| OliveOil | 4 | 83.33% | 90.00% | :g[+6.67]: |
| OliveOil | 5 | 63.33% | 83.33% | :g[+20.00]: |
| OliveOil | 6 | 33.33% | 83.33% | :g[+50.00]: |
| OliveOil | 7 | 76.67% | 86.67% | :g[+10.00]: |
| OliveOil | 8 | 73.33% | 76.67% | :g[+3.33]: |
| OliveOil | 9 | 86.67% | 90.00% | :g[+3.33]: |
| OliveOil | 10 | 70.00% | 90.00% | :g[+20.00]: |
| **OliveOil** | **mean** | **68.33%** | **86.67%** | :g[+18.33]: |
| Plane | 1 | 94.29% | 100.00% | :g[+5.71]: |
| Plane | 2 | 100.00% | 100.00% | 0.00 |
| Plane | 3 | 100.00% | 100.00% | 0.00 |
| Plane | 4 | 97.14% | 100.00% | :g[+2.86]: |
| Plane | 5 | 100.00% | 100.00% | 0.00 |
| Plane | 6 | 99.05% | 100.00% | :g[+0.95]: |
| Plane | 7 | 100.00% | 100.00% | 0.00 |
| Plane | 8 | 100.00% | 100.00% | 0.00 |
| Plane | 9 | 96.19% | 100.00% | :g[+3.81]: |
| Plane | 10 | 100.00% | 100.00% | 0.00 |
| **Plane** | **mean** | **98.67%** | **100.00%** | :g[+1.33]: |
| Strawberry | 1 | 98.11% | 98.38% | :g[+0.27]: |
| Strawberry | 2 | 97.03% | 98.11% | :g[+1.08]: |
| Strawberry | 3 | 97.30% | 98.65% | :g[+1.35]: |
| Strawberry | 4 | 97.30% | 98.38% | :g[+1.08]: |
| Strawberry | 5 | 95.95% | 98.38% | :g[+2.43]: |
| Strawberry | 6 | 97.03% | 98.38% | :g[+1.35]: |
| Strawberry | 7 | 97.57% | 98.65% | :g[+1.08]: |
| Strawberry | 8 | 97.30% | 98.38% | :g[+1.08]: |
| Strawberry | 9 | 97.84% | 98.11% | :g[+0.27]: |
| Strawberry | 10 | 97.57% | 98.38% | :g[+0.81]: |
| **Strawberry** | **mean** | **97.30%** | **98.38%** | :g[+1.08]: |
| ToeSegmentation2 | 1 | 86.15% | 93.85% | :g[+7.69]: |
| ToeSegmentation2 | 2 | 86.92% | 91.54% | :g[+4.62]: |
| ToeSegmentation2 | 3 | 79.23% | 93.85% | :g[+14.62]: |
| ToeSegmentation2 | 4 | 90.00% | 93.08% | :g[+3.08]: |
| ToeSegmentation2 | 5 | 66.92% | 90.77% | :g[+23.85]: |
| ToeSegmentation2 | 6 | 87.69% | 93.08% | :g[+5.38]: |
| ToeSegmentation2 | 7 | 92.31% | 92.31% | 0.00 |
| ToeSegmentation2 | 8 | 89.23% | 92.31% | :g[+3.08]: |
| ToeSegmentation2 | 9 | 93.85% | 93.08% | -0.77 |
| ToeSegmentation2 | 10 | 83.85% | 91.54% | :g[+7.69]: |
| **ToeSegmentation2** | **mean** | **85.62%** | **92.54%** | :g[+6.92]: |
| ArticularyWordRecognition | 1 | 97.33% | 98.67% | :g[+1.33]: |
| ArticularyWordRecognition | 2 | 96.33% | 98.67% | :g[+2.33]: |
| ArticularyWordRecognition | 3 | 97.67% | 98.67% | :g[+1.00]: |
| ArticularyWordRecognition | 4 | 98.33% | 98.67% | :g[+0.33]: |
| ArticularyWordRecognition | 5 | 98.67% | 99.67% | :g[+1.00]: |
| ArticularyWordRecognition | 6 | 98.00% | 99.00% | :g[+1.00]: |
| ArticularyWordRecognition | 7 | 98.67% | 98.67% | 0.00 |
| ArticularyWordRecognition | 8 | 98.33% | 98.67% | :g[+0.33]: |
| ArticularyWordRecognition | 9 | 98.00% | 99.33% | :g[+1.33]: |
| ArticularyWordRecognition | 10 | 97.67% | 98.67% | :g[+1.00]: |
| **ArticularyWordRecognition** | **mean** | **97.90%** | **98.87%** | :g[+0.97]: |
| Epilepsy | 1 | 97.83% | 99.28% | :g[+1.45]: |
| Epilepsy | 2 | 100.00% | 100.00% | 0.00 |
| Epilepsy | 3 | 97.83% | 98.55% | :g[+0.72]: |
| Epilepsy | 4 | 97.10% | 100.00% | :g[+2.90]: |
| Epilepsy | 5 | 97.10% | 99.28% | :g[+2.17]: |
| Epilepsy | 6 | 99.28% | 100.00% | :g[+0.72]: |
| Epilepsy | 7 | 98.55% | 100.00% | :g[+1.45]: |
| Epilepsy | 8 | 94.93% | 100.00% | :g[+5.07]: |
| Epilepsy | 9 | 97.10% | 100.00% | :g[+2.90]: |
| Epilepsy | 10 | 97.83% | 100.00% | :g[+2.17]: |
| **Epilepsy** | **mean** | **97.75%** | **99.71%** | :g[+1.96]: |
| Heartbeat | 1 | 77.56% | 70.73% | -6.83 |
| Heartbeat | 2 | 74.15% | 69.27% | -4.88 |
| Heartbeat | 3 | 71.22% | 65.37% | -5.85 |
| Heartbeat | 4 | 76.10% | 77.56% | :g[+1.46]: |
| Heartbeat | 5 | 72.20% | 74.15% | :g[+1.95]: |
| Heartbeat | 6 | 69.76% | 69.76% | 0.00 |
| Heartbeat | 7 | 74.63% | 78.54% | :g[+3.90]: |
| Heartbeat | 8 | 73.66% | 68.78% | -4.88 |
| Heartbeat | 9 | 57.56% | 64.39% | :g[+6.83]: |
| Heartbeat | 10 | 73.66% | 73.17% | -0.49 |
| **Heartbeat** | **mean** | **72.05%** | **71.17%** | -0.88 |
| NATOPS | 1 | 95.00% | 95.56% | :g[+0.56]: |
| NATOPS | 2 | 92.78% | 95.56% | :g[+2.78]: |
| NATOPS | 3 | 92.78% | 95.56% | :g[+2.78]: |
| NATOPS | 4 | 95.00% | 95.56% | :g[+0.56]: |
| NATOPS | 5 | 95.00% | 93.33% | -1.67 |
| NATOPS | 6 | 92.78% | 94.44% | :g[+1.67]: |
| NATOPS | 7 | 94.44% | 95.00% | :g[+0.56]: |
| NATOPS | 8 | 94.44% | 94.44% | 0.00 |
| NATOPS | 9 | 91.11% | 95.00% | :g[+3.89]: |
| NATOPS | 10 | 92.78% | 94.44% | :g[+1.67]: |
| **NATOPS** | **mean** | **93.61%** | **94.89%** | :g[+1.28]: |
| RacketSports | 1 | 88.82% | 91.45% | :g[+2.63]: |
| RacketSports | 2 | 90.79% | 89.47% | -1.32 |
| RacketSports | 3 | 86.84% | 92.11% | :g[+5.26]: |
| RacketSports | 4 | 86.84% | 90.13% | :g[+3.29]: |
| RacketSports | 5 | 90.79% | 90.13% | -0.66 |
| RacketSports | 6 | 88.82% | 90.13% | :g[+1.32]: |
| RacketSports | 7 | 89.47% | 89.47% | 0.00 |
| RacketSports | 8 | 90.79% | 92.11% | :g[+1.32]: |
| RacketSports | 9 | 90.79% | 91.45% | :g[+0.66]: |
| **RacketSports** | **mean** | **89.33%** | **90.72%** | :g[+1.39]: |
| UWaveGestureLibrary | 1 | 85.94% | 90.62% | :g[+4.69]: |
| UWaveGestureLibrary | 2 | 88.12% | 89.38% | :g[+1.25]: |
| UWaveGestureLibrary | 3 | 91.25% | 90.94% | -0.31 |
| UWaveGestureLibrary | 4 | 81.25% | 90.62% | :g[+9.38]: |
| UWaveGestureLibrary | 5 | 85.31% | 90.31% | :g[+5.00]: |
| UWaveGestureLibrary | 6 | 87.81% | 90.00% | :g[+2.19]: |
| UWaveGestureLibrary | 7 | 87.50% | 89.06% | :g[+1.56]: |
| UWaveGestureLibrary | 8 | 88.12% | 90.62% | :g[+2.50]: |
| UWaveGestureLibrary | 9 | 86.25% | 90.94% | :g[+4.69]: |
| **UWaveGestureLibrary** | **mean** | **86.84%** | **90.28%** | :g[+3.44]: |

> [!CAPTION] Table 7. Test accuracy of the same runs, laid out like Table 6. Small test sets move in large steps: one of the 28 test series of Coffee is 3.6 pp.

![Mean gain of the finish on every dataset](/assets/experiments/020-gain-from-the-finish.png)

> [!CAPTION] Figure 12. The mean gain from the finish on every dataset, from Tables 6 and 7. Blue: clearly better after the finish. Gray: the seeds do not decide (95% confidence interval; CIFAR-100 has only two seeds, so there even a large gain can stay gray).

**Answer: good. It improves most networks, makes no dataset clearly worse, and costs little.** The test accuracy rose in 136 of 189 runs, stayed the same in 21 and fell in 32. The mean rose on 19 of 22 datasets, clearly so on 12.

- **On images it adds more the harder the task is:** +0.05 pp on MNIST, +0.72 pp on Fashion-MNIST, +1.95 pp on CIFAR-10, +4.25 pp on CIFAR-100. On CIFAR-10 it takes 10 minutes of a run of 5.4 hours.
- **On time series the largest gains are partly a repair.** In 55 runs growing stopped before the first action, half of them after 5 epochs or fewer, so these networks had hardly been trained. The finish added 4.6 pp there, against 2.1 pp in the 123 runs that grew. A part of both gains comes from the validation series it also trains on.
- **It makes the result depend less on the seed.** On 20 of 22 datasets the seeds are closer together after the finish.
- **More training accuracy does not always help.** On DistalPhalanxTW, MiddlePhalanxOutlineCorrect and Heartbeat the training accuracy did not fall, but the mean test accuracy did, by 0.6 to 0.9 pp. The seeds do not decide whether these drops are real.

We did not compare the finish with growing for as many epochs more, or with training on without resetting the learning rate.

## How small are the networks?

**What we check: do known networks need more parameters for the same accuracy?**

![Accuracy and parameters of our networks and of known networks](/assets/experiments/020-accuracy-and-size.png)

> [!CAPTION] Figure 13. Test accuracy and parameters of our final networks (blue, one dot per seed) and of known networks (gray). Further left is smaller, further up is more accurate. The gray results are published ones, from networks that were trained differently.

**Answer: the large ones do, but the best small ones do not.** On CIFAR-10 our networks are as accurate as ResNet-50 with 6.1 times fewer parameters. But ResNet-20 is only 0.3 pp less accurate, and it is 14 times smaller than ours.

> [!NOTE] **Where we should aim: LeNet-5, ResNet-20 and DenseNet-BC.** On Fashion-MNIST, CIFAR-10 and CIFAR-100, ResNet-20 or DenseNet-BC is both smaller and more accurate than our networks are on average. On MNIST, LeNet-5 is smaller, but 0.5 pp less accurate.

| Dataset | growingnn | The smallest network that is as good | A larger network with similar accuracy |
| --- | --- | --- | --- |
| MNIST | 99.65%, 0.09M | LeNet-5: 99.20%, 0.06M. **Ours is 1.6× larger** | CNN of the CapsNet paper: 99.61%, 35.40M. **Ours is 377× smaller** |
| Fashion-MNIST | 95.01%, 0.61M | ResNet-20: 95.98%, 0.27M. **Ours is 2.3× larger** | ResNet-18, 3 stages: 94.90%, 2.78M. **Ours is 4.5× smaller** |
| CIFAR-10 | 93.54%, 3.85M | ResNet-20: 93.27%, 0.27M. **Ours is 14× larger** | ResNet-50: 93.62%, 23.52M. **Ours is 6.1× smaller** |
| CIFAR-100, seed 1 | 76.86%, 3.05M | DenseNet-BC: 77.73%, 0.80M. **Ours is 3.8× larger** | ResNet-1001: 77.29%, 10.20M. **Ours is 3.3× smaller** |
| CIFAR-100, seed 2 | 70.07%, 0.96M | ResNet-20: 70.03%, 0.27M. **Ours is 3.5× larger** | ShuffleNet: 70.06%, 1.00M. **Ours is the same size** |

> [!CAPTION] Table 8. Our networks (means of the seeds, both seeds for CIFAR-100) next to two known networks each. "As good" means at most 1 pp less accurate, "similar" at most 1 pp apart. ResNet-18 was used without its last stage. Sources of all known networks: [CapsNet and its CNN](https://arxiv.org/abs/1710.09829), [LeNet-5](http://yann.lecun.com/exdb/mnist/), [Fashion-MNIST list](https://github.com/zalandoresearch/fashion-mnist), [ResNet-20, ResNet-110 and WRN-28-10](https://arxiv.org/abs/1708.04896), [DenseNet-BC](https://arxiv.org/abs/1608.06993), [ResNet-1001](https://arxiv.org/abs/1605.07146), [VGG-16 on CIFAR-10](https://arxiv.org/abs/1608.08710), [ResNet-50 and ResNet-101 on CIFAR-10](https://github.com/kuangliu/pytorch-cifar), [CIFAR-100 list](https://github.com/weiaicunzai/pytorch-cifar100).

On the 12 time series datasets with one variable our networks have 0.58M parameters on average: 5.5 times fewer than the Encoder, about as many as ResNet (0.50M) and 2.2 times more than FCN.

**Why did CIFAR-10 grow so large?** Because the score counts only accuracy, a big action costs the search nothing. Widening a layer brought 55% to 93% of all new parameters. In seed 2 it was chosen 11 times out of 14, and two layers with 7 × 7 kernels now hold 77% of its 6.28M parameters. That did not pay off: seed 3 reached 94.0% with 2.64M, seed 2 93.8%.

## Summary: the state of growingnn today

| Task | Test accuracy | Parameters | Hours per run (search) | Next goal |
| --- | ---: | ---: | ---: | --- |
| MNIST | 99.65% | 0.09M | 0.6 (85%) | CapsNet: 99.75%, 8.20M |
| Fashion-MNIST | 95.01% | 0.61M | 1.9 (91%) | ResNet-20: 95.98%, 0.27M |
| CIFAR-10 | 93.54% | 3.85M | 5.4 (93%) | DenseNet-BC: 95.49%, 0.80M |
| CIFAR-100 | 73.47% | 2.00M | 12.2 (93%) | DenseNet-BC: 77.73%, 0.80M |
| Time series, one variable (12 datasets) | 88.04% | 0.58M | 0.1 (54%) | ROCKET: 89.94% |
| Time series, several variables (6) | 90.94% | 0.66M | 0.1 (78%) | ROCKET: 91.01% |

> [!CAPTION] Table 9. The numbers to beat: means over the seeds and datasets of this version, with a known result that is still better.

**What works**

- The same algorithm grows good networks for images and for time series. With one variable they are level with FCN and ResNet, networks that people designed.
- Actions do not disturb what the network has learned: 98% of them changed nothing at the moment they were applied.
- The finish is worth keeping: more accuracy on 19 of 22 datasets, for 2 to 17 minutes of training on images and less than one on time series.

**What stands out**

- Our networks are much smaller than large networks with a similar accuracy: 377 times smaller than the CNN of the CapsNet paper on MNIST and 6.1 times smaller than ResNet-50 on CIFAR-10. But the best small networks are smaller still: on CIFAR-10, ResNet-20 has 14 times fewer parameters than ours.
- On NATOPS every seed beats ROCKET, by 6.3 pp on average.

**What to improve**

- **Start small, and give every generation time.** This comes first: as long as the start network learns most of the task alone, it is hard to see whether any other change makes growing better.
- **The search does not focus.** It measures good and bad actions equally often. A smaller exploration weight could help.
- **The search ignores size.** ResNet-20 and DenseNet-BC show that much smaller networks can be as good or better; that is where we should aim. The score should count parameters.
- **The search can get stuck in one part of the network,** as in the weaker CIFAR-100 seed.
- **Late searches on CIFAR-100 test too roughly.** From generation 18 on, even the best candidate came out of its short test training worse than the network it was copied from.
- **The search takes 93% of the time** on CIFAR-10 and CIFAR-100.
- **Time series:** ROCKET is ahead (89.9% against 88.0% with one variable), and in 55 of 178 runs the network never grew, because all held-out series were already right.
- **Not measured yet:** the same networks trained for the same time without growing.
