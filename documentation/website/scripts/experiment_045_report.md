# Experiment 045: the best formula for new neurons that needs no data

## Context

When growingnn adds neurons to a layer, the new neurons are copies of old ones, and every copy is changed a little. The size of this change is the **difference d**. With a bigger d the network learns more from its new neurons, but it also forgets more of what it knew. We want to calculate the best d **before** the neurons are added, from the network alone.

[Experiment 022](/experiments/experiment-022-learn-more-and-forget-less) (how to add neurons that learn more and forget less) found the two functions behind it. [Experiment 026](/experiments/experiment-026-forgetting-from-the-weights) (forgetting from the weights) found a first formula that needs no data. Experiment 041 tested 100 such formulas with real trainings on five datasets. This report chooses one of them and checks how good it is.

## The formula

We describe learning and forgetting with two functions of d, as in Experiment 022:

$$\begin{aligned}
\text{learning}(d) &= \textcolor{#2a78d6}{L} \cdot \ln\frac{d}{d_0} \\[8pt]
\text{forgetting}(d) &= \textcolor{#eb6834}{F} \cdot d^{\,4}
\end{aligned}$$

The best difference is where learning minus forgetting is largest. There both functions are equally steep, $\textcolor{#2a78d6}{L} / d = 4 \cdot \textcolor{#eb6834}{F} \cdot d^{\,3}$, so

$$d_{\text{best}} = \left(\frac{\textcolor{#2a78d6}{L}}{4 \cdot \textcolor{#eb6834}{F}}\right)^{1/4}$$

$d_0$, the difference where the learning starts, drops out. What we need is a formula for $\textcolor{#2a78d6}{L}$ and one for $\textcolor{#eb6834}{F}$. We use these two, which are chosen [below](#which-pair-of-formulas-is-best):

$$\begin{aligned}
\textcolor{#2a78d6}{L} &= \frac{n \cdot \text{loss}}{150 \cdot (N + n)} \\[10pt]
\textcolor{#eb6834}{F} &= \frac{D}{4 \cdot \lVert W_{\text{last}} \rVert^2 / K} \cdot r_{\text{out}} \\[10pt]
d_{\text{best}} &= \left(\frac{n \cdot \text{loss} \cdot \lVert W_{\text{last}} \rVert^2 / K}{150 \cdot (N + n) \cdot D \cdot r_{\text{out}}}\right)^{1/4}
\end{aligned}$$

Every letter, and how we get it:

- $n$ is the number of new neurons. We choose it.
- $N$ is the number of neurons the layer has before. We read it from the network.
- $\text{loss}$ is the last validation loss that the training recorded before the neurons are added. Nothing is measured again for the formula.
- $K$ is the number of outputs of the network: its classes, its tokens, or the numbers it gives.
- $D$ says how much the outputs would change if every neuron of the layer got two copies that differ by d = 0.1, in %². It is calculated from the weights, biases and activations, without data and without running the network ([how](#how-is-d-calculated)).
- $\lVert W_{\text{last}} \rVert^2 / K$ is the size of the last layer: the squares of all its weights added up, divided by K. It puts D on the scale of the outputs.
- $r_{\text{out}}$ says how many directions the next layer really uses when it reads the growing layer. We take the singular values $s_i$ of its weight matrix, turn them into parts $p_i = s_i / \sum_j s_j$, and calculate $H = -\sum_i p_i \ln p_i$. Then $r_{\text{out}} = (e^H - 1)/(R - 1)$, where R is the smaller side of the matrix. It is 1 when all directions are used equally and 0 when only one is used.
- $150$ is one fixed number for every network, found in Experiment 022.
- $\textcolor{#2a78d6}{L}$ is the **strength of learning**: how much the network can learn from its new neurons. $\textcolor{#eb6834}{F}$ is the **strength of forgetting**: how much a difference costs.

So the difference is bigger when the layer gets many new neurons for every old one, when the loss is high, and when the outputs are big. It is smaller when a small change already moves the outputs a lot (big $D$) and when the next layer reads many directions (big $r_{\text{out}}$). In regression the unit of the answers drops out: with answers in centimetres in place of metres, $D$ and $\lVert W_{\text{last}} \rVert^2$ both get 10,000 times bigger.

## What did we measure?

| Dataset | The network | Outputs K | Activation | Cases |
| --- | --- | --- | --- | --- |
| Made-up numbers | gives the numbers of a bigger random network | 4 | tanh | [[cases_made_up]] of 420 |
| MNIST | says which digit is in a picture | 10 | ReLU | [[cases_mnist]] of 420 |
| Fashion-MNIST | says which kind of clothes is in a picture | 10 | ReLU | [[cases_fashion_mnist]] of 420 |
| CIFAR-10 | says which of 10 things is in a colour picture | 10 | ReLU | [[cases_cifar10]] of 420 |
| Text | says the next token of a story (TinyStories) | 1,024 | GELU | [[cases_text]] of 420 |

> [!CAPTION] Table 1. The datasets of Experiment 041. [[cases]] of 2,100 cases are done. The missing ones are the last seeds of three datasets, so every kind of network is already in the numbers.

The networks have 1, 2 or 4 hidden layers of 8 or 32 neurons, with up to 5 seeds. One layer of one network gets N/2, N or 2N new neurons, once after 30% of the training and once at its end. This is a **case**. In every case the layer was grown in separate copies of the network: with 20 fixed differences, and with the difference of each of the 100 formula sets. All copies then trained on with the same batches, and so did the network without new neurons.

### What do we count?

**One zero for the whole report: the same network without new neurons, trained on just as long.** Not the network before the change, and not a network with another difference.

![The loss of the same network without new neurons, with exact copies and with new neurons, while all three train on](/assets/experiments/045-what-we-count.png)

> [!CAPTION] Figure 1. An example: CIFAR-10, one hidden layer of 8 neurons that gets 8 more at the end of its training, the mean of 5 networks. All three lines are the same network, which trains on with the same batches. Lower is better.

- **Learning** is the gap at the end: how much lower the loss is than without new neurons.
- **Forgetting** is measured at the start, right after the neurons are added and before any training. It is the squared Change of the answers, as in [Experiment 022](/experiments/experiment-022-learn-more-and-forget-less#learning-and-forgetting).
- **Net gain** is learning minus forgetting. **Above 0** adding the neurons was better than not adding them. **Below 0** it was worse.

All three are in % of the loss before the neurons are added. Every dataset counts the same in a mean. To see if a lead could be chance, we draw the layers of every dataset again at random, 2,000 times; "between" gives the range of 95% of these draws.

### What came out

![Measured learning and forgetting against the difference d, one picture for every dataset](/assets/experiments/045-learning-and-forgetting-measured.png)

> [!CAPTION] Figure 2. Networks with one hidden layer of 8 neurons that gets 8 more, at the end of the training. Each dot is one difference, and the mean of 4 or 5 networks. Black line at 0: no new neurons. Blue: learning. Orange: forgetting. Red: the learning of exact copies. Every picture has its own scale, and the orange dots go on above it.

The dots have the shapes of Experiment 022: **learning** rises fast and then flattens or falls, **forgetting** stays near zero and then shoots up.

## Which pair of formulas is best?

To get a difference d we need **two** formulas: one for the strength of learning $\textcolor{#2a78d6}{L}$ and one for the strength of forgetting $\textcolor{#eb6834}{F}$. We have 10 candidates for each: L01 to L10 and F01 to F10. Every L can go with every F, so there are **10 × 10 = 100 pairs**. We call a pair a formula set. None of them needs data. [All 20 formulas](#all-20-formulas) are at the end of the report.

### How is one cell calculated?

Every cell of Figure 3 is one pair. We follow the cell **L02 with F10** in one network: CIFAR-10, one hidden layer of N = 8 neurons that gets n = 8 more.

| Step | What we do | In this network |
| --- | --- | --- |
| 1 | Take what is known before the growth | loss = [[cell_loss]], K = 10, D = [[cell_change]], ‖W_last‖² / K = [[cell_size]], r_out = [[cell_rank]] |
| 2 | Calculate both strengths with the two formulas of the cell | L = 8 · [[cell_loss]] / (150 · 16) = [[cell_L]], F = [[cell_change]] / (4 · [[cell_size]]) · [[cell_rank]] = [[cell_F]] |
| 3 | Calculate the best difference | d = (L / (4 · F))^(1/4) = [[cell_d]] |
| 4 | Add the 8 copies with this d, and measure the forgetting | the answers change by [[cell_answers]]%, so the forgetting is [[cell_forgetting]]% of the loss |
| 5 | Train on, next to the same network without new neurons | loss [[cell_with]] with them, [[cell_without]] without: learning is [[cell_learning]]% |
| 6 | Learning minus forgetting | **net gain [[cell_net]]%** |
| 7 | Mean over the 5 networks with other seeds | [[cell_group]]% |
| 8 | Mean over all kinds of growth on CIFAR-10 (layers, widths, numbers of new neurons, moments) | [[cell_dataset]]% |
| 9 | Mean over the five datasets | **[[ours_cell]]%, the number in the cell** |

> [!CAPTION] Table 2. How one cell of Figure 3 is calculated. Steps 1 to 3 are the formula and use no data. Steps 4 to 9 measure how good its difference is. The other 99 cells do the same with their own two formulas. The D here is the one of Experiment 026.

### Which cell do we choose?

![The net gain of the 100 pairs of formulas, with the mean of every row and column, and three marked cells](/assets/experiments/045-net-gain-of-the-100-sets.png)

> [!CAPTION] Figure 3. The net gain of all 100 pairs, in % of the loss before. Each row is one formula for $\textcolor{#2a78d6}{L}$, each column one for $\textcolor{#eb6834}{F}$. Bold: the mean of the row or column. Darker is better. Pink: our choice, which is also the highest value. Yellow: the pair that is best once D is calculated the new way. Purple: the formula we had before.

**Answer: L02 with F10, the pair with the highest number.**

| | Our choice: L02 with F10 | The other candidate: L01 with F08 |
| --- | --- | --- |
| Strength of learning | $L_{02} = \dfrac{n \cdot \text{loss}}{150 \cdot (N + n)}$ | $L_{01} = \dfrac{n \cdot \text{loss}}{150 \cdot N}$ |
| Strength of forgetting | $F_{10} = \dfrac{D}{4 \cdot \lVert W_{\text{last}} \rVert^2 / K} \cdot r_{\text{out}}$ | $F_{08} = \dfrac{D}{4} \cdot \sqrt{\dfrac{\text{loss}}{\ln(1 + K)}}$ |
| Net gain in Figure 3 | **[[ours_cell]]%** | [[l01f08_net]]% |
| Net gain with the new D | [[net_new]]% | **[[net_l01f08]]%** |

> [!CAPTION] Table 3. The formulas of the two pairs. L02 divides by N + n in place of N, so it gives a smaller d. F10 has no loss in it: it divides D by the mean squared size of the weights of the last layer, $\lVert W_{\text{last}} \rVert^2 / K$, and multiplies it by $r_{\text{out}}$, how many directions the weights out of the growing layer really use (from 0 to 1). All of them are calculated from the weights. The last row reads the result between the trained differences ([how](#is-the-new-formula-better)).

1. **It has the highest number of all 100 pairs,** [[ours_cell]]%. Its lead over L01 with F08 is [[lead_prev]] points and can be chance (between [[lead_prev_low]] and [[lead_prev_high]]).
2. **L02 is the steadiest formula for learning.** Its row has the highest mean, [[row_l02]]%, and L01 only [[row_l01]]%. L02 gives a smaller d, and this repairs a part of the mistake when $\textcolor{#eb6834}{F}$ sees too little forgetting: with F03, L02 has [[bad_l02]]% and L01 [[bad_l01]]%.
3. **F10 is not good with every formula for learning** ([[f10_low]] to [[f10_high]]%). The column F08 has the higher mean, [[f08_mean]]% against [[f10_mean]]%.
4. **With the new D the order turns.** Our pair gains [[net_new]]%, L01 with F08 [[net_l01f08]]%. Its lead of [[behind_l01f08]] points is not chance (between [[behind_l01f08_low]] and [[behind_l01f08_high]]), and it [holds on the older networks](#does-it-hold-on-older-networks) too.

So the choice rests on Figure 3, where D is still the old one. A training on fresh networks with both pairs side by side has to show which one is better.

## What goes wrong in deep networks?

Before a layer grows, the formula **calculates** how much the network will forget. In the experiment we then grew the layer and **measured** how much it really forgot. The two numbers should be the same.

When the calculated number is too low, the formula thinks that a change costs almost nothing. Then it makes the new neurons too different, and the network forgets too much. When it is too high, the formula is too careful, and the new neurons learn less than they could.

![For every dataset, the forgetting that was measured next to the one that the old and the new calculation give](/assets/experiments/045-forgetting-measured-and-calculated.png)

> [!CAPTION] Figure 4. The forgetting right after the neurons are added with d = 0.1, in % of the loss before (vertical axis), in networks with four hidden layers when the second, third or fourth of them grows. The middle case of every dataset. Orange: what the network really forgot. Purple: what the old D of Experiment 026 gives. Pink: what the new D gives. A good calculation is as high as the orange bar. Both use F10.

[[table_of_the_heights]]

> [!CAPTION] Table 4. The numbers of Figure 4. Difference: calculated minus really forgotten. Minus means that the calculation says too little, plus that it says too much.

**Answer: the old calculation is far off in deep layers. With the new one the pictures come closer, but it still says too little on every dataset.**

The old calculation of Experiment 026 takes two shortcuts. It looks only at the one layer before the growing one, as if that layer read the data. And behind the next layer it takes every neuron to change on its own, so that many changes cancel out. In a real network neurons read the same inputs and change **together**. The new D starts at the inputs and follows the middle of every neuron, and how much every two neurons move together, through every layer to the outputs ([the steps](#how-is-d-calculated)).

## Do the two functions fit the measurements?

![Measured learning and forgetting with our two functions and the best differences, for three layers of every dataset](/assets/experiments/045-learning-and-forgetting-with-the-functions.png)

> [!CAPTION] Figure 5. Networks with 32 neurons in every hidden layer, when one layer is doubled at the end of the training. Rows: the datasets. Columns: the layer that grows. Dots: measured, the mean of 3 to 5 networks. Black line at 0: no new neurons. Lines: our two functions. The blue one starts at the level of exact copies (red), and only its start $d_0$ was read from the dots. Vertical lines: the best difference with the new formula (pink) and with Experiment 026 (purple, dashed). Every picture has its own scale, and higher forgetting is cut off.

**Answer: the forgetting fits up to the best difference, and that is where we need it. The learning fits only roughly.**

- **The new formula repairs the deep layers** (right column). On CIFAR-10 Experiment 026 sees almost no forgetting in the third and fourth of four layers, so it chooses d = [[d3_026]] and [[d4_026]]. The new formula says [[d3_new]] and [[d4_new]], before the orange dots shoot up.
- **At big differences the real forgetting rises more slowly than d⁴** in the picture networks, because they use ReLU. There our function is too careful.
- **The best difference does not mean that adding neurons pays.** In [[panels_below]] of the [[panels]] pictures the blue dots at the pink line are below the black line: the network ends worse than without new neurons. In [[panels_always_below]] of them no difference helps, among them all three layers of text. These layers have 32 neurons. The small layers of Figure 2 gain on every dataset.

### On all datasets

[[table_of_the_functions]]

> [!CAPTION] Table 5. Measured, in the middle case of every dataset. Exponent: the p of forgetting ~ d^p, between d = 0.05 and 0.55. Our function uses 4. Number in place of 150: what $L_{02} = n \cdot \text{loss} \,/\, (150 \cdot (N + n))$ would need to be exact there.

**Answer: the shapes are about right, but the strength of learning is rough.** The exponent is almost 4 for tanh and GELU and about 3 for ReLU; we keep 4 for all.

- **The loss does not say how much there is to learn.** The 150 would have to be between [[constant_low]] and [[constant_high]], depending on the dataset. All ten formulas for $\textcolor{#2a78d6}{L}$ are [[learning_off_low]] to [[learning_off_high]] times off, so none of them solves this.
- **The learning does not always follow the function.** In [[groups_that_do_not_fit]] of [[groups]] kinds of growth it does not rise with d like a logarithm.

## Is the new formula better?

The difference of the new formula was not trained: we read its result between the 20 trained differences of the same case. Where we can check this, reading misses by up to 0.05 points ([[read_ours]]% read against [[ours_cell]]% trained).

![For every way to choose the difference: the net gain and the part of the learning that forgetting takes away](/assets/experiments/045-is-the-new-formula-better.png)

> [!CAPTION] Figure 6. What new neurons bring on the networks of Experiment 041, when their difference is chosen in five ways. The whole bar is the learning. The orange part is the forgetting. The blue part is what is left, the net gain. 0 is the same network without new neurons, trained just as long. The mean over the five datasets.

| Net gain against no new neurons | New formula: L02 with F10 | L01 with F08 | Experiment 026 | Always d = [[fixed]] | Experiment 022 (needs examples) |
| --- | --- | --- | --- | --- | --- |
| Made-up numbers | [[made_up_new]] | [[made_up_l01f08]] | [[made_up_026]] | [[made_up_fixed]] | [[made_up_022]] |
| MNIST | [[mnist_new]] | [[mnist_l01f08]] | [[mnist_026]] | [[mnist_fixed]] | [[mnist_022]] |
| Fashion-MNIST | [[fashion_mnist_new]] | [[fashion_mnist_l01f08]] | [[fashion_mnist_026]] | [[fashion_mnist_fixed]] | [[fashion_mnist_022]] |
| CIFAR-10 | [[cifar10_new]] | [[cifar10_l01f08]] | [[cifar10_026]] | [[cifar10_fixed]] | [[cifar10_022]] |
| Text | [[text_new]] | [[text_l01f08]] | [[text_026]] | [[text_fixed]] | [[text_022]] |
| **Mean** | **[[net_new]]** | **[[net_l01f08]]** | **[[net_026]]** | **[[net_fixed]]** | **[[net_022]]** |

> [!CAPTION] Table 6. The net gain in % of the loss before. Above 0: better than the same network without new neurons. Both pairs use the new D. [[fixed]] is the best fixed difference for these networks, chosen after seeing the results. Experiment 022 is only a comparison: it runs the whole network on examples.

**Answer: better than Experiment 026, but not clearly better than a fixed difference, and behind L01 with F08.**

- **Against Experiment 026** the new formula gains [[lead_026]] points more (between [[lead_026_low]] and [[lead_026_high]]).
- **Against one fixed difference** it gains [[lead_fixed]] points more, which can be chance (between [[lead_fixed_low]] and [[lead_fixed_high]]). On CIFAR-10 the two are equal.
- **Against L01 with F08** it gains [[behind_l01f08]] points less (between [[behind_l01f08_low]] and [[behind_l01f08_high]]).
- **Against the formula with examples** it gains [[behind_022]] points less (between [[behind_022_low]] and [[behind_022_high]]). This is the price for using no data.
- **The new D helps this pair only a little:** [[net_old_d]]% with the old D, [[net_new]]% with the new one, a lead of [[lead_old_d]] points that can be chance (between [[lead_old_d_low]] and [[lead_old_d_high]]). It helps most on CIFAR-10: [[cifar10_old_d]]% before, [[cifar10_new]]% now.
- **On text it makes the network worse than no new neurons.** Its difference is the biggest there ([[text_d]] in the middle case), and the forgetting takes more than the learning brings.
- **On Fashion-MNIST adding neurons does not pay** with any of the five ways.

### Does it hold on older networks?

The saved networks of Experiment 026 ([[older_layers]] kinds of layers) were not trained without new neurons, so we compare **two formulas with each other** there:

[[table_of_the_older_networks]]

> [!CAPTION] Table 7. How many points more net gain the new formula has than each other way, in % of the loss before. Plus: the new formula is better. Minus: the other one is better. In brackets: the range of 95% when the kinds of layers are drawn again. When it holds both plus and minus, the difference can be chance. [[older_left_out]] of the [[older_deeper]] deeper kinds (convolution, residual blocks, transformer) are left out, because F10 needs the weights of a plain next layer.

**Answer: there it is as good as Experiment 026 and the formula with examples, and much better than a fixed difference in deep networks. L01 with F08 is better than it in the deeper networks.** The best fixed difference there is [[older_best_fixed]], not [[fixed]]. So no fixed number is right everywhere.

### What does it cost to forget so little?

![Learning against the difference after 20%, 60% and 100% of the training that follows the growth](/assets/experiments/045-learning-while-the-network-trains-on.png)

> [!CAPTION] Figure 7. Learning with a fixed difference, in % of the loss before, at three moments of the training that follows the growth. 0 is the same network without new neurons at the same moment. The big dot is the best difference of each line. Pink line: the difference of the new formula in the middle case. Mean over the five datasets.

If only the loss at the end counts, a much bigger difference is better: d = [[big_fixed]] learns [[extra_learning]] points more, but right after adding the loss is [[rise_big]]% higher. The network repairs this while it trains on, so the difference with the most learning grows from [[moment_1]] over [[moment_2]] to [[big_fixed]]. Our formula weighs learning against forgetting, so it stays with the small difference. This is a choice of what we want, not a result.

## How many neurons? A first look

The second question is the best number of new neurons n. Experiment 042 tests it on CIFAR-10, but only [[numbers_done]] of [[numbers_planned]] networks are done, all with the same seed. So this shows a direction, not a result. Here the training after the growth is as long as the one before, about 16 times longer than in Experiment 041.

![Learning against the number of new neurons for networks with one hidden layer, after a tenth of the further training and at its end](/assets/experiments/045-learning-by-the-number-of-new-neurons.png)

> [!CAPTION] Figure 8. CIFAR-10, networks with one hidden layer of 4 to 32 neurons, one network each. Learning against the number of new neurons, in % of the loss before. 0 is the same network without new neurons at the same moment. Left: after a tenth of the further training. Right: at its end. The dark line goes down to [[n32_lowest]]%, and the one for 16 neurons to [[n16_lowest]]%.

**Answer: it depends on how big the layer already is, and on how long the network trains on.**

- **Small layers want many new neurons.** With 4 neurons, 16 new ones bring [[n4_best]]%.
- **Bigger layers want few or none.** With 32 neurons, 32 new ones end [[n32_doubled]]% worse than none. The likely reason is overfitting: the network learns the training pictures by heart. Without new neurons its loss also rises, by [[n32_unchanged]]%.
- **This shows only late.** After a tenth of the training, new neurons still look good in all four networks. Experiment 041 stops even earlier. In it, more new neurons learn more on four of the five datasets (with d = [[big_fixed]]).
- **Later layers bring little.** Behind the first hidden layer no number of new neurons brings more than [[later_best]]%.

So forgetting does not decide n, because it stays small. A rule for n has to know when a layer is big enough. The formula for $\textcolor{#2a78d6}{L}$ cannot say this: n · loss / (150 · (N + n)) is above zero for every layer.

## Are other ways to add neurons better?

So far we only compared copies with other copies. We searched for published methods that answer **our question**: the number of new neurons is given, how should they start?

| Way | How a new neuron starts | Needs data | Changes the answers at first |
| --- | --- | --- | --- |
| Our copies | copy of an old neuron, changed by the calculated d | no | a little |
| [Net2Net](https://arxiv.org/abs/1511.05641) (2015) | copy of an old neuron, exact or with a little noise | no | no |
| Random neurons, output 0 (the start used by [NORTH*](https://arxiv.org/abs/2202.08539), 2022) | random incoming weights, outgoing weights 0 | no | no |
| Opposite pairs (the idea of [Variance Transfer](https://arxiv.org/abs/2306.12700), 2023) | two equal random neurons with opposite outgoing weights, which cancel out | no | no |
| [GradMax](https://arxiv.org/abs/2201.05125) (2022) | incoming weights 0, outgoing weights from the gradient, so that they learn fast | yes, and a backward run | no |
| Random neurons | everything random | no | yes, a lot |

> [!CAPTION] Table 8. The ways in our first test. They are our own short versions, not the code of the authors. Variance Transfer also changes the old weights and the learning rates, and NORTH* also chooses directions that the layer does not have yet. We left both out.

[Firefly](https://arxiv.org/abs/2102.08574) (2021) and [TINY](https://arxiv.org/abs/2405.19816) (2024) need more work and come in the full experiment. For a first test we took [[ways_networks]] trained networks of Experiment 041 and doubled every layer in each of these ways. All of them then trained on with the same batches. CIFAR-10 is missing.

![Learning and forgetting for seven ways to add neurons](/assets/experiments/045-other-ways-to-add-neurons.png)

> [!CAPTION] Figure 9. Seven ways to double a layer, the mean over four datasets. Left: learning, against the same network without new neurons. Right: forgetting, right after the neurons are added. The two strong bars are the best way and ours.

[[table_of_the_ways]]

> [!CAPTION] Table 9. Learning on every dataset, forgetting, and the time to calculate the new weights of one layer (the middle case, layers of 8 and 32 neurons). Learning and forgetting are in % of the loss before.

**Answer: yes. Random neurons with output 0 learn the most on all four datasets, forget nothing, and need no formula.**

- **Against our copies** they learn [[zero_lead]] points more (between [[zero_lead_low]] and [[zero_lead_high]]), and they are better in [[zero_better]]% of the kinds of growth.
- **A better d does not help.** Copies with the best of 20 differences, chosen for every layer after seeing the results, learn [[best_copies]]%. This is still less than [[zero_learning]]%.
- **They also help wide layers:** [[zero_32]]% with 32 neurons, where our copies bring [[ours_32]]%. With 8 neurons it is [[zero_8]]% against [[ours_8]]%.
- **GradMax and opposite pairs** learn about as much as our copies, and forget nothing. **Net2Net** learns less than ours, so for copies the calculated difference does help.

**Why could this be?** We did not test the reason. A copy looks at the same thing as an old neuron, so it brings little that is new. It also changes how fast the old neuron learns ([Experiment 025](/experiments/experiment-025-adding-neurons-learning-and-forgetting)). A random neuron looks at something new, and with output 0 the old network stays exactly as it is.

**How sure is it?** It is a first test: only n = N, only dense networks, one learning rate, a short training after the growth, and no CIFAR-10.

### The experiment we need

New networks with new seeds, all five datasets, N/2, N and 2N new neurons, a short and a long training after the growth, and the best learning rate for each way. It measures forgetting, learning, how soon the network is better than without new neurons, and the cost of the calculation. A way is better than ours when it gains more on at least four of the five datasets and the lead is not chance. The winner then goes into growing runs with growingnn.

## Summary

| Layer that grows | Net gain | The network ends better than without new neurons |
| --- | --- | --- |
| 8 neurons | [[payoff_8]]% | in [[pays_8]]% of the kinds of growth |
| 32 neurons | [[payoff_32]]% | in [[pays_32]]% |
| **All** | **[[net_new]]%** | **in [[pays_all]]%** |

> [!CAPTION] Table 10. What adding neurons with the formula of this report brings, in % of the loss before, against the same network without new neurons. Every dataset counts the same.

- **It is better than the formula of Experiment 026,** about as good as one fixed difference, and behind L01 with F08 once D is calculated the new way. With data, Experiment 022 is [[behind_022]] points better.
- **It pays in small layers, not in wide ones.** It cannot say that a layer should not grow; that is the question of how many neurons to add.
- **Copying may be the wrong way altogether.** In the first test, random neurons with output 0 learned about three times as much and forgot nothing, without any formula.
- **Its weak points:** the new D is written only for plain rows of dense layers, the height of the forgetting is [[off_new_1]] times off in networks with one hidden layer, and on text its difference is too big.
- **It is not proven.** It is not in growingnn, its own differences were never trained, and the pair was chosen on the same results. Next come the [comparison with other ways](#the-experiment-we-need) and growing runs on CIFAR-10 and text.

### How fast is it?

[[table_of_the_times]]

> [!CAPTION] Table 11. Time to calculate the best difference of one layer, on one processor core. Networks with four hidden layers of this width, 3,072 inputs and 10 outputs, when the third hidden layer is doubled. Middle one of several runs.

It is [[slower_low]] to [[slower_high]] times slower than running 100 examples through these dense networks. So the reason for the formula is that it needs no data, not that it saves time.

## How is D calculated?

D is the answer to a small test: how much would the outputs change if every neuron got copies that differ by d = 0.1? We do not make these copies. We calculate what they would do.

1. **What comes in.** We do not know the data, so the inputs are taken to be independent, with a middle of 0 and a spread of 1 (for text: every token is equally likely).
2. **Into a layer.** With the weights $W$ and the bias $b$, the middles become $W\mu + b$. The table $S$ that says how much every two values move together becomes $W S W^{T}$.
3. **Through an activation.** The sum of every neuron is a bell curve. So we can calculate what the activation makes of its middle, and of every two neurons that move together.
4. **In the growing layer** one copy moves the sum z up by δ and the other one down by δ. What is left is $g = \frac{1}{2}\big(f(z + \delta) + f(z - \delta)\big) - f(z)$. It is 0 where the activation f is a straight line.
5. **To the outputs.** The change g goes through steps 2 and 3 of all later layers. An activation multiplies it by its slope.
6. **D** is the mean square of the change $\Delta_k$ of the K outputs, after their mean change $\bar\Delta$ is taken away:

$$D = 100^2 \cdot \frac{1}{K} \sum_k E\big[(\Delta_k - \bar\Delta)^2\big]$$

E is the mean over the bell curves, and $100^2$ turns parts into percent. With one output nothing is taken away.

**An example.** The third of four hidden layers on CIFAR-10 has N = 32 neurons and gets n = 32 more. The loss is [[example_loss]], ‖W_last‖² / K = [[example_size]] and r_out = [[example_rank]]. The old calculation gives D = [[example_old]], the new one D = [[example_new]]:

$$d_{\text{best}} = \left(\frac{32 \cdot [[example_loss]] \cdot [[example_size]]}{150 \cdot 64 \cdot [[example_new]] \cdot [[example_rank]]}\right)^{1/4} = [[example_d]]$$

## All 20 formulas

[[table_of_learning_formulas]]

> [!CAPTION] Table 12. The ten formulas for the strength of learning $\textcolor{#2a78d6}{L}$. Times off: how many times it is too high or too low against the measured one, in the middle case. 1 is exact. Mean net gain: the mean of its row in Figure 3.

[[table_of_forgetting_formulas]]

> [!CAPTION] Table 13. The ten formulas for the strength of forgetting $\textcolor{#eb6834}{F}$. Times off: the same for $\textcolor{#eb6834}{F} \cdot d^{\,4}$, for d from 0.01 to 1. All of them use the old way to calculate D. Mean net gain: the mean of its column in Figure 3.

| Letter | What it is |
| --- | --- |
| D_all | D with the two shortcuts of Experiment 026 |
| D_next, D_post | the same change at the next layer, and at the layer itself |
| D_corr | D_all when inputs of the layer change together |
| D_spec, D_norm | an upper limit of D_all, and D_all divided by the size of the last weights |
| r_in | how many directions the weights into the layer really use, from 0 to 1 |
| v_row | how different the neurons of the layer are from each other, from 0 to 1 |
| a_f | the part of its inputs for which a neuron passes a change on |
| eps | a very small number that avoids a division by zero |

> [!CAPTION] Table 14. The other letters of the 20 formulas. All of them come from the weights, as the letters [of our formula](#the-formula).
