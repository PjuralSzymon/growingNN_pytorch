# Experiment 047: where should a network grow, and by how much?

## Context

[Experiment 046](/experiments/experiment-046-ways-to-add-neurons) (how to add neurons, our way next to the published ways) closed one question: how new neurons should start. Published ways that start them with random incoming weights and outgoing weights of 0 are better than our copies with a calculated difference, so that work stops. Three questions are open, and growingnn has to answer them before every action:

1. **Which layer** should get the new neurons?
2. **How many** neurons should it get?
3. **Do we need to add neurons at all?**

Today growingnn answers them by trying: its search trains every candidate for a short time and keeps the best. This experiment asks whether the answers can be calculated instead. A formula may use the structure, the weights, the recorded loss, the history of the training and the gradients of the training that has happened. It may not use the dataset in any other way, and it may not train or try a grown network.

> [!NOTE] **This is a first look, made in one day.** All networks are small and fully connected, with three seeds, and they train for minutes on a processor. growingnn itself did not run, and the library is not changed. The report says which direction looks worth more work, not what is proven.

## What we count

**The gain** of a choice is the validation loss of the same network without new neurons minus the loss of the grown network, after both trained on with the same batches, in % of the loss before the growth. **Zero is the same network without new neurons, trained just as long.** New neurons start with random incoming weights and outgoing weights of 0.

**A score** is one number for a layer, or for a layer and a number of new neurons, calculated before anything is added. The choice with the highest score is taken.

The measurements come from 117 networks with 2 or 3 hidden layers of 4, 16 or 64 neurons, in all mixes of sizes, on three datasets with three seeds (round 1). Each trains for one generation. Then every hidden layer is tried with 2, 8 and 32 new neurons, each in its own copy that trains for one more generation: 810 choices. Round 3 did the same with 78 new networks and 1, 4, 16 and 64 new neurons: 720 choices that no formula was fitted to. Every grade in the Summary is from these new networks.

## Round 1: which layer?

![The gain of the layer that every signal names, next to always the first layer, a random layer and the best layer](/assets/experiments/047-where.png)

> [!CAPTION] Figure 1. Round 1: the gain of the layer that a score names, in % of the loss before (0 = the same network without new neurons), the mean of 2, 8 and 32 new neurons and of the three datasets. The bars stand from the highest gain at the top to the lowest. Left: after a whole generation. Right: after a tenth of a generation, which is as long as a short trial trains. Pink: the best layer, which only a training of every layer can know. "Wanted" is how strongly the gradient of the loss asks for something new between the inputs of a layer and its readers, the idea of GradMax.

**Answer: the simplest score names the layer best.** "Narrowest layer (1 / neurons)" names a layer that gains 20.2% of the loss, where the best layer gains 20.8% and a random layer 12.1%. It names the best layer in 78% of the networks.

- **The size of a layer decides most.** Among layers of the same size the first hidden layer gains about 2.7 times as much as a later one.
- **The scores from the gradients are not better than the size of the layer.**
- **There is little left to win here**: 0.6 points of gain separate the narrowest layer from the best one.

## Rounds 1 and 3: how many?

![The measured gain against the number of new neurons, for layers of 4, 16 and 64 neurons](/assets/experiments/047-how-much.png)

> [!CAPTION] Figure 2. Round 1: the mean gain against the number of new neurons, in % of the loss before (0 = no new neurons), one line for every size of layer. Left: after a whole generation. Right: after a tenth of a generation.

**Answer: the gain keeps rising with the number of new neurons, every further neuron brings less, and a wide layer gains little from any number.** One formula follows both the size of the layer and the number of new neurons. We call it **size and place**:

$$\text{gain}(N, n) = G \cdot P \cdot \left(\frac{1}{\sqrt{N}} - \frac{1}{\sqrt{N + n}}\right)$$

- $N$: the neurons the layer has. From the structure.
- $n$: the new neurons. The choice.
- $P$: the place of the layer, 2.7 for the first hidden layer and 1 for every later one. A constant, fitted in round 1.
- $G$: one number for a task: 28 for Fashion-MNIST, 91 for Made-up numbers and 78 for MNIST, in % of the loss before. Fitted in round 1 for every dataset. It is not calculated from the network.

An example with easy numbers: a first layer of 4 neurons that gets 12 new ones has $1/\sqrt{4} - 1/\sqrt{16} = 0.25$, so with G = 78 its gain is $78 \cdot 2.7 \cdot 0.25 \approx 53\%$ of the loss.

**On new networks, with nothing fitted to them, the formula explains this much of the differences between the measured gains: 90% on Fashion-MNIST, 59% on Made-up numbers and 90% on MNIST.** Inside one network the order of its choices by the formula has a rank correlation of 0.79 with the measured order.

- **It gives too little for wide layers.** The layers of 64 neurons gained 5.0% where the formula gave 1.7%.
- **G is not found.** Of five things that the training before the growth knows, the best one (the squared gradient at the layers, divided by the squared loss) gives a G within a factor of two of the real one in 58% of the 195 networks. Without G the formula orders the choices of one network, but it does not say how large a gain is.

## Rounds 2, 4 and 8: a network that grows by a rule

**Background.** One good choice is not yet a good network. In growingnn a network grows again and again, and every choice changes what the next choice should be.

**What we check.** 27 networks start small (4 neurons in each of 2 or 3 hidden layers, or 8 in each of 4) and grow four times. Every growth adds 8 neurons to one layer, and a rule names the layer. A short trial of every layer, which trains every choice for a tenth of a generation and keeps the best, is what growingnn's search does today. Round 8 added the three formulas that the search of round 7 found, and three scores in the style of papers; both are explained in the Summary.

![The validation loss at the end of networks that grow four times, for every policy that chooses the layer](/assets/experiments/047-policies.png)

> [!CAPTION] Figure 3. Rounds 2, 4 and 8: the validation loss at the end, as it is, for every rule, in every dataset; lower is better. Black line: the same network that never grows. Last picture: the mean of the datasets, in % of the loss of the network that never grows. The bars stand from the lowest mean on the left to the highest. Dark blue: the formulas found by the search. Green: scores in the style of papers. Pink: the short trial of every layer, which needs training.

| Policy | Needs | Made-up numbers | MNIST | Fashion-MNIST | Mean, in % of never growing | Layers it chose (first / later) | Weights at the end |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Found formula for question 1 | the weights | 0.487 | 0.168 | 0.407 | 51.3 | 63% / 37% | 12,321 |
| By the formula | the structure | 0.518 | 0.170 | 0.410 | 52.5 | 58% / 42% | 13,247 |
| Short trial of every layer (with training) | a training of every choice | 0.517 | 0.172 | 0.409 | 52.5 | 60% / 40% | 11,834 |
| Found formula for question 3 | the weights and the history of the training | 0.503 | 0.178 | 0.410 | 52.7 | 61% / 39% | 13,260 |
| Narrowest layer | the structure | 0.523 | 0.173 | 0.411 | 52.9 | 42% / 58% | 10,509 |
| Found formula for question 2 | the weights and the history of the training | 0.498 | 0.188 | 0.413 | 53.5 | 61% / 39% | 12,571 |
| In the style of NORTH | the gradients of the training | 0.539 | 0.203 | 0.415 | 55.9 | 65% / 35% | 16,198 |
| Always the first layer | nothing | 0.490 | 0.219 | 0.428 | 56.7 | 100% / 0% | 19,963 |
| In the style of GradMax | the gradients of the training | 0.504 | 0.251 | 0.441 | 60.3 | 50% / 50% | 10,002 |
| A random layer | nothing | 0.629 | 0.220 | 0.428 | 60.4 | 50% / 50% | 11,821 |
| In the style of TINY | the gradients of the training | 0.510 | 0.273 | 0.480 | 64.6 | 44% / 56% | 8,783 |
| Always the last hidden layer | nothing | 1.114 | 0.383 | 0.493 | 89.8 | 0% / 100% | 3,408 |
| Never grows | nothing | 1.276 | 0.431 | 0.530 | 100.0 | – | 2,950 |

> [!CAPTION] Table 1. Rounds 2, 4 and 8: the validation loss at the end for every rule, the mean in % of the loss of the network that never grows, how often the rule chose the first hidden layer, and the weights of the network at the end. The rows stand from the lowest mean at the top to the highest.

**Answer: a rule that needs only the structure ends as low as the short trial of every layer: "By the formula" is 0.1 points ahead of it.** The narrowest layer ends at 52.9% of the loss of the network that never grows, size and place at 52.5% and the short trial at 52.5%.

- **The found formulas** end at: found formula for question 1 51.3%, found formula for question 3 52.7% and found formula for question 2 53.5%. The best of them is lower than the two simple rules.
- **The scores in the style of papers** end at: in the style of north 55.9%, in the style of gradmax 60.3% and in the style of tiny 64.6%.

**Round 10: three more seeds.** The lead of a found formula rests on three seeds, so the found formulas and the rules they are compared with grew 27 more networks, with other seeds.

| Rule | Seeds 30 to 32 (round 8) | Seeds 33 to 35 (round 10) | All six seeds | Against size and place in 54 networks: lower / the same / higher |
| --- | ---: | ---: | ---: | ---: |
| Found formula for question 1 | 51.3 | 51.9 | 51.6 | 24 / 17 / 13 |
| By the formula | 52.5 | 52.5 | 52.5 | – |
| Short trial of every layer (with training) | 52.5 | 52.8 | 52.7 | 20 / 7 / 27 |
| Narrowest layer | 52.9 | 53.2 | 53.0 | 10 / 18 / 26 |
| Found formula for question 3 | 52.7 | 53.7 | 53.2 | 20 / 8 / 26 |
| Found formula for question 2 | 53.5 | 55.1 | 54.3 | 20 / 3 / 31 |

> [!CAPTION] Table 2. Rounds 8 and 10: the validation loss at the end, the mean in % of the loss of the network that never grows, for the three seeds of round 8, the three new seeds and all six. Last column: in how many networks the rule ends lower than size and place, the same (both chose the same layers) and higher. The rows stand from the lowest mean of all six seeds at the top to the highest.

## Round 5: a budget of weights, split between the layers

**Background.** A neuron of the first layer costs far more weights than a neuron of a later layer when the network reads many inputs. So "how many" has a second side: how many weights the neurons cost.

**What we check.** 27 networks grow four times, and every growth may add half of the weights that the network has. Four plans say which layers get the neurons: all to the first layer, all to the narrowest layer, every layer by the same part, and a split by the formula. The split by the formula gives one neuron at a time to the layer where size and place promises the most gain for the weights it adds, which ends in

$$N \propto \left(\frac{P}{c}\right)^{2/3}$$

- $c$: the weights that one neuron of the layer adds. From the structure.

**Answer: the split by the formula is the best of the four plans (53.4% of the loss of the network that never grows; the next plan, "All to the narrowest layer", 57.2%).** The short trial of the four plans ends at 51.1%, so the trial still finds something that no single plan has.

## Rounds 7 and 9: a search through 514,984 formulas

**Background.** The narrowest layer and size and place use almost nothing of the network. The earlier reports calculated much more: the learning L, the forgetting F and the reach D of [Experiment 045](/experiments/experiment-045-best-formula-without-data) (the best formula that needs no data), and the letters of Experiment 042. The training itself leaves a history: how far the weights of every layer have moved. This round asks whether a richer formula, built from these, is better.

**What we check.** For every layer of every network, 53 quantities that are known before the growth. A formula is one of five forms of the size part, times up to five quantities, each with a power from a short list:

$$\text{score} = \text{size}(N, n) \cdot x_1^{a} \cdot x_2^{b} \cdots$$

Every formula is graded on the 810 choices of round 1, once for every question. The best three for a question are kept, and only those are graded on the 720 choices of the new networks of round 3. The search ran twice: with all quantities, and without the gradients (154,031 formulas). The second family is the one we want: it needs no run of the network. No network was trained for this round.

The results are in the Summary, one question at a time.

**Round 9: learning minus forgetting.** A product of quantities is never below zero, so it cannot say that a growth does harm. The formulas of the earlier reports had two parts, and the best choice was where learning minus forgetting is largest. Round 9 gives the score that shape: one of the best products of round 7 as the learning part, minus a weight times one quantity with a power as the forgetting part. That makes 84,240 more formulas, without gradients, chosen and graded as before. The best one for every question:

**1. Which layer?**

$$\left(N^{-1/4} - (N + n)^{-1/4}\right) \cdot P \cdot h_{\text{in}}^{-0.25} \cdot m_{\text{out}}^{-0.25} \; - \; 1.2 \cdot 10^{-1} \cdot R^{-1}$$

**2. Which layer and how many?**

$$\left(\tfrac{1}{N} - \tfrac{1}{N + n}\right) \cdot P^{0.25} \cdot \overline{w_{\text{out}}^2}^{-0.5} \cdot m_{\text{in}} \cdot w_{\text{last}} \cdot r_{\text{in}}^{-0.5} \; - \; 1.0 \cdot 10^{-2} \cdot n^{0.5}$$

**3. Is it worth it at all?**

$$\left(N^{-1/4} - (N + n)^{-1/4}\right) \cdot c^{-0.25} \cdot P \cdot m_{\text{in}} \cdot L^{-0.5} \cdot W_{\text{all}}^{-0.25} \; - \; 8.9 \cdot 10^{-2} \cdot \text{loss}$$

| Question | Its grade | Learning minus forgetting | Best product of round 7 | Size and place |
| --- | --- | ---: | ---: | ---: |
| 1. Which layer? | gain of the layer it names | 20.4 | 20.4 | 20.2 |
| 2. Which layer and how many? | order inside a network | 0.81 | 0.80 | 0.79 |
| 3. Is it worth it at all? | order over all networks and datasets | 0.85 | 0.83 | 0.74 |

> [!CAPTION] Table 3. Round 9 on the new networks of round 3: the grade of the best formula of the kind learning minus forgetting, next to the best product of round 7 and to size and place. Each question has its own grade, explained in the Summary.

**Is the shape learning minus forgetting better? no. The shape learning minus forgetting is level with the products on all three questions.**

## Summary: the three questions

How new neurons should start is settled by published ways. What is not settled, here or in the papers we found, are the three questions below. For each one: what is known, what we have, and a check on the new networks of round 3.

![For every question: the grade of our three best formulas, of the two simple rules and of three scores in the style of papers](/assets/experiments/047-three-questions.png)

> [!CAPTION] Figure 4. The three questions, graded on the new networks of round 3 (0 on the first axis = the same network without new neurons). Dark blue: the three best formulas that the search found without gradients, chosen on the networks of round 1. Gray: the two simple rules of the rounds 1 to 5. Green: scores in the style of GradMax (the gradient that the best n new neurons would get), NORTH (how many directions the outputs of the layer use) and TINY (the part of what the loss asks of the next layer that the layer cannot give). These three are our short versions of the ideas as a score for a layer, not the full methods of the papers. Dashed line: the measured gains of the same network trained with another seed, used as a score. Black line in the first picture: the best layer. The bars stand from the best at the top to the worst.

**How good can a formula be?** No score can know the chance of one training. So we also graded what a second training knows: the measured gains of the same network, trained with another seed, used as a score. That is about the most that any formula can show on these networks, and it is the dashed line of Figure 4.

The letters of the found formulas:

- $N$: the neurons the layer has. From the structure.
- $P$: the place of the layer, 2.7 for the first hidden layer and 1 for every later one. A constant, fitted in round 1.
- $\ell$: the number of the hidden layer, 1 for the first one. From the structure.
- $w_{\text{last}}$: the mean squared weight of the output layer. Calculated from the weights.
- $\text{loss}$: the validation loss before the growth. From the recorded loss.
- $m_{\text{in}}$: how far the incoming weights of the layer moved since the start of the training, as a part of their length at the start. A layer that moved far has learned much. From the history of the training.
- $m_{\text{out}}$: the same for the weights with which the next layer reads the layer. From the history of the training.
- $N / N_{\max}$: the neurons of the layer for those of the widest hidden layer. From the structure.
- $q_\kappa$: the direction that the weights of the layer lose, 1 minus their smallest singular value for their largest (Experiment 042). Calculated from the weights.
- $r_{\text{in}}$: how many directions the weights of the layer use, for every neuron. Calculated from the weights.
- $\overline{w_{\text{out}}^2}$: the mean squared weight with which the next layer reads the layer. Calculated from the weights.
- $\text{spread}$: how unequal the lengths of the neurons of the layer are, their spread for their mean. Calculated from the weights.
- $R$: the neurons of the next layer, which read the layer. From the structure.
- $n$: the new neurons. The choice.
- $c$: the weights that one new neuron of the layer adds. From the structure.
- $W_{\text{all}}$: all weights of the network. From the structure.
- $L$: the learning of Experiment 045, $n \cdot \text{loss} / (150 \, (N + n))$. From the structure and the recorded loss.
- $h_{\text{in}}$: how far the incoming weights of the layer moved in the last half of the training, as a part of their length. From the history of the training.

### 1. Which layer should get the new neurons?

**What is known.** Several published methods score layers, and none is the agreed one. [GradMax](https://arxiv.org/abs/2201.05125) and [Firefly](https://arxiv.org/abs/2102.08574) look at the gradient that new neurons would get. [Self-Expanding Neural Networks](https://arxiv.org/abs/2307.04526) use a score from the gradient and the curvature, and their authors call the problem largely unsolved after 30 years. [TINY](https://arxiv.org/abs/2405.19816) measures a bottleneck for every layer. [NORTH](https://arxiv.org/abs/2202.08539) looks at how different the outputs of the neurons are. All of them need gradients or outputs on data. We read their abstracts and summaries, not the full papers.

**What we have.** The narrowest layer names layers that gain 20.2% of the loss, of 20.9% for the best layer. The best found formula reaches 20.4%:

$$\left(\tfrac{1}{\sqrt{N}} - \tfrac{1}{\sqrt{N + n}}\right) \cdot \ell^{-1} \cdot r_{\text{in}}^{-1} \cdot (1 + \text{spread})^{-1}$$

| Score | Formula | Needs | Gain of the layer it names | Names the best layer |
| --- | --- | --- | ---: | ---: |
| Found, second | $\left(\tfrac{1}{\sqrt{N}} - \tfrac{1}{\sqrt{N + n}}\right) \cdot P \cdot r_{\text{in}}^{-0.5} \cdot m_{\text{out}}^{-0.25}$ | history | 20.4 | 79% |
| Found, third | $\left(\tfrac{1}{\sqrt{N}} - \tfrac{1}{\sqrt{N + n}}\right) \cdot \ell^{-1} \cdot r_{\text{in}}^{-1} \cdot (1 + q_\kappa)^{-1}$ | weights | 20.4 | 78% |
| Found, first | $\left(\tfrac{1}{\sqrt{N}} - \tfrac{1}{\sqrt{N + n}}\right) \cdot \ell^{-1} \cdot r_{\text{in}}^{-1} \cdot (1 + \text{spread})^{-1}$ | weights | 20.4 | 78% |
| Narrowest layer | $1 / N$ | structure | 20.2 | 76% |
| Size and place | $P \cdot \left(\tfrac{1}{\sqrt{N}} - \tfrac{1}{\sqrt{N + n}}\right)$ | structure | 20.2 | 76% |
| In the style of NORTH | $r_{\text{act}}$ | gradients | 18.9 | 72% |
| In the style of GradMax | $\textstyle\sum_{k \le n} \sigma_k(M)^2$ | gradients | 17.9 | 57% |
| In the style of TINY | $B$ | gradients | 16.9 | 54% |

> [!CAPTION] Table 4. Question 1 on the new networks: the gain of the layer with the highest score, in % of the loss before, the mean of 1, 4, 16 and 64 new neurons and of the datasets, and how often that layer is the best one. The rows stand from the highest gain at the top to the lowest.

**Check: the simple rule is already near the limit, and one found formula is ahead by a little.** A second training of the same network reaches 20.5%. The found formulas (20.4%) and the narrowest layer (20.2%) are close to it, so on single choices no formula can show much more; with gradients allowed the search reaches 20.4% too. The scores in the style of papers are lower: GradMax 17.9, NORTH 18.9 and TINY 16.9.

In networks that grow four times (round 8, Figure 3) the first found formula ended lowest of all rules: 51.3% of the loss of the network that never grows, against 52.5% for size and place, 52.5% for the short trial of every layer and 52.9% for the narrowest layer. By itself with three seeds this lead is small and not yet safe. With three more seeds (round 10) it ends at 51.6% over all six seeds, size and place at 52.5% and the short trial at 52.7%. Of 54 networks it ends lower than size and place in 24, the same in 17 and higher in 13. The scores in the style of papers ended behind: in the style of north 55.9%, in the style of gradmax 60.3% and in the style of tiny 64.6%.

### 2. How many neurons should it get?

**What is known.** There is no formula. Self-Expanding Neural Networks add neurons while their score stays high, and TINY calculates the gain that the best new neurons should bring. [MorphNet](https://arxiv.org/abs/1711.06798) and [AutoSlim](https://arxiv.org/abs/1903.11728) search the sizes of all layers for a given cost, with training.

**What we have.** A score for every pair of a layer and a number of new neurons. Size and place orders the choices of a network with 0.79. The best found formula reaches 0.80:

$$\left(\tfrac{1}{\sqrt{N}} - \tfrac{1}{\sqrt{N + n}}\right) \cdot (1 + q_\kappa)^{-1} \cdot \overline{w_{\text{out}}^2}^{-0.5} \cdot m_{\text{in}} \cdot P^{0.25}$$

| Score | Formula | Needs | Order inside a network | Explained |
| --- | --- | --- | ---: | ---: |
| Found, second | $\left(\tfrac{1}{N} - \tfrac{1}{N + n}\right) \cdot P^{0.25} \cdot \overline{w_{\text{out}}^2}^{-0.5} \cdot m_{\text{in}} \cdot w_{\text{last}} \cdot (N / N_{\max})^{0.25}$ | history | 0.80 | 56% |
| Found, third | $\left(\tfrac{1}{N} - \tfrac{1}{N + n}\right) \cdot P^{0.25} \cdot \overline{w_{\text{out}}^2}^{-0.5} \cdot m_{\text{in}} \cdot w_{\text{last}} \cdot N^{0.25}$ | history | 0.80 | 60% |
| Found, first | $\left(\tfrac{1}{\sqrt{N}} - \tfrac{1}{\sqrt{N + n}}\right) \cdot (1 + q_\kappa)^{-1} \cdot \overline{w_{\text{out}}^2}^{-0.5} \cdot m_{\text{in}} \cdot P^{0.25}$ | history | 0.80 | 79% |
| Size and place | $P \cdot \left(\tfrac{1}{\sqrt{N}} - \tfrac{1}{\sqrt{N + n}}\right)$ | structure | 0.79 | 80% |
| Narrowest layer | $1 / N$ | structure | 0.50 | 27% |
| In the style of GradMax | $\textstyle\sum_{k \le n} \sigma_k(M)^2$ | gradients | 0.49 | −14% |
| In the style of NORTH | $r_{\text{act}}$ | gradients | 0.41 | 15% |
| In the style of TINY | $B$ | gradients | 0.17 | −2% |

> [!CAPTION] Table 5. Question 2 on the new networks. Order inside a network: the rank correlation of the scores with the measured gains over all choices (layer and number) of one network, the mean of the networks. Explained: the part of the differences between the gains, with one G for every dataset from round 1. The rows stand from the highest order at the top to the lowest.

**Check: the found formulas are level with size and place, and both are at the limit.** A second training of the same network reaches 0.80, no more than the formulas. On these networks a better formula for question 2 cannot be shown. With gradients allowed the search reaches 0.80. A score for a layer alone cannot order numbers, which is why the narrowest layer (0.50) and the scores in the style of papers (GradMax 0.49, NORTH 0.41 and TINY 0.17) are low here. What the search adds is the history of the training: how far the weights of a layer have moved, $m_{\text{in}}$, is in all three formulas.

### 3. Do we need to add neurons at all?

**What is known.** Published methods use a trigger or a schedule: grow at fixed intervals, grow when the training stops improving, or grow when a score passes a threshold (NORTH, Self-Expanding Neural Networks). [The Growing Wiki](https://growingnet.github.io/growing_wiki), an overview of these methods, notes that growing at fixed intervals is a simple baseline that often beats waiting for convergence. So this question is handled, not answered.

**What we have.** To say "do not grow", a score has to know how large a gain is, with nothing fitted to the network or the dataset. We grade that by the order of the scores over the choices of all networks and all datasets together. Size and place has 0.74, because its G is missing. The best found formula has 0.83:

$$\left(\tfrac{1}{N} - \tfrac{1}{N + n}\right) \cdot \ell^{-1} \cdot \overline{w_{\text{out}}^2}^{-0.5} \cdot m_{\text{in}}^{0.5} \cdot w_{\text{last}} \cdot \text{loss}^{-1}$$

| Score | Formula | Needs | Order over all networks | Tells what is worth it | Within a factor of two |
| --- | --- | --- | ---: | ---: | ---: |
| Found, first | $\left(\tfrac{1}{N} - \tfrac{1}{N + n}\right) \cdot \ell^{-1} \cdot \overline{w_{\text{out}}^2}^{-0.5} \cdot m_{\text{in}}^{0.5} \cdot w_{\text{last}} \cdot \text{loss}^{-1}$ | history | 0.83 | 0.89 | 62% |
| Found, second | $\left(\tfrac{1}{N} - \tfrac{1}{N + n}\right) \cdot \ell^{-0.5} \cdot \overline{w_{\text{out}}^2}^{-0.5} \cdot m_{\text{in}} \cdot w_{\text{last}} \cdot \text{loss}^{-1}$ | history | 0.82 | 0.89 | 60% |
| Found, third | $\left(\tfrac{1}{N} - \tfrac{1}{N + n}\right) \cdot P^{0.5} \cdot \overline{w_{\text{out}}^2}^{-0.5} \cdot m_{\text{in}} \cdot w_{\text{last}} \cdot \text{loss}^{-1}$ | history | 0.82 | 0.89 | 59% |
| Size and place | $P \cdot \left(\tfrac{1}{\sqrt{N}} - \tfrac{1}{\sqrt{N + n}}\right)$ | structure | 0.74 | 0.84 | 50% |
| In the style of NORTH | $r_{\text{act}}$ | gradients | 0.61 | 0.83 | 37% |
| Narrowest layer | $1 / N$ | structure | 0.46 | 0.71 | 38% |
| In the style of TINY | $B$ | gradients | 0.29 | 0.58 | 30% |
| In the style of GradMax | $\textstyle\sum_{k \le n} \sigma_k(M)^2$ | gradients | 0.25 | 0.62 | 31% |

> [!CAPTION] Table 6. Question 3 on the new networks. Order over all networks: the rank correlation of the scores with the measured gains over the choices of all networks and datasets together. Tells what is worth it: the chance that a choice that gains more than 1% of the loss (72% of the choices) has a higher score than one that gains less. Within a factor of two: with one constant for all datasets, from round 1, the part of those choices whose calculated gain is within a factor of two of the measured one. The rows stand from the highest order at the top to the lowest.

**Check: here the search found something.** The best found formula tells a choice that is worth it from one that is not with 0.89 (size and place: 0.84), and its gain is within a factor of two for 62% of the choices (50%). It replaces the missing G by three things the network already has: how far the weights of the layer moved ($m_{\text{in}}$), the size of the last weights, and the loss. A second training of the same network reaches 0.88 and is within a factor of two for 80% of the choices, so here there is room left. With gradients allowed the search reaches 0.84. The scores in the style of papers: GradMax 0.25, NORTH 0.61 and TINY 0.29.

### Where to go from here

- **Question 3 is where a formula can bring the most**, and the history of the training is the new ingredient. It is the "learning" of the earlier reports, read from what the training has done instead of calculated from the weights.
- **The first found formula for question 1 is the one to test next**, with more seeds and inside growingnn: it uses only the weights, and it ended lowest in the networks that grow.
- **The questions 1 and 2 need a harder test.** Here the simple rules already reach what a second training of the same network knows, so a richer formula cannot show more. On small fully connected networks the size of a layer decides almost everything. Convolutions, layers of very different kinds and bigger networks are where a richer formula has room.
- **The found formulas are a result of a search, not a theory.** They were chosen among 514,984 on one set of networks and held on another, but all networks are of one kind. Each needs an explanation, and a test inside growingnn, before it is used.
