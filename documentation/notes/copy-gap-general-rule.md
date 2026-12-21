# The copy gap: one rule for learning and forgetting

**Replaced on 2026-12-19.** The formulas below are older steps. The reports 021 to 026 that this note names were these older steps; their pages, generators and data snapshots are not in the repository any more (the result files of Experiments 024.1 to 024.6 are still on the PC that ran them, in `experiments/output/`; their scripts are in the commit c88ebf4, and `experiments/exp024_1_difference_of_copied_neurons.py` is the short version of the ones that report 021 uses). Report 021 (`experiment-021-learn-more-and-forget-less`) has the final ones: `learning(d) = L ln(d / d0)`, `forgetting(d) = F d^4`, and from them `d_best = (L / (4 F))^(1/4) = (n loss / (600 N Change^2))^(1/4)`. Both strengths are calculated before the training: `F = Change^2`, where Change is by how many percent the answers change in one small test with d = 0.1 (Frobenius norm), and `L = n loss / (150 N)`.

Name: the copy gap with the most learning is the **LFI** (learning–forgetting intersection) since 2026-12-17; reports 021 and 022 still call it LFS.

Analysis of reports 021 and 022, written on 2026-12-17. The one report built from it is Experiment 023 (`experiment-023-rule-for-learning-and-forgetting`). Where a number here differs from the report, the report is right: it is generated from the recorded results and checks its own claims.

What the report changed against this note:

- **The learning formula has the smooth start as its main form:** `n × g × log10(1 + (D / d0)²) / 2` with `D = d × 10^(t / W)`. The short form below was wrong when fitted alone, because it is only good well above d0.
- **The letters are fitted up to half of the LFI of each layer**, not up to a copy gap of 0.1. At the LFI the formula is then typically 20% too high on made-up data and 23% on text, not 7 to 16%.
- **Half of the LFI** gives typically 87% of the highest learning with 11% of the forgetting (140 layers of the main trainings).
- **The forgetting calculated from the weights is now Experiment 024.3** (`exp024_3_forgetting_from_weights.py`): 200 networks, measured forgetting 0.99 to 1.02 times the calculated one at a small copy gap.
- **Text above n = N:** the simple factor for more copies is up to 0.08 too low there, because the shift in the same direction does not cancel. The whole calculation gives 0.72 for two copies of every neuron, and 0.71 was measured.
- Pages 021 and 022 and their generators still exist, untouched.

After the user read the report (2026-12-17) it was rearranged into four steps on one example (forgetting, learning, LFI, best copy gap), and three ideas of the user were tested on all 140 layers:

- **Learning written with forgetting:** above the start s, `learning = n × g × log10(forgetting(d) / forgetting(s)) / p`. True by taking d out of the two formulas; in the example the learning grew by 0.032 for 16 times more forgetting, measured 0.029.
- **Learning as the mirror image of forgetting,** `(d / LFI)^(1/p)`: does not hold. It was typically 12 to 21% of the highest learning away, and the power that fits best grows with the layer (at most 0.21 with 2 neurons, 0.69 to 0.89 with 96). The learning formula now uses the start `s = d0 × 10^(-t / W)` in place of D and d0.
- **The LFI as the crossing of forgetting and learning:** roughly. With both in the units of the loss (loss jump right after adding, and what the new neurons learn) they crossed typically at 1.1 times the LFI, in 8 of 10 layers between 0.7 and 2.3 times. The forgetting at the LFI is not one level: it was between 0.003% and 12% of the signal.
- **The copy gap for an accepted forgetting f:** `d = LFI × f^(1/p)`. With 20% of the forgetting a layer typically got 84 to 97% of its highest learning.
- **A formula for the LFI** (user, 2026-12-17: "forgetting(d) = learning(d)"). With k = the loss that one unit of forgetting costs after the training, the two lines meet where `k × forgetting(d) = learning(d)`, and the most learning is where they rise equally fast: `LFI = (g / (2.3 × p × k × c))^(1/p)`. n drops out, as measured. With one k it gives the LFI only on made-up data (0.96 to 1.07 times the measured one in layers of 4 to 32 neurons, k about 0.36 of the loss). On text k falls about 200 times between 4 and 64 neurons, on images too, so there the formula is no better than the typical LFI of the task. Also tried without success: the crossing with the loss jump, a fixed level of forgetting at the LFI, forgetting of single neurons without the shift, and a regression on c, g, loss, s and N (best: within 1.4 times, the plain typical LFI is within 1.7 times).
- In the report d is now called the **difference** (user, 2026-12-17), not the copy gap.
- Tried and dropped: getting g and s from only two trial copy gaps (0.02 and 0.1). It was good on text (typically 3% off at half of the LFI) and bad elsewhere (11 to 23%).

## The rule in short

A layer has **N** neurons. We add **n** neurons to it. Each new neuron is a copy of one old neuron, changed by the **copy gap d** (d = 0.1 is a change of 10% of the neuron's weights; the changes of the copies of one neuron cancel out). Then the network trains for **t** steps.

When at most every neuron gets one copy (n ≤ N), both things are simply counted per added neuron:

- `forgetting = n × c × d^p`
- `learning = n × g × log10(d × 10^(t / W) / d0)`

The letters:

- **p, the power:** 4 for a smooth activation (tanh, GELU), 3 for ReLU. It is not fitted, it follows from the calculation in section 1.
- **c, the forgetting of one neuron:** one number of the layer. It is calculated from the weights of the layer with one pass over the data, without any training (section 1).
- **W, the waiting:** during the training the copy gap grows by itself, 10 times every W steps. So `d × 10^(t / W)` is the copy gap after t steps: the **grown copy gap**.
- **d0, the start:** the grown copy gap at which the copies are different enough to learn. It was 0.25 to 0.6 on made-up data and text. Below it the learning is close to 0.
- **g, the learning of one neuron:** how much learning one added neuron brings for every 10 times bigger grown copy gap.

What follows from the two formulas:

- **The copy gap does not change what is learned, only when.** A 10 times smaller copy gap learns the same thing W steps later.
- **Learning and forgetting are linked:** 10 times less forgetting costs W / p more training steps (a quarter of W for tanh and GELU, a third for ReLU).
- **The number of added neurons is a separate choice.** Up to n = N, every added neuron brings the same learning and the same forgetting, so n changes neither the LFI nor the best copy gap.
- **The best copy gap is half of the LFI.** There the layer has about 85% of its highest learning and about 8% of the forgetting it has at the LFI, and its loss is not yet worse right after the neurons are added.

![Learning for every copy gap and training length on one curve, and forgetting against the number of added neurons](copy-gap-general-rule-checks.png)

Figure. Top row: the mean learning of Experiment 021 (layer of 4 neurons, 4 added) for every copy gap from 0.000001 to 0.1 and every one of the 10 moments of the training, against the grown copy gap. Light dots are early in the training, dark dots late. The line is the learning formula in its full form (section 2). Bottom row: the mean forgetting of Experiment 022 for every number of added neurons, compared with one copy of every neuron; the line is calculated, not fitted. Each dot is the mean of 20 to 100 networks.

An example, the text layer of 8 neurons of Experiment 022 (c = 0.0243, g = 0.0157, W = 659 steps, d0 = 0.52, p = 4), with d = 0.1 and 750 steps:

| Added neurons | Forgetting, formula | Forgetting, measured | Learning, formula | Learning, measured |
| --- | ---: | ---: | ---: | ---: |
| 8 | 0.0000194 | 0.0000191 | 0.057 | 0.057 |
| 4 | 0.0000097 | 0.0000091 | 0.028 | 0.031 |

Forgetting is a part of how much the signal of the layer varies between examples. Learning is the loss with exact copies minus the loss with this copy gap, after the same training. The learning uses the full form of the formula.

## 1. Forgetting: calculated on paper

**What happens to one neuron.** A neuron has the weights w, gets the input x and gives `φ(a)`, where `a = w·x + bias` and φ is the activation. The next layer reads it with the weights o. The neuron becomes k copies. Copy j has the weights `w + d × v_j`, the changes v_j are random, as long as w, and their sum is zero. Each copy is read with o / k.

- The input sum of copy j moves from a to `a + e_j`, with `e_j = d × v_j·x`. For a random change this is a random number of the size `d × |w| × |x| / √D`, where D is the number of inputs.
- The neuron now sends `mean of φ(a + e_j)` instead of `φ(a)`.
- The changes cancel out (`sum of e_j = 0`), so the first, straight part of φ drops out. What is left is the curvature: `½ × φ''(a) × mean of e_j²`. This is **d²**.
- Forgetting is the squared change of the signal, so it is **d⁴**.
- ReLU has no curvature, only a corner at 0. Only the examples whose input sum is closer to 0 than the change are affected: a part d of the examples, each by an amount d. Squared and counted, this is `d × d² =` **d³**.

**The formula for a layer.** With `τ_i² = |w_i|² × |x|² / D` for neuron i:

- smooth activation: `forgetting = d⁴ × (shift + sum over copied neurons of 2 × spread_i / (k_i − 1)) / (4 × variation)`
  - `shift = mean over examples of |sum over copied neurons of o_i × φ''(a_i) × τ_i²|²`
  - `spread_i = |o_i|² × mean over examples of (φ''(a_i) × τ_i²)²`
  - `variation` = how much the signal of the layer varies between examples
  - with few inputs D, `2 / (k_i − 1)` becomes `(1 + 2 / (k_i − 1)) × D / (D + 2) − 1`
- ReLU: `forgetting = d³ × sum over copied neurons of I(k_i) × |o_i|² × z_i / variation`
  - `z_i` = how many examples have the input sum of neuron i at 0 (their density), times the mean of τ_i³ of these examples
  - `I(2) = 0.266, I(3) = 0.195, I(4) = 0.168, I(5) = 0.155`, and 0.110 for very many copies

**The number of added neurons.** When the neurons change independently of each other, the shift is the sum of the spreads and everything collapses to

- `forgetting = C × A × d^p`
- **C** is the forgetting constant of the layer when every neuron gets one copy (C = N × c).
- **A** depends only on n / N:

| n / N | 0.25 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | very many |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A, smooth | 0.25 | 0.5 | 1 | 0.83 | 0.67 | 0.56 | 0.50 | 0.33 |
| A, ReLU | 0.25 | 0.5 | 1 | 0.87 | 0.73 | 0.63 | 0.58 | 0.41 |

Up to n = N it is n / N: forgetting is a sum over the copied neurons. Above N every neuron has more copies, and their changes average out: with k copies the factor is `(1 + 2 / (k − 1)) / 3` for a smooth activation. Between whole numbers it is a straight line. So **forgetting is highest when every neuron gets exactly one copy**.

**Checks.**

| Check | Result |
| --- | --- |
| Power, fitted for copy gaps 0.001 to 0.05, all 140 layers of 022 | 3.99 to 4.00 with tanh and GELU, 2.95 to 3.09 with ReLU |
| A against the measured forgetting, made-up data, 23 layers | at most 0.012 away |
| A against the measured forgetting, images with Adam and SGD, 46 layers | at most 0.054 away, at most 0.027 for the layer of 8 |
| A on text | up to 0.33 away in big layers; see below |
| Forgetting calculated from the weights against the measured one, 10 newly trained networks, 24 cases | 0.98 to 1.04 times on made-up data, 1.00 to 1.01 on text, 0.88 to 1.02 on images |

- **Text is the one exception to A.** With GELU the curvature has the same sign for most examples, so the neurons shift the signal in a common direction, and this common shift does not average out with more copies. The full formula with the shift was 1.00 to 1.01 times the measured forgetting for layers of 8 and 32 neurons.
- **Where the formula stops.** For ReLU it holds up to d = 0.5 (typically within 2%). For tanh the measured forgetting is typically 5% below the formula at d = 0.1, 15% at 0.2 and 28% at 0.3; for GELU 1%, 4% and 8%. So for tanh and GELU the formula is on the safe side: the real forgetting was never bigger.
- **Other measures.** The distance of the answers of the whole network (report 021) has the same power and the same A; only C is another number. This holds for every measure that is a squared distance for small changes.
- The calculation uses nothing about what comes after the layer, so p and A should hold for any dense layer. Measured are only networks with one hidden layer.

## 2. Learning: the copy gap grows by itself

**Learning** is counted above exact copies here: the loss after training with exact copies minus the loss after the same training with the copy gap d. So the letter E of the reports is gone, and exact copies have learning 0.

Three things are measured:

- **In the end the copy gap does not matter.** After the long training of 021 (3,000 to 9,000 steps) every copy gap from 0.000001 to 0.56 ended within 6% of the same learning.
- **A smaller copy gap is the same curve, only later.** Every 10 times smaller copy gap needs the same number of extra steps, W. In the short trainings of 021 this was 39 to 40 steps on made-up data and 401 to 425 on text, at every level of learning, and the long training gave 40 and 393.
- **The reason is that the copies grow apart by themselves.** The script of 021 measured the distance between the two copies during the training: it grows by a fixed factor per step, at the rate that the waiting gives (0.059 per step from the distance and 0.058 from the waiting, on made-up data).

So learning depends only on the grown copy gap `d × 10^(t / W)`:

- full form: `learning = (G / 2) × log10(1 + (d × 10^(t / W) / d0)²)`
- simple form, when the grown copy gap is well above d0: `learning = G × log10(d × 10^(t / W) / d0) = G × (t / W − log10(d0 / d))`

Read the simple form as: **the copies wait `W × log10(d0 / d)` steps, and then the layer learns G / W per step.** G is the learning of the layer for every 10 times bigger grown copy gap (G = n × g).

**Checks.** The full form is fitted once to all copy gaps up to 0.1 and all moments of the training together (3 numbers for 600 points in 021):

| Task | Typical error, 021 | Typical error, 022 | W in 022 |
| --- | ---: | ---: | --- |
| Made-up data | 0.3% | 0.2 to 0.8% (4 to 64 neurons) | 63 to 110 steps |
| Text | 0.5% | 0.1 to 0.7% (4 to 96 neurons) | 438 to 1,917 steps |
| Images, Adam | 3.7% | 3 to 4% up to 8 neurons, 4 to 10% above | 115 to 130 steps for 3 to 8 neurons |
| Images, SGD | 3.9% | 3 to 5% for 3 to 16 neurons, 7 to 10% for the others | 63 to 140 steps for 3 to 16 neurons |

Errors are a part of the highest learning. The old formula `E + G × log10(1 + d / s)` is the same idea at one moment of the training: its s is `d0 × 10^(−t / W)`, which is why s got smaller with a longer training. With the square inside the logarithm the error on made-up data and text falls from 1.4 to 1.8% to 0.3 to 0.6%.

**The number of added neurons** (layer of 8, all four tasks):

- Up to n = N the highest learning is proportional to n: 0.25 to 0.28 for a quarter of the neurons, 0.51 to 0.54 for half, 0.74 to 0.78 for three quarters, each compared with n = N. W and d0 do not change (W was 73 to 75 steps on made-up data and 616 to 659 on text).
- Above N every extra neuron brings less: 4 times as many neurons brought 2.2 to 3.2 times the learning.

**The size of the layer** changes the numbers, not the formulas. A bigger layer has a bigger W: on text 438 steps with 4 neurons and 1,725 with 64. With the same training this is why report 022 found that a bigger layer needs a bigger copy gap.

**Limits.**

- The formula is for the first part of the training, while the learning is far from its final value (in the experiments up to about a third of it). Later every copy gap reaches the same learning.
- It holds up to about half of the LFI. At the LFI it is 7 to 16% too high, because there the forgetting takes learning away.
- On images W is not one number: the first learning comes with W of about 110 steps, but half of the final learning needed 330 steps for every 10 times smaller copy gap. The networks and neurons there start at very different speeds.
- G, W and d0 are measured, not calculated from the weights.

## 3. How learning and forgetting are linked

Both formulas contain d. Taking it out:

- `learning = G × (t / W − log10(d0) + log10(forgetting / (C × A)) / p)`

In words: **10 times more forgetting buys G / p more learning, which is the same as W / p fewer steps of waiting.** Learning grows with the logarithm of the forgetting, so the first bit of forgetting buys a lot and every further bit less.

In 021, between the copy gaps 0.05 and 0.1, the measured learning for 10 times more forgetting was 0.030 on text (the formula gives G / p = 0.029) and 0.054 on made-up data (0.059).

## 4. The LFI and the best copy gap

The LFI is the copy gap with the most learning after the given training.

- It was 0.26 to 0.38 in 021 and between 0.25 and 1.0 in 128 of the 140 layers of 022.
- It is not a fixed number of the layer: it moves with the length of the training, and after a long training there is no top at all.
- Up to n = N it does not depend on n (layer of 8: 0.45 on made-up data and 0.4 on text for 2, 4, 6 and 8 added neurons).
- No formula gives it yet. The third formula of report 022 needed the letter β, which differed 6 to 163 times between layers.

**The best copy gap** is where learning is furthest ahead of forgetting, when both are counted as a part of their value at the LFI (the widest place between the two lines of Figure 5 of report 021).

- From the two formulas it is `LFI / (2.3 × p × m)^(1/p)`, where m is how many times the copy gap can be made 10 times smaller before the learning is gone. This is 0.3 to 0.6 times the LFI.
- Measured on all 144 layers of both experiments: typically **0.50 times the LFI** (0.35 to 0.60 for 8 of 10 layers), with 86% of the highest learning and 8% of the forgetting at the LFI.
- At half of the LFI the loss right after adding the neurons is typically not higher than before (between 19% lower and 2% higher, as a part of the highest learning). At the LFI it is higher by 0.3 to 4 times the highest learning.
- Going below the LFI is cheap: half of the copy gap costs 0.3 × W steps and divides the forgetting by 16 (tanh, GELU) or 8 (ReLU).

## 5. Give me your layer

What the rule says for someone who wants to add neurons to a dense layer:

1. **How many neurons** is a free choice up to N: each one brings the same learning and the same forgetting. Above N each extra neuron brings less learning, and the forgetting falls.
2. **The copy gap:** half of the LFI. In the layers we measured this was typically 0.2 on made-up data and text, and 0.35 to 0.45 on images.
3. **What it will forget:** `C × A × d^p`, calculated from the weights before anything is trained.
4. **What it will learn:** nothing is lost by a smaller copy gap except time: W steps for every 10 times.

## What changes in the two reports

**Report 021.** Figures 3, 4 and 5, the setup and the table of the training lengths stay.

- The forgetting formula loses its fitted power. The report fitted up to the LFI, where the curve already bends, and got p = 3.9 and C = 9.4 on made-up data; for small copy gaps it is exactly d⁴ with C = 16.
- "The power seems to come from the activation, this still has to be checked" is now calculated.
- The learning formula loses E and s. The remark that s depends on the training becomes the main point: the copy gap grows 10 times every W steps.
- "At about 0.3 on every task" is true for this layer and this training, not in general.

**Report 022.** Figures 1, 2, 4 and 5 stay.

- The growth factor formula becomes A. It used the smooth numbers for ReLU too, which is why it was up to 0.12 away; ReLU has its own numbers. It also holds between whole factors.
- "A bigger layer forgets more, we do not know yet what decides this" is answered: C is calculated from the weights. On text the common shift grows with the layer.
- "A bigger layer needs a bigger copy gap" is explained by the bigger W.
- The prediction by multiplying letters (step 4) and the third formula with β (step 5) are replaced by sections 2 and 4 here.

## Not shown yet

- Only one hidden layer, dense, 2 to 96 neurons, four tasks, three activations.
- The forgetting calculated from the weights was first checked on 10 networks with a scratch script; it is now Experiment 024.3 with 200 networks.
- The learning for more than one copy of every neuron was measured only on the layer of 8.
- The formula for A says that the same number of new neurons forgets less when they are copies of fewer neurons (N new neurons as two copies of half of the neurons: 0.33 instead of 1). The experiments always spread the copies evenly, so this is a prediction.
- G, W, d0 and the LFI of a layer cannot be calculated from its weights yet. W could be measured cheaply, from how fast the copies grow apart in the first steps.
