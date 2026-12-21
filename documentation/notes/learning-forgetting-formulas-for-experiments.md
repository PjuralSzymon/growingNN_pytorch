# Learning, forgetting and the LFI: formulas and derivations for the next experiment

**Replaced on 2026-12-19.** The formulas below are older steps. The reports 021 to 026 that this note names were these older steps; their pages, generators and data snapshots are not in the repository any more (the result files of Experiments 024.1 to 024.6 are still on the PC that ran them, in `experiments/output/`; their scripts are in the commit c88ebf4, and `experiments/exp024_1_difference_of_copied_neurons.py` is the short version of the ones that report 021 uses). Report 021 (`experiment-021-learn-more-and-forget-less`) has the final ones: `learning(d) = L ln(d / d0)`, `forgetting(d) = F d^4`, and from them `d_best = (L / (4 F))^(1/4) = (n loss / (600 N Change^2))^(1/4)`. Both strengths are calculated before the training: `F = Change^2`, where Change is by how many percent the answers change in one small test with d = 0.1 (Frobenius norm), and `L = n loss / (150 N)`.

Written on 2026-12-17 for the agent that writes the next experiment. It collects every formula we have for adding neurons to a layer, how each one is derived, how well it fits the saved results, and what is still open. The aim of the next experiment: test these formulas and other forms of them, and find the ones that fit the results best.

Every claim has a status:

- **[report]** measured in report 023 (its page is now part of report 021; the data is in `documentation/website/data/experiments/experiment-023-rule-for-learning-and-forgetting.json`).
- **[scratch]** checked on 2026-12-17 with a scratch script, on few networks. Not in the repository, so it needs a real experiment.
- **[derived]** follows from the mathematics, not measured.
- **[idea]** not tested at all.

The older note `copy-gap-general-rule.md` has the history. Where it differs from this note, this note is newer.

## 1. The setting

One hidden layer and the layer after it:

$$y(x) = \sum_{i=1}^{N} o_i\,\varphi\big(a_i(x)\big), \qquad a_i(x) = w_i\cdot x + b_i$$

- $x$: one example, with $m$ inputs.
- $w_i$, $b_i$: weights and bias of neuron $i$. $a_i$ is its input sum.
- $\varphi$: the activation.
- $o_i$: the weights with which the next layer reads neuron $i$ (a vector, one number for every output).
- $y(x)$: the signal that the next layer gets from this layer.
- $N$: neurons of the layer. $n$: added neurons. The simple rules are for $n \le N$.

**Adding a neuron** copies one neuron. With one copy, neuron $i$ becomes two neurons:

$$w_i + d\,v_i \quad\text{and}\quad w_i - d\,v_i, \qquad \text{each read with } \tfrac12 o_i, \qquad \text{bias } b_i \text{ for both}$$

- $d$: the **difference** (called copy gap in reports 021 and 022).
- $v_i$: the change, a random direction with $|v_i| = |w_i|$. So $d = 0.1$ changes the weights by 10% of their size.
- In the experiments this is `changes_that_cancel_out` and `grown_networks` in `experiments/exp024_2_layer_size_and_growth.py`. When one neuron becomes $k$ neurons ($k = 2$ is one added copy, as `copies` in the code), each is read with $o_i / k$, and the changes are equally far from each other, each as long as $w_i$, with the sum zero.
- growingnn itself (`tell_copies_apart` in `growingnn/actions/utils/layer_output_resize.py`) takes the weights of the next neuron as the direction, not a random one, and does not scale it to $|w_i|$. The formulas below with a given $v_i$ cover this; the ones averaged over random directions do not.

**What is measured:**

- **Forgetting**: the squared change of the signal right after adding, before any training, as a part of how much the signal varies:

$$\text{forgetting}(d) = \frac{\big\langle\, |y_d(x) - y(x)|^2 \,\big\rangle}{V}, \qquad V = \big\langle\, |y(x) - \langle y\rangle|^2 \,\big\rangle$$

  $\langle\cdot\rangle$ is the mean over the validation examples. In the experiments it is also the mean over 8 or 16 random changes.

- **Learning**: the validation loss right before adding minus the validation loss after the training that follows. **What the new neurons learn** is the learning minus the learning of the same layer with exact copies ($d = 0$). All learning formulas below are for what the new neurons learn.

- **LFI**: this name is used for two things, and the experiment should report both.
  - **The top**: the difference with the most learning. This is what reports 021 to 023 measure and call LFI (LFS before).
  - **The crossing**: the difference where $\text{learning}(d) = \text{forgetting}(d)$. This is the definition the user gave on 2026-12-17.

## 2. Forgetting

### 2.1 What is left after the change [derived]

Write $e_i = d\,(v_i\cdot x)$ for how far the change moves the input sum. The two copies give

$$\tfrac12 o_i\,\varphi(a_i + e_i) + \tfrac12 o_i\,\varphi(a_i - e_i)$$

so the signal changes by

$$\Delta(x) = y_d(x) - y(x) = \sum_{i\,\in\,\text{copied}} o_i\,\delta_i(x), \qquad \delta_i = \tfrac12\varphi(a_i + e_i) + \tfrac12\varphi(a_i - e_i) - \varphi(a_i)$$

This is exact for every $d$. Two things follow:

- **As matrices nothing changes.** The two copies read $w_i + d v_i$ and $w_i - d v_i$ with half of $o_i$ each, so the product of the two weight matrices is the same before and after: $O' W' = O W$. A layer without an activation forgets exactly nothing. Any method that only compares matrices gives 0.
- **Only the bend of the activation is left.** For a smooth activation and a small $e_i$:

$$\delta_i = \tfrac12\,\varphi''(a_i)\,e_i^2 + O(e_i^4)$$

So the change of the signal grows with $d^2$ and the forgetting with $d^4$. The bend $\varphi''(a_i)$ depends on where the neuron works, so the forgetting cannot be fully separate from the inputs: with 10 times bigger inputs the same weights forget another amount.

### 2.2 The power p

$$\text{forgetting}(d) = C\,d^{\,p}, \qquad p = 4 \text{ for tanh and GELU}, \quad p = 3 \text{ for ReLU}$$

- **Smooth activation [derived, report]:** $\Delta \propto d^2$, so forgetting $\propto d^4$. Measured power for differences from 0.001 to 0.05: 3.99 to 4.00.
- **ReLU [derived, report]:** ReLU has no bend, only a corner at 0. For the two copies

$$\delta_i = \tfrac12\big(|e_i| - |a_i|\big)_+ \qquad\Rightarrow\qquad \int \delta_i^2\,da_i = \frac{|e_i|^3}{6}$$

  Only examples with $|a_i| < |e_i|$ are touched: a part $\propto d$ of them, each by an amount $\propto d$. Squared and added up this is $d^3$. Measured power: 2.95 to 3.09.
- Other activations are not measured. A smooth one should give 4, one with a corner 3.

### 2.3 With examples: the exact small-d formula [report]

This is Experiment 024.3 (`calculated_forgetting` in `experiments/exp024_3_forgetting_from_weights.py`). For a random direction of length $|w_i|$ and a given example, $v_i\cdot x$ has the mean square $|w_i|^2|x|^2/m$ and the mean fourth power $3\,|w_i|^4|x|^4 / (m(m+2))$. Define

$$\tau_i^2(x) = \frac{|w_i|^2\,|x|^2}{m}, \qquad \beta_i(x) = \tfrac12\,\varphi''\big(a_i(x)\big)\,\tau_i^2(x)$$

Then, as a mean over the random directions (one copy of every copied neuron):

$$\text{forgetting}(d) = d^4\Big(\sum_i c_i + \sum_{i\ne j} c_{ij}\Big)$$

$$c_i = \frac{3m}{m+2}\cdot\frac{|o_i|^2\,\langle\beta_i^2\rangle}{V}, \qquad c_{ij} = \frac{(o_i\cdot o_j)\,\langle\beta_i\beta_j\rangle}{V}$$

- $c_i$: the forgetting constant of neuron $i$ alone.
- $c_{ij}$: the pair term. It is not 0 when two neurons bend the signal in the same direction.
- In the code: `constant` is the whole bracket, `of_single_neurons` is $\sum c_i$. The code writes it as `shift` plus `spread`, which is the same sum.
- When one neuron becomes $k$ neurons, the factor $3m/(m+2)$ becomes $1 + S(k)$ with $S(k) = (1 + 2/(k-1))\,m/(m+2) - 1$.
- The report's letter is $c = C / N$, with $C$ the bracket when every neuron gets one copy. $n\,c\,d^p$ is right for $n < N$ only when the pair terms are small.

ReLU, with $\rho_i(0)$ the share of examples per unit of input sum at $a_i = 0$, and the mean taken over the examples at the corner:

$$c_i = \frac{\sqrt{2/\pi}}{3}\cdot\frac{|o_i|^2\,\rho_i(0)\,\langle\tau_i^3\rangle_{a_i = 0}}{V}, \qquad \frac{\sqrt{2/\pi}}{3} = 0.266$$

No pair terms at this order: two neurons are both at their corner only for a part $\propto d^2$ of the examples. When one neuron becomes $k$ neurons, 0.266 becomes `corner_number(k)`: 0.195, 0.168, 0.155 for $k$ = 3, 4, 5.

**Check [report]:** measured ÷ calculated at $d = 0.03$ was typically 0.99 to 1.02 on 200 networks.

**Where it stops [report]:** the formula is for small differences. With ReLU it held within 8% up to $d = 0.5$. With GELU the measured forgetting was 4% lower at 0.2 and 18% lower at 0.5; with tanh 24% and 64% lower. In the example layer (section 6) the measured forgetting at $d = 1$ is half of the formula.

### 2.4 Without examples: standard inputs [derived, scratch]

The user wants the forgetting from the weights alone. This works when we assume **standard inputs**: mean 0 and the same size $r$ in every direction (for $r = 1$ the covariance of the inputs is the identity). Then, with $z$ a standard normal number:

$$a_i = b_i + \sigma_i\,z, \qquad \sigma_i = r\,|w_i|$$

and the push $e_i$ has the spread $d\,\sigma_i$. For many inputs, or for a change at a right angle to $w_i$, the push and the input sum are independent, and

$$c_i = \frac34\cdot\frac{|o_i|^2\,\sigma_i^4\,B_i}{V}, \qquad B_i = \int \varphi''\big(b_i + \sigma_i z\big)^2\,\frac{e^{-z^2/2}}{\sqrt{2\pi}}\,dz$$

- The $\tfrac34$ is $\big(\tfrac12\big)^2$ from the bend times 3, the mean fourth power of a standard normal number.
- $B_i$ depends only on $b_i$, $\sigma_i$ and the activation. It is one integral over a bell curve, done on a fine grid. A coarse grid is wrong for big neurons: a Gauss–Hermite rule with 48 points overestimated $B_i$ by up to 40% for trained tanh layers.
- Pair term: $c_{ij} = \tfrac14\,(o_i\cdot o_j)\,\sigma_i^2\sigma_j^2\,B_{ij}/V$, where $B_{ij}$ is the mean of $\varphi''(a_i)\,\varphi''(a_j)$ for two input sums with the correlation $\cos(w_i, w_j)$.
- $V$ from the weights: $V = \sum_{i,j}(o_i\cdot o_j)\,\text{Cov}\big(\varphi(a_i), \varphi(a_j)\big)$ with the same two-neuron bell curve.

ReLU has a closed form, because the density of $a_i$ at 0 is $e^{-b_i^2/(2\sigma_i^2)}/(\sigma_i\sqrt{2\pi})$:

$$c_i = \frac{|o_i|^2\,\sigma_i^2\,e^{-b_i^2/(2\sigma_i^2)}}{3\pi\,V}$$

**Few inputs.** A random direction is not at a right angle to $w_i$, and for small $m$ this matters: the size of an example and the input sum depend on each other. The exact form for standard inputs replaces $B_i$ by

$$\frac{1}{m(m+2)}\int \varphi''\big(b_i + \sigma_i z\big)^2\,\big(z^4 + 2(m-1)z^2 + m^2 - 1\big)\,\frac{e^{-z^2/2}}{\sqrt{2\pi}}\,dz$$

**Inputs that are not standard.** The general form keeps two things apart: how far a change pushes the input sum, $\tau_i$, and where the neuron works, a bell curve with the mean $\mu_i$ and the spread $\sigma_i$:

$$c_i = \frac34\cdot\frac{|o_i|^2\,\tau_i^4\,B(\mu_i, \sigma_i)}{V} \quad\text{(smooth)}, \qquad c_i = \frac{\sqrt{2/\pi}}{3}\cdot\frac{|o_i|^2\,\tau_i^3}{V}\cdot\frac{e^{-\mu_i^2/(2\sigma_i^2)}}{\sigma_i\sqrt{2\pi}} \quad\text{(ReLU)}$$

- $\tau_i = |w_i|\sqrt{\langle|x|^2\rangle / m}$.
- Standard inputs: $\mu_i = b_i$, $\sigma_i = \tau_i = r|w_i|$.
- Two numbers per neuron from the data: $\mu_i$ and $\sigma_i$ are the mean and the spread of the input sum over the examples. These are the numbers a normalization layer keeps.
- Token inputs (the text task: two tokens, each picks one column of the layer), with all tokens equally likely: $\mu_i$ is $b_i$ plus the mean of the columns of each half, $\sigma_i^2$ is the sum of the variances of the columns of the two halves.
- [idea] The mean and the covariance $\Sigma$ of the inputs give the same without looking at the layer: $\mu_i = w_i\cdot\bar x + b_i$, $\sigma_i^2 = w_i^\top \Sigma\, w_i$.

**Check [scratch]:** calculated ÷ measured forgetting at $d = 0.03$ on trained networks of Experiment 024.2 (the measured one is the mean of 16 random changes):

| Task | Networks | Weights only | Without pair terms | Two numbers per neuron | With examples (2.3) |
| --- | --- | ---: | ---: | ---: | ---: |
| Made-up data, tanh, 8 inputs | 6 (4, 8, 32 neurons) | 0.99 to 1.04 with the few-inputs form; 1.03 to 1.25 without it | the same | the same as weights only | 0.99 to 1.02 |
| Text, GELU | 2 (8, 32 neurons) | 0.92, 1.08 | 0.79, 0.38 | 0.95, 1.07 | 1.00, 1.01 |
| Images, ReLU | 4 (8, 32 neurons) | 2.0 to 3.1 | the same | 0.98 to 1.14 | 0.94 to 1.03 |

- The made-up inputs are standard normal, so weights only is exact there.
- On text the pair terms carry about two thirds of the forgetting in the layer of 32 neurons.
- On images the pixels are not standard (neighbours are alike): the real spread of the input sums was 1.6 to 1.8 times $r|w_i|$, and $V$ from the weights was 0.10 to 0.19 of the real one.
- The text row used the coarse integration grid.

### 2.5 More copies and fewer neurons [report]

For $n > N$ a neuron gets more than one added copy, and their changes average out: with 2, 3 and 4 added copies ($k$ = 3, 4, 5) the forgetting is 0.67, 0.56 and 0.50 of the forgetting with one added copy (smooth), and 0.73, 0.63 and 0.58 (ReLU). The table and the derivation are in `copy-gap-general-rule.md`, section 1.

### 2.6 Tried and dropped: c from Jacobians at one reference input [derived, scratch]

A proposal was $c \approx \|J_d - J_0\|_F^2 / (n\,d^p\,\|J_0\|_F^2)$ with the Jacobians of the block at one fixed input $x_*$.

$$J_d - J_0 = \sum_i o_i\Big[\tfrac12\varphi'(a_i + e_i)(w_i + d v_i)^\top + \tfrac12\varphi'(a_i - e_i)(w_i - d v_i)^\top - \varphi'(a_i)\,w_i^\top\Big], \qquad e_i = d\,(v_i\cdot x_*)$$

- At $x_* = 0$: $e_i = 0$, so $J_d = J_0$ and $c = 0$ for every activation. Measured: $10^{-27}$.
- At one other input (layer of 8 neurons): with tanh between 0.02 and 6.4 depending on the input, measured $c$ = 0.13. With ReLU 0 at most inputs and 34 at one, measured $c$ = 0.002.
- Why: for a small $d$ and a smooth activation $J_d - J_0$ is the gradient of $\Delta(x)$ at $x_*$. One point cannot see where the neurons work. [idea] Its mean over standard inputs would be a real measure: for $\Delta = \tfrac12\kappa z^2$ the mean of $|\nabla\Delta|^2$ is $\tfrac43$ of the mean of $\Delta^2$. But that is again an average over inputs.

## 3. Learning

### 3.1 What is measured [report]

- Exact copies learn nothing new.
- After a long training every difference from 0.000001 to 0.56 ends within 6% of the same learning. The difference decides when the learning comes, not how much.
- A 10 times smaller difference learns the same, $W$ training steps later. $W$ was 40 steps on made-up data and about 400 on text for a layer of 4 neurons, and it grows with the layer (438 to 1,574 steps on text for 4 to 64 neurons).
- The reason: the copies move apart by themselves during the training, by a fixed factor per step.
- Up to $n = N$ every added neuron brings the same learning.
- Above the top the learning falls.

### 3.2 The logarithm [report]

$$\text{learning}(d) = n\,g\,\log_{10}\sqrt{1 + \Big(\frac{d}{s}\Big)^2}$$

Well above $s$ this is $n\,g\,\log_{10}(d/s)$; below $s$ it is close to 0.

- $g$: what one new neuron learns for every 10 times bigger difference. Measured.
- $s$: the difference where the learning starts in this training. Measured.
- With the training length $t$: $s = d_0\cdot 10^{-t/W}$, so above $s$

$$\text{learning}(d, t) = n\,g\,\Big(\frac{t}{W} + \log_{10}\frac{d}{d_0}\Big)$$

  The copies wait $W\log_{10}(d_0/d)$ steps and then learn $n\,g/W$ per step. $d_0$ was 0.25 to 0.37 on made-up data and 0.29 to 0.61 on text (layers of 4 to 96 neurons).
- Where the logarithm comes from: the difference grows like $d\cdot 10^{t/W}$ during the training, and after the copies are apart the layer learns at about a steady speed. Read at a fixed $t$, this is a straight line on a logarithmic axis of $d$.
- $N\,g$ was 0.09 to 0.13 for layers of 4 to 16 neurons on made-up data and text, and less in bigger layers. So there $\text{learning} \approx (n/N)\,G\,\log_{10}(d/s)$.
- Fit: fitted up to half of the top, it was typically 0.9% (made-up data) and 0.6% (text) of the highest learning away, 7% and 4% on images. At the top it is about 20% too high, and above the top it keeps rising while the measured learning falls.

**Learning written with forgetting [derived]:** both have $d$ in them. Above $s$:

$$\text{learning}(d) = \frac{n\,g}{p}\,\log_{10}\frac{\text{forgetting}(d)}{\text{forgetting}(s)}$$

For every 10 times bigger difference, forgetting is multiplied by $10^p$ and learning gets $n\,g$ added.

### 3.3 Power functions [scratch]

A power of $d$ has no $s$ and no logarithm, and gives a closed formula for the crossing:

$$\text{learning}(d) = n\,a\,d^{\,q}$$

Fitted to the measured means from 0 to the top, layers of 4 to 96 neurons that get as many more. The error is the root of the mean squared distance over the measured differences, in % of the highest learning; the value is the middle one of the layers, the range is in brackets.

| Form | Letters | Made-up data | Images, Adam | Images, SGD | Text |
| --- | ---: | ---: | ---: | ---: | ---: |
| $d^2$ | 1 | 35% (17 to 46) | 30% (19 to 55) | 27% (14 to 52) | 23% (15 to 34) |
| $d$ | 1 | 19% (5 to 31) | 19% (10 to 42) | 15% (5 to 38) | 10% (4 to 18) |
| $\sqrt d$ | 1 | 9% (8 to 15) | 10% (8 to 26) | 7% (5 to 22) | 10% (7 to 12) |
| $d^{1/p}$, the mirror of forgetting | 1 | 16% (14 to 20) | 9% (7 to 16) | 9% (2 to 13) | 20% (15 to 21) |
| $d^q$ with a free power | 2 | 8% (5 to 11) | 7% (3 to 9) | 4% (2 to 5) | 7% (4 to 7) |
| Logarithm of 3.2 | 2 | 3% (2 to 5) | 11% (2 to 13) | 6% (3 to 10) | 3% (2 to 3) |

- The free power was 0.51 (0.35 to 0.88) on made-up data, 0.33 (0.18 to 0.63) and 0.46 (0.21 to 0.83) on images, 0.72 (0.49 to 0.99) on text. It is always below 1: the learning rises fast and then flattens.
- **$\sqrt d$ is the user's choice for the simple model (2026-12-17).** It is a choice from the data, not something derived: the best power changes with the layer and the task.
- **$d^2$ does not hold.** It comes from $\log_{10}(1 + x) \approx x/\ln 10$ with $x = (d/s)^2$, which needs $d \ll s$. There the new neurons learn almost nothing. In the range we use, $x$ is 1 to 140.
- **The mirror** $d^{1/p}$ is the shape of the logarithm only when $s$ is about $e^p$ times below the top (55 for $p = 4$). Measured top ÷ $s$: 78 to 5 on made-up data and 26 to 4 on text, for layers of 4 to 96 neurons.
- The measured differences are not spread evenly (42 of them, most below 0.1), so the error counts small differences more. Another fitting range or weighting will change these numbers.
- Report 021 also tried a ceiling (fast at first, then flat). It was the best on made-up data and text (2.2% and 1.0%) and failed on images (13% and 15%).

### 3.4 Why the copies move apart [idea]

Not tested. It could give $W$, and so $s$, from the weights.

Let the two copies have the weights $w \pm \varepsilon$ and be read with $\tfrac12 o \pm \eta$. To second order the pair gives

$$o\,\varphi(a) + \tfrac12\,o\,\varphi''(a)\,(\varepsilon\cdot x)^2 + 2\,\eta\,\varphi'(a)\,(\varepsilon\cdot x)$$

With $r(x)$ the derivative of the loss by the signal, the loss changes by

$$\tfrac12\,\varepsilon^\top S\,\varepsilon + 2\,\eta^\top M\,\varepsilon, \qquad S = \big\langle (r\cdot o)\,\varphi''(a)\,x x^\top\big\rangle, \qquad M = \big\langle \varphi'(a)\,r\,x^\top\big\rangle$$

- $S$ is the splitting matrix of Liu et al. (2019).
- This is a quadratic form in $(\varepsilon, \eta)$ with the matrix $\begin{pmatrix} S & 2M^\top \\ 2M & 0\end{pmatrix}$. With $M \ne 0$ it has a negative eigenvalue, so exact copies sit on a saddle and a small difference grows by a fixed factor per step, as measured.
- For plain gradient descent the growth per step should be the learning rate times that eigenvalue, up to a factor of 2 that has to be checked, and $W = \ln 10$ divided by it. With Adam the step size is not the learning rate, so the SGD task is the place to test it.

## 4. The LFI

### 4.1 The crossing [derived]

With the logarithm, above $s$, $n$ drops out:

$$g\,\log_{10}\frac{d}{s} = c\,d^{\,p} \qquad\Rightarrow\qquad \text{LFI} = \Big[\frac{g}{c}\,\log_{10}\frac{\text{LFI}}{s}\Big]^{1/p} \approx \Big(\frac{g}{c}\Big)^{1/p}$$

- Start at 0.5 and repeat three times. The logarithm changes the result by a factor of 0.9 to 1.2 on made-up data and text.
- Exact: with $u = (d/s)^p$ the equation is $\ln u = \alpha u$, $\alpha = p\,\ln 10\,c\,s^p / g$, so $u = -W_{-1}(-\alpha)/\alpha$ with the Lambert function. The other branch is the trivial crossing next to $s$.
- With the smooth form: $d \leftarrow \big[\tfrac{g}{2c}\log_{10}(1 + (d/s)^2)\big]^{1/p}$.

With a power for learning:

$$a\,d^{\,q} = c\,d^{\,p} \qquad\Rightarrow\qquad \text{LFI} = \Big(\frac{a}{c}\Big)^{\frac{1}{p-q}}$$

For $\sqrt d$: $(a/c)^{2/7}$ with tanh and GELU, $(a/c)^{2/5}$ with ReLU.

### 4.2 The top [derived, report]

If the learning we see is what the new neurons learn minus $k$ times the forgetting, the top is where the two rise equally fast:

$$\text{logarithm:}\quad d_{\text{top}} = \Big(\frac{g}{\ln 10\;p\,k\,c}\Big)^{1/p}, \qquad \text{power:}\quad d_{\text{top}} = \Big(\frac{q\,a}{p\,k\,c}\Big)^{\frac{1}{p-q}}$$

- $k$: how much loss one unit of forgetting costs after the training. In report 023 it was about one number only on made-up data (0.29 to 0.45% of the loss for 1% of the signal); on text it fell from 2.8 to 0.012 between layers of 4 and 64 neurons.
- **The crossing is not the top.** With the same $k$ on both sides:

$$\Big(\frac{d_\times}{d_{\text{top}}}\Big)^{p} = p\,\ln\frac{d_\times}{s} \quad\text{(logarithm)}, \qquad \frac{d_\times}{d_{\text{top}}} = \Big(\frac{p}{q}\Big)^{\frac{1}{p-q}} \quad\text{(power)}$$

  For $\sqrt d$ this is 1.8 with $p = 4$ and 2.0 with $p = 3$; for the logarithm about 1.8 to 2.0 on made-up data and text. [idea] So in a model with one unit for both, the top is the crossing divided by about 1.9.

### 4.3 The units [derived, scratch]

Learning is in the units of the loss. Forgetting is a part of the signal. Setting them equal mixes the two. A factor $K$ between them moves the crossing only by $K^{-1/(p-q)}$, the fourth root for the logarithm: 16 times more moves it 2 times. This is why even the mixed crossing is not far off.

The forgetting in the units of the loss is the **loss jump** right after adding. It is deterministic too. With $\ell$ the loss as a function of the signal, $r = \partial\ell/\partial y$ and $H = \partial^2\ell/\partial y^2$:

$$J(d) = \big\langle \ell(y + \Delta) - \ell(y)\big\rangle \approx \langle r\cdot\Delta\rangle + \tfrac12\langle\Delta^\top H\,\Delta\rangle = A\,d^2 + B\,d^{\,p}$$

- The first part is $\propto d^2$, for ReLU too. As a mean over random directions, $A = \sum_i \langle (r\cdot o_i)\,\beta_i\rangle$ for a smooth activation, which is $\tfrac12|w_i|^2\,\text{tr}(S_i)/m$ for every neuron with the splitting matrix of 3.4. It can be negative: then adding the neurons makes the loss better at once.
- The second part is the forgetting weighted with the bend of the loss. For the squared error it is the forgetting times $V$ and a constant. For the cross-entropy $H = \text{diag}(\pi) - \pi\pi^\top$ with the predicted probabilities $\pi$.
- Measured [scratch]: loss jump ÷ forgetting at the top was 2.9 to 7.5 on made-up data and fell from 17 to 0.16 on text (4 to 96 neurons). At half of the top it was negative in the layers of up to 12 neurons on made-up data, in most layers on images with Adam and in all layers on images with SGD. In the example layer the loss jump grew like $d^3$ between 0.2 and 0.8, not like $d^4$.
- [idea] $A$ and $B$ from the weights, in the way of 2.4, are not worked out.

### 4.4 How the crossings compare with the measured top [scratch, report]

Predicted ÷ measured top, the middle value of the layers of 4 to 96 neurons that get as many more, with the range in brackets. $c$ is the measured forgetting at $d = 0.05$ divided by $n\,d^p$.

| Crossing of forgetting with | Made-up data | Images, Adam | Images, SGD | Text |
| --- | ---: | ---: | ---: | ---: |
| the logarithm (letters of report 023) | 1.4 (1.1 to 1.8) | 0.7 (0.6 to 2.0) | 0.7 (0.7 to 5.3) | 1.2 (0.6 to 3.8) |
| $\sqrt d$ | 1.4 (1.1 to 1.9) | 0.9 (0.6 to 2.7) | 0.8 (0.7 to 7.9) | 1.2 (0.6 to 4.2) |
| $d^{1/p}$ | 1.3 (1.0 to 1.7) | 0.8 (0.6 to 2.4) | 0.7 (0.7 to 6.7) | 1.1 (0.5 to 3.5) |
| $d^2$, coefficient fitted | 2.1 (1.4 to 3.5) | 0.9 (0.5 to 13) | 0.8 (0.6 to 219) | 1.6 (0.5 to 14) |
| $d^2$, coefficient $g/(2 s^2\ln 10)$ | 19 | 78,000 | 181 | 7 |
| Measured: learning dots and loss jump dots | 1.0 (0.7 to 1.4) | 0.7 (0.6 to 1.2) | 0.9 (0.8 to 2.8) | 1.0 (0.9 to 2.0) |

- **The line to beat [report]:** simply taking the typical top of the task was within 0.64 to 1.80, 0.67 to 1.57, 0.87 to 1.82 and 0.75 to 1.50 times the measured top for 8 of 10 layers.
- The top was between 0.25 and 1 in 128 of 140 layers.
- On text the mixed crossing falls with the layer size (3.5 times the top with 4 neurons, 0.6 times with 96) while the measured top stays between 0.3 and 0.5. The crossing in the units of the loss does not have this trend.

### 4.5 The best difference [report]

Half of the top typically gave 87% of the highest learning with 11% of the forgetting at the top. For an accepted part $f$ of the forgetting at the top: $d = \text{top}\cdot f^{1/p}$.

## 5. What the experiment could test

Measures to report for every form: the error of the fit in % of the highest learning, and predicted ÷ measured top, for all four tasks and all layer sizes, next to the line to beat of 4.4.

1. **Forgetting from the weights** (2.4) on all 200 networks of Experiment 024.3: weights only, with and without the pair terms, with the few-inputs form, two numbers per neuron, the mean and covariance of the inputs, and $V$ from the weights. The scratch check had 12 networks.
2. **The shape of learning** (3.2, 3.3): logarithm, $\sqrt d$, free power, mirror, ceiling. Fit ranges up to half of the top and up to the top, and one weighting that does not favour small differences.
3. **One formula past the top:** learning minus $k$ times forgetting, or minus the loss jump, so that the fall above the top is in the formula. Then the top and the crossing both follow from it (4.2).
4. **The LFI:** the crossing in mixed units, the crossing with the loss jump, the top of 4.2, and the crossing divided by 1.9. Which one gives the measured top best?
5. **The loss jump from the weights** (4.3): $A\,d^2 + B\,d^p$ against the measured loss right after adding.
6. **$W$ from the weights** (3.4), first on the SGD task.
7. **How the letters change with the training length:** $s = d_0\cdot 10^{-t/W}$ is measured; for $a$ of the $\sqrt d$ form nothing is known.
8. [idea] On text a large part of the forgetting is a shift of the whole signal in one direction. Its mean over the examples is a constant, so a correction of the bias of the next layer would remove it. This changes the action itself, not only the formulas.

Limits of everything above: one hidden dense layer, 2 to 96 neurons, four tasks, three activations, random directions of the change.

## 6. Example layer and data

The example of report 023: the text task (GELU, Adam, 750 steps after adding), a layer of 8 neurons that gets 8 more, 30 networks.

| Letter | Value | From |
| --- | ---: | --- |
| $p$ | 4 | GELU |
| $c$ | 0.024 ($n\,c$ = 0.193; without pair terms 0.165) | calculated, Experiment 024.3 |
| $g$ | 0.0141 ($n\,g$ = 0.113) | fit of report 023, up to half of the top |
| $s$ | 0.034 | $d_0 = 0.503$, $W = 640$ steps, $t = 750$ |
| $a$ | 0.0212 ($n\,a$ = 0.169) | $\sqrt d$ fitted from 0 to 0.4 |
| Top, measured | 0.40 | |
| Crossing, logarithm | 0.96 | 0.5 → 0.91 → 0.95 → 0.96 |
| Crossing, $\sqrt d$ | 0.96 | $(0.0212 / 0.0242)^{2/7}$ |
| Crossing of the measured dots | 0.90 | learning and forgetting |
| Crossing of the measured dots, loss jump | 0.59 | learning and loss jump |
| Top from 4.2 with $k = 1$ | 0.50 | $(g / (\ln 10\; p\, c))^{1/4}$ |

Measured means (the learning of exact copies is −0.027, the loss before adding 3.598):

| $d$ | What the new neurons learn | Forgetting | Loss jump |
| ---: | ---: | ---: | ---: |
| 0.01 | 0.0021 | 0.0000000020 | 0.0000 |
| 0.02 | 0.0072 | 0.000000031 | 0.0000 |
| 0.05 | 0.0277 | 0.0000012 | 0.0001 |
| 0.1 | 0.0569 | 0.000019 | 0.0005 |
| 0.2 | 0.0858 | 0.00029 | 0.0033 |
| 0.3 | 0.0956 | 0.0014 | 0.0115 |
| 0.4 | 0.0978 | 0.0040 | 0.0281 |
| 0.5 | 0.0963 | 0.0090 | 0.056 |
| 0.6 | 0.0926 | 0.017 | 0.097 |
| 0.8 | 0.0810 | 0.045 | 0.222 |
| 1.0 | 0.0641 | 0.093 | 0.404 |

Where the saved results are:

- `documentation/website/data/experiments/experiment-023-rule-for-learning-and-forgetting.json`
  - `main_trainings[task].layers["8x2"]`: `gaps`, `learning` (at the end of the training; subtract the first value, which is exact copies), `learning_during_training` (the first row is right after adding, so its negative is the loss jump), `forgetting`, `loss_before`, `learning_without_growth`.
  - `letters_of_the_learning_formula[task][layer]`: `G` ($= n\,g$), `W`, `d0`.
  - `calculation.tasks[task].layers`: `constant`, `of_single_neurons`, `part_of_shift`, `measured`.
  - The tasks are `synthetic`, `images`, `images_sgd`, `language`. A layer is named neurons x growth factor, so `8x2` is 8 neurons that get 8 more.
- `experiments/exp024_2_layer_size_and_growth.py`: `TASKS`, `data_of`, `trained_small_network`, `copies_of_every_neuron`, `changes_that_cancel_out`, `grown_networks`, `signal_to_next_layer`.
- `experiments/exp024_3_forgetting_from_weights.py`: `calculated_forgetting`, `measured_forgetting`, `input_sums`, `SECOND_DERIVATIVES`, `corner_number`.
- The text task needs the system Python, the project's `.venv` has no `datasets`. The token files it reads are already saved, so the scratch checks ran in `.venv`.

The scratch scripts of the [scratch] checks are in a temporary folder and may be gone: `check_weights_only.py`, `check_jacobian_c.py`, `check_power_learning.py`, `check_crossing.py` and `check_c.py` in `D:\dev\temp\claude\s\197498405578\scratchpad\`. Everything they calculate is written out above.
