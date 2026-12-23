# Experiment 022: how to add neurons that learn more and forget less

## Context

In this report we add new neurons to a layer that is already trained. The network already knows something about its data. With the new neurons it should **learn** more, but it should not **forget** what it already knows.

The easiest way to add a neuron is to copy an old one. With an exact copy the answers of the network stay the same, so nothing is forgotten. But [Experiment 021](/experiments/experiment-021-tinystories-fixed-action-lists) showed that nothing new is learned either: exact copies get the same correction in every training step, so they stay equal forever.

So the copies have to be a little different. We call the size of this change the **difference d**. With d = 0 the copies are exact, with d = 0.1 the change is 10% of the neuron, and with d = 1 it is as big as the neuron itself.

With a bigger difference the network learns more from its new neurons, but it also forgets more. Which difference is the best? To find out, we measured learning and forgetting in many layers. Both follow a simple function of d:

$$\begin{aligned}
\text{learning}(d) &= [[L]] \cdot \ln\frac{d}{d_0} \\[8pt]
\text{forgetting}(d) &= [[F]] \cdot d^{\,4}
\end{aligned}$$

The best difference is where learning minus forgetting is largest. It follows from these two functions:

$$\boxed{\;\; d_{\text{best}} = \left(\frac{[[L]]}{4 \cdot [[F]]}\right)^{1/4} = \left(\frac{n \cdot \text{loss}}{600 \cdot N \cdot \text{Change}^{\,2}}\right)^{1/4} \;\;}$$

> [!NOTE] **In words.** $[[L]]$ is the strength of learning of a layer, and $[[F]]$ is its strength of forgetting. The more the layer can learn, the bigger the best difference. The more it forgets, the smaller. Everything in the formula is known before the neurons are added: N old neurons get n new ones, the loss says how wrong the answers of the network are, and the Change says by how many percent its answers change in a small test. The 600 is the same for every network. $\ln$ is the natural logarithm, and $d_0$ is where the learning starts. The best difference does not need it. Step 1 explains every letter, Step 2 shows how to calculate $[[L]]$ and $[[F]]$, and Step 3 derives this formula.

**What came out:**

- **The formula works.** New networks that grew with it have a mean score of [[both_ours]]%, where 100% is the best of ten differences that we tried in each layer. One fixed difference for all of them reaches at most [[both_best_number]]%.
- **growingnn grows better networks with it.** On CIFAR-10 they reach [[search_now]]% instead of [[search_before]]% test accuracy[[seeds_so_far]]. Adding neurons no longer hurts the network, so growingnn does it more often and the networks get bigger. At the same size they are [[same_size_loss]] points worse.

> [!WARNING] **growingnn already does this by default, but it is not proven yet.** We tested it [on CIFAR-10 only](#does-growingnn-grow-better-networks-with-it). The same comparison on text is still missing.

## The problem

### How a neuron is copied

A neuron multiplies its inputs by its **weights**, adds everything up, and sends the sum through a fixed curve, the **activation**. Here this is tanh, GELU or ReLU. A copy has the same weights, so it gives the same number. The next layer reads each of the two with half of the old weight, and the answers of the network stay the same.

To make the two copies different, we take a random change, one number for every weight. We make it as long as the weights of the neuron and multiply it by d. (The length of a list of numbers is the root of the sum of their squares.) One copy gets this change, and the other one gets the opposite change.

![One neuron before copying, with an exact copy, and with a changed copy, with a number on every connection](/assets/experiments/022-copying-a-neuron.png)

> [!CAPTION] Figure 1. How neuron n1 is copied, with made-up numbers on every connection. Left: before. Middle: an exact copy n1' (green). Both give 0.8, and the old weight 1.5 is split into 0.75 and 0.75. Right: a copy with d = 0.5. The weights (0.6, 0.4) have the length 0.72, and the change (0.2, -0.3) has half of it, 0.36. It is added to one copy and taken away from the other. The output is 1.3 in all three networks, because here every neuron simply passes on its sum.

A real activation is bent, so on the right the output would move a little. This is the forgetting.

When a layer gets fewer new neurons than it has, only some of its neurons are copied. When it gets more, one neuron gets several copies, and their changes add up to zero.

### Learning and forgetting

The **loss** of a network is one number that says how wrong its answers are. Training makes it smaller. So we measure learning by the loss, and forgetting by the answers:

$$\begin{aligned}
\text{learning}(d) &= \text{loss}(0) - \text{loss}(d) \\[8pt]
\text{forgetting}(d) &= \text{Change}(d)^{\,2}
\end{aligned}$$

**Learning** compares two networks after the same training: one got its new neurons with the difference d, and the other one got exact copies. Exact copies bring nothing new, so they are the zero. (They are not the same as no new neurons at all, but this does not change the best difference: [see below](#are-our-choices-right).) When the loss is 2.0 with exact copies and 1.8 with the difference d, the learning is 0.2.

**Forgetting** is measured right after the neurons are added, before any training. A network that forgets gives other answers than before. So we look how much its answers have changed:

1. We write the old answers of the network into a matrix $A$, with one row for every example and one column for every output. For classes and words we write down the square roots of the probabilities, because then the squared Change is a kind of loss (see below). (Our matrices have 2,000 examples.)
2. We add the new neurons and write the new answers to the same examples into a matrix $B$.
3. We calculate by which part the matrix has changed:

$$\text{Change} = \frac{\lVert A - B \rVert}{\max\left(\lVert A \rVert,\ \lVert B \rVert\right)} \qquad \text{with} \qquad \lVert X \rVert = \sqrt{\textstyle\sum_{i,j} X_{ij}^{\,2}}$$

> [!NOTE] **In words.** $\lVert X \rVert$ is the **Frobenius norm** of a matrix X. It says how big the whole matrix is: we square all its numbers, add them up, and take the root. So the Change is 0% when all answers stay the same, and 1% when the difference between the answers is 1% as big as the answers themselves.

**Why the square?** Because the squared Change is a kind of loss, so we can subtract it from the learning. For classes and words it is half of what the loss would rise if the old answers were the right ones. For numbers it is this rise, as a part of the mean squared answer ([Proof 2](#proof-2-the-squared-change-is-a-loss)). A Change of 10% counts as ${0.1^2 = 0.01}$.

### What we measured

We trained small networks with one hidden layer. Then we added neurons to this layer and trained on. We did this [[difference_count]] times with every network, each time with another difference from 0 to 2.

| Task | What the network does | Activation | Trained with | Steps after adding | Networks for each layer |
| --- | --- | --- | --- | --- | --- |
[[task_rows]]

> [!CAPTION] Table 1. The four tasks. In each of them we measured 35 layers: they have 2 to 96 neurons and get a quarter to four times as many new ones. The pictures are Fashion-MNIST, the texts are TinyStories. A step is one small correction of all weights, and Adam and SGD are two ways to calculate it. The loss is always measured on data that the network does not train on.

This is what came out for one layer of every task. Every dot is a measurement:

![Measured learning and forgetting for many differences, in one layer of every task](/assets/experiments/022-measurements.png)

> [!CAPTION] Figure 2. A layer of 16 neurons that gets 16 more, for each task. Each dot is one difference, and the mean of [[main_networks]] networks ([[example_networks]] for text). Blue: what the network has learned at the end of the training. Orange: what it forgot when the neurons were added. Red: exact copies, the zero of both. Every picture has its own scale, and the orange dots go on above it. Learning is the fall of the loss, and forgetting is the squared Change.

In all four tasks the dots have the same two shapes:

- **Learning** rises fast and then flattens. With very different copies it falls again.
- **Forgetting** stays near zero for a long time and then shoots up.

So somewhere in between the network learns a lot and forgets very little. To find this place for every layer, we first look for two functions that go through the dots.

We measured [[layer_count]] layers like this, at five moments of the training: after 20, 40, 60, 80 and 100% of it. Our formulas come from them. Two other sets helped us to choose between formulas: **[[other_count]] other networks** with up to 8 hidden layers, among them residual, convolutional and transformer networks, which trained much longer, and **[[new_count]] layers of new sizes**, some with another activation than in Table 1. When everything was decided, we tested the result with [new networks](#networks-that-grow-with-the-formula).

## Step 1: two simple functions

We look for functions with the same shapes as the dots. These are our two functions:

$$\begin{aligned}
\text{learning}(d) &= [[L]] \cdot \ln\frac{d}{d_0} \\[8pt]
\text{forgetting}(d) &= [[F]] \cdot d^{\,4}
\end{aligned}$$

All layers have the same two functions. Only the numbers in them are different. This is what every letter means:

- $d$ is **the difference**. We choose it, and everything else belongs to the layer.
- $[[L]]$ is **the strength of learning**. It sets how high the learning curve is: a layer with a 2 times bigger $[[L]]$ learns 2 times as much at every difference.
- $[[F]]$ is **the strength of forgetting**. It sets how high the forgetting curve is: a layer with a 2 times bigger $[[F]]$ forgets 2 times as much at every difference.
- $d_0$ is **where the learning starts**. With a smaller difference the copies stay almost equal during the whole training and learn only a little, so our function is 0 there. A longer training gives them more time to become different, so $d_0$ gets smaller. We know $d_0$ only after the training, but the best difference does not need it.
- $\ln$ is the natural logarithm. It grows by the same amount each time d doubles. So from d = 0.05 to 0.1 the learning grows as much as from 0.1 to 0.2.

With the right numbers, both functions come close to the dots of Figure 2:

![The measured learning and forgetting of Figure 2 with our two functions](/assets/experiments/022-two-functions.png)

> [!CAPTION] Figure 3. The dots of Figure 2 with our two functions (black lines). Above every picture are the numbers of its two functions. The line for learning ends at the highest blue dot.

**How do we get these numbers?** For Figure 3 we read them from the dots. For $[[F]]$ one orange dot is enough, the one at d = 0.1, and it is measured before the training. $[[L]]$ and $d_0$ are the two numbers with which the function comes closest to the blue dots, up to the highest one. So we know this **measured $[[L]]$** only after the training. Step 2 shows how to calculate $[[F]]$ and $[[L]]$ **before** any training.

The functions do not hit every dot. In the two image tasks the network already learns something below $d_0$, in Figure 3 about 30% of its highest learning. And when the difference is big, the real forgetting grows more slowly than our function, most of all with ReLU (the two image tasks). But we only need the best difference that follows from the two functions, and [at the end](#how-good-is-it) we check how good it is.

### Why is learning a logarithm?

Because a small difference learns the same as a big one, only later:

![How much the loss fell during a very long training, for exact copies and three differences](/assets/experiments/022-long-training.png)

> [!CAPTION] Figure 4. How much the loss fell after 4 neurons got 4 more, in two of the tasks. Red: exact copies learn almost nothing, however long they train. Blue: three differences, the darker the bigger. Each line is the mean of [[long_networks]] networks ([[long_networks_text]] for text). The made-up data comes from a smaller random network than in Table 1. In the right picture the loss first rises a little in all networks, also with exact copies. This is not forgetting, it comes from starting the training again. The waits that the text gives are measured where a line reaches half of the highest learning.

While the network trains, the two copies move apart, and in equal times their distance grows by equal factors. So every time d is 10 times smaller, the copies have to wait about the same number of steps longer before they learn: [[waits_synthetic]] steps with made-up data and [[waits_language]] with text. (In Figure 4 every line has a 100 times smaller d than the one before, so it comes two of these waits later.) In the image tasks the waits are less equal: [[waits_images]] steps with Adam and [[waits_images_sgd]] with SGD.

While the copies wait, they bring nothing, and after that they all learn about equally fast. So as long as the loss still falls steadily, the same amount of learning is missing every time we make d 10 times smaller. This is exactly what a logarithm does.

This explains the logarithm only for small differences. In [[above_the_start]] of our [[layer_count]] layers the best difference is so big that the copies hardly have to wait. There the logarithm is simply a curve that fits the dots well ([Table 5](#are-our-choices-right)).

### Why is forgetting a power?

One copy gets a change and the other one the opposite change, so the two almost cancel out. Only a small rest is left, because the activation is bent. This rest grows like $d^2$. Forgetting is a square, so it grows like $d^4$.

So the 4 is not a fit. It follows from the shape of the activation ([Proof 1](#proof-1-forgetting-is-a-power)), and it is also what we measure: [[smooth_powers]] for tanh and GELU. Only ReLU is different, because it is bent in a single corner. There the power is 3 for small differences (measured: [[corner_powers]]). We take 4 for ReLU too. So one function is enough for all networks, and the best difference that follows from it is not worse ([see here](#are-our-choices-right)).

## Step 2: how to calculate F and L

A growing network cannot try hundreds of trainings before it adds its neurons. It does not have to: both strengths can be calculated from the network as it is now.

![All letters of the formula, with arrows from what is known to what is calculated](/assets/experiments/022-what-comes-from-what.png)

> [!CAPTION] Figure 5. What is calculated from what. Everything on the left is known or measured before the neurons are added. All arrows go to the right, so no number depends on itself.

### The strength of forgetting F

Here one small test is enough. In a copy of the network we add the new neurons with the small difference **d = 0.1**. Nothing is trained for this. We measure the Change of the answers, write it in percent, and throw the copy away. Then

$$[[F]] = \text{Change}^{\,2} \qquad \text{with the Change of the small test in \%}$$

So when the answers change by 3% in the test, $[[F]]$ is 9. Here Change means only the one from the test at d = 0.1, so $[[F]]$ is a single number for the whole layer.

**Why is it so simple?** Our function has to give the forgetting that we have just measured. At d = 0.1 it says ${[[F]] \cdot 0.1^4 = [[F]] \,/\, 10{,}000}$. The measured forgetting is the squared Change. When the Change is written in percent, we have to divide it by 100 first, and the square gives 10,000 again: ${(\text{Change} / 100)^2 = \text{Change}^{\,2} \,/\, 10{,}000}$. Both are equal when $[[F]]$ is ${\text{Change}^{\,2}}$.

When the network really grows, it uses the same random change as in this test, only longer or shorter. (In our [[layer_count]] layers F is the mean of 8 tests with 8 random changes. One is enough, as we checked [at the end](#are-our-choices-right).)

**How many examples?** In the trainings of this report the matrices had 2,000 examples. growingnn makes the test for every candidate of a search, so it takes only the first 100 validation examples (of a text, the first texts that give 100 answers). We checked this on [[small_test_networks]] trained networks with one hidden layer, each doubled with the same random change. With the first 100 examples the best difference is [[small_test_numbers]] times the one with 2,000 for made-up numbers, and [[small_test_text]] times for text. Pictures vary more: [[small_test_pictures]] times in 8 of 10 networks, and [[small_test_pictures_all]] times at the most. Random inputs instead of real examples do not work: for pictures they make the difference too small, [[random_pictures]] times the right one, because noise reaches the corners of ReLU in another way than real pictures.

**Why the answers and not the weights?** We change the weights of the layer, so we could also compare them. For this the old matrix gets a row of zeros for every new neuron, so that both matrices have the same size. But then the Change is always the same: about 71% in every layer that is doubled, because half of its rows are new. (For other numbers of new neurons it is about ${\sqrt{n / (N + n)}}$.) The strength of forgetting is not the same at all: in the doubled layers it goes from [[doubled_forgetting]]. How much a network forgets depends on what it does with the changed neurons, and this is visible only in its answers. We also [tested this](#are-our-choices-right).

### The strength of learning L

$$[[L]] = \frac{n \cdot \text{loss}}{150 \cdot N}$$

- **loss** says how wrong the answers are before the neurons are added. A network with more errors has more to learn.
- **n** is the number of new neurons, and **N** is the number of old ones. Twice as many new neurons learn about twice as much (less when there are many). And the more neurons a layer already has, the less one more brings.
- **150** is a fixed number, the same for every network and every task. We found it once, as the number that gives the best differences in trained networks ([see how](#are-our-choices-right)). It is the only number in our formulas that we had to find in experiments.

$[[L]]$ is only an estimate. In single layers the $[[L]]$ that we read from the trainings is several times bigger or smaller, for example because a part of the loss of pictures and texts can never be learned. This is good enough, because the best difference depends only on the fourth root of $[[L]]$ ([see below](#what-the-formula-says)).

### F and L of one layer

This is the whole calculation for the text layer of Figure 3, where 16 neurons get 16 more:

| What | How | Result |
| --- | --- | --- |
| loss | measured on some examples, before the neurons are added | [[example_loss]] |
| Change | add 16 neurons with d = 0.1 as a test, compare the answers | [[example_change]]% |
| $[[F]]$ | ${[[example_change]]^2}$ | **[[example_forgetting]]** |
| $[[L]]$ | ${16 \cdot [[example_loss]] \,/\, (150 \cdot 16)}$ | **[[example_learning]]** |

> [!CAPTION] Table 2. The two strengths of one layer, calculated without any training. The measured L of this layer is [[example_learning_read]] (Figure 3). In the saved trainings of the [[layer_count]] layers we had stored the rise of the loss and not the two matrices, so their Change was calculated back from it, as in Proof 2.

## Step 3: the best difference

Now we know $[[L]]$ and $[[F]]$. Only $d_0$ is still unknown, but it will drop out. The best difference follows in four small steps.

**1. What we have.** The two functions of Step 1:

$$\begin{aligned}
\text{learning}(d) &= [[L]] \cdot \ln\frac{d}{d_0} \\[8pt]
\text{forgetting}(d) &= [[F]] \cdot d^{\,4}
\end{aligned}$$

**2. What we look for.** The difference with the largest **net gain**. This is the learning minus the forgetting:

$$\text{net gain}(d) = [[L]] \cdot \ln\frac{d}{d_0} \;-\; [[F]] \cdot d^{\,4}$$

We could also look only at the learning and take the highest blue dot, because a long enough training repairs what was forgotten. But then the network would give much worse answers right after it has grown. We want it to learn **and** to keep what it knows, so we subtract the squared Change from the learning. This is our choice, and it [has a price](#where-it-is-weak): a bigger difference often learns a little more.

The net gain first rises and then falls. At its highest point it does neither: the curve is flat there.

**3. How steep are the two functions?** This is what the **derivative** of a function says: how much it rises when d grows a little. It is written with a small line. The derivatives of our two functions are

$$\begin{aligned}
\text{learning}'(d) &= \frac{[[L]]}{d} \\[8pt]
\text{forgetting}'(d) &= 4 \cdot [[F]] \cdot d^{\,3}
\end{aligned}$$

The start $d_0$ is gone. It only moves the whole learning curve up or down, and this does not change how steep the curve is.

**4. Compare them and solve for d.** The net gain is learning minus forgetting, so its derivative is the first derivative minus the second. At the highest point the net gain is flat, so its derivative is zero:

$$\text{learning}'(d) - \text{forgetting}'(d) = 0$$

So both derivatives are equal there, and we can solve for d:

$$\begin{aligned}
\text{learning}'(d) &= \text{forgetting}'(d) && \text{both are equally steep} \\[6pt]
\frac{[[L]]}{d} &= 4 \cdot [[F]] \cdot d^{\,3} && \text{both derivatives put in} \\[6pt]
[[L]] &= 4 \cdot [[F]] \cdot d^{\,4} && \text{multiplied by } d \\[6pt]
d^{\,4} &= \frac{[[L]]}{4 \cdot [[F]]} && \text{divided by } 4 \cdot [[F]] \\[6pt]
d_{\text{best}} &= \left(\frac{[[L]]}{4 \cdot [[F]]}\right)^{1/4} && \text{the root undoes the power}
\end{aligned}$$

![The two functions and their net gain, with the best difference at the same place in both](/assets/experiments/022-derivation.png)

> [!CAPTION] Figure 6. The steps 1 and 2 for the text layer of Figure 3, with its measured L. Top: the two functions. The arrow is the net gain at the best difference (dashed line). Bottom: the net gain for every d. It is highest at the dashed line.

> [!NOTE] **Why not learning(d) = forgetting(d)?** This is the place on the right in Figure 6, where the two curves meet. There the network forgets as much as it learns, so the net gain is zero. We look for the place where the learning is as high above the forgetting as possible. There the two derivatives are equal, not the two functions.

**Is it really the highest point?** Yes, and it is the only one. Above $d_0$ the learning gets flatter all the time, and the forgetting gets steeper all the time. So their derivatives can be equal at one place only. Before this place the net gain rises, and after it the net gain falls.

There is one condition: at this place the network has to learn more than it forgets. Otherwise exact copies are better. For our two functions this means that $d_{\text{best}}$ is more than ${e^{1/4} = 1.28}$ times $d_0$. With the measured $[[L]]$ this was so in all our [[layer_count]] layers. A growing network cannot check it, because $d_0$ is known only after the training.

### The formula to use

For our text layer, the $[[F]]$ and $[[L]]$ of Table 2 give

$$d_{\text{best}} = \left(\frac{[[example_learning]]}{4 \cdot [[example_forgetting]]}\right)^{1/4} = [[example_best]]$$

With the measured $[[L]]$ it would be [[example_best_read]], as in Figure 6.

We can also put in what $[[L]]$ and $[[F]]$ are. Then we see everything that the best difference depends on:

$$\begin{aligned}
d_{\text{best}}^{\;4} &= \frac{[[L]]}{4 \cdot [[F]]} && \text{the result of step 4} \\[10pt]
&= \frac{n \cdot \text{loss}}{150 \cdot N} \cdot \frac{1}{4 \cdot \text{Change}^{\,2}} && [[L]] \text{ and } [[F]] \text{ put in} \\[10pt]
&= \frac{n \cdot \text{loss}}{600 \cdot N \cdot \text{Change}^{\,2}} && 4 \cdot 150 = 600
\end{aligned}$$

$$\boxed{\;\; d_{\text{best}} = \left(\frac{n \cdot \text{loss}}{600 \cdot N \cdot \text{Change}^{\,2}}\right)^{1/4} \;\;}$$

> [!NOTE] **In words.** Above the line is how much the layer can learn, and below it is how much it forgets. The power 1/4 is the fourth root: take the square root, and then the square root again. The fourth root of 1/600 is about 0.2, so we can also write ${d_{\text{best}} = 0.2 \cdot \left(n \cdot \text{loss} \,/\, (N \cdot \text{Change}^{\,2})\right)^{1/4}}$. The Change is in percent.

For our text layer this is ${(16 \cdot [[example_loss]] \,/\, (600 \cdot 16 \cdot [[example_change]]^2))^{1/4} = [[example_best]]}$ again. And this is every letter, with the place where it comes from:

| Letter | What it is | Where it comes from | In our [[layer_count]] layers |
| --- | --- | --- | --- |
| $d$ | the difference: the size of the change of a copy, as a part of the neuron | we choose it | 0 to 2 |
| $d_{\text{best}}$ | the best difference | calculated with this formula | [[range_best]] |
| $N$ | the number of old neurons in the layer, or in all layers together when several grow at once | known | 2 to 96 |
| $n$ | the number of new neurons, counted in the same way | we choose it | [[range_added]] |
| loss | how wrong the answers are before the neurons are added | measured on some examples | [[range_loss]] |
| Change | how much the answers change in the small test with d = 0.1, in percent | measured on 100 validation examples (2,000 in our trainings), without training | [[range_change]]% |
| 600 | 4 times 150. The 4 comes from the power of the forgetting | the 150 was found once, as the number that gives the best differences in trained networks | the same in all |
| $[[F]]$ | the strength of forgetting | calculated: ${\text{Change}^{\,2}}$ | [[range_forgetting]] |
| $[[L]]$ | the strength of learning | calculated: ${n \cdot \text{loss} \,/\, (150 \cdot N)}$ | [[range_learning]] |
| $d_0$ | where the learning starts | not needed, it drops out | |

> [!CAPTION] Table 3. Every letter of the formulas.

So a growing network that adds neurons has to do only three things: measure the loss, make one small test, and calculate.

### What the formula says

- **Only the ratio of $[[L]]$ and $[[F]]$ counts:** how many times stronger the learning is than the forgetting.
- **The network may forget a fixed part of its loss.** In our function the forgetting at the best difference is always ${[[L]] / 4}$, so ${n \cdot \text{loss} \,/\, (600 \cdot N)}$. For a layer that is doubled this is 1/600 of the loss. For our text layer it is [[example_allowed]], a Change of [[example_allowed_change]]% in the answers. The real forgetting there is smaller: in the middle layer it is [[real_smooth]] times this value with tanh and GELU, and [[real_corner]] times with ReLU.
- **The length of the training is not in the formula.** A longer training mostly makes $d_0$ smaller, and $d_0$ dropped out. In our [[layer_count]] layers this is right: the mean of the measured best differences is [[best_early]] after 20% of the training and [[best_late]] at the end. In a much longer training a small difference learns nearly as much as a big one in the end (Figure 4), so the best difference gets smaller. In the [[other_count]] other networks the mean is [[best_early_other]] after 10% of the training and [[best_late_other]] at the end. Our formula does not know this, but its mean score there is [[moments_other]]% at all four moments.
- **It forgives mistakes.** When $[[L]]$ is 2 times too big, the fourth root makes d only [[double]] times too big. That is why a roughly right $[[L]]$ is good enough. With an $[[L]]$ that is 2 times too small or too big, the [[layer_count]] layers still have a score of [[half_wrong]] and [[twice_wrong]]%, instead of [[ours]]%. With one that is 10 times too small it is [[tenth]]%, and with one that is 10 times too big only [[ten_times]]%. So too big costs more than too small.

## How good is it?

What counts is the net gain, so we judge every rule by its **score**: the net gain at the difference it chooses, in % of the net gain at the best difference from the measurements. The net gain is almost flat around its highest point, so a difference that is only roughly right still has a high score. When a rule lets the network forget more than it learns, the net gain is below zero, and we count this as 0%.

### All layers

![Measured learning and forgetting in 12 layers, with the best difference from the measurements and from our formula](/assets/experiments/022-best-place-in-12-layers.png)

> [!CAPTION] Figure 7. Layers of 4, 16 and 64 neurons (rows) that get as many new ones as they have, for all four tasks (columns), at the end of the training. Learning and forgetting are in % of the highest learning of the layer. Green line: the best difference from these measurements, where the net gain (learning minus forgetting) is largest. Black line: our formula, which knows only the loss before and one small test. The numbers above each picture are the places of the two lines.

| How the difference is chosen | [[layer_count]] layers | [[other_count]] other networks | [[new_count]] layers of new sizes |
| --- | --- | --- | --- |
[[score_rows]]

> [!CAPTION] Table 4. The mean score in %, over the whole training. Careful: the 150 in our formula was chosen on these three sets and [[earlier_count]] more layers, so its scores here are a little too good. The clean test comes [below](#networks-that-grow-with-the-formula). The last two rows need many trainings. The last one is not 0, because the real forgetting is smaller than our function.

**Answer: our formula is good on all three sets.** In the [[layer_count]] layers it has a score of **[[ours]]%**, and the best fixed number, [[best_number]], has [[number_score]]%. In the [[other_count]] other networks our formula has [[ours_other]]%. There the same fixed number has only [[number_other]]%, and the one that is best there, [[best_number_other]], has [[best_number_other_score]]%. With the measured $[[L]]$ the score of the [[layer_count]] layers would be [[derived_score]]%, so calculating $[[L]]$ before the training costs nothing there. In the four tasks alone our formula has [[task_scores]]%.

The other two sets are single networks, so their measurements are noisy. Even the measured $[[L]]$ reaches only [[derived_other]] and [[derived_new]]% there.

### Networks that grow with the formula

Two things are still missing. No network was really grown with the calculated difference, we only looked up how good it would be between the measured ones. And the networks of Table 4 also helped us to choose the 150 ([see how](#are-our-choices-right)). So we fixed the formula and then made a last test with new networks: [[grown_count]] layers of small networks, and [[deeper_count]] deeper and other networks of the same kinds as before. Each of them did what a growing network would do: measure the loss, make one small test, calculate the best difference, and grow with it. For comparison the same network also grew with exact copies and with ten fixed differences. Here 100% is the best of these ten in each layer.

**Answer: yes, it also works in networks that really grow with it.** In the small networks the formula has a score of **[[grown_ours]]%**, and the best fixed number, [[grown_number]], has [[grown_best_number]]%. The formula is better in all six kinds of small networks (made-up data with tanh, GELU and ReLU, images with Adam and with SGD, and text), even when every kind gets its own best fixed number. In the worst of the [[grown_count]] layers it still reaches [[lowest_ours]]%, and the fixed number only [[lowest_fixed]]%.

In the deeper networks the formula has **[[deeper_ours]]%**. The fixed number that is best there, [[deeper_number]], has [[deeper_best_number]]%. This is too close to say which one is better. But always [[deeper_number]] is bad in the small networks ([[deeper_number_in_small]]%), and always [[grown_number]] is bad in the deeper ones ([[grown_number_in_deeper]]%). So a fixed number is only good when somebody knows before which one is right. One fixed number for both groups together reaches at most [[both_best_number]]%. The formula reaches [[both_ours]]%, and it does not need this choice.

The lowest scores of the [[deeper_count]] kinds of deeper networks are [[two_lowest]]%. There the learning jumps up and down from one difference to the next, because the new neurons bring almost nothing or the training is very noisy. So no difference is clearly good there.

One of the [[deeper_networks]] deeper networks could not be judged. It has 8 layers, and after its first training it gave the same answer for every picture. Such a network is called dead. Its Change is exactly 0, so our formula would divide by zero. Then we take the largest difference we allow, 1, because nothing can be forgotten. This was right here: with all fixed differences below 0.3 the network stayed dead (a loss of [[dead_loss]]), and with a difference of 1 it learned again (a loss of [[revived_loss]]).

## How many neurons should be added?

With the best difference for each case we can ask what every single new neuron brings:

![The net gain of every new neuron for different numbers of new neurons](/assets/experiments/022-how-many-neurons.png)

> [!CAPTION] Figure 8. The highest net gain divided by the number of new neurons, in % of what it is when the layer is doubled (dashed line). Mean of layers with 4, 8, 16 and 32 neurons, at the end of the training.

**Answer: doubling the layer is a reasonable limit.** Up to this point every new neuron brings about the same. With twice as many, each one brings [[gain_two]]% of it, depending on the task, and with four times as many only [[gain_four]]%. More neurons still bring more in total, but each one is less worth it. We did not test if two small steps are better than one big one.

## Does growingnn grow better networks with it?

**Answer: yes.** On CIFAR-10 (small color pictures of 10 kinds) the mean test accuracy went from **[[search_before]]% to [[search_now]]%**, and it is higher with every seed.

**What we did.** Every run is a whole training from the start, not from a trained network. A small new network (two convolutions and two dense layers of 8 neurons, 10 thousand parameters) trains for 10 generations of 30 epochs. After each of the first 9 generations growingnn tries the possible actions in short trainings and keeps the best one. We did this once with the old way to add neurons and once with the new one. Everything else is the same.

![Test accuracy with the old and the new way to add neurons](/assets/experiments/022-before-and-now.png)

> [!CAPTION] Figure 9. Test accuracy at the end of the training. Every dot is one whole training of 300 epochs. A thin line connects two runs that started with the same weights (the same seed), and the thick lines are the means. The mean difference is [[search_difference]] points (± its standard error). The axis does not start at 0.

[[partial]]**The whole trainings.** In the first three generations both versions are on average about the same. From the fourth generation on, the new version is ahead with every seed:

![Validation accuracy and number of parameters of every run during the whole training](/assets/experiments/022-growingnn-training.png)

> [!CAPTION] Figure 10. All runs of Figure 9 from the first to the last epoch: validation accuracy (left) and number of parameters (right). Every row is one seed. The dots under the curves show after which generations growingnn added neurons. The gray lines are the ends of the generations (30 epochs each).

**Why it is better now:**

- **Before**, growingnn rescaled the old weights to make room for new neurons. This cost the network [[lost_before]] points of accuracy at once, so growingnn avoided it: only [[chosen_before]] actions in these runs added neurons (gray dots).
- **Now** it copies old neurons and makes the copies as different as the formula says. The accuracy changes by at most [[changed_now]] points, so growingnn does it often: [[chosen_now]] actions (purple dots). The networks grow to [[size_now]] thousand parameters instead of [[size_before]] thousand.

**The gain comes from bigger networks, not from better neurons.** When both ways have to grow with the same list of actions, the networks have the same size, and the new way ends at [[same_size_now]]% instead of [[same_size_before]]% (5 seeds). We do not know why yet.

[[usual_test]]

## Where it is weak

- **A network that has nothing left to learn.** Our $[[L]]$ grows with the whole loss, also when almost nothing of it can be learned. Then the difference is too big. We tried this with two kinds of made-up data: numbers with a lot of noise, where the score is [[noise_score]]%, and classes that are mostly drawn by chance, where it is only [[chance_score]]%. The damage is small, because the formula allows a doubled layer to forget only about 1/600 of the loss. But exact copies or a small fixed difference would be better there.
- **Numbers in another unit.** When a network gives numbers, its loss depends on their unit. If all numbers were 10 times bigger, the loss would be 100 times bigger and the Change the same, so our difference would be 3.2 times bigger. In our networks the mean squared answer is [[range_size]]. Much bigger or smaller numbers should be scaled first, as it is usual for training anyway. Classes and words do not have this problem.
- **The very beginning.** In [[low_cases]] of [[all_cases]] cases the score was below [[low_score]]%, and [[low_cases_early]] of them were right after the start, at 20% of the training.
- **How much forgetting counts is our choice, and it has a price.** A bigger difference often leads to a lower loss at the end of the training. With our differences the [[layer_count]] layers reach on average [[reached]]% of their highest learning, and in the image tasks only [[reached_images]]% (Adam) and [[reached_images_sgd]]% (SGD). Even the best difference from the measurements reaches only [[reached_best]]%, because it also has to avoid the forgetting. Who cares only about the end of a long training can take a bigger difference. If forgetting counted twice, the best difference would be [[double]] times smaller.
- **A small test that is not small.** In some deep networks the answers change a lot even with d = 0.1: by more than 10% in [[big_tests]] of the [[other_count]] other networks, and by up to [[largest_test_change]]%. There $[[F]]$ is only rough, and a smaller test could be better.
- **Only a few runs of growingnn.** The networks behind the formula were trained by scripts that were written for this report. At that time growingnn took a fixed difference of 0.1 when it doubled a layer, and a fixed 0.1 has a score of [[fixed_tenth]]% on the [[layer_count]] layers. With the formula we grew networks only [on CIFAR-10](#does-growingnn-grow-better-networks-with-it), and not on text.

## What was already known

- Exact copies stay exact copies in any training with SGD ([Chen et al., 2023](https://arxiv.org/abs/2306.04251)).
- Opposite changes are the best small way to split a neuron in two ([Liu et al., 2019](https://arxiv.org/abs/1910.02366)).
- When neurons start almost alike, a smaller difference delays the learning like a logarithm. This was found in 1996 by Biehl, Riegler and Wöhler (quoted by [Worschech and Rosenow, 2024](https://arxiv.org/abs/2410.09005)).

## Summary

- **Two functions describe what a difference d does.** Learning grows like a logarithm of d, and forgetting like $d^4$.
- **Every layer has its own strengths, and we get both before the training.** Forgetting comes from one small test: ${[[F]] = \text{Change}^{\,2}}$. Learning is estimated from the loss and the number of neurons: ${[[L]] = n \cdot \text{loss} \,/\, (150 \cdot N)}$.
- **The best d is where both functions are equally steep:** ${\displaystyle d_{\text{best}} = \left(\frac{[[L]]}{4 \cdot [[F]]}\right)^{1/4} = \left(\frac{n \cdot \text{loss}}{600 \cdot N \cdot \text{Change}^{\,2}}\right)^{1/4}}$.
- **It works in small and in deeper networks.** The formula has a score of [[both_ours]]% in both groups together. One fixed number for both reaches at most [[both_best_number]]%.
- **Doubling a layer is a reasonable limit.** Up to there every new neuron brings about the same, and beyond it less.
- **Exact copies end worse than no new neurons.** This does not change the best difference. But measured against the network that got no new neurons, [[losing]] of the [[layer_count]] layers, all with [[losing_neurons]] neurons or more in the tasks with images and text, end worse than without new neurons ([see why](#are-our-choices-right)).
- **growingnn works better with it, because it grows bigger networks.** With the search it reaches [[search_now]]% on CIFAR-10 instead of [[search_before]]%[[seeds_so_far]]. At the same size the networks are [[same_size_loss]] points worse, and we do not know why yet.

## Are our choices right?

Some parts of the formula were our choice. We checked each of them.

**The logarithm.** Other shapes fit the learning too, so we derived the best difference from each of them, on the [[layer_count]] layers:

| Shape | Function | Distance from the measured learning | Score of the difference that follows from it |
| --- | --- | --- | --- |
[[shape_rows]]

> [!CAPTION] Table 5. Five shapes for the learning. Each was fitted to every layer at all five moments. The distance is in % of the highest learning of the layer. For the last column each shape took the place of the logarithm in Step 3. Both are means of all layers and moments.

All shapes with two numbers lead to almost the same best difference. We take the logarithm because for small differences we know where it comes from, and because it gives the simplest formula.

**What learning is compared with.** Learning compares a network that got new neurons with one that got exact copies ([see above](#learning-and-forgetting)). We can also compare it with the same network that got no new neurons, trained on the same batches for as many steps. Every network of the [[layer_count]] layers was also trained like this, but its loss was measured only at the end of the training.

![Learning against the network that got no new neurons, for the layers of Figure 2](/assets/experiments/022-learning-against-no-new-neurons.png)

> [!CAPTION] Figure 11. The layers of Figure 2 at the end of the training, with learning measured in two ways. Filled blue: learning against the same network that got no new neurons. Empty blue: learning against exact copies, as in Figure 2. Orange: forgetting, as in Figure 2. Red: exact copies against no new neurons. Black line: the network that got no new neurons. Every picture has its own scale, and the orange dots go on above it.

**Answer: the best difference stays the same, but exact copies are not the same as no new neurons.**

- **Exact copies end worse than no new neurons** in [[copies_worse]] of the [[layer_count]] layers, by up to [[copies_cost_most]]% of the loss before. In Figure 11 they are [[cost_synthetic]]% worse on made-up data, [[cost_images]]% with images and Adam and [[cost_language]]% in text, and [[cost_images_sgd]]% better with images and SGD.
- **This cost is the same for every difference.** Learning against no new neurons is learning against exact copies minus the cost, so all blue dots move down by the same amount. The best difference, $[[L]]$ and the formula do not change. What changes is where learning starts: in the text layer of Figure 11 the network beats no new neurons only from d = [[text_learns_from]] on, and exact copies already from d = [[text_learned_from]] on.
- **Some bigger layers do not pay.** At the best difference from the measurements, [[still_gain]] of the [[layer_count]] layers end better than with no new neurons. The other [[losing]] end up to [[losing_most]]% of the loss worse. All of them are in the tasks with images and text, and have [[losing_neurons]] neurons or more. On made-up data every layer gains.

A likely reason for the cost: a neuron with c copies is read by the next layer through c weights instead of one. Adam moves every weight by about the same step, so their sum moves c times as far. This report does not test it.

**The other choices:**

- **The matrix of the answers.** We could also take the Change of another matrix: the weights of the layer, or what the layer sends to the next one. Each of the three got the number instead of 150 that is best for it in the new small networks ([see above](#networks-that-grow-with-the-formula)). There the two other matrices are almost as good. But in the deeper networks both fall behind, the weights most of all, because the numbers that fit the small networks do not fit there. For the answers the best number in the small networks is [[constant_of_the_answers]], almost our 150, and it also fits the deeper ones.
- **The four things in the formula.** We let a fit choose the powers of n, loss, N and the Change freely, so that it comes as close as possible to the measured best differences of all [[all_count]] layers that we had measured by then. (These are the three sets of Table 4 and [[earlier_count]] layers of more networks.) It found ${n^{[[power_added]]} \cdot \text{loss}^{[[power_loss]]} \,/\, (N^{[[power_neurons]]} \cdot (\text{Change}^{\,2})^{[[power_change]]})}$. Our formula says 0.25 for all four. The fitted powers are not better: their mean score is [[free_score]]%, and that of our formula is [[ours_all_sets]]%.
- **The number 150.** We chose it on the same [[all_count]] layers, in [[set_count]] sets that count the same. The best number is [[best_constant]], and every number from [[constant_low]] to [[constant_high]] is at most one point worse, so we took the round 150. When we choose it without one of the sets, we always get [[constants_without]], and the score of the set that was left out is at most [[lost_without]] points below its own best one. The new networks were trained after this choice.
- **The power 4 for ReLU.** There the real power is 3 for a small d. With 3 for ReLU and 4 for the others, and with the best number instead of 150, the mean score of the [[set_count]] sets is [[real_power_score]]%. With our formula it is [[ours_all_sets]]%. So the second power brings nothing.
- **How forgetting is counted.** We count the squared Change. We could also count what the loss would rise if the old answers were the right ones ([Proof 2](#proof-2-the-squared-change-is-a-loss)). This is 2 times as much for classes and words, and up to 8 times for our numbers. Then the same formula needs [[constant_in_the_loss]] instead of [[best_constant]], its differences are [[smaller_in_the_loss]] times smaller, and its score is [[score_in_the_loss]]%. So the form of the formula stays, only the number changes.
- **A longer formula.** We also tried a formula with more parts: the power 3 for ReLU, two numbers instead of the 150 (one for networks that give numbers, one for classes and words), and a factor that turns the Change into the rise of the loss. It was made for counting this rise, and then its score on the [[all_count]] layers is [[longer_score]]%. The short formula has [[score_in_the_loss]]% there. So the extra parts bring nothing. The new small networks also grew with both formulas. There each one is better with the way to count for which its numbers were chosen: ours and the longer one have [[short_and_long]]% when we count the squared Change, and [[short_and_long_as_a_loss]]% when we count the rise of the loss.
- **The norm.** We also compared the two matrices of answers with four other norms, and again each of them got the number that suits it best in the new small networks. The largest singular value leads to a score of [[norm_largest_singular_value]]%, the sum of all singular values to [[norm_sum_of_singular_values]]%, the largest number to [[norm_largest_entry]]%, the sum of all numbers to [[norm_sum_of_entries]]%, and our Frobenius norm to [[norm_ours]]%. (Singular values say how much a matrix can stretch a list of numbers.) So no other norm is clearly better.
- **The small test.** Our forgetting is the mean of 8 random changes. With only one of them the scores of the two other sets are almost the same: [[one_change]]. So one test is enough. Its size is not very important either. (With another test difference, $[[F]]$ is the squared Change, as a part, divided by the fourth power of this difference.) With a test at d = 0.05 or 0.2 the score of the [[layer_count]] layers is [[score_other_tests]]%. The best difference then moves by at most [[test_moves_smooth]]% with tanh and GELU and [[test_moves_corner]]% with ReLU. But a much smaller test is bad for ReLU, because there the real forgetting does not grow like $d^4$: with d = 0.01 the score is only [[score_small_test]]%.
- **The few measured differences.** The [[other_count]] other networks were measured only at 0.01, 0.03, 0.1, 0.32 and 1. Between them we draw the learning as a straight line over ln d, and the forgetting as a power. With only so few differences the score of the [[layer_count]] layers would be [[few_score]]% instead of [[ours_exact]]%. So the scores of the other networks can be off by a few points.

## Proofs

### Proof 1: forgetting is a power

Let z be the sum that a neuron gets for one example, $\varphi$ the activation, and $u$ how far the whole change moves this sum at d = 1. The two copies get $z + d\,u$ and $z - d\,u$, and the next layer reads each with half of the old weight. What is left over is

$$\delta = \tfrac{1}{2}\varphi(z + d\,u) + \tfrac{1}{2}\varphi(z - d\,u) - \varphi(z)$$

**tanh and GELU.** In Taylor's formula all odd powers of d cancel out, so

$$\delta = \tfrac{1}{2}\,\varphi''(z)\,u^2\,d^2 + O(d^4)$$

The move of the answers is a sum of such rests, each times a fixed weight, so it grows like $d^2$. Its square grows like $d^4$.

**ReLU.** The bend is only in the corner at z = 0. There is a rest only when the two copies are on different sides of it:

$$\delta = \tfrac{1}{2}\max(d\,|u| - |z|,\ 0)$$

Let $\rho$ say how often z is close to 0 (its density there), and let $\langle \cdot \rangle$ be the mean over all examples. For a small d it is

$$\langle \delta^2 \rangle = \rho \left\langle \int_{-d|u|}^{d|u|} \tfrac{1}{4}\left(d\,|u| - |z|\right)^2 dz \right\rangle = \frac{\rho\,\langle |u|^3 \rangle}{6}\, d^3$$

On the right, the mean of $|u|^3$ is taken over the examples that are close to the corner.

The mixed terms of two neurons need an example that is close to both corners. They grow like $d^4$ and do not matter for a small d.

Our function uses $d^4$ for ReLU too. It goes through the forgetting at the test difference 0.1, so it is right there. At bigger differences the real forgetting is smaller than our function.

**In the answers.** Later layers pass a small move on in proportion. The mean squared distance is the square of this move. For classes and words the probabilities are made from such numbers (with the softmax). When these move by a small $\Delta$, the Kullback-Leibler divergence is $\frac{1}{2}\text{Var}(\Delta) + O(\Delta^3)$, with the variance over the classes, so it is a square too. With more than two copies of a neuron the changes also add up to zero, and the powers stay the same.

### Proof 2: the squared Change is a loss

**Numbers.** Their loss is the mean squared distance from the right answers. If the old answers A were the right ones, the loss of the new answers B would be the sum of all squared differences, divided by how many numbers the matrix has. Let this be m. Then

$$\frac{\lVert A - B \rVert^2}{m} = \frac{\lVert A \rVert^2}{m} \cdot \frac{\lVert A - B \rVert^2}{\lVert A \rVert^2} = \frac{\lVert A \rVert^2}{m} \cdot \text{Change}^{\,2}$$

and $\lVert A \rVert^2 / m$ is the mean of all squared answers. So the squared Change is this loss as a part of the mean squared answer. (When B is the bigger matrix, the Change is divided by its size. In a small test the two sizes are almost the same.)

**Classes and words.** Their loss is the cross-entropy. If the old probabilities were the right ones, the new ones would raise it by the Kullback-Leibler divergence, the usual distance between probabilities. Let q be the old probabilities of one example and $q + \varepsilon$ the new ones. Both add up to 1, so the changes $\varepsilon$ add up to 0. For small changes the divergence is

$$\sum_j q_j \ln\frac{q_j}{q_j + \varepsilon_j} = \frac{1}{2} \sum_j \frac{\varepsilon_j^{\,2}}{q_j} + O(\varepsilon^3)$$

The matrices hold the roots of the probabilities, and $\sqrt{q_j + \varepsilon_j} - \sqrt{q_j} = \varepsilon_j \,/\, (2\sqrt{q_j}) + O(\varepsilon^2)$. So the squared distance of two rows is

$$\sum_j \left(\sqrt{q_j + \varepsilon_j} - \sqrt{q_j}\right)^2 = \frac{1}{4} \sum_j \frac{\varepsilon_j^{\,2}}{q_j} + O(\varepsilon^3)$$

This is half of the divergence, so the divergence is 2 times the squared distance. (Up to a constant factor, the distance between the roots of probabilities is known as the Hellinger distance.) The probabilities of one example add up to 1, so every row has the length 1. Therefore $\lVert A \rVert^2 = \lVert B \rVert^2$ is the number of examples, and the mean divergence is ${2 \cdot \text{Change}^{\,2}}$. So the squared Change is half of this rise of the loss.

In the small tests of our new networks, the rise of the loss was [[said_numbers]] times what these two formulas say for numbers, and [[said_classes]] times for classes and words.
