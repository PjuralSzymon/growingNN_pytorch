# Experiment 027: how to add neurons that learn more and forget less

## Context

In this report we add new neurons to a layer that is already trained. The network already knows something about its data. With the new neurons it should **learn** more, but it should not **forget** what it already knows.

The easiest way to add a neuron is to copy an old one. With an exact copy the answers of the network stay the same, so nothing is forgotten. But [Experiment 020](/experiments/experiment-020-tinystories-fixed-action-lists) showed that nothing new is learned either: exact copies get the same correction in every training step, so they stay equal forever.

So the copies have to be a little different. We call the size of this change the **difference d**. With d = 0 the copies are exact, with d = 0.1 the change is 10% of the neuron, and with d = 1 it is as big as the neuron itself.

With a bigger difference the network learns more from its new neurons, but it also forgets more. Which difference is the best? To find out, we measured learning and forgetting in many layers. Both follow a simple function of d:

$$\begin{aligned}
\text{learning}(d) &= \textcolor{#2a78d6}{L} \cdot \ln\frac{d}{d_0} \\[8pt]
\text{forgetting}(d) &= \textcolor{#eb6834}{F} \cdot d^{\,p}
\end{aligned}$$

The best difference is where learning minus forgetting is largest. It follows from these two functions:

$$\boxed{\;\; d_{\text{best}} = \left(\frac{\textcolor{#2a78d6}{L}}{p \cdot \textcolor{#eb6834}{F}}\right)^{1/p} \;\;}$$

> [!NOTE] **In words.** $\textcolor{#2a78d6}{L}$ is the strength of learning of a layer, and $\textcolor{#eb6834}{F}$ is its strength of forgetting. The more it can learn, the bigger the best difference. The more it forgets, the smaller. Both are calculated before the neurons are added: $\textcolor{#2a78d6}{L}$ from the loss and the number of neurons, and $\textcolor{#eb6834}{F}$ from how much the answers of the network change in a small test. The power p is 4 or 3, depending on the kind of neurons. $d_0$ is where the learning starts, and the best difference does not depend on it. Step 1 explains every letter, Step 2 shows how to calculate $\textcolor{#2a78d6}{L}$ and $\textcolor{#eb6834}{F}$, and Step 3 derives this formula.

## The problem

### How a neuron is copied

A neuron multiplies its inputs by its **weights**, adds everything up, and sends the sum through a fixed curve, the **activation**. Here this is tanh, GELU or ReLU. A copy has the same weights, so it gives the same number. The next layer reads each of the two with half of the old weight, and the answers of the network stay the same.

To make the two copies different, we take a random change, one number for every weight. We make it as long as the weights of the neuron and multiply it by d. (The length of a list of numbers is the root of the sum of their squares.) One copy gets this change, and the other one gets the opposite change.

![One neuron before copying, with an exact copy, and with a changed copy, with a number on every connection](/assets/experiments/027-copying-a-neuron.png)

> [!CAPTION] Figure 1. How neuron n1 is copied, with made-up numbers on every connection. Left: before. Middle: an exact copy n1' (green). Both give 0.8, and the old weight 1.5 is split into 0.75 and 0.75. Right: a copy with d = 0.5. The weights (0.6, 0.4) have the length 0.72, and the change (0.2, -0.3) has half of it, 0.36. It is added to one copy and taken away from the other. The output is 1.3 in all three networks, because here every neuron simply passes on its sum.

A real activation is bent, so on the right the output would move a little. This is the forgetting.

When a layer gets fewer new neurons than it has, only some of its neurons are copied. When it gets more, one neuron gets several copies, and their changes add up to zero.

### Learning and forgetting

The **loss** of a network is one number that says how wrong its answers are. Training makes it smaller. We measure learning and forgetting in this same unit, so that we can subtract one from the other:

$$\begin{aligned}
\text{learning}(d) &= \text{loss}(0) - \text{loss}(d) \\[8pt]
\text{forgetting}(d) &= \text{distance}(\text{new answers}, \text{old answers})
\end{aligned}$$

> [!NOTE] **In words.** **Learning** compares two networks after the same training: one got its new neurons with the difference d, and the other one got exact copies. Exact copies bring nothing new, so they are the zero. When the loss is 2.0 with exact copies and 1.8 with the difference d, the learning is 0.2. **Forgetting** is measured right after the neurons are added, before any training. It says how much the loss would rise if the old answers were the right ones. For numbers this is the mean squared distance, and for classes and words it is the Kullback-Leibler divergence, the usual distance between probabilities.

### What we measured

We trained small networks with one hidden layer. Then we added neurons to this layer and trained on. We did this 42 times with every network, each time with another difference from 0 to 2.

| Task | What the network does | Activation | Trained with | Steps after adding | Networks for each layer |
| --- | --- | --- | --- | --- | --- |
| Made-up data | learns to give the same numbers as a bigger random network | tanh | Adam | 100 | 84 or 100 |
| Images, Adam | says which kind of clothes is in a picture | ReLU | Adam | 550 | 84 or 100 |
| Images, SGD | the same | ReLU | SGD | 400 | 84 or 100 |
| Text | guesses the next piece of a text | GELU | Adam | 750 | 30 |

> [!CAPTION] Table 1. The four tasks. In each of them we measured 35 layers: they have 2 to 96 neurons and get a quarter to four times as many new ones. The pictures are Fashion-MNIST, the texts are TinyStories. A step is one small correction of all weights, and Adam and SGD are two ways to calculate it. The loss is always measured on data that the network does not train on.

This is what came out for one layer of every task. Every dot is a measurement:

![Measured learning and forgetting for many differences, in one layer of every task](/assets/experiments/027-measurements.png)

> [!CAPTION] Figure 2. A layer of 16 neurons that gets 16 more, for each task. Each dot is one difference, and the mean of 100 networks (30 for text). Blue: what the network has learned at the end of the training. Orange: what it forgot when the neurons were added. Red: exact copies, the zero of both. Every picture has its own scale, and the orange dots go on above it.

In all four tasks the dots have the same two shapes:

- **Learning** rises fast and then flattens. With very different copies it falls again.
- **Forgetting** stays near zero for a long time and then shoots up.

So somewhere in between the network learns a lot and forgets very little. To find this place for every layer, we first look for two functions that go through the dots.

We measured 140 layers like this, at five moments of the training: after 20, 40, 60, 80 and 100% of it. Our formulas come from them. Two other sets helped us to choose between formulas: **36 other networks** with up to 8 hidden layers, among them residual, convolutional and transformer networks, which trained much longer, and **38 layers of new sizes**, some with another activation than in Table 1. When everything was decided, we tested the result with [new networks](#networks-that-grow-with-the-formula).

## Step 1: two simple functions

We look for functions with the same shapes as the dots. These are our two functions:

$$\begin{aligned}
\text{learning}(d) &= \textcolor{#2a78d6}{L} \cdot \ln\frac{d}{d_0} \\[8pt]
\text{forgetting}(d) &= \textcolor{#eb6834}{F} \cdot d^{\,p}
\end{aligned}$$

All layers have the same two functions. Only the numbers in them are different. This is what every letter means:

- $d$ is **the difference**. We choose it, and everything else belongs to the layer.
- $\textcolor{#2a78d6}{L}$ is **the strength of learning**. It sets how high the learning curve is: a layer with a 2 times bigger $\textcolor{#2a78d6}{L}$ learns 2 times as much at every difference (Figure 4).
- $\textcolor{#eb6834}{F}$ is **the strength of forgetting**. It sets how high the forgetting curve is: a layer with a 2 times bigger $\textcolor{#eb6834}{F}$ forgets 2 times as much at every difference (Figure 4).
- $d_0$ is **the start of the learning**. With a smaller difference our function is 0. The longer the network trains, the smaller $d_0$ is.
- $p$ is **the power of the forgetting**. It is 4 for tanh and GELU and 3 for ReLU.
- $\ln$ is the natural logarithm. It grows by the same amount each time d doubles. So from d = 0.05 to 0.1 the learning grows as much as from 0.1 to 0.2.

With the right numbers, both functions come close to the dots of Figure 2:

![The measured learning and forgetting of Figure 2 with our two functions](/assets/experiments/027-two-functions.png)

> [!CAPTION] Figure 3. The dots of Figure 2 with our two functions (black lines). Above every picture are the numbers of its two functions. The line for learning ends at the highest blue dot.

The two strengths decide how high the curves are:

![The learning function and the forgetting function of one layer, with half and with twice the strength](/assets/experiments/027-strengths.png)

> [!CAPTION] Figure 4. What L and F do. Dark: the two functions of the text layer in Figure 3. Light: the same functions with half of the strength and with twice the strength.

**How do we get these numbers?** For Figure 3 we read them from the dots. For $\textcolor{#eb6834}{F}$ one orange dot is enough, the one at d = 0.1, and it is measured before the training. $\textcolor{#2a78d6}{L}$ and $d_0$ are the two numbers with which the function comes closest to the blue dots, up to the highest one. So we know this **measured $\textcolor{#2a78d6}{L}$** only after the training. Step 2 shows how to calculate $\textcolor{#eb6834}{F}$ and $\textcolor{#2a78d6}{L}$ **before** any training.

The functions do not hit every dot. In the two image tasks the network already learns something below $d_0$, in Figure 3 about 30% of its highest learning. And with tanh and GELU the real forgetting grows more slowly than our function when the difference is big. But we only need the best difference that follows from the two functions, and [at the end](#how-good-is-it) we check how good it is.

### Why is learning a logarithm?

Because a small difference learns the same as a big one, only later:

![How much the loss fell during a very long training, for exact copies and three differences](/assets/experiments/027-long-training.png)

> [!CAPTION] Figure 5. How much the loss fell after 4 neurons got 4 more, in two of the tasks. Red: exact copies learn almost nothing, however long they train. Blue: three differences, the darker the bigger. Each line is the mean of 10 networks (8 for text). The made-up data comes from a smaller random network than in Table 1. In the right picture the loss first rises a little in all networks, also with exact copies. This is not forgetting, it comes from starting the training again. The waits that the text gives are measured where a line reaches half of the highest learning.

While the network trains, the two copies move apart, and in equal times their distance grows by equal factors. So every time d is 10 times smaller, the copies have to wait about the same number of steps longer before they learn: 40 to 41 steps with made-up data and 409 to 454 with text. (In Figure 5 every line has a 100 times smaller d than the one before, so it comes two of these waits later.) In the image tasks the waits are less equal: 198 to 330 steps with Adam and 135 to 246 with SGD.

While the copies wait, they bring nothing, and after that they all learn about equally fast. So every time we make d 10 times smaller, the same amount of learning is missing at the end. This is exactly what a logarithm does. [Proof 2](#proof-2-learning-is-a-logarithm) shows it step by step.

### Why is forgetting a power?

One copy gets a change and the other one the opposite change, so the two almost cancel out. Only a small rest is left, because the activation is bent. This rest grows like $d^2$. Forgetting is a squared distance, so it grows like $d^4$. ReLU is bent only in its corner. There the rest grows like $d$ and its square like $d^2$, but the number of examples that are close to the corner also grows like $d$. Together this is $d^3$.

So the power p is not a fit. It follows from the shape of the activation ([Proof 1](#proof-1-forgetting-is-a-power)). The measured powers are 3.98 to 4.00 for tanh and GELU and 2.94 to 3.07 for ReLU.

## Step 2: how to calculate F and L

A growing network cannot try hundreds of trainings before it adds its neurons. It does not have to: both strengths can be calculated from the network as it is now.

![All letters of the formula, with arrows from what is known to what is calculated](/assets/experiments/027-what-comes-from-what.png)

> [!CAPTION] Figure 6. What is calculated from what. Everything on the left is known or measured before the neurons are added. All arrows go to the right, so no number depends on itself.

### The strength of forgetting F

A network that forgets gives other answers than before. So we make a small test: we add the new neurons with the small difference **d = 0.1** and look how much the answers change. Nothing is trained for this.

1. We write the answers of the network into a matrix $A$, with one row for every example and one column for every output. For classes and words we write down the square roots of the probabilities. (Our matrices have 2,000 examples.)
2. In a copy of the network we add the new neurons with d = 0.1. We write its answers to the same examples into a matrix $B$, and throw the copy away.
3. We calculate how much the matrix has changed:

$$\text{Change} = \frac{\lVert A - B \rVert}{\max\left(\lVert A \rVert,\ \lVert B \rVert\right)} \qquad \text{with} \qquad \lVert X \rVert = \sqrt{\textstyle\sum_{i,j} X_{ij}^{\,2}}$$

> [!NOTE] **In words.** $\lVert X \rVert$ is the **Frobenius norm** of a matrix X. It says how big the whole matrix is: we square all its numbers, add them up, and take the root. So the Change is 0% when all answers stay the same, and 1% when the difference between the answers is 1% as big as the answers themselves.

When the network really grows, it uses the same random change as in this test, only longer or shorter.

The strength of forgetting follows directly from this Change:

$$\textcolor{#eb6834}{F} = c \cdot \frac{\text{Change}^{\,2}}{0.1^{\,p}}$$

- **The square** is there because forgetting is a squared distance.
- $c$ turns the Change into the unit of the loss. For classes and words $c$ is 2. Then ${c \cdot \text{Change}^{\,2}}$ is the Kullback-Leibler divergence ([Proof 3](#proof-3-the-change-of-the-answers-is-the-forgetting)). For numbers $c$ is the mean of all squared answers, and ${c \cdot \text{Change}^{\,2}}$ is the mean squared distance.
- $0.1^{\,p}$ is there because we made the test at d = 0.1. Our function says that the layer forgets ${\textcolor{#eb6834}{F} \cdot 0.1^{\,p}}$ there, so we divide by $0.1^{\,p}$.

The 0.1 is not important. In the 140 layers every test between 0.01 and 0.2 gives almost the same best difference, at most 10% away.

**Why the answers and not the weights?** We change the weights of the layer, so we could also compare them. For this the old matrix gets a row of zeros for every new neuron, so that both matrices have the same size. But then the Change is always the same: about 71% in every layer that is doubled, because half of its rows are new. (For other numbers of new neurons it is about ${\sqrt{n / (N + n)}}$.) The strength of forgetting is not the same at all: in the doubled layers it goes from 0.033 to 50. How much a network forgets depends on what it does with the changed neurons, and this is visible only in its answers.

| Which matrix we compare | Change in the small test, when the layer is doubled | Score in 30 layers of small networks | Score in 32 deeper networks |
| --- | --- | --- | --- |
| the weights of the layer | always 71% | 83% | 60% |
| what the layer sends to the next one | 0.17 to 2.5% | 87% | 87% |
| **the answers of the network** | 0.27 to 2.5% | **87%** | **95%** |

> [!CAPTION] Table 2. F from three different matrices, in the new networks of [Table 7](#networks-that-grow-with-the-formula). The score says how good the difference is that follows from it, 100% is the best possible one ([see below](#how-good-is-it)). Only for the answers we know c. For the two other matrices we took the c that gives the best score in the small networks, one for numbers and one for classes and words. The Change is also the one in the small networks. In the 32 deeper networks every layer has exactly one next layer.

In the small networks the two other matrices are almost as good. These networks are all alike, and the root of Step 3 makes the rest of the mistake small. But in the deeper networks, where $\textcolor{#eb6834}{F}$ goes from 0.03 to 6,627, both fall behind, the weights most of all. The c of the small networks does not fit there. For the answers no such c has to be found.

### The strength of learning L

$$\textcolor{#2a78d6}{L} = \text{share} \cdot \frac{n}{N} \cdot \text{loss}$$

- **loss** says how wrong the answers are before the neurons are added. A network with more errors has more to learn.
- $n / N$ compares the number n of new neurons with the number N of old ones. Twice as many new neurons learn about twice as much (a bit less when there are many). And the more neurons a layer already has, the less one more brings.
- **share** is a fixed number: **0.01** when the network gives numbers, and **0.003** when it chooses between classes or words. We found these two numbers once, in trained networks, and every new network uses them as they are. They are the only numbers in our formulas that we had to choose ([see how](#are-our-choices-right)).

![The measured strength of learning over n divided by N times the loss, with our formula](/assets/experiments/027-calculated-learning.png)

> [!CAPTION] Figure 7. Is the calculated L right? Each mark is a layer with its measured L, here one L for all five moments of the training together (as in Figure 9). Blue dots: the 140 layers. Open circles: 30 layers of [new networks](#networks-that-grow-with-the-formula). For made-up data some of these have GELU or ReLU neurons. Black line: our formula.

With made-up data and text the measured $\textcolor{#2a78d6}{L}$ grows with ${(n / N) \cdot \text{loss}}$, as the formula says. With images the dots are spread more widely, so there only the size is roughly right. In 80% of our 140 layers the measured $\textcolor{#2a78d6}{L}$ is 0.7 to 3.5 times the calculated one, and in half of them it is more than 1.8 times. Step 3 shows why this is good enough.

Most blue dots are above the line. This is on purpose. A difference that is too big costs more than one that is too small ([Proof 4](#proof-4-what-a-mistake-costs)), so the line has to fit the layers that learn little too. In the left picture these are the open circles below the line, with GELU and ReLU neurons.

**Why are there two shares?** Because a part of the loss can never be learned. A picture can look like a shirt and like a coat, and after the same three words different words can follow. Even a perfect network keeps this part of its loss. To check this idea we made new data, for which we know exactly how much can be learned:

| Made-up data | Activation | Part of the loss that can be learned | Measured $\textcolor{#2a78d6}{L}$, in % of the loss | Measured $\textcolor{#2a78d6}{L}$, in % of what can be learned |
| --- | --- | --- | --- | --- |
| numbers | tanh | 100% | 3.2% | 3.2% |
| numbers | GELU | 100% | 0.92% | 0.92% |
| numbers | ReLU | 100% | 0.77% | 0.77% |
| numbers with noise | tanh | 15% | 0.33% | 2.2% |
| classes | tanh | 100% | 1.1% | 1.1% |
| classes, drawn by chance | tanh | 2.8% | 0.038% | 1.4% |

> [!CAPTION] Table 3. Layers of 16 neurons that get 16 more, with the measured L of 20 new networks in each row. Noise: a random number is added to every right answer. Drawn by chance: the big random network gives only the chances of four classes, and then one of them is drawn.

In % of the whole loss, $\textcolor{#2a78d6}{L}$ is very different in these rows: the biggest one is 84 times the smallest one. In % of what can be learned they are much closer, 0.77 to 3.2%. So $\textcolor{#2a78d6}{L}$ is **roughly 1% of what can still be learned**. For the numbers of our made-up data this is the whole loss, so the share is 0.01. (Numbers with a lot of noise need a smaller one.) With images and text nobody knows this part. There the measurements lead to 0.003, as if about a third of the loss could still be learned.

### F and L of one layer

This is the whole calculation for the text layer of Figure 3, where 16 neurons get 16 more:

| What | How | Result |
| --- | --- | --- |
| loss | measured on some examples, before the neurons are added | 3.305 |
| Change | add 16 neurons with d = 0.1 as a test, compare the answers | 0.756% = 0.00756 |
| $\textcolor{#eb6834}{F}$ | ${2 \cdot 0.00756^2 \,/\, 0.1^4}$ | **1.14** |
| $\textcolor{#2a78d6}{L}$ | ${0.003 \cdot (16 / 16) \cdot 3.305}$ | **0.00992** |

> [!CAPTION] Table 4. The two strengths of one layer, calculated without any training. The measured L of this layer is 0.0262 (Figure 3). In the saved trainings we had stored the Kullback-Leibler divergence of the small test and not the two matrices, so this Change was calculated back from it.

## Step 3: the best difference

Now we know $\textcolor{#2a78d6}{L}$, $\textcolor{#eb6834}{F}$ and p. Only $d_0$ is still unknown, but it will drop out. The best difference follows in four small steps.

**1. What we have.** The two functions of Step 1:

$$\begin{aligned}
\text{learning}(d) &= \textcolor{#2a78d6}{L} \cdot \ln\frac{d}{d_0} \\[8pt]
\text{forgetting}(d) &= \textcolor{#eb6834}{F} \cdot d^{\,p}
\end{aligned}$$

**2. What we look for.** The difference with the largest **net gain**. This is the learning minus the forgetting:

$$\text{net gain}(d) = \textcolor{#2a78d6}{L} \cdot \ln\frac{d}{d_0} \;-\; \textcolor{#eb6834}{F} \cdot d^{\,p}$$

We could also look only at the learning and take the highest blue dot, because a long enough training repairs what was forgotten. But then the network would give much worse answers right after it has grown. We want it to learn **and** to keep what it knows, so forgetting counts as much as learning. This is our choice.

The net gain first rises and then falls. At its highest point it does neither: the curve is flat there.

**3. How steep are the two functions?** This is what the **derivative** of a function says: how much it rises when d grows a little. It is written with a small line. The derivatives of our two functions are

$$\begin{aligned}
\text{learning}'(d) &= \frac{\textcolor{#2a78d6}{L}}{d} \\[8pt]
\text{forgetting}'(d) &= p \cdot \textcolor{#eb6834}{F} \cdot d^{\,p-1}
\end{aligned}$$

The start $d_0$ is gone. It only moves the whole learning curve up or down, and this does not change how steep the curve is.

**4. Compare them and solve for d.** The net gain is learning minus forgetting, so its derivative is the first derivative minus the second. At the highest point the net gain is flat, so its derivative is zero:

$$\text{learning}'(d) - \text{forgetting}'(d) = 0$$

So both derivatives are equal there, and we can solve for d:

$$\begin{aligned}
\text{learning}'(d) &= \text{forgetting}'(d) && \text{both are equally steep} \\[6pt]
\frac{\textcolor{#2a78d6}{L}}{d} &= p \cdot \textcolor{#eb6834}{F} \cdot d^{\,p-1} && \text{both derivatives put in} \\[6pt]
\textcolor{#2a78d6}{L} &= p \cdot \textcolor{#eb6834}{F} \cdot d^{\,p} && \text{multiplied by } d \\[6pt]
d^{\,p} &= \frac{\textcolor{#2a78d6}{L}}{p \cdot \textcolor{#eb6834}{F}} && \text{divided by } p \cdot \textcolor{#eb6834}{F} \\[6pt]
d_{\text{best}} &= \left(\frac{\textcolor{#2a78d6}{L}}{p \cdot \textcolor{#eb6834}{F}}\right)^{1/p} && \text{the root undoes the power}
\end{aligned}$$

![The two functions, their net gain and their derivatives, with the best difference at the same place in all three](/assets/experiments/027-derivation.png)

> [!CAPTION] Figure 8. The steps 1 to 3 for the text layer of Figure 3, with its measured L. Top: the two functions. The arrow is the net gain at the best difference (dashed line). Middle: the net gain for every d. It is highest at the dashed line. Bottom: the derivatives of the two functions, drawn with the two formulas of step 3. They are equal at the dashed line.

> [!NOTE] **Why not learning(d) = forgetting(d)?** This is the place on the right in Figure 8, where the two curves meet. There the network forgets as much as it learns, so the net gain is zero. We look for the place where the learning is as high above the forgetting as possible. There the two derivatives are equal, not the two functions.

**Is it really the highest point?** Yes, and it is the only one. Above $d_0$ the learning gets flatter all the time, and the forgetting gets steeper all the time. So their derivatives can be equal at one place only. Before this place the net gain rises, and after it the net gain falls.

There is one condition: at this place the network has to learn more than it forgets. Otherwise exact copies are better. For our two functions this means that $d_{\text{best}}$ is more than $e^{1/p}$ times $d_0$: 1.28 times for p = 4 and 1.40 times for p = 3. With the measured $\textcolor{#2a78d6}{L}$ this was so in all our 140 layers. A growing network cannot check it, because $d_0$ is known only after the training.

### The formula to use

For our text layer, the $\textcolor{#eb6834}{F}$ and $\textcolor{#2a78d6}{L}$ of Table 4 give

$$d_{\text{best}} = \left(\frac{0.00992}{4 \cdot 1.14}\right)^{1/4} = 0.22$$

With the measured $\textcolor{#2a78d6}{L}$ it would be 0.28, as in Figure 8. Both are close to each other, although the two $\textcolor{#2a78d6}{L}$ are not: the root makes the mistake small.

We can also put in what $\textcolor{#2a78d6}{L}$ and $\textcolor{#eb6834}{F}$ are. Then we see everything that the best difference depends on:

$$\begin{aligned}
d_{\text{best}}^{\;p} &= \frac{\textcolor{#2a78d6}{L}}{p \cdot \textcolor{#eb6834}{F}} && \text{the result of step 4} \\[10pt]
&= \frac{\text{share} \cdot \frac{n}{N} \cdot \text{loss}}{p \cdot c \cdot \text{Change}^{\,2} \,/\, 0.1^{\,p}} && \textcolor{#2a78d6}{L} \text{ and } \textcolor{#eb6834}{F} \text{ put in} \\[10pt]
&= 0.1^{\,p} \cdot \frac{\text{share} \cdot n \cdot \text{loss}}{p \cdot N \cdot c \cdot \text{Change}^{\,2}} && 0.1^{\,p} \text{ moved to the front}
\end{aligned}$$

$$\boxed{\;\; d_{\text{best}} = 0.1 \cdot \left(\frac{\text{share} \cdot n \cdot \text{loss}}{p \cdot N \cdot c \cdot \text{Change}^{\,2}}\right)^{1/p} \;\;}$$

> [!NOTE] **In words.** We start with the difference of the small test, 0.1, and correct it. The upper part of the fraction says how much the layer can learn, and the lower part says how much it forgot in the test. When the upper part is bigger, the best difference is bigger than 0.1. When the lower part is bigger, it is smaller.

For our text layer this is ${0.1 \cdot (0.003 \cdot 16 \cdot 3.305 \,/\, (4 \cdot 16 \cdot 2 \cdot 0.00756^2))^{1/4} = 0.22}$ again. And this is every letter, with the place where it comes from:

| Letter | What it is | Where it comes from | In our 140 layers |
| --- | --- | --- | --- |
| $d$ | the difference: the size of the change of a copy, as a part of the neuron | we choose it | 0 to 2 |
| $d_{\text{best}}$ | the best difference | calculated with this formula | 0.043 to 0.46 |
| $p$ | the power of the forgetting | fixed by the activation: 4 for tanh and GELU, 3 for ReLU | 4 or 3 |
| $N$ | the number of old neurons in the layer, or in all layers together when several grow at once | known | 2 to 96 |
| $n$ | the number of new neurons, counted in the same way | we choose it | 2 to 128 |
| loss | how wrong the answers are before the neurons are added | measured on some examples | 0.07 to 4.5 |
| Change | how much the answers change in the small test with d = 0.1 | measured on some examples, without training | 0.22 to 1.7% (classes and words) |
| $c$ | turns the Change into the unit of the loss | 2 for classes and words, the mean of all squared answers for numbers | |
| $\textcolor{#eb6834}{F}$ | the strength of forgetting | calculated: ${c \cdot \text{Change}^{\,2} \,/\, 0.1^{\,p}}$ | 0.01 to 50 |
| share | a fixed number that says how much can be learned from a loss | found once in trained networks: 0.01 for numbers, 0.003 for classes and words | 0.01 or 0.003 |
| $\textcolor{#2a78d6}{L}$ | the strength of learning | calculated: ${\text{share} \cdot (n / N) \cdot \text{loss}}$ | 0.00033 to 0.06 |
| $d_0$ | the start of the learning | not needed, it drops out | |

> [!CAPTION] Table 5. Every letter of the formulas.

So a growing network that adds neurons has to do only three things: measure the loss, make one small test, and calculate.

### What the formula says

- **Only the ratio of $\textcolor{#2a78d6}{L}$ and $\textcolor{#eb6834}{F}$ counts:** how many times stronger the learning is than the forgetting.
- **The length of the training is not in the formula.** A longer training mostly makes $d_0$ smaller (Figure 9), and $d_0$ dropped out. In our 140 layers this is right: the mean of the measured best differences is 0.24 after 20% of the training and 0.25 at the end. In a much longer training a small difference learns nearly as much as a big one in the end (Figure 5), so the best difference gets smaller. In the 36 other networks the mean is 0.11 after 10% of the training and 0.06 at the end. Our formula does not know this, but its mean score there is 90 to 95% at all four moments.
- **It forgives mistakes.** When $\textcolor{#2a78d6}{L}$ is 2 times too big, the root makes d only 1.19 times (p = 4) or 1.26 times (p = 3) too big. That is why a roughly right $\textcolor{#2a78d6}{L}$ is good enough.

![The learning of one layer at five moments of the training with the same strength of learning](/assets/experiments/027-one-strength.png)

> [!CAPTION] Figure 9. The learning of one layer (made-up data, 16 neurons that get 16 more) at five moments of the same training. For the black curves we looked for one L that fits all five moments together. Only their start is different: it moves to the left.

## How good is it?

### One layer

To know the best difference of the text layer for sure, we trained 30 networks with each of the 42 differences, 1,260 in total. They give the green line. The black line comes from our formula:

![Measured learning and forgetting of one layer, with the best difference from the measurements and from our formula](/assets/experiments/027-best-place-in-one-layer.png)

> [!CAPTION] Figure 10. The text layer of Figure 2 with its best difference. Green line: from the measurements. Here the net gain (arrow) is largest. Black line: from our formula. Red: exact copies, the zero of both.

The two lines are not at the same place. But what counts is the net gain, so we judge every rule by its **score**: the net gain at the difference it chooses, in % of the net gain at the green line. Here it is 94%, because the net gain is almost flat around its highest point. When a rule lets the network forget more than it learns, its score is 0%.

### All layers

![Measured learning and forgetting in 12 layers, with the best difference from the measurements and from our formula](/assets/experiments/027-best-place-in-12-layers.png)

> [!CAPTION] Figure 11. Layers of 4, 16 and 64 neurons (rows) that get as many new ones as they have, for all four tasks (columns), at the end of the training. Learning and forgetting are in % of the highest learning of the layer. Green line: the best difference from these measurements. Black line: our formula, which knows only the loss before and one small test. The numbers above each picture are the places of the two lines.

| How the difference is chosen | 140 layers | 36 other networks | 38 layers of new sizes |
| --- | --- | --- | --- |
| **our formula** | **93.7** | **92.5** | **85.0** |
| always 0.21, the best fixed number for the 140 layers | 85.4 | 60.7 | 73.1 |
| our formula with the same share for all tasks, 0.003 | 89.7 | 92.6 | 78.6 |
| an $\textcolor{#2a78d6}{L}$ that also grows with $\textcolor{#eb6834}{F}$: ${\textcolor{#2a78d6}{L} = 0.036 \cdot \sqrt{n \cdot \text{loss} \cdot \textcolor{#eb6834}{F}} \,/\, N}$ ([see below](#are-our-choices-right)) | 95.3 | 75.1 | 85.3 |
| our formula with the measured $\textcolor{#2a78d6}{L}$ | 97.8 | 91.1 | 86.7 |
| the place where learning(d) = forgetting(d), with the measured $\textcolor{#2a78d6}{L}$ and $d_0$ | 22.6 | – | – |

> [!CAPTION] Table 6. The mean score in %, over the whole training. The numbers in the second, third and fourth row are the best ones for the 140 layers. The last two rows need no such number, but many trainings. The last one is not 0, because with tanh and GELU the real forgetting is smaller than our function.

**Answer: our formula is good on all three sets.** In the 140 layers it has a score of **94%**, and the best fixed number, 0.21, has 85%. In the 36 other networks our formula has 92%. There the same fixed number has only 61%, and the one that is best there, 0.06, has 86%. With the measured $\textcolor{#2a78d6}{L}$ the score of the 140 layers would be 98%. So the two functions are good enough, and calculating $\textcolor{#2a78d6}{L}$ before the training costs only a little. In the four tasks alone our formula has 90, 97, 92 and 95%.

The other two sets are single networks, so their measurements are noisy. Even the measured $\textcolor{#2a78d6}{L}$ reaches only 91 and 87% there.

![The score of every fixed number and of our formula on the three sets of networks](/assets/experiments/027-every-fixed-number.png)

> [!CAPTION] Figure 12. The score of every fixed number from 0.01 to 0.5 (grey) and of our formula (black). The grey dot is the best fixed number of each set, chosen after seeing the results.

A fixed number would have to be 0.21 for the 140 layers and 0.06 for the other networks. The formula finds the right size by itself:

![The best difference for layers of 2 to 96 neurons and for different numbers of new neurons, measured and from our formula](/assets/experiments/027-what-changes-the-best-difference.png)

> [!CAPTION] Figure 13. What changes the best difference. Above: layers of 2 to 96 neurons that get as many new ones as they have. Below: layers that get half to four times as many new neurons as they have, the mean of layers with 4, 8, 16 and 32 neurons. Green: from the measurements at the end of the training. Black: our formula.

Big layers need a smaller difference, and more new neurons need a bigger one. The formula follows both. Only below about 12 neurons it can be the other way round: in the text task the best difference first rises with the size of the layer. The formula rises there too, but less.

### Networks that grow with the formula

Two things are still missing. No network was really grown with the calculated difference, we only looked up how good it would be between the measured ones. And the networks of Table 6 also helped us to choose the formula ([see how](#are-our-choices-right)). So we made a last test after all choices were made, with new networks: 30 layers of small networks, and 36 deeper and other networks of the same kinds as before. Each of them did what a growing network would do: measure the loss, make one small test, calculate the best difference, and grow with it. For comparison the same network also grew with exact copies and with ten fixed differences.

| New networks | Networks for each layer | Calculated differences | Our formula | Always 0.15 | Always 0.04 |
| --- | --- | --- | --- | --- | --- |
| Made-up data | 40 | 0.06 to 0.27 | 91 | 75 | 31 |
| Images, Adam | 10 | 0.13 to 0.39 | 97 | 91 | 64 |
| Images, SGD | 10 | 0.15 to 0.44 | 87 | 80 | 57 |
| Text | 6 | 0.19 to 0.29 | 97 | 72 | 12 |
| Made-up data, ReLU | 40 | 0.07 to 0.35 | 86 | 72 | 28 |
| Made-up data, GELU | 40 | 0.09 to 0.36 | 82 | 64 | 19 |
| **all 30 layers of small networks** |  | 0.06 to 0.44 | **90** | **76** | **35** |
| **36 deeper and other networks** | 2 | 0.02 to 0.34 | **91** | **68** | **89** |

> [!CAPTION] Table 7. The score of networks that were grown with exactly the calculated difference. Here 100% is the best of the ten fixed differences in this layer. The first six rows are each the mean of five layers: 4, 16 and 64 neurons that were doubled, and 16 neurons that got 8 or 32 new ones. The last two columns are the fixed numbers that are best for all small networks and for all deeper networks.

**Answer: yes, it also works in networks that really grow with it.** In the small networks the formula has a score of **90%**, and the best fixed number, 0.15, has 76%. The formula is better in all six tasks, even when every task gets its own best fixed number. In the worst of the 30 layers it still reaches 70%, and the fixed number only 10%.

In the deeper networks the formula has **91%**. The fixed number that is best there, 0.04, has 89%, and this difference is too small to count. But 0.04 is bad in the small networks (35%), and 0.15 is bad in the deeper ones (68%). So a fixed number is only good when somebody knows before which one is right. One fixed number for both groups together reaches at most 73%. The formula reaches 91%, and it does not need this choice.

Two of the 36 kinds of deeper networks have a very low score, 20 and 27%. In one of them the training is so noisy that the loss jumps up and down, and in the other one new neurons bring nothing at all. So no difference is clearly good there.

## How many neurons should be added?

With the best difference for each case we can ask what every single new neuron brings:

![The net gain of every new neuron for different numbers of new neurons](/assets/experiments/027-how-many-neurons.png)

> [!CAPTION] Figure 14. The highest net gain divided by the number of new neurons, in % of what it is when the layer is doubled (dashed line). Mean of layers with 4, 8, 16 and 32 neurons, at the end of the training.

**Answer: as many as the layer has is a good choice.** Up to this point every new neuron brings about the same. With twice as many, each one brings 64 to 99% of it, depending on the task, and with four times as many only 40 to 86%. More neurons still bring more in total, but each one is less worth it.

## Are our choices right?

Some parts of the two functions and of $\textcolor{#2a78d6}{L}$ were our choice. We checked each of them, most of them on the 140 layers.

**The logarithm.** Other shapes fit the learning too, so we derived the best difference from each of them:

| Shape | Function | Distance from the measured learning | Score of the difference that follows from it |
| --- | --- | --- | --- |
| **Logarithm** | ${\textcolor{#2a78d6}{L} \cdot \ln(d / d_0)}$ | 4.5% | 97.8% |
| Power | ${a \cdot d^{\,b}}$ | 5.3% | 97.6% |
| Hyperbola | ${a \cdot d / (d + b)}$ | 4.3% | 97.9% |
| Exponential | ${a \cdot (1 - e^{-d / b})}$ | 4.3% | 97.6% |
| Square root | ${a \cdot \sqrt{d}}$ | 10.3% | 92.8% |

> [!CAPTION] Table 8. Five shapes for the learning. Each was fitted to every layer at all five moments. The distance is in % of the highest learning of the layer. For the last column each shape took the place of the logarithm in Step 3. Both are means of all layers and moments.

All shapes with two numbers lead to almost the same best difference. We take the logarithm because for small differences we know where it comes from, and because it gives the simplest formula.

**The other choices:**

- **The form of $\textcolor{#2a78d6}{L}$.** We let a fit choose the powers of the loss, of n and of N freely. For the measured $\textcolor{#2a78d6}{L}$ it found ${\text{loss}^{1.24} \cdot n^{0.78} / N^{0.81}}$. Our formula says ${\text{loss} \cdot n / N}$.
- **An $\textcolor{#2a78d6}{L}$ that also grows with $\textcolor{#eb6834}{F}$.** This sounds right: neurons that can move the answers more can also repair more. With ${\textcolor{#2a78d6}{L} = 0.036 \cdot \sqrt{n \cdot \text{loss} \cdot \textcolor{#eb6834}{F}} \,/\, N}$ one number is enough for all tasks, and in the 140 layers it is even a little better than our formula (Table 6). But in some deeper networks $\textcolor{#eb6834}{F}$ is thousands of times bigger, and $\textcolor{#2a78d6}{L}$ is not. There this rule takes differences that are much too big, so we did not use it.
- **The two shares.** In the 140 layers alone, the best share for numbers is 0.02. But there all networks with numbers have tanh neurons. In a first round of new networks 0.02 was too much for GELU and ReLU neurons: their scores were 61 and 55%, and with 0.01 they are 80 and 77%. So we took 0.01, although it costs the tanh layers a few points. For classes and words every share from 0.0019 to 0.0034 is at most one point worse than the best one. When we choose it from two of the three tasks, the third one still has a score of 97, 87 and 92%. The networks of Table 7 were trained after these choices.
- **The norm.** We also compared the two matrices of answers with four other norms, and each norm got the c that suits it best. In the small networks of Table 7, looked up between their fixed differences, the Frobenius norm leads to a score of 88%, the largest singular value to 89%, the sum of all singular values to 87%, the largest number to 85%, and the sum of all numbers to 79%. (Singular values say how much a matrix can stretch a list of numbers.) So no other norm is clearly better, and only for the Frobenius norm we know c before any training. With this c the score is 87%.
- **The small test.** Our forgetting is the mean of 8 random changes. With only one of them the scores of the two other sets are almost the same: 92.6% instead of 92.5% and 84.1% instead of 85.0%. So one test is enough. Its size is not important either. In 8 of the 36 other networks a test with d = 0.01 instead of 0.1 moves the best difference by more than 10%, because in deeper networks the forgetting does not follow our function exactly up to 0.1. But their mean score stays the same, 92.6%.
- **The few measured differences.** The 36 other networks were measured only at 0.01, 0.03, 0.1, 0.32 and 1. Between them we draw the learning as a straight line over ln d, and the forgetting as a power. With only so few differences the score of the 140 layers would be 93.1% instead of 93.7%, so this is good enough.

## Where it is weak

- **A network that has nothing left to learn.** Our $\textcolor{#2a78d6}{L}$ is a part of the whole loss. When almost all of this loss can never be learned, $\textcolor{#2a78d6}{L}$ is too big, and so is the difference. With the two kinds of data in Table 3 that can hardly be learned the score is only 64% (numbers with noise) and 25% (classes drawn by chance).
- **The very beginning.** In 13 of 700 cases the score was below 70%, and 9 of them were right after the start, at 20% of the training.
- **One choice is ours:** learning and forgetting count the same. If forgetting counted twice, the best difference would be 1.19 or 1.26 times smaller.
- **growingnn does not use it yet.** The library takes a fixed difference of 0.1, and makes the change from the weights of the next neuron instead of a random one. A fixed 0.1 has a score of 64% on the 140 layers.

## What was already known

- Exact copies stay exact copies in any training with SGD ([Chen et al., 2023](https://arxiv.org/abs/2306.04251)).
- Opposite changes are the best small way to split a neuron in two ([Liu et al., 2019](https://arxiv.org/abs/1910.02366)).
- When neurons start almost alike, a smaller difference delays the learning like a logarithm. This was found in 1996 by Biehl, Riegler and Wöhler (quoted by [Worschech and Rosenow, 2024](https://arxiv.org/abs/2410.09005)).

## Summary

- **Two functions describe what a difference d does.** Learning grows like a logarithm of d, and forgetting like $d^4$ or $d^3$.
- **Every layer has its own strengths, and both are known before the training.** $\textcolor{#eb6834}{F}$ comes from how much the answers change in one small test: ${\textcolor{#eb6834}{F} = c \cdot \text{Change}^{\,2} \,/\, 0.1^{\,p}}$. $\textcolor{#2a78d6}{L}$ comes from the loss and the number of neurons: ${\textcolor{#2a78d6}{L} = \text{share} \cdot (n / N) \cdot \text{loss}}$.
- **The best d is where both functions are equally steep:** ${\displaystyle d_{\text{best}} = \left(\frac{\textcolor{#2a78d6}{L}}{p \cdot \textcolor{#eb6834}{F}}\right)^{1/p}}$.
- **It works.** In new networks that really grew with it the score is 90%, and the best fixed number has 76%. In deeper networks a fixed number can be as good, but it has to be another one. One number for both reaches 73%, and the formula 91%.
- **As many new neurons as the layer has is a good choice.** Beyond that, every new one brings less.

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

**In the answers.** Later layers pass a small move on in proportion. The mean squared distance is the square of this move. For classes and words the probabilities are made from such numbers (with the softmax). When these move by a small $\Delta$, the Kullback-Leibler divergence is $\frac{1}{2}\text{Var}(\Delta) + O(\Delta^3)$, with the variance over the classes, so it is a square too. With more than two copies of a neuron the changes also add up to zero, and the powers stay the same.

### Proof 2: learning is a logarithm

This is a model and not a full proof. Let s be how far each copy is from the middle of the two. At the start this is d. Two almost equal copies get almost equal corrections, and the small difference between the corrections is proportional to s. So s grows by equal factors:

$$s(t) = d \cdot e^{\,t / \tau}$$

Here e is the number 2.718, and $\tau$ is the number of steps in which s grows e times. The learning starts when s reaches some size $s_0$. This happens at the step $t_0 = \tau \ln(s_0 / d)$. From then on the loss falls by v in every step. After T steps the network has learned

$$v\,(T - t_0) = v\,\tau \cdot \ln\frac{d}{s_0\, e^{-T / \tau}}$$

This is our function with $\textcolor{#2a78d6}{L} = v\,\tau$ and $d_0 = s_0\,e^{-T/\tau}$. The length T of the training is only in $d_0$. So in this model $\textcolor{#2a78d6}{L}$ stays the same during the training.

The model has two limits. A copy with a difference above $s_0$ does not have to wait at all. There the logarithm is only a good description of the dots, and in 78 of our 140 layers the best difference is in this region. And the loss cannot fall by v forever: in a very long training all networks come to nearly the same loss, and then $\textcolor{#2a78d6}{L}$ gets smaller.

### Proof 3: the change of the answers is the forgetting

**Numbers.** The mean squared distance between the new and the old answers is the sum of all squared differences, divided by how many numbers the matrix has. Let this be m. Then

$$\frac{\lVert A - B \rVert^2}{m} = \frac{\lVert A \rVert^2}{m} \cdot \frac{\lVert A - B \rVert^2}{\lVert A \rVert^2} = c \cdot \text{Change}^{\,2}$$

because $c = \lVert A \rVert^2 / m$ is the mean of all squared answers. (When B is the bigger matrix, the Change is divided by its size. In a small test the two sizes are almost the same.)

**Classes and words.** Let q be the old probabilities of one example and $q + \varepsilon$ the new ones. Both add up to 1, so the changes $\varepsilon$ add up to 0. For small changes the Kullback-Leibler divergence is

$$\sum_j q_j \ln\frac{q_j}{q_j + \varepsilon_j} = \frac{1}{2} \sum_j \frac{\varepsilon_j^{\,2}}{q_j} + O(\varepsilon^3)$$

The matrices hold the roots of the probabilities, and $\sqrt{q_j + \varepsilon_j} - \sqrt{q_j} = \varepsilon_j \,/\, (2\sqrt{q_j}) + O(\varepsilon^2)$. So the squared distance of two rows is

$$\sum_j \left(\sqrt{q_j + \varepsilon_j} - \sqrt{q_j}\right)^2 = \frac{1}{4} \sum_j \frac{\varepsilon_j^{\,2}}{q_j} + O(\varepsilon^3)$$

This is half of the divergence, so the divergence is 2 times the squared distance. (Up to a constant factor, the distance between the roots of probabilities is known as the Hellinger distance.) The probabilities of one example add up to 1, so every row has the length 1. Therefore $\lVert A \rVert^2 = \lVert B \rVert^2$ is the number of examples, and the mean divergence is ${2 \cdot \text{Change}^{\,2}}$.

In our new networks the forgetting in the small test was 1.00 times ${c \cdot \text{Change}^{\,2}}$ for numbers and 0.96 to 1.02 times for classes and words.

### Proof 4: what a mistake costs

At the best place $\textcolor{#eb6834}{F}\,d_{\text{best}}^{\,p} = \textcolor{#2a78d6}{L} / p$. With a difference that is x times the best one, the lost net gain is therefore

$$\text{lost} = \textcolor{#2a78d6}{L} \left(\frac{x^{\,p} - 1}{p} - \ln x\right)$$

A strength $\textcolor{#2a78d6}{L}$ that is taken k times too big gives $x = k^{1/p}$, so

$$\text{lost} = \frac{\textcolor{#2a78d6}{L}}{p}\,(k - 1 - \ln k)$$

| Mistake | Lost with $p = 4$ | Lost with $p = 3$ |
| --- | --- | --- |
| d is half of the best one | 0.46 L | 0.40 L |
| d is twice the best one | 3.06 L | 1.64 L |
| L is taken 2 times too small | 0.05 L | 0.06 L |
| L is taken 2 times too big | 0.08 L | 0.10 L |
| L is taken 10 times too small | 0.35 L | 0.47 L |
| L is taken 10 times too big | 1.67 L | 2.23 L |

> [!CAPTION] Table 9. What a mistake costs, as a part of L. In half of our 140 layers the whole net gain at the end of the training is more than 2.6 L.

Too big costs more than too small, above all when the mistake is big. The measurements say the same. With an $\textcolor{#2a78d6}{L}$ that is 2 times too big or too small the 140 layers still have a score of 93%. With one that is 10 times too small it is 73%, but with one that is 10 times too big only 20%.

## All values

| Task | $N$ | $n$ | Loss | ${c \cdot \text{Change}^{\,2}}$ | $\textcolor{#eb6834}{F}$ | $\textcolor{#2a78d6}{L}$ | $d_{\text{best}}$ | Green line | Score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Made-up data | 4 | 4 | 1.52 | 0.000141 | 1.41 | 0.0152 | 0.23 | 0.25 | 100 |
| Made-up data | 16 | 16 | 0.86 | 0.00111 | 11.1 | 0.0086 | 0.12 | 0.17 | 94 |
| Made-up data | 64 | 64 | 0.212 | 0.00391 | 39.1 | 0.00212 | 0.06 | 0.10 | 78 |
| Images, Adam | 4 | 4 | 0.543 | 0.0000374 | 0.0374 | 0.00163 | 0.24 | 0.30 | 99 |
| Images, Adam | 16 | 16 | 0.401 | 0.000074 | 0.074 | 0.0012 | 0.18 | 0.17 | 100 |
| Images, Adam | 64 | 64 | 0.394 | 0.000141 | 0.141 | 0.00118 | 0.14 | 0.14 | 100 |
| Images, SGD | 4 | 4 | 0.561 | 0.0000415 | 0.0415 | 0.00168 | 0.24 | 0.22 | 100 |
| Images, SGD | 16 | 16 | 0.398 | 0.0000443 | 0.0443 | 0.00119 | 0.21 | 0.12 | 93 |
| Images, SGD | 64 | 64 | 0.347 | 0.0000518 | 0.0518 | 0.00104 | 0.19 | 0.12 | 85 |
| Text | 4 | 4 | 3.99 | 0.000192 | 1.92 | 0.012 | 0.20 | 0.23 | 100 |
| Text | 16 | 16 | 3.31 | 0.000114 | 1.14 | 0.00992 | 0.22 | 0.29 | 94 |
| Text | 64 | 64 | 2.97 | 0.000143 | 1.43 | 0.0089 | 0.20 | 0.23 | 96 |

> [!CAPTION] Table 10. The 12 layers of Figure 11, to check the formula with a calculator. The power p is 4 for made-up data and text and 3 for images. The share is 0.01 for made-up data and 0.003 for images and text. The green line and the score (in %, at the end of the training) come from the trainings. Everything else is calculated without them. Only the two shares were chosen with these layers.
