# Experiment 026: forgetting calculated from the weights of the network

## Context

When growingnn adds neurons to a layer, the new neurons are copies of old ones, and every copy is changed a little. The size of this change is the **difference d**. With a bigger difference the network learns more, but it also forgets more. [Experiment 022](/experiments/experiment-022-learn-more-and-forget-less) (how to add neurons that learn more and forget less) found how both depend on d. But to get the forgetting, growingnn has to run the whole network on examples of the data set, for every layer that could grow. This is slow in big networks.

A user of growingnn has some network that we do not know. We want to look at this network and say at once how to grow it. So we ask: **can we calculate the forgetting from the weights alone, without data, without training and without running the network?**

**Yes.** [The best formula we found](#the-best-formula-we-found) needs only the weights of the network.

**What came out:**

- **The formula is almost as good as running the network.** Its differences have a mean score of **[[chosen_mean]]%**, where 100% is the best difference of every network. Running the whole network on examples gives [[whole_mean]]%, and measuring nothing gives [[nothing_mean]]%.
- **It is the last of many ideas.** We tried [[version_count]] versions of four simpler ideas, then runs on random inputs, [[strength_count]] strengths of forgetting and [[weight_version_count]] ways to calculate the change from the weights ([what we tried](#what-did-we-try)).
- **It has limits.** It is weak for pictures, and it does not work for a network with one output ([where is it weak?](#where-is-it-weak)).

> [!WARNING] **Core change without an experiment that shows it is better.** growingnn already adds neurons with a calculated difference by default, with the formula of Experiment 022, which runs the whole network on 100 examples. This was compared with the earlier way only on CIFAR-10: better when the search chooses the actions, but worse with the same actions. On text there was only one quick check, without a clear difference. The new formula of this report is **not in growingnn yet**, and no growing run has tested it. Evidence so far: only the saved small networks of Experiment 022. Needed before it replaces the old one: the same growing runs with both formulas, on CIFAR-10 and on text, with several seeds.

## The best formula we found

We tried several options for the strength of forgetting F ([all of them](#what-did-we-try)). **This is the best one we have found so far:**

$$\boxed{\;\; F = \frac{D}{4} \cdot \frac{\text{loss}}{\ln K} \;\;}$$

The strength of learning L stays as in Experiment 022:

$$L = \frac{n \cdot \text{loss}}{150 \cdot N}$$

Together they give the best difference, the one that every new copy should get. The loss is in both, so it cancels out:

$$\boxed{\;\; d_{\text{best}} = \left(\frac{L}{4 \cdot F}\right)^{1/4} = \left(\frac{n \cdot \ln K}{150 \cdot N \cdot D}\right)^{1/4} \;\;}$$

### Why this formula?

The simplest option was $F = C^2$, where C says by how many percent the outputs change. We compared both on the two types of tasks:

| Mean score | $F = C^2$ | $F = \frac{D}{4} \cdot \frac{\text{loss}}{\ln K}$ |
| --- | --- | --- |
| Regression tasks | **[[squared_regression]]%** | [[chosen_regression]]% |
| Classification tasks | [[squared_classification]]% | **[[chosen_classification]]%** |
| **Mean** | [[squared_mean]]% | **[[chosen_mean]]%** |

> [!CAPTION] Table 1. The mean score of the two formulas for F. 100% is the best difference of every network. The better one of each row is bold.

**We use the formula on the right for all tasks.** In regression it is only [[squared_better]] points worse, but in classification it is [[squared_worse]] points better. So one formula is enough, and we do not need a separate one for each type of task.

### What the letters mean

| Letter | What it is | Where it comes from | When it is bigger |
| --- | --- | --- | --- |
| $n$ | how many neurons we add | we choose it | the best difference is bigger |
| $N$ | how many neurons the layer has now | the network | the best difference is smaller |
| $K$ | how many outputs the network has: the number of classes, or of words. $\ln K$ is the loss of a network that only guesses | the network | the best difference is bigger |
| $D$ | how much the outputs change in a small test, where the copies differ by 0.1 | [calculated from the weights](#how-d-is-calculated) | the best difference is smaller |
| loss | how wrong the answers of the network are | the training so far | no effect, it cancels out |
| 150 | a fixed number for how much new neurons learn | Experiment 022, the same for every network | |

> [!CAPTION] Table 2. Every letter of the formulas. All of them are known before the layer grows.

> [!NOTE] **In words.** The formula weighs two things. New neurons **learn** more when there are many of them for every old one: this is $n / (150 \cdot N)$. And the network **forgets** more when a change of the copies moves its outputs a lot: this is $D / \ln K$. The best difference is where learning minus forgetting is largest.

### How to use it

1. Read N and K from the network, and choose n.
2. Calculate D from the weights ([four steps](#how-d-is-calculated)).
3. Put them into the formula. The result is d.
4. Copy the neurons, and change every copy by a random amount, d times as long as its weights.

**An example.** A text network has a layer with N = [[example_neurons]] neurons and gets n = [[example_added]] more. It chooses between K = 1,024 words, so ln K = [[example_ln]]. Its weights give D = [[example_change]]:

$$d_{\text{best}} = \left(\frac{[[example_added]] \cdot [[example_ln]]}{150 \cdot [[example_neurons]] \cdot [[example_change]]}\right)^{1/4} = [[example_difference]]$$

So every copy is changed by [[example_percent]]% of the length of its weights.

The formula needs no data, no training and no run of the network, and still its score is close to that of running the whole network ([[whole_mean]]%). [Where the formula comes from](#where-does-the-formula-come-from) is shown after what we tried.

## Setup

### What the formula may use

| What | Used |
| --- | --- |
| N, n and K | yes |
| Weights, biases and activations of the network as it is now | yes |
| The loss so far | allowed, but it cancels out |
| Examples of the data set, or their means and spreads | **no** |
| Any run of the network, also on random numbers | **no** |
| Any training or measurement after the change | **no** |

> [!CAPTION] Table 3. The inputs of the formula. All of them are known before the layer grows.

### The networks and the score

We trained nothing new. We use [[network_count]] saved networks of Experiment 022, where many differences were tried in every network and each one was trained on.

| | Regression | Classification |
| --- | --- | --- |
| The answer is | [[regression_outputs]] numbers | one of 10 classes or 1,024 words |
| Data | made-up numbers | pictures (Fashion-MNIST) and text (TinyStories) |
| Small networks, one hidden layer | [[regression_small]] layers | [[classification_small]] layers |
| Deeper networks, up to 8 hidden layers | [[regression_deeper]] kinds | [[classification_deeper]] kinds, among them residual, convolutional and transformer networks |

> [!CAPTION] Table 4. The networks that the formula is checked on.

The **score** of a difference is its gain (learning minus forgetting) in % of the best gain in that network. As in Experiment 022, learning is counted from exact copies in the score. In a mean score small and deeper networks count the same, and so do regression and classification.

## What did we try?

We kept the learning of Experiment 022 and looked only for a better way to get the forgetting. This took four steps.

### 1. Where can we see the forgetting?

First we looked at places before the end of the network: at the layer that grows, and at the layers after it.

![Bars with the scores of all ways to see the forgetting, in small and in deeper networks](/assets/experiments/026-what-we-tried.png)

> [!CAPTION] Figure 1. The mean score of every idea in the small (left) and in the deeper networks (right). Gray: ways that need examples. Light purple: ways that need no data. Dark purple: the final formula. Every way but the last one got one fitted number, the best one for the small networks. So the right side shows if it still works in bigger networks.

[[table_of_the_ideas]]

> [!CAPTION] Table 5. The ideas of Figure 1. Where we tried several versions of an idea, this is the best one, so its score is a bit too friendly.

**Answer: at the layer that grows we see only a part of the forgetting.** No idea that stays there is as good in deeper networks as the whole network.

- **Looking further into the network helps in classification.** Right after the growing layer the score is [[look_0]]%, one layer later [[look_1]]%, two layers later [[look_2]]%, and at the answers [[look_end]]%. In regression one layer is enough ([[look_numbers_1]]%, the same as at the answers).
- **The weights alone, without the bend of the activation,** are good enough in small networks, but clearly worse in deeper ones.
- **Random inputs can replace the examples.** When the whole network runs once on random inputs, the score in deeper networks is [[random_deeper]]%, as good as with examples. But the whole network still has to run.
- **The small run** was our first formula without data: only the growing layer and the next one run, on 100 random inputs.

### 2. How strong is the forgetting?

The small run gives C, the change of the output of the next layer in percent. To get the strength of forgetting F from it, we compared [[strength_count]] formulas:

[[table_of_the_strengths]]

> [!CAPTION] Table 6. The mean score of every formula for F, with the change C of the small run. A letter k is a fitted number: the best one for all networks, given in the last column.

**Answer: the network forgets a part of its loss, and this part grows with C².** Without the loss the score falls, and without C it falls much more in deeper networks. The best formulas need a fitted number (5/3 or 2). This was still a weak point: we could not explain this number.

### 3. Can we calculate the change without any run?

The small run adds the neurons and runs two layers. For a formula we want only the weights. So we replaced the random inputs by bell curves, whose middle and spread we calculate from the weights. We tried [[weight_version_count]] versions. These show what matters, all with F = 5/3 · loss · C²:

[[table_of_the_weights]]

> [!CAPTION] Table 7. The mean score when the change C is calculated from the weights. The last three calculations are simpler ones, in which the neurons also move independently. The small run is here for comparison. Its score is not exactly that of Table 6, because here the ten draws of random inputs are averaged first.

**Answer: yes, when we follow the change through all later layers.** This is almost as good as the small run. It matters that every neuron is counted for itself, that neurons with the same inputs move together, and that the inputs come from the weights of the layer before.

### 4. Can we get rid of the fitted number?

Yes. A classifier turns its outputs into probabilities, and mathematics says how much these move. This gives the 1/4 and the ln K of the final formula, and the 5/3 is gone. The next sections show where this formula comes from, how to calculate D, and [how it compares with the earlier ones](#is-it-as-good-as-running-the-network).

## Where does the formula come from?

### Learning and forgetting

Experiment 022 found these two functions of d:

$$\begin{aligned}
\text{learning}(d) &= L \cdot \ln\frac{d}{d_0} \\[8pt]
\text{forgetting}(d) &= F \cdot d^{\,4}
\end{aligned}$$

**L** is the strength of learning and **F** the strength of forgetting. $d_0$ is the difference where the learning starts. We do not need it. We keep the learning exactly as it was:

$$L = \frac{n \cdot \text{loss}}{150 \cdot N}$$

The strength of forgetting is new:

$$F = \frac{D}{4} \cdot \frac{\text{loss}}{\ln K}$$

- **D / 4:** a classifier turns its outputs into probabilities. When the outputs change a little, the (square roots of the) probabilities change by a quarter of it, both squared. This is mathematics, not a fitted number.
- **loss / ln K** says how unsure the network is. Near 0 it is sure: a small change of the outputs hardly moves the probabilities. At 1 it only guesses, and the probabilities move a lot. This part is an estimate, because the exact value would need examples.

### The best difference

Learning minus forgetting is largest where both rise equally fast, so where their derivatives are equal:

$$\begin{aligned}
\frac{L}{d} &= 4 \cdot F \cdot d^{\,3} \\[8pt]
d^{\,4} &= \frac{L}{4 \cdot F} = \frac{n \cdot \text{loss}}{150 \cdot N} \cdot \frac{\ln K}{D \cdot \text{loss}} \\[8pt]
d_{\text{best}} &= \left(\frac{n \cdot \ln K}{150 \cdot N \cdot D}\right)^{1/4}
\end{aligned}$$

The loss stands above and below the line, so it cancels out.

## How D is calculated

The small test asks: how much would the outputs change if every neuron got copies that differ by d = 0.1? We do not make these copies. We calculate what they would do.

### Step 1: what comes into a neuron

The activation f gets a sum z in every neuron. For different inputs z is different, and its values form a bell curve. For neuron i its middle $m_i$ and its spread $s_i$ are

$$m_i = b_i + \sum_j w_{ij} \cdot \mu_j \qquad\qquad s_i^{\,2} = \sum_j w_{ij}^{\,2} \cdot \sigma_j^{\,2}$$

- $w_{ij}$ are the weights of the neuron and $b_i$ is its bias.
- $\mu_j$ and $\sigma_j$ are the middle and the spread of input j. They come from the weights of the layer before.
- For the first layer we do not know the data. There we assume a middle of 0 and a spread of 1, or equally likely words.

### Step 2: what two copies do

One copy moves z up by δ, the other one down by δ. The size of δ is 0.1 times the length of the weights of the neuron, times the size of its inputs. Most of the two moves cancels. What is left is

$$g_i = \frac{f(z + \delta) + f(z - \delta)}{2} - f(z)$$

This is 0 where the activation is a straight line. Copies forget only where the activation bends.

### Step 3: what reaches the outputs

$$\Delta_k = \sum_i v_{ki} \cdot g_i$$

$\Delta_k$ is the change of output k, and $v_{ki}$ is the weight from neuron i to output k. With more layers in between, the change is passed on through their weights and activations in the same way.

### Step 4: D

$$D = 100^2 \cdot \frac{1}{K} \sum_k E\big[(\Delta_k - \bar\Delta)^2\big]$$

- $\bar\Delta$ is the mean change of all outputs. We take it away, because it does not matter: when all outputs rise by the same amount, the probabilities stay the same.
- E is the mean over the bell curves of Step 1. It is calculated, not measured.
- $100^2$ turns parts into percent.

In residual, convolutional and transformer networks we follow the change only to the next layer. There D is the relative change of that layer times the size of the outputs, which comes from the weights of the last layer.

## Does the forgetting fit the measurements?

We take 12 small layers of Experiment 022: 4, 16 and 64 neurons that are doubled, in all four tasks. The dots are its measurements. The formula knows nothing about them.

![Measured learning and forgetting in 12 layers, with the learning function of Experiment 022 and the new forgetting](/assets/experiments/026-new-lines-in-12-layers.png)

> [!CAPTION] Figure 2. Layers of 4, 16 and 64 neurons (rows) in four tasks (columns), at the end of the training. Blue dots: how much lower the loss is than that of the same network without new neurons. Orange dots: the forgetting. Black: the learning function of Experiment 022. It starts at the loss of exact copies, which is often a bit worse than no new neurons. Thin black line at 0: no new neurons. Dashed: its forgetting, which needs the whole network. Purple: the new forgetting, from the weights. Above every picture is F before and now. The dots are the mean of 100 networks (30 for text). These networks were not saved, so D comes from [[fewest_networks]] to [[most_networks]] other networks of the same kind.

**Answer: the shape is right, the height only in part.** In [[fits]] of the 12 layers F is less than 2 times away from the measured one. For made-up data and text with 4 and 16 neurons the purple line lies close to the dashed one. For pictures it is too high, up to [[highest]] times. For made-up data with 64 neurons it is [[lowest]] times too low.

A likely reason for the pictures: neighbouring pixels change together, and the formula assumes that all inputs are independent. In these networks the real spread inside the neurons is about twice the calculated one.

## Is the best difference right?

![Measured learning and forgetting in 12 layers, with the best difference from the measurements, from the formula before and from the new formula](/assets/experiments/026-best-place-in-12-layers.png)

> [!CAPTION] Figure 3. The layers of Figure 2, with the same dots. Green line: the best difference from the measurements. Dashed black line: the formula of Experiment 022, with the whole network. Purple line: the new formula, from the weights. The numbers above each picture are the places of the three lines.

**Answer: close enough.** The purple lines reach a score of [[twelve_low]]% to [[twelve_high]]%, [[twelve_mean]]% in the mean ([[twelve_before]]% with the whole network). Errors in F count little, because the best difference takes the fourth root: with an F that is 16 times too high, d is only 2 times too small. But the error has a direction: in [[too_small]] of the 12 layers the difference is more than a fifth too small.

**The best difference does not mean that adding neurons pays.** In [[not_paying]] of the 12 layers, with 64 neurons for images (Adam) and text, the blue dots at the green line are below the black line: the network ends worse than without new neurons. [Experiment 025](/experiments/experiment-025-adding-neurons-learning-and-forgetting) (adding neurons, their learning and their forgetting) looks at why.

## Is it as good as running the network?

Now all networks, over their whole training.

![Bars with the mean score of six ways to get the forgetting, for regression and for classification](/assets/experiments/026-scores.png)

> [!CAPTION] Figure 4. The mean score in regression (left) and in classification (right). Purple: the new formula. Gray: the whole network, which needs examples. Light: other ways that need no data.

[[table_of_the_versions]]

> [!CAPTION] Table 8. The mean score of the most important ways to get F, in %. C is the relative change of all outputs in percent, from the same steps without taking the mean change away. Small run: the first formula without data, 5/3 · loss · C² with the C of the small run. Nothing measured: the same F for all layers. The last column is a check on the older networks of Experiment 022, on which nothing was chosen.

**Answer: almost.** The new formula loses [[behind_whole]] points against the whole network, and of the ways in Table 8 that need no data it has the best mean score. Only one run of the whole network on random inputs was a bit better in deeper networks ([Table 5](#1-where-can-we-see-the-forgetting)).

- **It works for both kinds of tasks.** $C^2$ alone is [[squared_better]] points better in regression, but [[squared_worse]] points worse in classification.
- **It needs no fitted factor in F.** The same calculation with 5/3 · loss · C² is [[before_behind]] points behind. This lead could still be chance: with other layers of the same kinds it would be between [[lead_low]] and [[lead_high]] points.
- **loss / ln K helps in classification** ([[unsure_helps]] points). In regression it costs [[unsure_costs]] points.

## Where is it weak?

[[table_of_errors]]

> [!CAPTION] Table 9. How many times F is too high or too low against the measured one, in the middle network. The third seed was trained only for this check, so it has no score.

- **Deeper regression networks:** F is too low in all [[deeper_regression_count]] of them, so the difference is too big. Their score is still good ([[deeper_regression_score]]%), because the gain is flat around the best difference.
- **The unit of the answers in regression:** D depends on it. With answers in centimeters in place of meters D is 10,000 times bigger, and the best difference 10 times smaller. We see it in our networks: the answers have a spread of about 3 in the small ones and about 1 in the deeper ones, so D is about 9 times smaller there. This is why F fits in the small networks and is too low in the deeper ones. In classification there is no such unit.
- **Regression with one output does not work.** Then ln K = 0 and there is no mean change to take away. Our regression networks have [[regression_outputs]] outputs. In regression ln K also has no meaning of its own, so there the formula gives good differences, but we cannot explain it.
- **Inputs that are very different** from a middle of 0 and a spread of 1 give a wrong D in the first layer.

## Summary

### What did not work?

Looking only at the growing layer, or only at the weights without the bend of the activation. Both miss a part of the forgetting in deeper networks. In classification it helps to follow the change through the later layers.

### What does it cost to leave out the data?

[[behind_whole]] points of score: [[chosen_mean]]% in place of [[whole_mean]]%.

### Is one formula enough?

For classification, yes. For regression it gives good differences in our networks, but it depends on the unit of the answers, and with one output it does not work.

### What is missing?

The formula still has to go into growingnn, for every kind of network a user can bring, with a rule for one output. Then it has to be tested against the formula of Experiment 022 in growing runs.

### The best formulas we found so far

$$\begin{aligned}
\text{strength of learning:} \quad & L = \frac{n \cdot \text{loss}}{150 \cdot N} \\[10pt]
\text{strength of forgetting:} \quad & F = \frac{D}{4} \cdot \frac{\text{loss}}{\ln K} \\[10pt]
\text{best difference:} \quad & \boxed{\; d_{\text{best}} = \left(\frac{n \cdot \ln K}{150 \cdot N \cdot D}\right)^{1/4} \;}
\end{aligned}$$

We use them for all tasks. They need only the weights, N, n and K: no data, no training and no run of the network. Their mean score is [[chosen_mean]]% ([what every letter means](#what-the-letters-mean)).
