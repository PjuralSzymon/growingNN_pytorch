# Experiment 023: the difference rule in the other ways to grow

> **Unpublished report.** Written on 22 December 2026 and kept as this one file for later: it is not on the website. Every figure was replaced by a table with its numbers. The experiment scripts, their tests, the generator of this report and its charts are not in the repository, so these numbers can only be made again by writing and running the experiments again.

## Context

In this report a trained network grows in several ways: a layer gets new neurons, a convolution gets new channels, a kernel gets bigger, and a new layer or a new block is put in.

[Experiment 022](../../website/content/experiments/experiment-022-learn-more-and-forget-less.md) looked at one of these ways: new neurons that are copies of old ones. The copies must differ a little, by a **difference d**. With a bigger d the network learns more from its new neurons, but it also forgets more of what it knew. Learning grows like a logarithm of d and forgetting like $d^4$, and the best difference is where both are equally steep:

$$d_{\text{best}} = \left(\frac{L}{4 \cdot F}\right)^{1/4} = \left(\frac{n \cdot \text{loss}}{600 \cdot N \cdot \text{Change}^{\,2}}\right)^{1/4}$$

> **In words.** N old neurons get n new ones. The loss says how wrong the answers of the network are before it grows. The Change says by how many percent its answers move in a small test with d = 0.1. $L$ is the strength of learning of the layer and $F$ its strength of forgetting: Experiment 022 explains both.

Every other way to grow also has a size of its change at the start. A new channel can be read with zeros or with small random weights. The new places of a bigger kernel can start with zeros or with random numbers. So we ask four questions:

1. Does the rule give a better start for new channels of a convolution, and for new neurons?
2. Does it say how much a convolution layer should change when it gets a bigger kernel, a new layer or a new block?
3. Does it say how many neurons or channels to add?
4. Does the gain of a better start stay when the training after the growth is much longer?

> **The result in short.** The rule needs a learning that grows with the size of the change. New channels, a bigger kernel and a new layer (in the path or next to it) do not have it: they learn as much from zero, and with zero they forget nothing. So zero is their best size, and growingnn already starts them at zero (AddResLinearLayer is also offered with a second start that is not zero). Where a bigger start does learn more, it is mostly a head start. A new residual block that starts with a size of 1 to 2 has gained 2 to 3 times as much after 500 steps as one that starts at zero, which is how DuplicateBlock starts it, but after 8,000 steps a block of size 1 has no lead left. Copied neurons with every difference from 0.03 to 0.5 give the same loss after a training that is 16 times as long: only exact copies, which never learn, and a difference of 1 are still worse. The number of new units lasts: in a layer of 8 neurons a bigger growth still gains more after the long training. Their kind lasts at least longer: where the network trains with Adam, new channels of a convolution are still ahead of copies with the calculated d after the long training, though in one of the two networks this lead is shrinking. After the usual, short training three more things came out. New neurons and channels that nothing reads gain more than copies with the calculated d in 8 of 9 kinds of network. In the dense networks that train with Adam the gain of a layer grows with the logarithm of its size. And a layer that grows several times ends best when it takes one big step early. Nothing was changed in growingnn: the last section says what we would test there.

> **How strong the evidence is.** All networks are small and train for a few thousand steps on a processor. Sections 1 to 6 measure the gain after a short training, 100 to 750 steps after the growth. Only the block of Section 5 also trains for 2,000 and 8,000 steps, and the paths of Section 6 have 3,000 to 5,000 steps. Section 7 trains 16 times as long, in a layer of 8 units and, for one question, in a layer of 32 neurons. Each number of Sections 1 to 6 is a mean of 6 to 20 networks, each number of Section 7 of 6, and it comes with its standard error (±). A difference that is smaller than about two errors is not a result.

## Setup

### The ways to grow

Each way to grow gets one number: the **size d** of its change at the start. With d = 0 the network gives exactly the same answers as before it grew. We write **unit** for a neuron of a dense layer or a channel of a convolution.

| Way to grow | What is added | What the size d is | growingnn today |
| --- | --- | --- | --- |
| **Copies** | Every new unit is a copy of an old one, and the next layer reads each copy with an equal part of the old weight. | Every copy gets a random change, d times as long as its weights. The changes of the copies of one unit add up to zero. | AddNeurons, with the calculated d |
| **New units** | Units with new random weights. | The weights that read them are random, and d times as long as the weights that read an old unit. With d = 0 nothing reads the new units yet. | WidenConv (channels), with d = 0 |
| **Unread copies** | Copies of old units that nothing reads yet. | Every copy gets a random change, d times as long as its weights. Nothing is forgotten with any d. | not used |
| **Bigger kernel** | A kernel of 3×3 becomes 5×5. | The new places are random, and d times as long as the old kernel. | WidenConv (kernel), with d = 0 |
| **New layer** | A convolution that passes on what it gets. | It gets a random change, d times as long as its weights. | AddSeqConvLayer, with d = 0 |
| **Residual layer** | One more convolution or linear layer next to an old one, without a BatchNorm. It reads what the layer before computed, and its output is added to the output of the old one. | Its weights are random, and d times as big as those of a new layer of PyTorch. | AddResConvLayer, with d = 0. AddResLinearLayer has two starts: d = 0, and a layer that passes on what it reads |
| **New block** | A residual block: a convolution and a BatchNorm, added to what goes past them. The convolution has random weights, or it passes every channel on, as in DuplicateBlock. | The BatchNorm multiplies by d, so with d = 0 the block adds nothing. | DuplicateBlock, with d = 0 |

> Table 1. The ways to grow of this report. The length of a list of numbers is the root of the sum of their squares. The last column says which action of growingnn starts in this way. AddSeqLinearLayer, the new layer of a dense network, was not measured.

### The networks

A row of the next table is a **kind of network**. Every kind is trained several times with other random numbers, and each of these is one **network**.

| Network | What it learns | How it is built | Trained with | Steps before and after it grows | Networks for each layer |
| --- | --- | --- | --- | --- | --- |
| Made-up data, Adam | the numbers that a bigger random network gives | one hidden layer, tanh | Adam, 0.01 | 3,000 and 100 | 20 |
| Images, Adam | which kind of clothes is in a picture | one hidden layer, ReLU | Adam, 0.001 | 9,000 and 550 | 8 |
| Images, SGD | the same | the same | SGD, 0.01 | 6,000 and 400 | 8 |
| Text, Adam | the next piece of a text | one hidden layer, GELU | Adam, 0.01 | 6,000 and 750 | 6 |
| Convolution, Adam | which kind of clothes is in a picture | convolution, ReLU, pooling, convolution, ReLU, mean of every channel, linear | Adam, 0.002 | 1,500 and 400 | 6 to 10 |
| Convolution, SGD | the same | the same | SGD, 0.05 | 1,500 and 400 | 6 |
| Convolution with BatchNorm, SGD | the same | the same, with a BatchNorm after each convolution | SGD, 0.05 | 1,500 and 400 | 6 to 10 |
| Residual, SGD | what is in a small colour picture | convolution, BatchNorm, ReLU, one residual block, mean of every channel, linear | SGD, 0.05 | 2,000 and 500 | 6 to 10 |
| Residual, Adam | the same | the same | Adam, 0.003 | 2,000 and 500 | 6 to 10 |
| Dense, Adam | which kind of clothes is in a picture | one hidden layer, ReLU | Adam, 0.001 | 3,000 and 500 | 6 |
| Dense, SGD | the same | the same | SGD, 0.01 | 3,000 and 500 | 6 |
| Dense with two hidden layers, Adam | the same | two hidden layers, ReLU | Adam, 0.001 | 3,000 and 500 | 10 |
| Dense with two hidden layers, SGD | the same | the same | SGD, 0.01 | 3,000 and 500 | 10 |

> Table 2. The networks. The first 4 are the dense networks of Experiment 022, and the layer that grows is their hidden layer. In the convolution and residual networks the channels of the first convolution grow. The residual network is the one that the CIFAR-10 regression of growingnn starts from. The dense networks at the end have a shorter training: those with one hidden layer are used in Sections 4 and 6, and those with two hidden layers in Section 5 only. SGD always has a momentum of 0.9. The pictures are Fashion-MNIST, and for the residual network CIFAR-10 at half its size. The loss is always measured on data that the network does not train on. In the task with made-up data one seed draws the network and the network that made the data, so the neurons of the network start in the direction of the first neurons of the one that made the data. We saw this after the runs, and the same holds for Experiment 022.

### What is measured

Every network goes through the steps of Experiment 022. It is trained, and then it grows in every way and with every size, each time in its own copy. Right after the growth we measure the **forgetting**: the squared Change of the answers, as in Experiment 022. Then every copy trains on, and so does the network that did not grow. The loss is measured at ten moments of this training, at equal distances, and the loss at the end is the mean of the last three. The **gain** is how much lower the loss of the grown network is at the end than the loss of the network that did not grow. We give it in % of the loss before the growth, so that networks with different losses can be compared. A gain of 2% means: the loss is lower by 2% of what it was.

Copies also grow with the difference that the formula above calculates for them.

In a network with a BatchNorm the statistics of the BatchNorm are measured again after the growth, and every loss and every Change is measured with them. Only the formula measures its own Change before that, because this is what AddNeurons does.

## 1. Does forgetting grow like $d^4$ everywhere?

**What we check.** The formula has a 4 because forgetting grows with the fourth power of d. Is that so for the other ways to grow?

| Way to grow | Layers | Size 0.03 | Size 0.1 | Size 0.2 | Size 0.3 | Size 0.5 | Size 1 | Power |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| copies | 56 | 0.00773 | 0.504 | 5.16 | 19.2 | 91.8 | 605 | 3.4 |
| new units that are read | 56 | 0.516 | 5.72 |  | 50.4 |  | 454 | 2.0 |
| bigger kernel | 6 | 14.3 | 160 |  | 1,530 |  | 7,060 | 2.0 |
| new layer | 6 | 31.7 | 362 |  | 2,670 |  | 10,100 | 1.9 |
| new block | 4 | 0.392 | 4.35 |  | 39.2 |  | 423 | 2.0 |

> Table 3. Forgetting (the squared Change of the answers, in %²) at every size of the change. Every number is the typical value of the layers that grew in this way: their geometric mean, with every layer as a mean of its networks. An empty place was not measured. The last column is the power: forgetting grows like the size to this power, as a mean of the layers, between the sizes 0.03 and 0.3.

**Answer: no. Only copies forget like $d^4$. All other ways forget like $d^2$.** The measured power is 3.4 for copies, and 1.9 to 2.0 for the other ways. For copies it is 3.0 to 3.9 in the single kinds of network: near 4 in the dense networks with tanh and GELU, and near 3 in the dense networks with ReLU. Unread copies are not in the table, because they forget nothing. A residual layer is not in it either: the power of the residual convolution is 2.0.

The reason is the one of Experiment 022. The changes of the copies of a unit add up to zero, so their first effect on the answers cancels out, and only the second one is left. A change that is added to zeros has nothing to cancel with. Its first effect stays, the answers change in proportion to d, and their squared Change grows like $d^2$.

So the rule can be written for every way to grow. With forgetting ${F \cdot d^{\,p}}$ the same steps as in Experiment 022 give:

$$d_{\text{best}} = \left(\frac{L}{p \cdot F}\right)^{1/p}$$

- $L$ is the strength of learning: how much the gain grows when d gets bigger.
- $F$ is the strength of forgetting.
- $p$ is the power of forgetting: 4 for copies, 2 for all other ways.

But this formula is only right when learning grows with d. If the network learns as much with every d, then $L$ is zero, and the best d is zero. So the next sections ask for every way to grow: does its gain rise with its size?

### Copies: learning and forgetting side by side

**What we check.** Experiment 022 rests on two shapes. With a bigger difference d copies learn more, like a logarithm of d, and they forget more, like $d^4$. Do copies show both shapes in the networks of this report, also the copied channels of a convolution? **Learning** is counted as in Experiment 022: how much more the network has gained after the training with the difference d than with exact copies, which bring nothing new. **Forgetting** is the squared Change of the answers right after the growth.

| Network | What | d = 0.03 | d = 0.1 | d = 0.2 | d = 0.3 | d = 0.5 | d = 1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Made-up data, Adam | learning | +2.8 ± 0.1 | +8.5 ± 0.2 | +11.3 ± 0.2 | +11.8 ± 0.3 | +7.0 ± 0.3 | −50.5 ± 1.9 |
| Made-up data, Adam | forgetting | 0.0182 | 1.99 | 24.1 | 89.5 | 381 | 1,740 |
| Images, Adam | learning | +0.8 ± 0.1 | +1.0 ± 0.1 | +1.3 ± 0.1 | +1.6 ± 0.1 | +2.0 ± 0.1 | +2.3 ± 0.2 |
| Images, Adam | forgetting | 0.0116 | 0.404 | 3.12 | 10.4 | 47.8 | 406 |
| Images, SGD | learning | +0.8 ± 0.1 | +1.0 ± 0.1 | +1.3 ± 0.1 | +1.4 ± 0.2 | +1.5 ± 0.1 | +1.0 ± 0.1 |
| Images, SGD | forgetting | 0.00691 | 0.267 | 2.12 | 7.10 | 32.9 | 262 |
| Text, Adam | learning | +0.3 ± 0.0 | +0.9 ± 0.0 | +1.5 ± 0.0 | +1.8 ± 0.0 | +1.9 ± 0.0 | +0.8 ± 0.0 |
| Text, Adam | forgetting | 0.00572 | 0.687 | 10.1 | 45.6 | 267 | 1,990 |
| Convolution, Adam | learning | +0.0 ± 0.0 | +0.0 ± 0.0 | −0.0 ± 0.0 | −0.1 ± 0.1 | −0.3 ± 0.2 | −1.3 ± 0.5 |
| Convolution, Adam | forgetting | 0.162 | 7.87 | 71.7 | 238 | 884 | 3,370 |
| Convolution, SGD | learning | −0.2 ± 0.2 | −0.0 ± 0.2 | +0.5 ± 0.3 | +0.3 ± 0.4 | +0.4 ± 0.5 | −2.9 ± 2.1 |
| Convolution, SGD | forgetting | 0.268 | 13.0 | 120 | 505 | 1,710 | 5,450 |
| Convolution with BatchNorm, SGD | learning | +1.1 ± 0.3 | +1.6 ± 0.3 | +1.8 ± 0.3 | +2.2 ± 0.4 | +2.6 ± 0.4 | +1.8 ± 0.6 |
| Convolution with BatchNorm, SGD | forgetting | 0.0810 | 6.53 | 56.6 | 180 | 803 | 4,390 |
| Residual, SGD | learning | +0.9 ± 0.1 | +1.3 ± 0.1 | +1.7 ± 0.1 | +1.9 ± 0.1 | +2.1 ± 0.1 | +1.8 ± 0.1 |
| Residual, SGD | forgetting | 0.0235 | 1.79 | 20.4 | 71.5 | 291 | 1,230 |
| Residual, Adam | learning | +0.5 ± 0.1 | +0.8 ± 0.1 | +1.1 ± 0.1 | +1.2 ± 0.1 | +1.5 ± 0.2 | +1.5 ± 0.2 |
| Residual, Adam | forgetting | 0.194 | 11.1 | 82.6 | 225 | 628 | 1,630 |

> Table 4. Copies in a layer that doubles, at every difference d. Learning is in % of the loss before the growth, and the ± is its standard error over the networks. Forgetting is the squared Change, in %². Mean of the layers with 4 to 64 neurons in the first four networks, and of the layers with 4 and 8 channels in the convolution and residual networks. These are the copies of Tables 5 and 7, shown in another way.

**Answer: in 7 of the 9 kinds of network, yes. In the two convolution networks without a BatchNorm copies learn nothing with any d.**

- **Learning rises with d and then flattens** in the four dense networks and in the three convolution networks with a BatchNorm (the residual networks have one). In each of them it is clearly higher at d = 0.3 than at d = 0.03. It is highest at a d of 0.3 to 1, and in 5 of the 7 it is clearly lower again at d = 1. In the other 2 it is highest at d = 1, the biggest d here.
- **Like a logarithm, as far as two steps can show.** A logarithm adds the same amount every time d gets about three times as big. From 0.03 to 0.1 and from 0.1 to 0.3 the learning rises by +0.2 to +0.9% of the loss in every step, and in the task with made-up data by +5.7 and +3.3%. This is a weak check: it has only two steps.
- **Forgetting stays small and then grows fast.** From d = 0.03 to d = 0.3, which is 10 times the difference, it grows 900 to 8,000 times in the 9 kinds of network. A fourth power would give 10,000 times, and a third power 1,000 times.
- **Without a BatchNorm the copied channels of a convolution do not learn.** In the two convolution networks without one the learning is not clearly above zero at any d, and their forgetting grows as in the other networks. So there is nothing to weigh against the forgetting there.

So the two shapes of Experiment 022 are there for copied channels too, where the convolution has a BatchNorm. Section 2 asks whether such copies are then the best way to add channels.

## 2. Channels of a convolution: copies or new channels?

**What we check.** A convolution gets as many new channels as it has. Which start gains most: copies with the calculated d, or new channels that nothing reads yet, as growingnn makes them today? And does the gain of a way to grow rise with its size?

| Network | Start | Size 0 | Size 0.03 | Size 0.1 | Size 0.2 | Size 0.3 | Size 0.5 | Size 1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Convolution, Adam | copies | +0.1 ± 0.2 | +0.1 ± 0.2 | +0.1 ± 0.1 | +0.1 ± 0.2 | +0.0 ± 0.2 | −0.2 ± 0.2 | −1.2 ± 0.5 |
| Convolution, Adam | new units | +2.1 ± 0.2 | +2.0 ± 0.2 | +1.7 ± 0.2 |  | +1.4 ± 0.2 |  | +1.2 ± 0.2 |
| Convolution, Adam | unread copies | +0.5 ± 0.1 |  | +0.5 ± 0.1 |  | +0.5 ± 0.1 |  | +1.0 ± 0.2 |
| Convolution, SGD | copies | −1.9 ± 0.6 | −2.0 ± 0.4 | −1.9 ± 0.5 | −1.4 ± 0.5 | −1.5 ± 0.8 | −1.4 ± 0.6 | −4.8 ± 2.2 |
| Convolution, SGD | new units | +0.3 ± 0.2 | +0.4 ± 0.1 | +0.2 ± 0.1 |  | +0.2 ± 0.1 |  | +0.5 ± 0.2 |
| Convolution, SGD | unread copies | −0.7 ± 0.5 |  | −0.6 ± 0.6 |  | −0.5 ± 0.5 |  | −0.3 ± 0.4 |
| Convolution with BatchNorm, SGD | copies | −0.2 ± 0.2 | +0.9 ± 0.4 | +1.4 ± 0.4 | +1.6 ± 0.4 | +2.0 ± 0.4 | +2.4 ± 0.5 | +1.6 ± 0.5 |
| Convolution with BatchNorm, SGD | new units | +2.6 ± 0.4 | +2.8 ± 0.4 | +2.6 ± 0.3 |  | +2.0 ± 0.3 |  | +0.3 ± 0.4 |
| Convolution with BatchNorm, SGD | unread copies | +1.3 ± 0.3 |  | +1.5 ± 0.3 |  | +2.0 ± 0.3 |  | +2.6 ± 0.4 |
| Residual, SGD | copies | +0.1 ± 0.1 | +1.0 ± 0.2 | +1.4 ± 0.2 | +1.8 ± 0.2 | +2.0 ± 0.2 | +2.2 ± 0.2 | +1.8 ± 0.2 |
| Residual, SGD | new units | +2.6 ± 0.1 | +2.6 ± 0.1 | +2.7 ± 0.1 |  | +2.6 ± 0.1 |  | +1.6 ± 0.1 |
| Residual, SGD | unread copies | +1.3 ± 0.2 |  | +1.4 ± 0.2 |  | +1.6 ± 0.2 |  | +1.7 ± 0.2 |
| Residual, Adam | copies | −0.1 ± 0.0 | +0.4 ± 0.1 | +0.7 ± 0.2 | +1.0 ± 0.2 | +1.1 ± 0.2 | +1.4 ± 0.2 | +1.4 ± 0.2 |
| Residual, Adam | new units | +3.3 ± 0.1 | +3.3 ± 0.2 | +3.2 ± 0.2 |  | +3.0 ± 0.1 |  | +2.8 ± 0.2 |
| Residual, Adam | unread copies | +2.5 ± 0.2 |  | +2.5 ± 0.2 |  | +2.7 ± 0.3 |  | +2.9 ± 0.2 |

> Table 5. The gain of a convolution that doubles its channels, at every size of the change at the start, in % of the loss before the growth. Copies: the size is their difference d, and size 0 is exact copies. New units: the size is that of the weights that read the new channels, and size 0 is the start of WidenConv. Unread copies: the size is their difference. Mean of the layers with 4 and 8 channels, and the ± is the standard error over the networks. An empty place was not measured. Below zero the network ends worse than one that did not grow.

| Network | New channels | Copies, calculated d | Exact copies | Copies, best fixed d | New minus copies | New channels win in |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Convolution, Adam | **+2.1 ± 0.2** | +0.1 ± 0.2 (d = 0.19) | +0.1 ± 0.2 | +0.1 ± 0.2 (d = 0.03) | +2.0 ± 0.3 | 10 of 10 |
| Convolution, SGD | **+0.3 ± 0.2** | −1.4 ± 0.8 (d = 0.13) | −1.9 ± 0.6 | −1.4 ± 0.5 (d = 0.2) | +1.7 ± 0.7 | 5 of 6 |
| Convolution with BatchNorm, SGD | **+2.6 ± 0.4** | +1.4 ± 0.4 (d = 0.094) | −0.2 ± 0.2 | +2.4 ± 0.5 (d = 0.5) | +1.2 ± 0.4 | 9 of 10 |
| Residual, SGD | **+2.6 ± 0.1** | +1.8 ± 0.2 (d = 0.18) | +0.1 ± 0.1 | +2.2 ± 0.2 (d = 0.5) | +0.8 ± 0.2 | 10 of 10 |
| Residual, Adam | **+3.3 ± 0.1** | +0.8 ± 0.1 (d = 0.13) | −0.1 ± 0.0 | +1.4 ± 0.2 (d = 1) | +2.5 ± 0.1 | 6 of 6 |

> Table 6. Gains in % of the loss before the growth, as a mean of the layers with 4 and 8 channels. New channels are read with zeros. The d in brackets is the mean calculated d, or the best fixed one. Exact copies have d = 0. The best fixed d is chosen after the training, so it is the most that copies can reach. The last two columns compare new channels with copies that have the calculated d, in the same networks.

**Answer: new channels that are read with zeros gain more than copies with the calculated d in all 5 kinds of network.** In 5 of them the difference is more than two errors. So the start of WidenConv stays as it is. This is after the usual training. Section 7 trains 16 times as long: there new channels are still ahead of copies with the calculated d where the network trains with Adam, and with SGD the two are not clearly apart. The two tables show more:

- **Copies need a difference.** Where copies gain, their gain is near zero with exact copies and rises with d, as in Experiment 022. The formula finds 54 to 81% of what the best fixed d gains. Its d is 3 to 8 times smaller than the best fixed one here: its constant was chosen in dense layers. A small part of this is the BatchNorm: with the statistics measured again, the Change of the formula is smaller, and its d would be 1.2 to 1.7 times bigger.
- **New channels do not need a size.** Their gain is highest when nothing reads them, or it stays about the same up to a size of 0.1. The most that a size adds in any network is 0.3% of the loss, which is within the error there. Reading them with bigger weights only costs: the forgetting grows, and the learning does not.
- **Copies gain nothing in the convolution networks without a BatchNorm**, with any d (Convolution, Adam and Convolution, SGD). In one network we looked at the copies during the training: they did not move apart. We did not measure this in more networks.
- **The convolution network that trains with SGD is at the limit of its learning rate.** Exact copies, which compute what the network computed, end 1.9% of the loss worse there than the network that did not grow (Section 3 says why exact copies change a training). So its row says which start disturbs such a training least, and little about d.

So the rule has nothing to improve here: the best size of new channels is zero, because their learning does not grow with the size.

The rows of unread copies show why new channels are so good. An unread copy forgets nothing, however different it is, so its $F$ is zero, and the rule sets no limit for the difference. The gain of unread copies is highest at d = 1, the biggest d here, where little is left of the channel that was copied: such a copy is nearly a new random channel. So the start of WidenConv is close to where the rule ends when nothing reads the new channels. The difference cannot grow without end: in the dense layers of Section 3, where d goes up to 3, unread copies gain most at a d of 0.3 to 1, and less at 3.

## 3. Neurons of a dense layer: the same question

**What we check.** AddNeurons adds copies with the calculated d. Would new neurons that nothing reads yet be better there too? These are the four tasks of Experiment 022.

| Network | Start | Size 0 | Size 0.03 | Size 0.1 | Size 0.2 | Size 0.3 | Size 0.5 | Size 1 | Size 3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Made-up data, Adam | copies | −0.6 ± 0.0 | +2.2 ± 0.1 | +7.9 ± 0.2 | +10.6 ± 0.3 | +11.1 ± 0.3 | +6.3 ± 0.3 | −51.1 ± 1.9 |  |
| Made-up data, Adam | new units | +12.0 ± 0.3 | +11.6 ± 0.3 | +9.9 ± 0.3 |  | +7.6 ± 0.3 |  | −3.1 ± 0.6 |  |
| Made-up data, Adam | unread copies | +6.7 ± 0.2 |  | +7.7 ± 0.2 |  | +10.7 ± 0.2 |  | +13.1 ± 0.2 | +8.9 ± 0.2 |
| Images, Adam | copies | −0.6 ± 0.0 | +0.2 ± 0.1 | +0.4 ± 0.1 | +0.6 ± 0.1 | +0.9 ± 0.1 | +1.4 ± 0.1 | +1.7 ± 0.2 |  |
| Images, Adam | new units | +2.5 ± 0.1 | +2.6 ± 0.1 | +2.6 ± 0.1 |  | +2.4 ± 0.2 |  | +1.5 ± 0.2 |  |
| Images, Adam | unread copies | +2.3 ± 0.2 |  | +2.3 ± 0.1 |  | +2.3 ± 0.1 |  | +2.2 ± 0.1 | +1.9 ± 0.1 |
| Images, SGD | copies | +0.6 ± 0.2 | +1.4 ± 0.3 | +1.6 ± 0.3 | +1.9 ± 0.3 | +2.0 ± 0.4 | +2.1 ± 0.3 | +1.6 ± 0.3 |  |
| Images, SGD | new units | +0.6 ± 0.1 | +0.7 ± 0.1 | +0.9 ± 0.1 |  | +1.3 ± 0.1 |  | +0.9 ± 0.1 |  |
| Images, SGD | unread copies | −0.1 ± 0.2 |  | −0.1 ± 0.1 |  | +0.0 ± 0.1 |  | −0.0 ± 0.1 | −1.2 ± 0.2 |
| Text, Adam | copies | −1.3 ± 0.0 | −1.0 ± 0.0 | −0.3 ± 0.0 | +0.3 ± 0.0 | +0.5 ± 0.0 | +0.6 ± 0.0 | −0.4 ± 0.0 |  |
| Text, Adam | new units | +2.7 ± 0.0 | +2.7 ± 0.0 | +2.7 ± 0.0 |  | +2.5 ± 0.0 |  | +1.5 ± 0.0 |  |
| Text, Adam | unread copies | +1.6 ± 0.0 |  | +1.6 ± 0.0 |  | +1.8 ± 0.0 |  | +1.6 ± 0.0 | +0.5 ± 0.0 |

> Table 7. As Table 5, for dense layers that double their neurons. Mean of the layers with 4, 8, 16, 32 and 64 neurons.

| Network | New neurons | Copies, calculated d | Exact copies | Copies, best fixed d | New minus copies | New neurons win in |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Made-up data, Adam | **+12.0 ± 0.3** | +9.6 ± 0.3 (d = 0.2) | −0.6 ± 0.0 | +11.1 ± 0.3 (d = 0.3) | +2.4 ± 0.3 | 19 of 20 |
| Images, Adam | **+2.5 ± 0.1** | +0.8 ± 0.1 (d = 0.22) | −0.6 ± 0.0 | +1.7 ± 0.2 (d = 1) | +1.7 ± 0.1 | 8 of 8 |
| Images, SGD | +0.6 ± 0.1 | **+2.0 ± 0.3** (d = 0.24) | +0.6 ± 0.2 | +2.1 ± 0.3 (d = 0.5) | −1.3 ± 0.3 | 1 of 8 |
| Text, Adam | **+2.7 ± 0.0** | +0.5 ± 0.0 (d = 0.3) | −1.3 ± 0.0 | +0.6 ± 0.0 (d = 0.5) | +2.1 ± 0.1 | 6 of 6 |

> Table 8. As Table 6, for the dense layers, as a mean of the layers with 4 to 64 neurons.

**Answer: with Adam new neurons gain more. In the one task that trains with SGD, copies gain more.** With Adam, new neurons that nothing reads gain more than copies with the calculated d in all 3 tasks. In the task with SGD it is the other way round, in every size of layer: copies with the calculated d gain 2.0% of the loss, and new neurons 0.6%. Reading the new neurons with bigger weights helps a little there, but copies stay ahead (Table 7). The means hide one exception: in the task with made-up data the smallest layer, with 4 neurons, gains more with copies (10.6% against 7.4%), and the layer with 8 neurons gains the same with both. All of this is after the usual training: Section 7 trains 16 times as long, and there the two are not clearly apart at the end.

**Copies also change how the network trains.** An exact copy computes what the network computed. But the next layer now reads a neuron through two weights, and each of them gets the full correction, so the step of the next layer doubles. With SGD the step of the layer itself is halved as well. So exact copies do not gain zero (Table 8): with Adam they end 0.6 to 1.3% of the loss worse than the network that did not grow, and with SGD 0.6% better. This is a part of every gain of copies. New neurons do not have it: nothing reads them at the start, so the old weights train as before.

Only one of the four tasks trains with SGD, with one learning rate, so we cannot say that this holds for SGD in general. Why could the optimizer decide? The changed steps are one reason: they cost with Adam and help with this SGD, whose learning rate is small. A likely second reason is how fast a new neuron comes into use. A neuron that nothing reads gets a small correction at first. Adam makes every correction about equally big, so the new neurons are in use after a few steps. SGD takes the corrections as they are, and the new neurons stay nearly unused for a long time. We did not test the second reason alone.

Two of the three kinds of convolution network that train with SGD have a BatchNorm, which makes the output of every new channel as big as that of an old one. There new channels do well with SGD too. In the third kind, without a BatchNorm, they gain almost nothing (Table 6).

## 4. Can a new unit be bigger?

**What we check.** A new unit that nothing reads forgets nothing, whatever its own weights are. So the rule has no forgetting to weigh against its size. Does a new unit learn more when its output is bigger? This is another size than the d of Sections 2 and 3, which says how big the weights are that read the new units. Here these weights stay zero, and the size says how big the output of a new unit is, counted against a unit of a new network. So size 1 here is the start with d = 0 of Sections 2 and 3. With a BatchNorm on the units the BatchNorm multiplies by the size. Without one the own weights of the unit are that many times as long.

| Network | Norm on the units | Size 0.3 | Size 1 | Size 3 | Size 10 | Best size minus size 1 | Networks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense, Adam | none | +7.3 ± 0.8 | +7.5 ± 0.8 | **+7.7 ± 0.8** | +7.4 ± 0.7 | +0.2 ± 0.3 | 6 |
| Dense, SGD | none | +2.6 ± 0.7 | +3.5 ± 0.9 | **+4.0 ± 0.9** | +2.6 ± 0.7 | +0.4 ± 0.1 | 6 |
| Convolution, Adam | none | +1.7 ± 0.4 | +1.7 ± 0.4 | +2.1 ± 0.3 | **+2.7 ± 0.4** | +1.0 ± 0.4 | 6 |
| Convolution, SGD | none | +0.0 ± 0.1 | +0.0 ± 0.1 | **+0.7 ± 0.3** | −3.3 ± 4.7 | +0.6 ± 0.2 | 6 |
| Convolution with BatchNorm, SGD | BatchNorm | +1.6 ± 0.3 | **+2.8 ± 0.5** | −4.0 ± 2.6 | −26.3 ± 2.5 | +0.0 ± 0.0 | 6 |
| Residual, SGD | BatchNorm | +1.3 ± 0.1 | **+2.7 ± 0.3** | +2.5 ± 0.2 | −9.8 ± 0.7 | +0.0 ± 0.0 | 6 |
| Residual, Adam | BatchNorm | +2.1 ± 0.2 | +2.9 ± 0.1 | +3.5 ± 0.2 | **+3.6 ± 0.2** | +0.8 ± 0.2 | 6 |

> Table 9. The gain of a layer that doubles its units, at every size of the output of the new units, in % of the loss before the growth. Nothing reads the new units at the start, so nothing is forgotten with any size. Size 1 is a unit as a new network makes it. Mean of the layers with 4 and 8 units, and the ± is the standard error over the networks. The highest gain of a row is bold.

**Answer: a little bigger is slightly better in most kinds of network and clearly worse in one, much bigger is dangerous, and smaller is never better.**

- **Size 3** gains clearly more than size 1 in 4 of 7 kinds of network, by 0.3 to 0.7% of the loss. In the convolution network with a BatchNorm it is clearly worse: it gains 6.8 ± 2.7% of the loss less than size 1.
- **Size 10** is safe with Adam only: there it gains as much as size 1 or more. With SGD it gains clearly less than size 1 in 3 of 4 kinds of network, and in 2 of them, both with a BatchNorm, the network ends clearly worse than one that did not grow. In the convolution network without a BatchNorm the networks differ too much to say.
- **Size 0.3** is never better than size 1, and it is clearly worse in 4 kinds of network.

"Clearly" means by more than two errors, here and below.

So the size of a unit in a new network is a good and safe start, and WidenConv uses it. A likely reason for the danger of big units: the weights that read a new unit get a correction that is as big as the output of the unit. SGD takes this correction as it is, so a unit that is 10 times as big makes the steps of these weights 10 times as big. Adam makes all steps about equally big.

The dense tasks of Experiment 022 have a second measurement of this kind. There the new neurons got weights that are as long as those of the old neurons are on average: a trained neuron has longer weights than a new one.

| Network | New neurons | New neurons as long as the old ones | Difference | Networks |
| --- | ---: | ---: | ---: | ---: |
| Made-up data, Adam | +12.0 ± 0.3 | +15.1 ± 0.3 | +3.0 ± 0.1 | 20 |
| Images, Adam | +2.5 ± 0.1 | +2.6 ± 0.1 | +0.2 ± 0.1 | 8 |
| Images, SGD | +0.6 ± 0.1 | +0.7 ± 0.1 | +0.1 ± 0.1 | 8 |
| Text, Adam | +2.7 ± 0.0 | +1.7 ± 0.0 | −1.0 ± 0.1 | 6 |

> Table 10. The gain of new neurons that nothing reads, in % of the loss before the growth, as a mean of the layers with 4 to 64 neurons. The difference is that of the same networks.

Longer new neurons gain more in the task with made-up data and less in the text task. With pictures the difference stays below 0.3% of the loss. In the tasks with made-up data and with text they do better in big layers and worse in small ones. So the length of the old neurons is not a better start in general.

## 5. How much should a convolution layer change?

**What we check.** A bigger kernel, a new layer, a residual layer and a new block start at zero in growingnn. Would a size above zero be better?

| Way to grow | Network | Size 0 | Size 0.03 | Size 0.1 | Size 0.3 | Size 1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| bigger kernel | Convolution, Adam | +1.8 ± 0.2 | +1.8 ± 0.2 | +1.7 ± 0.2 | +1.2 ± 0.2 | −1.6 ± 0.7 |
| bigger kernel | Convolution, SGD | +1.0 ± 0.6 | +0.8 ± 0.4 | +0.7 ± 0.5 | +1.1 ± 0.4 | −15.5 ± 10.0 |
| bigger kernel | Convolution with BatchNorm, SGD | +2.1 ± 0.4 | +2.1 ± 0.4 | +1.9 ± 0.3 | +1.7 ± 0.4 | −2.5 ± 1.0 |
| new layer | Convolution, Adam | +1.3 ± 0.3 | +1.4 ± 0.3 | +1.5 ± 0.3 | +0.7 ± 0.3 | −1.9 ± 0.8 |
| new layer | Convolution with BatchNorm, SGD | +3.1 ± 0.3 | +3.0 ± 0.2 | +3.2 ± 0.2 | +2.7 ± 0.3 | +0.2 ± 0.5 |
| residual convolution | Residual, SGD | −0.1 ± 0.2 | −0.2 ± 0.2 | −0.2 ± 0.3 | −0.3 ± 0.3 | −0.3 ± 0.2 |
| residual convolution | Residual, Adam | +1.0 ± 0.1 | +1.0 ± 0.1 | +1.0 ± 0.1 | +0.9 ± 0.1 | +0.9 ± 0.1 |
| new block | Residual, SGD | +0.4 ± 0.1 | +0.4 ± 0.1 | +0.6 ± 0.1 | +1.0 ± 0.1 | +1.6 ± 0.1 |
| new block | Residual, Adam | +1.2 ± 0.1 | +1.2 ± 0.1 | +1.3 ± 0.1 | +1.6 ± 0.1 | +2.4 ± 0.2 |

> Table 11. The gain at every size of the change at the start, in % of the loss before the growth, for the four ways that change a convolution layer. The new block has random weights. The residual convolution was measured in the residual network only, in networks of its own. The residual linear layer of a dense network is in Table 12 only. Mean of the layers with 4 and 8 channels, and the ± is the standard error over the networks.

| Way to grow | Network | Gain at size 0 | Best size | Gain at the best size | Best size minus size 0 | Gain at size 1 | Change at size 1 | Networks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bigger kernel | Convolution, Adam | +1.8 ± 0.2 | 0 | +1.8 ± 0.2 | +0.0 ± 0.0 | −1.6 ± 0.7 | 81% | 10 |
| bigger kernel | Convolution, SGD | +1.0 ± 0.6 | 0.3 | +1.1 ± 0.4 | +0.1 ± 0.4 | −15.5 ± 10.0 | 86% | 6 |
| bigger kernel | Convolution with BatchNorm, SGD | +2.1 ± 0.4 | 0.03 | +2.1 ± 0.4 | +0.0 ± 0.1 | −2.5 ± 1.0 | 89% | 10 |
| new layer | Convolution, Adam | +1.3 ± 0.3 | 0.1 | +1.5 ± 0.3 | +0.1 ± 0.1 | −1.9 ± 0.8 | 117% | 10 |
| new layer | Convolution with BatchNorm, SGD | +3.1 ± 0.3 | 0.1 | +3.2 ± 0.2 | +0.1 ± 0.1 | +0.2 ± 0.5 | 79% | 10 |
| residual convolution | Residual, SGD | −0.1 ± 0.2 | 0 | −0.1 ± 0.2 | +0.0 ± 0.0 | −0.3 ± 0.2 | 44% | 10 |
| residual convolution | Residual, Adam | +1.0 ± 0.1 | 0.03 | +1.0 ± 0.1 | +0.0 ± 0.0 | +0.9 ± 0.1 | 20% | 10 |
| residual linear layer, random | Dense with two hidden layers, Adam | −0.3 ± 0.1 | 0.03 | −0.3 ± 0.2 | +0.0 ± 0.0 | −3.2 ± 0.5 | 82% | 10 |
| residual linear layer, random | Dense with two hidden layers, SGD | −1.0 ± 0.2 | 0.1 | −0.9 ± 0.2 | +0.1 ± 0.1 | −1.4 ± 0.2 | 57% | 10 |
| residual linear layer, passes on | Dense with two hidden layers, Adam | −0.3 ± 0.1 | 0.03 | −0.3 ± 0.2 | +0.0 ± 0.0 | −12.3 ± 0.6 | 103% | 10 |
| residual linear layer, passes on | Dense with two hidden layers, SGD | −1.0 ± 0.2 | 0.03 | −0.9 ± 0.2 | +0.1 ± 0.1 | −2.9 ± 0.3 | 85% | 10 |
| new block | Residual, SGD | +0.4 ± 0.1 | 1 | +1.6 ± 0.1 | +1.2 ± 0.1 | +1.6 ± 0.1 | 24% | 10 |
| new block | Residual, Adam | +1.2 ± 0.1 | 1 | +2.4 ± 0.2 | +1.2 ± 0.1 | +2.4 ± 0.2 | 18% | 6 |

> Table 12. Gains in % of the loss before the growth. The best size is the one with the highest mean gain. The Change at size 1 is the Change of the answers right after a growth with that size, as in Experiment 022: with 100% the answers have moved as far as they are long. The residual linear layer has two rows for every network: with random weights, and with d times the weights that pass on what the layer reads. Size 1 of the second kind is the second start of AddResLinearLayer.

**Answer: a bigger kernel, a new layer and a residual layer should start at zero, as they do. A new block learns sooner with a size above zero.**

- **Bigger kernel:** the gain at size 0 is as high as at any other size, within the error, and it falls with the size. With size 1 the network ends worse than one that did not grow.
- **New layer:** the gain is the same from size 0 to 0.1 within the error, and it falls above. A size brings nothing. In the convolution network that trains with SGD the training does not survive a new layer of any size, also not one of size 0: the loss ends as not-a-number. This network is not in Tables 11 and 12.
- **Residual convolution:** no size gains more than size 0: the mean gain moves by at most 0.2% of the loss between the sizes. This convolution brings little here with any size: +1.0 ± 0.1% of the loss with Adam, and −0.1 ± 0.2% with SGD, which cannot be told from zero.
- **Residual linear layer:** no size gains more than size 0, and with size 1 the network ends clearly worse. This matters for AddResLinearLayer, because its second start is such a size 1: a layer that passes on what it reads. With it the Change of the answers is 85 to 103%, and the network ends 12.0 ± 0.6% and 1.8 ± 0.4% of the loss worse than with zeros (Adam and SGD). The last section says what the search did with this start in earlier runs. The layer itself brings nothing here: with zeros the gain is −0.3 ± 0.1% of the loss with Adam and −1.0 ± 0.2% with SGD.
- **New block:** the gain rises with the size up to size 1, the biggest one here.

### A new block with bigger sizes

**What we check.** Where does the gain of a new block stop rising? And is it the same for the block that DuplicateBlock makes? That block has no random weights: its convolution passes every channel on.

| Block | Network | Size 0 | Size 1 | Size 2 | Size 4 | Loss right after the growth at sizes 1, 2 and 4 | Networks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| random weights | Residual, SGD | +0.6 ± 0.1 | +1.9 ± 0.1 | **+2.2 ± 0.1** | +1.7 ± 0.2 | +8%, +28%, +90% | 12 |
| random weights | Residual, Adam | +1.2 ± 0.0 | +2.3 ± 0.1 | +3.1 ± 0.1 | **+3.8 ± 0.1** | +4%, +13%, +43% | 12 |
| as DuplicateBlock makes it | Residual, SGD | +0.8 ± 0.1 | +1.8 ± 0.1 | +2.4 ± 0.1 | **+2.7 ± 0.1** | +3%, +12%, +35% | 6 |
| as DuplicateBlock makes it | Residual, Adam | +1.1 ± 0.0 | +2.3 ± 0.1 | +3.0 ± 0.1 | **+3.7 ± 0.2** | +1%, +5%, +17% | 6 |

> Table 13. The gain at every size of a new block, in % of the loss before the growth. The size is the number that the BatchNorm of the block multiplies by at the start: a new BatchNorm of PyTorch multiplies by 1, and DuplicateBlock starts with 0. Mean of the layers with 4 and 8 channels, and the ± is the standard error over the networks. The highest gain of a row is bold. The last but one column says how much higher the loss is right after the growth than before it.

**Answer: after 500 steps a new block has gained most with a size of 2 to 4, in both kinds of block.**

- **Zero is the worst size after 500 steps.** A block that starts with a size of 1 or 2 has gained 2 to 3 times as much as one that starts at zero: 1.0 to 1.9% of the loss more. This is so for both kinds of block and both optimizers.
- **Both kinds of block gain the same** up to a size of 2. The block of DuplicateBlock disturbs the network less: with a size of 1 the loss right after the growth is 1 to 3% higher, against 4 to 8% with random weights.
- **Where the gain stops rising depends on the network.** With the block of DuplicateBlock it still rises at 4, the biggest size here. The block with random weights is past its best size at 4 when the network trains with SGD.

**Does a block that starts at zero catch up later?** After the 500 steps of Table 13 the gains of all sizes were still rising. So the block of DuplicateBlock was measured again in other networks, with a training after the growth that is 4 times and 16 times as long.

| Network | Steps after the growth | Size 0 | Size 1 | Size 2 | Size 4 | Networks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual, SGD | 500 | +0.8 ± 0.1 | +1.8 ± 0.1 | +2.4 ± 0.1 | **+2.7 ± 0.1** | 6 |
| Residual, SGD | 2,000 | +2.6 ± 0.1 | +3.4 ± 0.2 | +3.8 ± 0.2 | **+4.5 ± 0.3** | 6 |
| Residual, SGD | 8,000 | +4.3 ± 0.1 | +4.3 ± 0.2 | **+4.5 ± 0.2** | +4.4 ± 0.3 | 6 |
| Residual, Adam | 500 | +1.1 ± 0.0 | +2.3 ± 0.1 | +3.0 ± 0.1 | **+3.7 ± 0.2** | 6 |
| Residual, Adam | 2,000 | +3.1 ± 0.2 | +3.8 ± 0.2 | +4.4 ± 0.2 | **+5.6 ± 0.4** | 6 |
| Residual, Adam | 8,000 | +4.6 ± 0.2 | +4.7 ± 0.3 | +5.0 ± 0.2 | **+5.6 ± 0.2** | 6 |

> Table 14. The block as DuplicateBlock makes it, after the usual training and after two longer ones, each in networks of its own. Gains in % of the loss before the growth, and the highest gain of a row is bold.

| Size of the block | Network | 800 | 1,600 | 2,400 | 3,200 | 4,000 | 4,800 | 5,600 | 6,400 | 7,200 | 8,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Residual, SGD | +1.0 ± 0.1 | +0.9 ± 0.2 | +0.6 ± 0.1 | +0.4 ± 0.2 | +0.1 ± 0.1 | +0.0 ± 0.1 | +0.2 ± 0.2 | −0.0 ± 0.1 | +0.1 ± 0.1 | −0.2 ± 0.1 |
| 1 | Residual, Adam | +1.0 ± 0.1 | +0.8 ± 0.1 | +0.6 ± 0.1 | +0.4 ± 0.1 | +0.3 ± 0.1 | +0.3 ± 0.2 | +0.2 ± 0.1 | +0.2 ± 0.1 | +0.1 ± 0.1 | +0.0 ± 0.2 |
| 2 | Residual, SGD | +1.7 ± 0.1 | +1.4 ± 0.1 | +0.9 ± 0.1 | +0.6 ± 0.3 | +0.3 ± 0.1 | +0.3 ± 0.1 | +0.1 ± 0.3 | +0.3 ± 0.2 | +0.2 ± 0.1 | −0.2 ± 0.2 |
| 2 | Residual, Adam | +1.9 ± 0.1 | +1.4 ± 0.1 | +1.1 ± 0.1 | +0.9 ± 0.2 | +0.8 ± 0.1 | +0.6 ± 0.1 | +0.5 ± 0.1 | +0.5 ± 0.1 | +0.4 ± 0.1 | +0.4 ± 0.1 |
| 4 | Residual, SGD | +1.9 ± 0.3 | +2.0 ± 0.3 | +1.0 ± 0.2 | +0.8 ± 0.3 | +0.5 ± 0.3 | +0.3 ± 0.2 | +0.4 ± 0.1 | +0.1 ± 0.2 | +0.4 ± 0.2 | −0.5 ± 0.3 |
| 4 | Residual, Adam | +2.7 ± 0.1 | +2.3 ± 0.2 | +1.9 ± 0.2 | +1.6 ± 0.3 | +1.5 ± 0.2 | +1.1 ± 0.2 | +1.1 ± 0.2 | +1.1 ± 0.2 | +1.2 ± 0.1 | +0.7 ± 0.1 |

> Table 15. The lead of a block that starts above zero during the 8,000 steps after the growth: how much lower its loss is than that of the block that starts at zero, in % of the loss before the growth. The columns are the steps after the growth. Above zero the block that started above zero is ahead. Mean of the layers with 4 and 8 channels, and the ± is the standard error over 6 networks.

**Answer: with a block of size 1, yes: its lead is a head start, and the block that starts at zero catches up. With SGD it also catches up with the bigger blocks. With Adam the blocks of size 2 and 4 keep a small lead to the end.**

- **The first steps.** Right after the growth a block of size 1 is behind, because its loss is 1 to 3% higher. After 100 steps it is clearly ahead, in the networks of Table 13.
- **The lead gets smaller.** After 800, 2,400, 4,800 and 8,000 steps the lead of a block of size 1 is 1.0%, 0.6%, 0.3% and 0.0% of the loss with Adam, and 1.0%, 0.6%, 0.0% and −0.2% with SGD.
- **The end.** At the end of the 8,000 steps, as a mean of the last three moments as in Table 14, a block of size 1 has no clear lead left: +0.1 ± 0.1% of the loss with Adam and −0.1 ± 0.1% with SGD. With SGD the blocks of size 2 and 4 have no clear lead either. But from 4,800 to 7,200 steps they were still ahead by 0.2 to 0.3% of the loss, so their catch-up rests on the last measurement. With Adam the blocks of size 2 and 4 are still ahead, by 0.4 ± 0.1% and 1.0 ± 0.1%. Their lead fell up to 4,800 steps and has not clearly fallen since.

So for a block of size 1, and with SGD for every size, the size decides how soon the block learns, and not how much. For the sizes 2 and 4 with Adam these measurements do not say whether zero catches up. We measured this in small networks only: a bigger network may need more steps to catch up.

**Why does a block learn late from zero, and new channels do not?** Both start with something at zero. New channels are read by many weights, and every one of them gets its own correction from the first step. A block is held at zero by its BatchNorm alone: one number for every channel. Until these numbers have grown, the convolution of the block gets almost no correction, and the block learns late. This is the problem of exact copies again: learning starts only when something is different. The residual convolution fits this reason: it also starts at zero, but it has no BatchNorm of its own, every one of its weights is corrected from the first step, and it gains the same with every size. Still, the reason is likely and not proven: the block and the residual convolution differ in more than their BatchNorm.

**What does the rule say about the size of a block?** After 500 steps the rule fits in its form: learning grows with the size, and forgetting like $d^2$. But its strength of learning was chosen for copied neurons, and it does not fit a block. With ${L = n \cdot \text{loss} \,/\, (150 \cdot N)}$ and forgetting counted as the squared Change, the formula gives a size of about 0.3. After 500 steps the best size is 2 to 4, which is 7 to 13 times as big. In the network that trains with SGD, a block with random weights and a size of 1 gives a Change of the answers of 21 to 27%, and the loss right after the growth is 5 to 10% higher: the network repairs this within the 500 steps of the training. A formula for the block needs its own strength of learning, and two kinds of network are too few to choose it. And because the block that starts at zero catches up, such a formula could only give a head start.

## 6. How many units should be added?

### One growth

**What we check.** Experiment 022 found that doubling a layer is a reasonable limit: beyond it every new neuron brings less. Does the rule say more?

The rule itself sets no limit. At the best d the forgetting is always a quarter of $L$, however many neurons are added, and new units that nothing reads forget nothing at all. So the number of new units is decided by what they gain and by what they cost. What they gain follows a simple law:

$$\text{gain}(n) = G \cdot \ln\left(1 + \frac{n}{N}\right)$$

- $N$ is the number of units before the growth and $n$ the number of new ones.
- $G$ is a constant of the layer. It is the gain of a layer that gets 1.7 times as many new units as it has, because $\ln(2.7) = 1$.

| Network | What | ×1.25 | ×1.5 | ×2 | ×3 | ×4 | G |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Made-up data, Adam | new units | +2.97 | +5.53 | +9.35 | +15.70 | +21.34 |  |
| Made-up data, Adam | copies with the calculated d | +2.55 | +5.31 | +9.93 | +16.31 | +21.99 |  |
| Made-up data, Adam | the law | +3.28 | +5.96 | +10.19 | +16.15 | +20.38 | +14.7 |
| Images, Adam | new units | +1.11 | +1.74 | +2.67 | +4.27 | +5.28 |  |
| Images, Adam | copies with the calculated d | +0.25 | +0.43 | +0.74 | +1.28 | +1.40 |  |
| Images, Adam | the law | +0.87 | +1.57 | +2.69 | +4.26 | +5.37 | +3.9 |
| Images, SGD | new units | +0.02 | +0.08 | +0.15 | +0.25 | +0.36 |  |
| Images, SGD | copies with the calculated d | +0.48 | +0.79 | +1.12 | +1.01 | +0.79 |  |
| Images, SGD | the law | +0.05 | +0.10 | +0.17 | +0.26 | +0.33 | +0.2 |
| Text, Adam | new units | +1.52 | +2.76 | +4.62 | +6.92 | +8.24 |  |
| Text, Adam | copies with the calculated d | +0.51 | +0.92 | +1.54 | +3.23 | +4.37 |  |
| Text, Adam | the law | +1.38 | +2.51 | +4.29 | +6.80 | +8.59 | +6.2 |
| Convolution, Adam | new units | +0.71 | +0.97 |  | +2.66 | +3.45 |  |
| Convolution, Adam | copies with the calculated d | −0.06 | −0.13 |  | +0.49 | +0.42 |  |
| Convolution, Adam | the law | +0.55 | +1.00 |  | +2.71 | +3.42 | +2.5 |
| Convolution with BatchNorm, SGD | new units | +1.25 | +1.60 |  | +3.18 | +3.91 |  |
| Convolution with BatchNorm, SGD | copies with the calculated d | +0.73 | +0.56 |  | +1.53 | +1.84 |  |
| Convolution with BatchNorm, SGD | the law | +0.66 | +1.19 |  | +3.24 | +4.08 | +2.9 |
| Residual, SGD | new units | +0.69 | +1.18 |  | +2.67 | +2.86 |  |
| Residual, SGD | copies with the calculated d | +0.38 | +0.98 |  | +1.85 | +2.08 |  |
| Residual, SGD | the law | +0.50 | +0.91 |  | +2.47 | +3.12 | +2.3 |

> Table 16. The gain of a layer of 8 units that grows to 1.25, 1.5, 2, 3 and 4 times its size, in % of the mean loss before the growth. New units are read with zeros, and copies get the calculated d. The law is $G \cdot \ln(1 + n/N)$ with the G of the last column, the one that fits the gains of new units best. Every number is a mean of the same networks. In the convolution networks the factor 2 is missing: it was measured in other networks.

| Network | Networks | G | Distance from $G \ln(1 + n/N)$ | Distance from $a \cdot n/N$ | Distance from $a \cdot n/(N+n)$ | Law closest in |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Made-up data, Adam | 20 | +14.7 | 5% | 12% | 19% | 99% of the draws |
| Images, Adam | 8 | +3.9 | 4% | 20% | 11% | 92% of the draws |
| Images, SGD | 8 | +0.2 | 12% | 8% | 26% | 39% of the draws |
| Text, Adam | 6 | +6.2 | 5% | 22% | 10% | 100% of the draws |
| Convolution, Adam | 6 | +2.5 | 3% | 15% | 13% | 88% of the draws |
| Convolution with BatchNorm, SGD | 6 | +2.9 | 12% | 25% | 6% | 17% of the draws |
| Residual, SGD | 6 | +2.3 | 12% | 27% | 4% | 0% of the draws |

> Table 17. How well three shapes describe the gain of new units in a layer of 8 that grows by the factors of Table 16. G is in % of the loss before the growth, and it comes from all factors together: Table 18 has the G of one doubling. The distance is the mean distance of the measured gains from the best curve of that shape, in % of the mean gain. $a \cdot n/N$ says that every new unit brings the same. $a \cdot n/(N+n)$ says that the gain cannot pass a limit. For the last column the measured networks are drawn again 2,000 times, as many as were measured and with repeats. It says in which part of the draws the law is the closest of the three shapes.

**Answer: in the dense networks that train with Adam the gain grows with the logarithm of the size of the layer, so every doubling brings about the same. In the convolution networks with a BatchNorm, which train with SGD, the gain flattens earlier than that. In the dense network with SGD the measurements do not decide it.**

- **Dense networks with Adam** (made-up data, images and text): the law is the closest of the three shapes, and it stays the closest in more than 90% of the draws (Table 17).
- **All dense networks:** a layer that grows to four times its size gains 1.8 to 2.3 times as much as one that doubles, and the law says 2.
- **The dense network with SGD:** new neurons gain so little there that the shapes cannot be told apart.
- **Convolution networks:** in the network that trains with Adam the law is the closest shape again. In the two networks with a BatchNorm, which train with SGD, the gain flattens earlier than the law says, and the shape with a limit is closer.

**G is not the same for every layer.** In the image and the text task it is highest in the smallest layer, and after the usual training it falls to about zero in the biggest layers (Section 7 shows that G can be much higher after a long training):

| Network | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Made-up data, Adam | +10.7 | +13.5 | +20.3 | +21.5 | +20.9 |
| Images, Adam | +13.0 | +3.8 | +1.2 | −0.1 | −0.0 |
| Images, SGD | +4.5 | +0.2 | +0.0 | +0.0 | −0.3 |
| Text, Adam | +9.4 | +6.7 | +3.3 | +0.7 | −0.8 |
| Convolution, Adam | +3.5 | +2.5 |  |  |  |
| Convolution, SGD | +0.6 | +0.2 |  |  |  |
| Convolution with BatchNorm, SGD | +5.3 | +2.1 |  |  |  |
| Residual, SGD | +5.0 | +2.5 |  |  |  |
| Residual, Adam | +5.0 | +4.5 |  |  |  |

> Table 18. The G of new units in layers of N units, in % of the loss before the growth. It comes from one doubling of the layer: its gain divided by ln 2. An empty place was not measured.

In the image and the text task a layer of 32 neurons or more has a G below 1% of the loss, and it can be below zero: on data that it did not train on, such a layer gains almost nothing from more neurons in the short training after the growth, or it loses a little. In the task with made-up data G stays above 10% of the loss at every size, because this data was made by a network of 128 neurons. So the G of new units says whether a layer is worth growing with new units in the usual training, and the law says how much a growth then brings. Section 7 measures G again after a much longer training, and there it is much higher. G is not a fixed part of the loss, so it cannot be calculated before the growth, as the $L$ of Experiment 022 can. It has to be measured, and one growth is enough for that.

The law says what a number of units is worth before it is tried. One measured gain gives $G$, and then the gain of every other number follows. With a price $c$ for every new unit, the best number is where one more unit gains exactly its price:

$$n_{\text{best}} = \frac{G}{c} - N$$

So a layer should grow by a part of its size and not by a fixed number, and a layer that is already big for its $G$ should not grow at all, as far as the usual training shows.

**Where G is near zero, more copies cost in the usual training.** The law was fitted to new units. AddNeurons adds copies, so we look at copies in a layer of 32 neurons, which has a G below 1% in three of the four tasks (Table 18).

| Network | Factor 1.5 | Factor 2 | Factor 4 | Factor 4 minus factor 2 | Networks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Made-up data, Adam | +5.4 ± 0.3 | +10.3 ± 0.3 | +21.9 ± 0.4 | +11.6 ± 0.4 | 20 |
| Images, Adam | −0.1 ± 0.1 | −0.2 ± 0.1 | −1.0 ± 0.3 | −0.8 ± 0.3 | 8 |
| Images, SGD | +0.9 ± 0.2 | +1.6 ± 0.3 | +0.7 ± 0.2 | −0.9 ± 0.1 | 8 |
| Text, Adam | −0.3 ± 0.0 | −0.5 ± 0.0 | −1.0 ± 0.1 | −0.5 ± 0.1 | 6 |

> Table 19. A layer of 32 neurons that grows by three factors, with copies that get the calculated d, as AddNeurons adds them. Gains in % of the loss before the growth, in the same networks.

In these three tasks a growth to four times the size gains 0.5 to 0.9% of the loss less than a doubling, and in 2 of them the network ends clearly worse than without growing. In the image task that trains with SGD copies still gain 0.7 to 1.6% of the loss in this layer, where new neurons gain nothing (Table 18): copies change the steps of the training, as Section 3 found. Only in the task with made-up data, where G is high, does the factor of 4 gain about twice as much as the factor of 2. In a layer of 8 the law also fits copies less well than new units: for copies it is the closest shape in the task with made-up data and in the image task with Adam (in 92 and 76% of the draws), and not in the other two tasks (0 and 8%).

### Several growths in a row

**What we check.** Experiment 022 left open whether two small steps are better than one big one. Here a layer of 4 units becomes one of 32 along four paths, and all networks train for the same number of steps.

| Path | The size of the layer in the ten pieces of the training | Pieces with 32 units |
| --- | --- | ---: |
| Three doublings | 4, 8, 8, 16, 16, 32, 32, 32, 32, 32 | 5 |
| Six small steps | 4, 6, 8, 11, 16, 23, 32, 32, 32, 32 | 4 |
| All at once, early | 4, 32, 32, 32, 32, 32, 32, 32, 32, 32 | 9 |
| All at once, late | 4, 4, 4, 4, 4, 32, 32, 32, 32, 32 | 5 |

> Table 20. The four paths. Every path is walked twice: with copies that get the calculated d at every growth, and with new units that are read with zeros. Two networks never grow: one stays at 4, and a new network of 32 trains for all ten pieces. A piece has 300 steps in the convolution network, 500 steps in the dense network and 400 steps in the residual network. The optimizer starts again with every piece, as it does with every generation of growingnn.

| Path | Dense, Adam: copies | Dense, Adam: new units | Convolution, Adam: copies | Convolution, Adam: new units | Residual, SGD: copies | Residual, SGD: new units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three doublings | 0.384 ± 0.003 | 0.366 ± 0.003 | 0.746 ± 0.012 | 0.679 ± 0.007 | 1.347 ± 0.004 | 1.316 ± 0.003 |
| Six small steps | 0.388 ± 0.004 | 0.371 ± 0.002 | 0.733 ± 0.011 | 0.688 ± 0.010 | 1.396 ± 0.007 | 1.349 ± 0.004 |
| All at once, early | 0.357 ± 0.004 | 0.349 ± 0.002 | 0.701 ± 0.011 | 0.648 ± 0.008 | 1.273 ± 0.007 | 1.218 ± 0.003 |
| All at once, late | 0.394 ± 0.006 | 0.367 ± 0.003 | 0.775 ± 0.012 | 0.706 ± 0.008 | 1.425 ± 0.006 | 1.352 ± 0.002 |
| The network that stays at 4 | 0.564 ± 0.023 | 0.564 ± 0.023 | 0.832 ± 0.016 | 0.832 ± 0.016 | 1.684 ± 0.005 | 1.684 ± 0.005 |
| The new network of 32 | 0.343 ± 0.003 | 0.343 ± 0.003 | 0.700 ± 0.018 | 0.700 ± 0.018 | 1.199 ± 0.004 | 1.199 ± 0.004 |

> Table 21. The loss at the end of the training, for every path and for the two networks that never grow. These two have the same number in both columns of a network. The loss at the end is the mean after the last three pieces, and the ± is the standard error over the networks. Lower is better.

| Path | Dense, Adam: copies | Dense, Adam: new units | Convolution, Adam: copies | Convolution, Adam: new units | Residual, SGD: copies | Residual, SGD: new units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three doublings | +11.8 ± 1.0 | +6.5 ± 1.3 | +6.6 ± 3.0 | −2.9 ± 2.6 | +12.4 ± 0.3 | +9.8 ± 0.5 |
| Six small steps | +12.9 ± 1.4 | +8.0 ± 1.0 | +4.8 ± 3.1 | −1.7 ± 2.9 | +16.4 ± 0.4 | +12.5 ± 0.5 |
| All at once, early | **+4.1 ± 1.2** | **+1.7 ± 0.7** | **+0.3 ± 3.0** | **−7.4 ± 3.0** | **+6.2 ± 0.3** | **+1.6 ± 0.3** |
| All at once, late | +14.8 ± 1.6 | +6.9 ± 0.8 | +10.7 ± 2.9 | +0.9 ± 2.7 | +18.9 ± 0.6 | +12.8 ± 0.4 |

> Table 22. How much higher the loss at the end of a path is than the loss of the new network of 32, in % of that loss. Lower is better, and 0 means: as good as a network that had 32 units from the start. The lowest loss of a column is bold, and every number is a mean of 8 networks. The network that stays at 4 ends 19 to 64% higher. The ± is the error of this difference to the new network of 32. Two paths of one column were walked by the same networks, so the difference between them is known more exactly than these errors show.

**Answer: no. One big step early ends best, and small steps are not better than doublings.**

- **Early is better than late.** The path that grows to 32 at once and early ends lowest in every kind of network, with copies and with new units. In the same networks three doublings end 4 to 8% higher, and one big step late 5 to 13% higher. Each of these differences is clear. With new units the early path ends 1.7 ± 0.7% and 1.6 ± 0.3% above the network that had 32 units from the start in the dense and the residual network. In the convolution network it ends clearly below it, by 7.4 ± 3.0%.
- **Small steps are not better.** Six small steps end as high as three doublings or higher. In no case do they end clearly lower. They also train for one piece less at the last size (Table 20), so the two cannot be told apart fully.
- **New units end lower than copies** on all 12 paths and networks, by 2 to 10% of the loss. Two of these networks train with Adam, where Section 3 found the same. The third trains with SGD and has a BatchNorm.

All paths train for the same number of steps, and not for the same cost: a step of a layer of 32 costs more than a step of a layer of 4. So the result is not that a network should start big. It says that a layer which is going to be big learns most when it gets there early, and that many small growths lose training time at sizes that are too small.

## 7. Is a better start only a head start?

**What we check.** Section 5 found that a block of size 1 learns sooner than a block that starts at zero, and not more. The gains of Sections 2 to 4, and of the single growths of Section 6, were all measured after a short training: 100 to 750 steps after the growth. Are they head starts too? A layer of 8 units doubles, and the training after the growth is 16 times as long as usual: 1,600, 8,800, 6,400 and 12,000 steps in the four dense tasks.

| Network | Start | 1.6× | 3.2× | 4.8× | 6.4× | 8× | 9.6× | 11.2× | 12.8× | 14.4× | 16× |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Made-up data, Adam | exact copies | −0.0 ± 0.0 | +0.0 ± 0.1 | −0.1 ± 0.1 | −0.1 ± 0.1 | −0.0 ± 0.1 | −0.1 ± 0.0 | −0.1 ± 0.1 | −0.1 ± 0.1 | −0.1 ± 0.1 | −0.1 ± 0.0 |
| Made-up data, Adam | copies with the calculated d | +15.3 ± 1.0 | +20.4 ± 0.9 | +22.6 ± 1.0 | +24.0 ± 1.1 | +24.7 ± 1.0 | +25.1 ± 1.1 | +25.3 ± 1.2 | +25.8 ± 1.1 | +26.0 ± 1.1 | +26.0 ± 1.2 |
| Made-up data, Adam | new units | +15.6 ± 0.6 | +21.0 ± 0.6 | +22.6 ± 0.6 | +23.5 ± 0.7 | +24.5 ± 0.8 | +24.7 ± 0.8 | +25.0 ± 0.7 | +25.4 ± 0.9 | +25.6 ± 1.0 | +25.8 ± 1.1 |
| Images, Adam | exact copies | −0.4 ± 0.1 | −0.1 ± 0.1 | −0.0 ± 0.1 | +0.1 ± 0.2 | −0.3 ± 0.1 | −0.1 ± 0.2 | −0.1 ± 0.1 | −0.1 ± 0.2 | −0.3 ± 0.1 | −0.2 ± 0.1 |
| Images, Adam | copies with the calculated d | +1.1 ± 0.1 | +3.4 ± 0.3 | +4.9 ± 0.5 | +6.0 ± 0.4 | +6.6 ± 0.3 | +6.9 ± 0.2 | +7.7 ± 0.4 | +8.3 ± 0.6 | +8.2 ± 0.3 | +7.4 ± 0.4 |
| Images, Adam | new units | +4.6 ± 0.2 | +7.4 ± 0.5 | +8.3 ± 0.6 | +9.1 ± 0.5 | +9.4 ± 0.5 | +9.5 ± 0.6 | +9.6 ± 0.6 | +9.1 ± 0.4 | +8.3 ± 0.4 | +8.2 ± 0.6 |
| Images, SGD | exact copies | +0.6 ± 0.5 | +0.0 ± 0.3 | −0.0 ± 0.1 | +0.1 ± 0.3 | −0.0 ± 0.2 | +0.1 ± 0.2 | +0.4 ± 0.3 | −0.1 ± 0.3 | −0.1 ± 0.2 | +0.0 ± 0.3 |
| Images, SGD | copies with the calculated d | +2.1 ± 0.5 | +3.0 ± 0.2 | +4.4 ± 0.2 | +5.1 ± 0.3 | +6.3 ± 0.6 | +6.5 ± 0.5 | +7.3 ± 0.5 | +7.3 ± 0.3 | +7.7 ± 0.6 | +8.2 ± 0.8 |
| Images, SGD | new units | +0.3 ± 0.1 | +1.2 ± 0.3 | +2.6 ± 0.4 | +4.0 ± 0.4 | +5.3 ± 0.4 | +5.4 ± 0.4 | +6.5 ± 0.4 | +6.9 ± 0.3 | +7.0 ± 0.5 | +8.3 ± 0.6 |
| Text, Adam | exact copies | −0.8 ± 0.0 | −0.7 ± 0.1 | −0.7 ± 0.0 | −0.7 ± 0.1 | −0.6 ± 0.0 | −0.6 ± 0.0 | −0.6 ± 0.0 | −0.5 ± 0.0 | −0.5 ± 0.0 | −0.5 ± 0.1 |
| Text, Adam | copies with the calculated d | +3.5 ± 0.1 | +5.6 ± 0.1 | +6.5 ± 0.1 | +7.0 ± 0.1 | +7.3 ± 0.1 | +7.5 ± 0.2 | +7.5 ± 0.1 | +7.6 ± 0.1 | +7.8 ± 0.2 | +7.8 ± 0.1 |
| Text, Adam | new units | +5.8 ± 0.1 | +6.9 ± 0.0 | +7.3 ± 0.1 | +7.5 ± 0.1 | +7.7 ± 0.1 | +7.8 ± 0.1 | +7.8 ± 0.1 | +7.9 ± 0.1 | +7.9 ± 0.2 | +8.0 ± 0.1 |
| Convolution, Adam | exact copies | +0.9 ± 0.7 | +1.4 ± 0.4 | +1.7 ± 0.4 | +2.0 ± 0.3 | +1.4 ± 0.8 | +2.1 ± 0.2 | +3.0 ± 0.3 | +2.4 ± 0.5 | +2.6 ± 0.3 | +2.7 ± 0.5 |
| Convolution, Adam | copies with the calculated d | +0.9 ± 0.6 | +1.5 ± 0.4 | +1.8 ± 0.4 | +2.0 ± 0.2 | +1.5 ± 0.7 | +2.4 ± 0.1 | +3.2 ± 0.4 | +2.6 ± 0.5 | +2.9 ± 0.3 | +3.0 ± 0.6 |
| Convolution, Adam | new units | +3.5 ± 0.6 | +5.2 ± 0.7 | +6.5 ± 0.8 | +7.1 ± 1.0 | +7.2 ± 0.8 | +7.7 ± 0.8 | +8.4 ± 0.8 | +8.2 ± 1.2 | +8.5 ± 0.8 | +8.1 ± 1.1 |
| Residual, SGD | exact copies | −0.1 ± 0.3 | +0.5 ± 0.3 | +0.1 ± 0.3 | +0.6 ± 0.4 | +0.4 ± 0.2 | +0.3 ± 0.2 | +0.1 ± 0.2 | +0.6 ± 0.1 | +0.1 ± 0.1 | −0.0 ± 0.1 |
| Residual, SGD | copies with the calculated d | +2.2 ± 0.4 | +4.9 ± 0.5 | +6.0 ± 0.5 | +7.6 ± 0.7 | +6.6 ± 0.3 | +9.1 ± 0.6 | +8.9 ± 0.7 | +10.1 ± 0.9 | +9.2 ± 0.8 | +10.9 ± 0.7 |
| Residual, SGD | new units | +2.8 ± 0.3 | +5.2 ± 0.7 | +6.4 ± 0.7 | +8.0 ± 0.7 | +7.5 ± 0.6 | +8.4 ± 0.4 | +9.2 ± 0.7 | +9.8 ± 0.8 | +9.8 ± 0.5 | +9.9 ± 0.9 |
| Residual, Adam | exact copies | +0.2 ± 0.1 | +0.4 ± 0.2 | +0.7 ± 0.2 | +0.5 ± 0.3 | +0.8 ± 0.2 | +0.4 ± 0.2 | +0.6 ± 0.2 | +0.9 ± 0.1 | +0.4 ± 0.2 | +0.7 ± 0.1 |
| Residual, Adam | copies with the calculated d | +2.3 ± 0.3 | +3.5 ± 0.7 | +6.4 ± 0.7 | +5.5 ± 0.3 | +6.5 ± 0.3 | +7.3 ± 0.5 | +7.4 ± 0.3 | +8.0 ± 0.4 | +7.9 ± 0.4 | +8.5 ± 0.6 |
| Residual, Adam | new units | +5.3 ± 0.5 | +7.7 ± 0.5 | +9.0 ± 0.5 | +8.9 ± 0.4 | +9.2 ± 0.4 | +9.6 ± 0.7 | +10.0 ± 0.5 | +10.0 ± 0.8 | +10.8 ± 0.6 | +10.2 ± 0.6 |

> Table 23. The gain of a layer of 8 units that doubles, during a training after the growth that is 16 times as long as usual, in % of the loss before the growth. The columns are the moments of this training, in times the usual one. The gain is counted against the network that did not grow, at the same moment. Exact copies have d = 0, and nothing reads the new units at the start. Every number is a mean of 6 networks, and the ± is the standard error over the networks.

| Network | Training | Exact copies | d = 0.03 | d = 0.3 | d = 1 | Calculated d | New units |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Made-up data, Adam | 1.6× | −0.0 ± 0.0 | +11.8 ± 1.0 | +15.5 ± 0.9 | +13.2 ± 1.1 | +15.3 ± 1.0 | +15.6 ± 0.6 |
| Made-up data, Adam | 16× | −0.1 ± 0.1 | +26.2 ± 1.3 | +26.1 ± 1.2 | +25.6 ± 0.7 | +25.9 ± 1.1 | +25.6 ± 1.0 |
| Images, Adam | 1.6× | −0.4 ± 0.1 | +0.7 ± 0.2 | +1.2 ± 0.1 | +1.5 ± 0.2 | +1.1 ± 0.1 | +4.6 ± 0.2 |
| Images, Adam | 16× | −0.2 ± 0.1 | +8.0 ± 0.3 | +7.9 ± 0.3 | +6.6 ± 0.2 | +8.0 ± 0.4 | +8.6 ± 0.4 |
| Images, SGD | 1.6× | +0.6 ± 0.5 | +1.5 ± 0.6 | +2.1 ± 0.5 | +1.9 ± 0.6 | +2.1 ± 0.5 | +0.3 ± 0.1 |
| Images, SGD | 16× | −0.1 ± 0.0 | +7.7 ± 0.4 | +7.7 ± 0.4 | +6.1 ± 0.3 | +7.7 ± 0.5 | +7.4 ± 0.3 |
| Text, Adam | 1.6× | −0.8 ± 0.0 | +1.5 ± 0.1 | +3.5 ± 0.1 | +2.1 ± 0.2 | +3.5 ± 0.1 | +5.8 ± 0.1 |
| Text, Adam | 16× | −0.5 ± 0.0 | +7.8 ± 0.1 | +7.7 ± 0.1 | +7.3 ± 0.2 | +7.7 ± 0.1 | +7.9 ± 0.1 |
| Convolution, Adam | 1.6× | +0.9 ± 0.7 | +0.9 ± 0.7 | +0.6 ± 0.7 | −2.0 ± 1.6 | +0.9 ± 0.6 | +3.5 ± 0.6 |
| Convolution, Adam | 16× | +2.6 ± 0.2 | +2.6 ± 0.2 | +3.4 ± 0.4 | +3.7 ± 1.3 | +2.8 ± 0.2 | +8.3 ± 0.9 |
| Residual, SGD | 1.6× | −0.1 ± 0.3 | +1.2 ± 0.3 | +2.6 ± 0.4 | +2.9 ± 0.3 | +2.2 ± 0.4 | +2.8 ± 0.3 |
| Residual, SGD | 16× | +0.2 ± 0.1 | +9.5 ± 0.6 | +10.1 ± 0.7 | +9.8 ± 0.6 | +10.1 ± 0.7 | +9.8 ± 0.5 |
| Residual, Adam | 1.6× | +0.2 ± 0.1 | +1.4 ± 0.1 | +2.7 ± 0.3 | +3.6 ± 0.2 | +2.3 ± 0.3 | +5.3 ± 0.5 |
| Residual, Adam | 16× | +0.7 ± 0.1 | +8.3 ± 0.3 | +8.5 ± 0.4 | +9.0 ± 0.4 | +8.1 ± 0.4 | +10.4 ± 0.6 |

> Table 24. Gains in % of the loss before the growth, at the first moment of Table 23 and at its end (the mean of the last three moments). Every number is a mean of 6 networks. The training after the growth is counted in times the usual one: 1.6× is the first moment, and 16× the end. The columns from "Exact copies" to "Calculated d" are copies with that difference d, and exact copies have d = 0. The differences 0.1, 0.2 and 0.5 were measured too and are not shown. In the dense networks the calculated d is 0.24 to 0.32, so its column is close to that of d = 0.3.

**Answer for neurons: for the difference of copies, yes. After 16 times the usual training every difference from 0.03 to 0.5 gives the same loss. Two starts are still worse: exact copies never gain, and a difference of 1 gains less. For new neurons against copies the long training does not decide it.**

- **Exact copies never start.** Their gain stays between −0.8 and +0.6% of the loss, early and at the end, and it is never clearly above zero. An exact copy gets the same correction as the neuron that it was copied from, so the two stay the same in every step. So copies need a difference, however long the training is. In the text task the gain of exact copies stays clearly below zero, because copies change the steps of the training (Section 3).
- **The difference decides how soon copies learn, and not how much.** Early, after 1.6 times the usual training, copies with the calculated d gain 0.4 to 3.5% of the loss more than copies with d = 0.03, clearly in every task. This lead is clear up to 3.2 to 4.8 times the usual training. At the end the differences from 0.03 to 0.5 lie 0.2 to 0.4% of the loss apart, and the one that gains most is not clearly ahead of the one that gains least.
- **A difference of 1 is still worse at the end.** There copies with d = 1 gain 0.4 to 1.6% of the loss less than copies with the calculated d, clearly in 3 of the 4 tasks. The task with made-up data is the exception. In the two image tasks this cost comes during the long training: early, d = 1 is not clearly behind there.
- **New neurons against copies stay open.** Early, new neurons are clearly ahead of copies with the calculated d in the image and the text task with Adam, by 2.3 to 3.4% of the loss, and they stay clearly ahead up to 8.0 to 11.2 times the usual training. In the image task with SGD copies are clearly ahead, by 1.8%, up to 6.4 times. At the end the two are not clearly apart in any task: new neurons minus copies is −0.3 ± 1.0, +0.6 ± 0.6, −0.4 ± 0.7 and +0.2 ± 0.2% of the loss (made-up data, images with Adam, images with SGD, text). But in the image task with Adam the lowest loss of the whole training is clearly lower with new neurons, by 1.7 ± 0.5% of the loss before. The two meet at the end because the networks with new neurons get worse on the validation data in the last moments. So with Adam new neurons may be better, and not only sooner. Section 6 points the same way: after several growths new units ended lower than copies.

The training was not at its end: in all four tasks the gain of copies was still clearly rising in the last moments. So "at the end" means the end of this training.

**And the channels of a convolution?** The same measurement in three kinds of convolution network: the convolution network with Adam, the residual network with SGD and the residual network with Adam. They are the lower rows of Tables 23 and 24, and the numbers below are in this order.

**Answer for channels: with Adam, new channels are still ahead of copies with the calculated d after the long training. With SGD the two are not clearly apart. In the residual networks the difference of copies is mostly a head start.**

- **New channels against copies with the calculated d.** Early, new channels are ahead by +2.6 ± 0.7, +0.6 ± 0.4 and +3.1 ± 0.4% of the loss. At the end they are ahead by +5.5 ± 0.8, −0.3 ± 0.4 and +2.2 ± 0.3%, clearly in 2 of the 3 kinds of network: the two that train with Adam.
- **The lead with Adam.** In the convolution network the lead grew, from 4.4% of the loss in the first half of the training to 5.4% in the second. In the residual network it shrank, from 3.2% of the loss in the first half of the training to 2.3% in the second, so there it may be a long head start. There the calculated d is also not the difference that gains most at the end: against copies with d = 1 the lead of new channels is +1.4 ± 0.4% of the loss, which is a clear difference.
- **With SGD** the two are not clearly apart at the end, and which of them is ahead changes from one moment to the next. The lowest loss of the whole training is 0.6 ± 0.2% of the loss lower with copies, which is a clear difference.
- **The difference of copies in the residual networks.** Early, copies with a difference of 0.5 are +1.7 ± 0.1 and +1.7 ± 0.2% of the loss ahead of copies with 0.03 (SGD, Adam). At the end they are +0.7 ± 0.3 and +0.5 ± 0.4% ahead, out of a gain of 10 and 9%: this is a clear difference with SGD and not a clear difference with Adam. So most of the lead of a bigger difference is a head start, and a small part of it can stay.
- **Copies in the convolution network.** Copies with the calculated d end close to exact copies (+2.8 ± 0.2% against +2.6 ± 0.2% of the loss), far behind new channels (+8.3 ± 0.9%). With a difference of 1 the copies gain more than with the calculated d in 2 of the 6 networks (+0.9 ± 1.2% on average, not a clear difference), and less than new channels in 6 of the 6 networks (new channels are +4.6 ± 0.5% ahead).
- **Exact copies** gain +2.6 ± 0.2, +0.2 ± 0.1 and +0.7 ± 0.1% of the loss at the end. They stay the same as their originals, so this is no new learning: it can only come from the changed steps of the training (Section 3).

The training was not at its end here either: in the last moments the gain of copies with the calculated d was still rising, by +0.5 ± 0.2, +1.9 ± 0.5 and +1.1 ± 0.3% of the loss, clearly in 2 of the 3 kinds of network.

So after a long training the start of WidenConv, new channels that are read with zeros, is still ahead of copies with the calculated d where the network trains with Adam, and not clearly apart from them in the one network with SGD.

**Does the number of new neurons count after the long training?** The size of the change at the start mostly decides how soon the network learns. The number of new neurons should decide how much. So the layer of 8 neurons grows by five factors and then trains 16 times as long, in the three dense tasks that train fast enough for this.

| Network | Start | ×1.25 | ×1.5 | ×2 | ×3 | ×4 | ×4 against ×2 | Networks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Made-up data, Adam | copies | +8.1 ± 0.5 | +14.4 ± 0.5 | +25.9 ± 1.1 | +42.7 ± 1.0 | +54.4 ± 0.7 | 2.1 | 6 |
| Made-up data, Adam | new neurons | +6.9 ± 0.4 | +13.5 ± 0.4 | +25.6 ± 1.0 | +41.5 ± 0.6 | +53.8 ± 0.8 | 2.1 | 6 |
| Images, Adam | copies | +2.9 ± 0.3 | +4.9 ± 0.4 | +8.0 ± 0.4 | +11.3 ± 0.5 | +13.0 ± 0.4 | 1.6 | 6 |
| Images, Adam | new neurons | +3.6 ± 0.4 | +5.6 ± 0.7 | +8.6 ± 0.4 | +10.3 ± 0.7 | +12.2 ± 0.5 | 1.4 | 6 |
| Images, SGD | copies | +2.6 ± 0.3 | +5.3 ± 0.6 | +7.7 ± 0.5 | +10.5 ± 0.4 | +11.5 ± 0.6 | 1.5 | 6 |
| Images, SGD | new neurons | +2.8 ± 0.1 | +4.5 ± 0.4 | +7.4 ± 0.3 | +11.2 ± 0.7 | +13.3 ± 0.6 | 1.8 | 6 |

> Table 25. The gain at the end of the long training when a layer of 8 neurons grows by five factors, in % of the loss before the growth, in the same networks. The copies get the calculated d. The last but one column says how many times as much a growth to four times the size gains as a doubling: the law of Section 6 says 2.

**Answer: yes. A bigger growth still gains more after the long training, with copies and with new neurons.**

- **The size of a growth lasts.** In every task and with both starts a growth to four times the size gains clearly more than a doubling: 1.4 to 2.1 times as much, where the law says 2. In the two image tasks it is 1.4 to 1.8 times at the end, so there the gain flattens earlier than the law. This number still moves during the training: for new neurons with Adam it fell from 1.9 at the first moment to 1.3 at the last, and for copies with SGD it rose from 1.0 to 1.5.
- **G depends on how long the training is.** After the long training the G of this layer (the gain of its doubling, divided by ln 2) is 37, 12 and 11% of the loss, against 13.5, 3.8 and 0.2% after the usual training (made-up data, images with Adam, images with SGD). So a small G after the usual training can mean a layer that learns slowly, and not a layer that is big enough. In the image task with SGD the G of Section 6 says that this layer is not worth growing, and after the long training its doubling gains 7.4 ± 0.3% of the loss.

So in this layer of 8 neurons the number of new units decides how much a growth brings, and the size of the change at the start decides mostly how soon.

**Is a layer with a G near zero big enough, or only slow?** For the layer of 8 neurons in the image task with SGD the answer above is: slow. Section 6 found a G near zero also in the layer of 32 neurons of both image tasks, and there a growth to four times the size gained less than a doubling (Table 19). This layer now doubles or grows to four times its size, and then trains 16 times as long.

| Network | Start | ×2, early | ×4, early | ×2, at the end | ×4, at the end | Networks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Images, Adam | copies | −0.4 ± 0.4 | −1.7 ± 0.5 | −2.7 ± 0.4 | −11.2 ± 0.8 | 6 |
| Images, Adam | new neurons | −0.1 ± 0.1 | +0.3 ± 0.2 | −1.4 ± 0.7 | −2.6 ± 0.6 | 6 |
| Images, SGD | copies | +1.3 ± 0.6 | −0.1 ± 0.4 | +2.2 ± 0.2 | +1.8 ± 0.4 | 6 |
| Images, SGD | new neurons | −0.1 ± 0.1 | −0.1 ± 0.1 | +1.1 ± 0.2 | +2.2 ± 0.2 | 6 |

> Table 26. The layer of 32 neurons that doubles (×2) or grows to four times its size (×4), with a training after the growth that is 16 times as long. Gains in % of the loss before the growth, against the network that did not grow at the same moment: early (after 1.6 times the usual training) and at the end. Below zero the grown network is worse. The copies get the calculated d.

**Answer: mostly big enough. After the long training a growth of this layer costs with Adam, and with SGD it gains +1.1 to +2.2% of the loss, several times less than in the layer of 8.**

- **With Adam the bigger layer ends worse.** At the end copies are at −2.7 ± 0.4 and −11.2 ± 0.8% of the loss (a doubling, four times the size), and new neurons at −1.4 ± 0.7 and −2.6 ± 0.6%. 4 of the 4 numbers are clearly below zero.
- **With SGD the gain is small.** At the end the grown networks are +1.1 to +2.2% of the loss ahead of the network that did not grow, clearly in 4 of the 4 cases. With the same growths the layer of 8 gained +7.4 to +13.3% (Table 25).
- **A growth hardly lowers the best loss.** The lowest loss of the whole training is only 0.1 to 0.6% of the loss before lower with a growth than without, over both optimizers and all growths. The rest of what Table 26 shows comes later in the training, when all these networks get worse on the validation data, at different speeds.
- **What tells the two layers apart.** Without a growth neither network gets much better in the long training: the lowest loss is 99.2 ± 0.3 and 97.8 ± 0.4% of the loss before with the layer of 8, and 99.9 ± 0.1 and 98.5 ± 0.9% with the layer of 32 (Adam, SGD). But the network with the layer of 32 gets worse on the validation data when it only trains longer: without a growth its loss ends +13.7 ± 1.1 and +3.6 ± 1.6% above the loss before (Adam, SGD). The network with the layer of 8 stays where it was: +0.5 ± 0.4 and −0.6 ± 0.4%. So in these two layers a G near zero after the usual training meant "big enough" where more training alone already made the network worse on the validation data, and "slow" where it did not.

**What this means for the rule.** The formula of Experiment 022 gives a difference near the one that learns most in the usual training, and that gain is real there. But for copies it is a gain in time. After 16 times the usual training every difference from 0.03 to 0.5 gave the same loss, in the one layer that was measured: 8 neurons that double. So the calculated d would show where the training after a growth is short: in the search, which judges a candidate after a short training, and when the next growth comes soon. This follows from the measurements here. It was not measured in a search.

## Summary

| Way to grow | Action of growingnn | Its start today | What we measured |
| --- | --- | --- | --- |
| Copies | AddNeurons | the calculated d | After the usual training the formula finds 49 to 91% of what the best fixed d gains, and new neurons that nothing reads gain more with Adam and less in the one dense task with SGD. After a training 16 times as long every d from 0.03 to 0.5 gives the same loss. |
| New channels | WidenConv | random, read with zeros | Best as they are. A reading size brings nothing, a bigger unit brings little and can break the training, and copies do not gain more with any d. After a training 16 times as long they are still ahead of copies with the calculated d with Adam, and not clearly apart from them with SGD. |
| Bigger kernel | WidenConv | zeros in the new places | Size 0 is best. |
| New layer | AddSeqConvLayer | passes on what it gets | Sizes from 0 to 0.1 are equally good. In the convolution network that trains with SGD the training failed after a new layer of every size, also of size 0. |
| Residual layer | AddResConvLayer, AddResLinearLayer | zeros, and for the linear layer also one that passes on what it reads | Size 0 is as good as any size, or better. The start that passes on ends clearly worse than zeros. |
| New block | DuplicateBlock | its BatchNorm multiplies by 0 | A size of 1 to 2 gains 2 to 3 times as much as 0 after 500 steps. After 8,000 steps the block that started at 0 has caught up with a block of size 1. |

> Table 27. Every way to grow, with the start that growingnn uses and what came out for the size of its change.

- **Forgetting has two powers.** Copies forget like $d^4$, because their changes cancel out. Everything that is added to zeros forgets like $d^2$. The rule of Experiment 022 becomes ${d_{\text{best}} = \left(L \,/\, (p \cdot F)\right)^{1/p}}$.
- **The rule needs a learning that grows with d.** Copies have it. New channels, a bigger kernel, a new layer and a residual layer learn as much from zero, so zero is their best size, and growingnn already uses it, except in the second start of AddResLinearLayer.
- **A bigger start is mostly a head start.** After 500 steps a block of size 1 to 2 has gained 2 to 3 times as much as a block that starts at zero, and after 8,000 steps a block of size 1 has no lead left. Only with Adam the blocks of size 2 and 4 are still ahead, by up to 1% of the loss. Copied neurons with every difference from 0.03 to 0.5 give the same loss after a training that is 16 times as long. Two starts are still worse there: exact copies never learn, and a difference of 1 gains 0.4 to 1.6% of the loss less in 3 of 4 tasks. So the calculated d counts where the training after a growth is short.
- **The kind of the new units can last.** New units that nothing reads forget nothing and are as different as a unit can be. After the usual training new channels gain more than copies with the calculated d in every kind of network, and new neurons gain more with Adam and less in the one dense task with SGD. After the long training new channels are still ahead of copies with the calculated d where the network trains with Adam, with a lead that is shrinking in one of the two networks. New neurons and copies are not clearly apart there, but with Adam new neurons are ahead for most of the training, and they end lower when a layer grows several times.
- **Copies change the steps of the training.** The next layer reads a copied unit through two weights, so its step doubles. After the usual training, exact copies of neurons end 0.6 to 1.3% of the loss worse than the network that did not grow with Adam, and 0.6% better with SGD. This is a part of every gain of copies.
- **The number of new units lasts.** After the usual training the gain grows with the logarithm of the size of the layer in the dense networks with Adam, and it flattens even earlier in the convolution networks with a BatchNorm. So a layer should grow by a part of its size. After the long training a layer of 8 neurons still gains 1.4 to 2.1 times as much from a growth to four times the size as from a doubling, and its G is several times as high as after the usual training: a small G there can mean a layer that learns slowly. In the layer of 32 neurons of the image tasks, where more training alone already made the network worse on the validation data, the G near zero was mostly right: after the long training a growth cost with Adam and brought little with SGD. When a layer grows several times, one big step early ends best, and small steps are not better than doublings.

### What was not changed in growingnn

Nothing in growingnn was changed for this report. This is what the measurements say about four possible changes, each with what it still needs:

1. **A duplicated block that starts above zero: no change proposed.** Where the copied block ends with a BatchNorm, DuplicateBlock could leave that BatchNorm at 1, where a new BatchNorm of PyTorch starts, and not set it to 0. Such a block was clearly ahead from 100 steps after the growth, with 2.1 to 2.2 times the gain after 500 steps, and the block that starts at 0 needed several thousand steps to catch up. Three things speak against the change. The head start was gone after 8,000 steps here, and in the CIFAR-10 regression of growingnn the training between two growths (a generation) has about 10,600 steps. The search would likely still prefer the block above zero: in the regression it judges a candidate after about 350 steps (10 epochs on a tenth of the training images), where such a block is already ahead here. With the default search (20 epochs on a simulation set of 32 examples, which is 20 steps when a batch has 32 examples or more) it would see mostly the higher loss right after the growth. And DuplicateBlock gives the BatchNorm of the new block the statistics of a new one (mean 0 and variance 1), and growingnn does not measure them again: with them the Change of the answers is 27 to 28%, against 13 to 16% with measured ones. What would decide it: the CIFAR-10 regression with both starts on several seeds. Blocks that end with another layer, as in the language models, were not measured.
2. **New neurons as a second start of AddNeurons.** Where no normalization reads all neurons of the layer together, new neurons that nothing reads change nothing, and with Adam they gained more than copies. In the one task with SGD copies gained more, so the search could get both starts as candidates and choose. After a training 16 times as long the two were not clearly apart, though with Adam new neurons were ahead for most of it (Section 7). Still needed: growing runs with both starts, as in the comparison that brought the calculated d into AddNeurons.
3. **A bigger step as one more candidate of AddNeurons.** AddNeurons is offered with the growth factors 1.1, 1.5 and 2, and WidenConv with 2 and 4. Where a layer still gains, a factor of 4 gained about twice as much as a factor of 2, and with the law a factor of 1.1 gains about seven times less than a factor of 2. But in a layer whose G is near zero after the usual training a factor of 4 gained less than a factor of 2 (Table 19), and after a training 16 times as long a growth of this layer cost with Adam and brought little with SGD (Section 7). After a training 16 times as long a layer of 8 still gained 1.4 to 2.1 times as much with a factor of 4 as with a factor of 2 (Section 7). So a factor of 4 could be one more candidate, and the search would measure where it helps. Still needed: growing runs with this candidate.
4. **The second start of AddResLinearLayer is an open question.** The action is offered with two starts: zeros, and a layer that passes on what it reads. Here the second one gave a Change of the answers of 85 to 103% and ended clearly worse than zeros in both kinds of network. But the searches of earlier growing runs did not avoid it. In the 1,400 saved searches that measured both starts between the same two layers, the search chose a layer that passes on 140 times and one with zeros 159 times. The two kinds of run differ. The score of the search is higher for a better candidate. In the language models the layer that passes on had a lower score than zeros in 77% of these pairs, and it was chosen 28 times against 48 times. In the image runs its score was lower in 50% of the pairs and higher in 42%, and it was chosen 112 times against 111 times. So the small networks here do not decide it, and we propose no change. Still needed: growing runs with zeros only.
