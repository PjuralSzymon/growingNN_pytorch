# Experiment 020: growing along fixed lists of actions

## Context

Which actions make a language model better while it grows? In Experiment 018 the search widened a small language model two or three times and then chose only small actions: the grown networks stayed below 30,000 parameters, at a validation loss above 3.3. This experiment does not search. The network grows along lists of actions written by hand, so we can see what each kind of action brings, also far past the size where the search stopped. The final network of each list is also trained from scratch, to see whether growing it was worth it.

> [!NOTE] Two results. Widening the token vector by half was the best action: it helped every time, and six of them in a row took the validation loss from 4.21 to 2.96. But no grown network was as good as the same network trained from scratch: the best list ended 0.10 behind, the others more than 1.0.

## Setup

Every run starts from a very small network: one convolution step, one attention step with learned positions and one feed-forward step. In this network a token is described by 4 numbers, its **token vector**. Every step reads the token vector and writes back to it, so its width decides how much the network can say about a token.

The lists use four kinds of action:

- **Widen the token vector by half:** 4 values become 6.
- **Double the token vector:** 4 values become 8.
- **Double the inside of the attention step:** the attention step itself works with twice as many values, and the token vector stays as it is.
- **Copy a step:** a second attention or convolution step is added right after the first one.

A list applies one action after each of the first six generations, and then the network only trains for four more. Each list has a name, used in the whole report:

| List | Gen. 0 | Gen. 1 | Gen. 2 | Gen. 3 | Gen. 4 | Gen. 5 | Final size |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| **Gradual widening** | 4 → 6 | 6 → 9 | 9 → 13 | 13 → 19 | 19 → 28 | 28 → 42 | 98,796 |
| **Doubling** | 4 → 8 | 8 → 16 | 16 → 32 | 32 → 64 | 64 → 128 | 128 → 256 | 602,124 |
| **Doubling + wide attention** | 4 → 8 | 8 → 16 | 16 → 32 | 32 → 64 | attention 4 → 8 | attention 8 → 16 | 153,612 |
| **Doubling + attention copies** | 4 → 8 | 8 → 16 | 16 → 32 | 32 → 64 | copy attention | copy attention | 152,716 |
| **Doubling + convolution copies** | 4 → 8 | 8 → 16 | 16 → 32 | 32 → 64 | copy convolution | copy convolution | 152,740 |
| **Short doubling** | 4 → 8 | 8 → 16 | 16 → 32 | 32 → 64 | — | — | 150,540 |
| **Short doubling, no attention** | 4 → 8 | 8 → 16 | 16 → 32 | 32 → 64 | — | — | 133,068 |

> [!CAPTION] Table 1. The seven lists: what changes after each generation. "4 → 6" is the width of the token vector before and after the action; "attention 4 → 8" is the inside of the attention step. "Final size" is the number of parameters. The last two lists are controls that stop after four actions; the last one starts without an attention step.

All lists widen the token vector first, because only that adds many parameters: the embedding, the positions and the output layer get wider with it. Every list grew with two seeds, and the final networks of the first five lists were also trained from scratch with two seeds: 24 runs. Every action is one the search could have chosen at that moment.

| Setting | Value |
| --- | --- |
| Data | TinyStories, a 1,024-token tokenizer, windows of 256 tokens |
| Start | 9,420 parameters; 8,328 without the attention step |
| Training | 10 generations of 10 epochs, 100,000 new windows an epoch, batch 128, AdamW without weight decay, gradient clipping at 1 |
| Learning rate | one value for each generation, falling from 0.0099 to 0.001 along a cosine |
| From scratch | the final network of the list with new random weights: the same 100 epochs and learning rates, no actions |

> [!CAPTION] Table 2. Settings, the same for every run.

## Which action brought the most benefit?

**What we check: how the validation loss moves along every list, and how much it changes after each kind of action.**

![Validation loss and parameters of the grown networks](/assets/experiments/020-grown-training.png)

> [!CAPTION] Figure 1. The seven grown runs of seed 1. Top: validation loss after every epoch; the numbers under the Gradual widening line are its widenings of the token vector. Bottom: parameters on a log scale. Gray lines are generation boundaries (10 epochs per generation); an action is applied at the boundary. The four doubling lists that never copy a step lie on top of each other near 4.2.

- **Gradual widening is the best line.** After each of the first six generations it did the same thing: it widened the token vector by half, 4 → 6 → 9 → 13 → 19 → 28 → 42. A clear drop of the loss followed every time.
- **Doubling goes nowhere.** It reached 602,124 parameters, six times more than Gradual widening, and its loss stayed near 4.2. Doubling the inside of the attention step did not help it either.
- **The two lists that copy a step have one jump.** They are stuck with the other doubling lists until the first copied step after generation 4. Then the loss falls from about 4.2 to 3.7 in one generation, and the second copied step changes almost nothing.

| Action | Times applied | Parameters added | Change of the validation loss after it |
| --- | ---: | ---: | ---: |
| **Widen the token vector by half** | 12 | 4,704 to 32,928 | -0.307 to -0.118 |
| Copy a step, the first time | 4 | 1,088 to 1,100 | -0.475 to -0.451 |
| Copy a step, the second time | 4 | 1,088 to 1,100 | -0.029 to -0.016 |
| Double the token vector | 20 | 8,316 to 301,056 | -0.019 to +0.013 |
| Double the inside of the attention step | 4 | 1,024 to 2,048 | -0.007 to -0.004 |
| No action, only training (the two controls) | 8 | 0 | -0.010 to -0.002 |

> [!CAPTION] Table 3. Every action of the grown runs, both seeds. The change is from right before the action to the end of the next generation, so it includes 10 epochs of training. The last row is the same for the two controls after generations 4 and 5, when the other lists got their last two actions. Actions that several lists share are counted once.

**Answer: widening the token vector by half.** It lowered the loss all 12 times, by 0.12 to 0.31. The first copied step brought the largest single drop, 0.45 to 0.47, but only once, and only because it freed a network that doubling had left stuck (explained below). The second copy brought 0.02 to 0.03. In Experiment 018, where the networks were not stuck, a copied step brought 0.01 to 0.04 and a widening by half 0.20 to 0.29, so the order is the same there.

More parameters are not the reason: doubling adds the most of all, and the loss moved about as little as without any action (-0.003 on average, against -0.007).

### What happened in Gradual widening?

**What we check: the loss around each of its six widenings.**

| After generation | Token vector | Parameters | Loss before the widening | Right after it | 1 epoch later | 10 epochs later |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0 | 4 → 6 | 9,420 → 14,124 | 4.201 | 4.359 | 3.953 | 3.909 |
| 1 | 6 → 9 | 14,124 → 21,180 | 3.909 | 4.080 | 3.713 | 3.668 |
| 2 | 9 → 13 | 21,180 → 30,588 | 3.668 | 4.265 | 3.542 | 3.474 |
| 3 | 13 → 19 | 30,588 → 44,700 | 3.474 | 4.222 | 3.382 | 3.292 |
| 4 | 19 → 28 | 44,700 → 65,868 | 3.292 | 4.193 | 3.240 | 3.124 |
| 5 | 28 → 42 | 65,868 → 98,796 | 3.124 | 3.340 | 3.098 | 3.007 |

> [!CAPTION] Table 4. The six widenings of Gradual widening, seed 1. All losses are validation losses. Seed 2 shows the same.

**Answer: every widening first hurts the network and then makes it better than before.** To make 6 values out of 4, the action mixes neighboring values. The mix is not exactly the old network, so the loss jumps up: after the second to fifth widening it was back at 4.06 to 4.55, about where the start network was. But the new values all differ from each other, so each can learn something of its own. One epoch was enough to get below the loss from before the widening, every time and in both seeds. The gain gets smaller on the way: the first widening lowered the loss by 0.29 to 0.31, the sixth by 0.12. The network gets wider and the learning rate falls at the same time, so we cannot say which of the two causes it.

## Is a grown network as good as the same network trained from scratch?

Every final network was trained in two ways. Both end with exactly the same layers and sizes, after the same 100 epochs:

- **Grown:** starts with 9,420 parameters, gets its actions one by one, and has its final size only after generation 5.
- **From scratch:** has the final size from the first epoch, starts with new random weights, and gets no actions.

**What we check: the validation loss after the last epoch.**

![Validation loss after the last epoch, grown and from scratch](/assets/experiments/020-final-loss.png)

> [!CAPTION] Figure 2. Validation loss after epoch 100: grown along the list (filled) and the same network trained from scratch (hollow). One dot per seed; the seeds differ by at most 0.02, so most pairs look like one dot. The numbers are means of the two seeds. The two controls were not trained from scratch.

**Answer: no, for every list.** Two different things are behind it.

**The doubling lists ended 1.0 to 1.6 behind, because doubling left them stuck.** The networks themselves are good: from scratch they reach 2.60 to 2.74. So this gap is about how the doubling action sets its new weights, not about the structure it builds.

**Gradual widening learned all the way and still ended 0.10 behind.** This is the comparison that matters most, because here growing worked:

![Gradual widening, grown and from scratch](/assets/experiments/020-gradual-widening-from-scratch.png)

> [!CAPTION] Figure 3. Gradual widening, seed 1: validation loss after every epoch of the grown network (solid) and of its final network trained from scratch (dashed). Gray lines are generation boundaries (10 epochs per generation).

The network from scratch was better after 4 epochs (seed 1) and 6 epochs (seed 2) than the grown one after all 100. Growing did not save time either: both took 25 to 26 minutes. Why the grown network stays behind was not tested. A likely reason is that it had its final size only for the last 40 epochs, when the learning rate had already fallen from 0.0099 to 0.0028 and lower.

**What this means:** when the final network is already known, training it from scratch is better than growing it with these actions. What growing can still bring is finding a good network, and this experiment does not test that, because the lists were written by hand.

The networks from scratch also show which structure is worth building. With the token vector at 64 values and almost the same number of parameters, a wide attention step reached 2.60, and two more attention or convolution steps 2.64. All three beat Doubling, which put four times as many parameters into the token vector alone (2.74). So a very wide token vector is not the best place for parameters. Growing did not show this, because those grown networks were stuck.

## Why did the doubling lists get stuck?

**What we check: how many values of the token vector really differ from each other.** Two short checks repeated the actions on the start network, with 3 epochs of training before and after each change.

| Change to the network | Values in the token vector | Values that really differ | Loss before | 3 epochs after |
| --- | ---: | ---: | ---: | ---: |
| widened by half | 4 → 6 | 4 → 6 | 4.23 | 3.94 |
| doubled | 4 → 8 | 4 → 4 | 4.23 | 4.21 |
| doubled, then a little random noise on the token embedding | 4 → 8 | 4 → 8 | 4.23 | 3.76 |
| doubled four times | 4 → 64 | 4 → 4 | 4.22 | 4.23 |
| doubled four times, then the attention step copied | 64 | 4 → 8 | 4.23 | 3.75 |
| the attention step copied a second time | 64 | 8 → 8 | 3.75 | 3.73 |
| doubled four times, then the convolution step copied | 64 | 4 → 8 | 4.23 | 3.74 |
| the convolution step copied a second time | 64 | 8 → 8 | 3.74 | 3.71 |

> [!CAPTION] Table 5. The short checks, seed 1, with the training settings of the experiment and a constant learning rate of 0.01. "Values that really differ": how many values of the token embedding are not a copy or a mix of the others, before the change and 3 epochs after it. The noise is 1% of the embedding's spread.

**Answer: doubling adds copies, not new values.** It makes two equal copies of every value. Equal copies get the same correction in every training step, so they stay equal: after four doublings the network has 64 values and still uses only 4. With a little noise the copies are no longer equal, and the same doubled network learns.

**This also explains the jump of the copied step.** After four doublings each value has 16 equal copies, and the new step reads only 2 of them. Those 2 begin to differ from the other 14, so the network goes from 4 different values to 8, and the loss falls. The second copied step reads the same 2 copies, so it frees nothing new.

## Summary

- **Best action: widening the token vector by half.** It helped 12 times out of 12 and took the validation loss from 4.21 to 2.96 (means of two seeds). The search of Experiment 018 used it only two or three times and stopped; going on was worth it.
- **Doubling the token vector was broken.** It adds parameters but no new values, and the network stops learning. These runs used the action as it was then; growingnn now makes the two copies differ, which only short runs have checked so far.
- **For copying a step and for a wider attention step, growing gave no clear answer.** The lists used them only on a stuck network. Trained from scratch, the network with the wide attention step was the best of all (2.60).
- **Growing lost to training from scratch on every list**, by 0.10 even where it worked. With these actions, growing is not a better way to train a network we already know.
