# Experiment 020: growing along fixed lists of actions

## Context

Which actions make a language model better while it grows? In Experiment 018 the search widened a small language model two or three times and then chose only small actions: the grown networks stayed below 30,000 parameters, at a validation loss above 3.3. This experiment does not search. The network grows along lists of actions written by hand, so we can see what each kind of action brings, also far past the size where the search stopped. The final networks are also trained from scratch, to see whether growing them was worth it.

> [!NOTE] The first runs learned badly, because doubling a layer did not work: it made two equal copies of every neuron. We found the cause and fixed it, and the same lists now end 1.0 to 1.5 lower in validation loss. With the fix, the best list doubled the width of the network four times and then made its attention step wider: the validation loss fell from 4.21 to 2.68. Every grown network still ended a little behind the same network trained from scratch, by 0.03 to 0.10.

> [!NOTE] **What this does not show yet:** doubling is clearly better with the fix on these lists. How much the fix helps when the search chooses the actions, or on another task, is not tested.

## What was wrong at first, and what did the fix change?

The network describes every token by a few numbers, its **token vector**: 4 at the start. Seven lists of actions make it wider in different ways. Six of them double it, 4 → 8 → 16 and so on. One, Gradual widening, makes it wider by half each time.

**What we saw first: the doubling lists hardly learned.**

![Validation loss and parameters before the fix](/assets/experiments/020-grown-training-before-fix.png)

> [!CAPTION] Figure 1. Before the fix: the seven lists, seed 1. Top: validation loss after every epoch; the numbers under the Gradual widening line are its widenings of the token vector. Bottom: parameters on a log scale. Each line is one list of actions; Table 3 says what each list does. Gray lines are generation boundaries (10 epochs per generation); an action is applied at the boundary.

Before the fix, Doubling grew to 602,124 parameters and its loss stayed near 4.2, where it had started. Gradual widening reached 2.96 with six times fewer parameters. So the size was not the problem; the doubling was. Every doubling in Figure 1 was followed by a flat line, and every widening by half by a clear drop.

**How a layer gets wider.** The action Add neurons makes a layer wider by ×1.5 or ×2, and it has to keep what the network has learned. With ×1.5 every new neuron is a different mix of two neighbouring old neurons. With ×2 every neuron gets a second copy of itself, and the weights that read both copies are halved, so the network computes the same as before:

![Doubling one neuron in a small example network](/assets/experiments/020-doubling-a-neuron.png)

> [!CAPTION] Figure 2. Doubling neuron n1 in a small example network with made-up numbers and no activation function. In each circle: the neuron's name and its value for the inputs x1 = 1 and x2 = 0.5. On each line: the weight. Left: the network before. Middle: before the fix, the copy n1' (green) gets exactly the weights of n1 (orange), and both send half of the old weight 1.5 to the output. Right: now, 10% of the weights of the next neuron, n2, is added to n1 and taken from n1'. In all three the output stays 1.3, so doubling does not change what the network computes.

**Why an exact copy is a problem.** In the middle of Figure 2, n1 and n1' have the same weights in and the same weight out, so they compute the same value and training gives them the same correction g in every step. After the step they are still equal: w − η·g = w − η·g. They stay copies for good, and the wider network learns nothing the narrower one could not. Short checks counted how many values of the token vector really differ from each other:

| Change to the network | Values in the token vector | Values that really differ | Loss before | 3 epochs after |
| --- | ---: | ---: | ---: | ---: |
| widened by half | 4 → 6 | 4 → 6 | 4.23 | 3.94 |
| doubled, equal copies | 4 → 8 | 4 → 4 | 4.23 | 4.21 |
| doubled, then a little random noise on the token embedding | 4 → 8 | 4 → 8 | 4.23 | 3.76 |
| doubled four times, equal copies | 4 → 64 | 4 → 4 | 4.22 | 4.23 |

> [!CAPTION] Table 1. The short checks, made before the fix, one seed: 3 epochs of training before and after each change, at a constant learning rate of 0.01. "Values that really differ": how many values of the token embedding are not a copy or a mix of the others, before the change and 3 epochs after it. The noise is 1% of the embedding's spread.

After four doublings the network had 64 values and still used only 4. With a little noise the copies were no longer equal, and the same doubled network learned. This is also why the two lists that copy a step came partly unstuck at epoch 50: the new step reads only some of the copies, so those begin to differ from the rest.

**The fix: copies that differ a little** (right of Figure 2). growingnn now adds 10% of the next neuron's weights to one copy and takes the same amount from the other. Their values differ (0.83 and 0.77), but their sum and the output stay the same, and from the first step they get different corrections. Nothing else in growingnn changed between the two sets of runs.

![Validation loss and parameters with the fix](/assets/experiments/020-grown-training.png)

> [!CAPTION] Figure 3. With the fix: the same seven lists and the same seed, drawn as in Figure 1. The loss axis starts a little lower, at 2.6, because the losses now get that low.

Now the loss falls after every doubling, and the doubling lists are ahead of Gradual widening from the first one on. Only Short doubling, no attention, is caught up again, at about epoch 75.

| List | Before the fix | Now | Difference |
| --- | ---: | ---: | ---: |
| Gradual widening (never doubles) | 2.962 | 2.959 | -0.003 |
| Doubling | 4.184 | 2.771 | -1.413 |
| Doubling + wide attention | 4.181 | 2.680 | -1.501 |
| Doubling + attention copies | 3.707 | 2.710 | -0.997 |
| Doubling + convolution copies | 3.686 | 2.712 | -0.974 |
| Short doubling | 4.181 | 2.827 | -1.353 |
| Short doubling, no attention | 4.170 | 2.978 | -1.193 |

> [!CAPTION] Table 2. Validation loss after the last epoch, means of two seeds, before the fix and now. Gradual widening has no doubling, so it shows how little the result moves without the fix.

**Answer: the fix works.** Every list that doubles now ends 0.97 to 1.50 lower, and the one that never doubles stayed where it was. The rest of this report uses the runs with the fix.

## Setup

Every run starts from a very small network: one convolution step, one attention step with learned positions and one feed-forward step. Every step reads the token vector and writes back to it, so its width decides how much the network can say about a token.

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

> [!CAPTION] Table 3. The seven lists: what changes after each generation. "4 → 6" is the width of the token vector before and after the action; "attention 4 → 8" is the inside of the attention step. "Final size" is the number of parameters. The last two lists are controls that stop after four actions; the last one starts without an attention step.

All lists widen the token vector first, because only that adds many parameters: the embedding, the positions and the output layer get wider with it. Every list grew with two seeds, and the final networks of the first five lists were also trained from scratch with two seeds. Every action is one the search could have chosen at that moment.

| Setting | Value |
| --- | --- |
| Data | TinyStories, a 1,024-token tokenizer, windows of 256 tokens |
| Start | 9,420 parameters; 8,328 without the attention step |
| Training | 10 generations of 10 epochs, 100,000 new windows an epoch, batch 128, AdamW without weight decay, gradient clipping at 1 |
| Learning rate | one value for each generation, falling from 0.0099 to 0.001 along a cosine |
| From scratch | the final network of the list with new random weights: the same 100 epochs and learning rates, no actions |

> [!CAPTION] Table 4. Settings, the same for every run.

## Which action brought the most benefit?

**What we check: how the validation loss moves along every list, and how much it changes after each kind of action.**

![Validation loss of the grown networks from epoch 40 on](/assets/experiments/020-grown-training-from-epoch-40.png)

> [!CAPTION] Figure 4. The validation losses of Figure 3 from epoch 40 on, at a larger scale: seed 1, after every epoch. Gray lines are generation boundaries (10 epochs per generation); the last two actions are applied at epochs 50 and 60. The five doubling lists that start with attention have the same actions until epoch 50.

| Action | Times applied | Parameters added | Loss right after it | Loss 10 epochs later |
| --- | ---: | ---: | ---: | ---: |
| **Double the token vector**, the first four times | 48 | 8,316 to 75,264 | -0.001 to +0.002 | -0.492 to -0.094 |
| Double the token vector, the fifth and sixth time | 4 | 150,528 to 301,056 | no change | -0.061 to -0.023 |
| Widen the token vector by half | 12 | 4,704 to 32,928 | +0.078 to +0.857 | -0.304 to -0.116 |
| Double the inside of the attention step | 4 | 1,024 to 2,048 | +0.191 to +0.329 | -0.099 to -0.071 |
| Copy a step | 8 | 1,088 to 1,100 | no change | -0.109 to -0.052 |
| No action, only training (the two controls) | 8 | 0 | — | -0.039 to -0.014 |

> [!CAPTION] Table 5. Every action of the grown runs, both seeds: the smallest and the largest change of the validation loss from right before the action (below zero is better). "Right after it" is before any training; "10 epochs later" is the end of the next generation. The last row is the two controls after generations 4 and 5, when the other lists got their last two actions.

**Answer: doubling the token vector, while it is still narrow. Later, changing a step brings more.** The gains in Table 5 come from different moments of a run, so the fair comparisons are the two moments where different actions start from the same kind of network.

**The first action.** From the same start network, doubling lowered the loss by 0.46 to 0.49, widening by half by 0.29 to 0.30. Doubling also adds twice as many parameters, but it stays ahead at a similar size: after 30 epochs and with 37,644 parameters, Short doubling was at 3.36; after 40 epochs and with 44,700 parameters, Gradual widening was at 3.47.

Doubling also keeps what the network has learned: the loss right after it moves by less than 0.003. Widening by half mixes neighboring values, so the loss first jumps up by 0.08 to 0.86. One epoch of training wins that back.

**The last two actions.** Five lists make the same four doublings, to 64 values, and then differ:

| Last two actions | Parameters added | Final loss, seed 1 | Final loss, seed 2 |
| --- | ---: | ---: | ---: |
| **double the inside of the attention step, twice** | 3,072 | 2.670 | 2.689 |
| copy the attention step, twice | 2,176 | 2.711 | 2.709 |
| copy the convolution step, twice | 2,200 | 2.700 | 2.724 |
| double the token vector, twice | 451,584 | 2.770 | 2.772 |
| nothing, only training | 0 | 2.820 | 2.834 |

> [!CAPTION] Table 6. The five lists that start with attention and double the token vector four times: what they do after generations 4 and 5, and the validation loss after the last epoch.

With 64 values in the token vector, the steps are a better place for new parameters. A wider attention step was best and a copied step came close, each with only 2,000 to 3,000 new parameters. Two more doublings added 451,584 parameters and brought less. This order is the same in both seeds, but the lead of the wider attention step over the copies is small: 0.03, when two seeds of one list differ by up to 0.02. Widening the attention step also has a setback: the loss jumps up by 0.19 to 0.33, and one epoch wins it back.

Attention in the start network helps too: the same four doublings ended at 2.83 with it and at 2.98 without it. The start with attention also has the learned positions, so its network is 13% larger.

## Is a grown network as good as the same network trained from scratch?

Every final network was trained in two ways. Both end with exactly the same layers and sizes, after the same 100 epochs:

- **Grown:** starts with 9,420 parameters, gets its actions one by one, and has its final size only after generation 5.
- **From scratch:** has the final size from the first epoch, starts with new random weights, and gets no actions.

**What we check: the validation loss after the last epoch.**

![Validation loss after the last epoch, grown and from scratch](/assets/experiments/020-final-loss.png)

> [!CAPTION] Figure 5. Validation loss after epoch 100: grown along the list (filled) and the same network trained from scratch (hollow), the best grown network on top. One dot per seed; where two seeds are close they look like one dot. The numbers are means of the two seeds. The two controls were not trained from scratch.

**Answer: no, but the doubling lists come close.** They ended 0.03 to 0.08 behind, Gradual widening 0.10. From scratch was better in both seeds of every list, and it got there sooner: after 10 to 50 epochs, depending on the list, it was already better than the grown network after all 100.

Why grown networks stay behind was not tested. A likely reason is that they have their final size only for the last 40 epochs, when the learning rate has already fallen from 0.0099 to 0.0028 and lower.

Growing did rank the networks correctly. Grown or from scratch, the order is the same: the wide attention step first, then the copied steps, then Doubling with four times as many parameters, then Gradual widening. So for these five, the grown networks already show which structure is worth building. Finding a good network is what growing is for, but this experiment does not test that, because the lists were written by hand.

## Summary

- **Doubling was broken and now works.** Its two copies of a neuron were equal and stayed equal. Now they differ a little, and the same lists end 1.0 to 1.5 lower. Whether the search grows better networks with the fix is not tested yet.
- **Best list: double the token vector four times, then make the attention step wider.** The loss fell from 4.21 to 2.68 at 153,612 parameters. Doubling all six times reached only 2.77 at 602,124.
- **Widening by half works too, but more slowly.** It helped every time and ended at 2.96, with 98,796 parameters.
- **Growing still loses to training from scratch on every list**, by 0.03 to 0.10. When the final network is already known, training it from scratch is better.
