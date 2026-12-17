# Experiment 018: training settings for growing a TinyStories language model

## Context

In Experiment 017 the grown language models stayed at a test loss of 2.51 and 2.77. This experiment looks for the training settings around the algorithm that let growingnn grow a TinyStories language model from 8,328 parameters into a good one of at most 500,000 parameters.

## Setup

The experiment tests the settings one at a time, in five stages: the optimizer and learning rate (stage 1), the starting network (stage 2, in two parts), the learning rate over the run (stage 3), the weight of the parameter count in the search's score (stage 4), and all chosen settings together in a longer run (stage 5). Each stage's winner is used by every later stage; the rules for choosing a winner were fixed before any run. Stage 1 and stage 2.1 train fixed networks that do not grow; from stage 2.2 on the networks grow.

| Fixed in every run | Value |
| --- | --- |
| Data | all of TinyStories; the validation split's stories split in half into validation and test |
| Tokenizer | byte-level BPE, 1,024 tokens; 1.322 of our tokens for one token of the TinyStories paper |
| Training | windows of 256 tokens, 100,000 new windows per epoch, batch 128, gradient clipping at 1, no weight decay |
| Growth | generations of 10 epochs; growth actions only (no shrinking, no dropout) |
| Search | Monte Carlo 2, 5 minutes, or longer until every candidate is scored once. A candidate is scored by its next-token validation loss after 2 epochs on 5,000 training windows. The 4 best are then measured 2 more times on the whole validation set, and the best of them is applied |
| Size goal | at most 500,000 parameters, checked at the end; nothing limits the search to it |
| Time | 72 hours of training for the whole experiment |

> [!CAPTION] Table 1. Settings that no stage changes.

## Stage 1: optimizer and learning rate

Stage 1 picks the optimizer and its learning rate. To do it quickly it trains a fixed network that does not grow (378,816 parameters) for 30 epochs, 17 minutes a run, with six settings: SGD with momentum 0.9 at learning rates 0.1, 0.3 and 1.0, and AdamW at 0.001, 0.003 and 0.01. The one with the lowest validation loss wins and is used by every later stage.

![Stage 1: optimizer and learning rate](/assets/experiments/018-stage1-optimizer.png)

> [!CAPTION] Figure 1a. Next-token loss of the fixed network for each optimizer and learning rate; training (bold) and validation (dotted). One training of 30 epochs, no growth, so no generation boundaries.

**AdamW at learning rate 0.01 reached the lowest validation loss, 2.155**; the other settings ended between 2.184 and 2.266. It is the highest learning rate tested for AdamW, so a higher rate may be better still. The AdamW runs were not compared on the planned schedule: growingnn never trains below a learning rate of 0.001, so AdamW at 0.001 trained at a constant rate and the other two stopped falling at 0.001.

The network trained in this stage is an example structure based on the LFM2 model, with six convolution blocks at width 64; it does not come from another experiment.

![Networks of stage 1: optimizer and learning rate](/assets/experiments/018-stage1-fixed-network-block.png)

> [!CAPTION] Figure 1b. The fixed network of stage 1 with one of its six blocks (the input at the top). The [whole network](/assets/experiments/018-stage2-network-six_blocks_kernel3.png) repeats the part from `norms.0` to the second `add` six times. Blue: the layers of the convolution step. [[How to read network graphs|How to read this graph]].

**Decision:** AdamW at learning rate 0.01.

## Stage 2: starting network

The search has no action that adds attention, so a grown network has attention only when it starts with it. The starting network is therefore chosen in two steps: stage 2.1 checks on large fixed networks which kind of block is worth starting with, and stage 2.2 grows small networks made of those blocks.

### Stage 2.1: building block type

Which kind of block learns TinyStories best? Four fixed networks of about 380,000 parameters (width 64, six blocks) train for 30 epochs with the winner of stage 1. They differ only in the mixing step, the part of a block that reads earlier tokens:

1. **Convolutions, kernel 3.** The network of stage 1. It sees 13 tokens.
2. **Convolutions, kernel 7.** It sees 37 tokens.
3. **Attention in the last two blocks.** It sees the whole window of 256 tokens.
4. **Attention in the last two blocks, with learned positions.** The same, and it can also tell how far back a token is.

Attention goes on to stage 2.2 only when it beats the best convolution network by 0.03 or more, and learned positions only when they lower the loss by another 0.02. The kernel does not go on, because the search can widen a kernel itself.

![Networks of stage 2.1: building block type](/assets/experiments/018-stage2-architectures.png)

> [!CAPTION] Figure 2a. The three kinds of block, each drawn as a network with one block (the input at the top). Colored: the mixing step; yellow: the learned positions. Networks 1 and 2 have six blocks of their kind. Networks 3 and 4 have four blocks of the first kind and then two attention blocks, and only 4 has the learned positions. The whole networks: [1](/assets/experiments/018-stage2-network-six_blocks_kernel3.png), [2](/assets/experiments/018-stage2-network-six_blocks_kernel7.png), [3](/assets/experiments/018-stage2-network-six_blocks_attention.png), [4](/assets/experiments/018-stage2-network-six_blocks_attention_positions.png). [[How to read network graphs|How to read this graph]].

![Stage 2.1: building block type](/assets/experiments/018-stage2-context.png)

> [!CAPTION] Figure 2b. Next-token loss of the fixed-size network for each way to see earlier tokens; training (bold) and validation (dotted). One training of 30 epochs, no growth.

| Setting | Parameters | Tokens it sees | Validation loss | Test loss | Test loss per paper token | Test tokens right | Minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| convolutions, kernel 3 | 378,816 | 13 | 2.155 | 2.143 | 2.833 | 49.1% | 17 |
| convolutions, kernel 7 | 380,352 | 37 | 2.048 | 2.032 | 2.687 | 51.4% | 17 |
| last two blocks attention | 378,432 | 256 | 1.998 | 1.984 | 2.623 | 53.0% | 19 |
| **last two blocks attention, learned positions** | 394,816 | 256 | **1.921** | 1.906 | 2.520 | 54.8% | 19 |

> [!CAPTION] Table 2. Stage 2.1: building block type, seed 1. Bold: the lowest validation loss. "Per paper token" is the test loss times 1.322, comparable with the TinyStories paper.

**Decision:** attention with learned positions: validation loss 1.9208 against 2.0481 of the best convolution-only network; an attention start runs in stage 2.2.

### Stage 2.2: starting architecture

Stage 2.1 let attention with learned positions through, so this stage checks whether attention also helps a small network that grows. It grows three starting networks (Figure 3a) for 100 epochs each, with a search after every 10 epochs:

1. **Width 4, convolution** (8,328 parameters). One convolution block, the smallest start.
2. **Width 4, with attention** (9,420 parameters). The same network with one attention step and learned positions added. It wins only when its validation loss is lower by 0.02 or more.
3. **Width 8, convolution** (16,880 parameters). The start of Experiment 017, twice as wide. It is only a reference and cannot win, because this experiment is about growing from 8,328 parameters.

![Networks of stage 2.2: starting architecture](/assets/experiments/018-stage3-starting-networks.png)

> [!CAPTION] Figure 3a. The three starting networks, drawn whole (the input at the top). Blue: the convolution step, green: the attention step, yellow: the learned positions. [[How to read network graphs|How to read this graph]].

![Stage 2.2: starting architecture](/assets/experiments/018-stage3-start.png)

> [!CAPTION] Figure 3b. Growth runs from each starting network. Top: next-token loss, training (bold) and validation (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (10 epochs per generation); a search follows each one.

| Run | Parameters | Width of the token vector | Tokens it sees | Validation loss | Test loss | Test loss per paper token | Hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| width 4, one convolution block | 8,328 → 28,047 | 4 → 13 | 11 | 3.366 | 3.355 | 4.436 | 2.0 |
| width 4, with one attention step and learned positions | 9,420 → 22,214 | 4 → 9 | 256 | 3.563 | 3.554 | 4.698 | 2.2 |
| width 8 (start of Experiment 017) | 16,880 → 27,064 | 8 → 12 | 11 | 3.317 | 3.306 | 4.371 | 2.5 |

> [!CAPTION] Table 3. Stage 2.2: starting architecture, seed 1. "Per paper token" is the test loss times 1.322, comparable with the TinyStories paper.

**Decision:** start from width 4 (8,328 parameters).

## Stage 3: learning rate over the run

Should the learning rate fall during the whole run, or stay constant while the network grows? The width-4 start grows again, now at a constant rate for 80 epochs, and then trains for 20 epochs on a cosine without growing. It is compared with the run of stage 2.2, which has one cosine over all 100 epochs, and wins only when its validation loss is lower by 0.02 or more.

![Stage 3: learning rate over the run](/assets/experiments/018-stage4-schedule.png)

> [!CAPTION] Figure 4. The two learning-rate schedules. Top: next-token loss, training (bold) and validation (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (10 epochs per generation); the final training of the constant schedule has none.

**Decision:** one cosine over all epochs (validation loss 3.366 against 3.571).

## Stage 4: parameter weight in the search score

Should the search prefer small networks? Its score can also count the parameters, here with a weight of 0 (as in the earlier stages), 0.1 or 0.5. All three runs start from the width-4 network, the one chosen in stage 2.2; the width-8 network was only a reference there. The winner is the smallest network within 0.02 of the best validation loss.

![Stage 4: parameter weight in the search score](/assets/experiments/018-stage5-parameter-weight.png)

> [!CAPTION] Figure 5. Growth runs for each weight of the parameter count in the search's score. Top: next-token loss, training (bold) and validation (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (10 epochs per generation).

| Run | Parameters | Width of the token vector | Tokens it sees | Validation loss | Test loss | Test loss per paper token | Hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parameter weight 0 | 8,328 → 28,047 | 4 → 13 | 11 | 3.366 | 3.355 | 4.436 | 2.0 |
| parameter weight 0.1 | 8,328 → 19,366 | 4 → 9 | 9 | 3.569 | 3.557 | 4.702 | 2.1 |
| parameter weight 0.5 | 8,328 → 12,876 | 4 → 6 | 5 | 3.832 | 3.818 | 5.048 | 1.5 |

> [!CAPTION] Table 4. Stage 4: parameter weight in the search score, seed 1. "Per paper token" is the test loss times 1.322, comparable with the TinyStories paper.

**Decision:** parameter weight 0.

## Stage 5: final

All chosen settings together, planned for 550 epochs on two seeds. The run was stopped by hand because it was too slow, and seed 2 did not run. Figure 6 shows the first 300 epochs of seed 1.

**What we check: does a longer run grow a better network?**

![Stage 5: final](/assets/experiments/018-stage6-final.png)

> [!CAPTION] Figure 6. The final setting, seed 1. Top: next-token loss, training (bold) and validation (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (10 epochs per generation).

**Answer: no.** After 300 epochs the validation loss was 3.507 with 20,518 parameters. The same setting reached 3.366 in 100 epochs in stage 2.2. The epochs that are not shown change nothing: at epoch 420, the last one recorded, the loss was 3.491.

## Summary

The stages chose AdamW at learning rate 0.01, the width-4 start, one cosine over the run and parameter weight 0. Growing did not give a good language model: the best growth run ended at a validation loss of 3.317 with 27,064 parameters, while a fixed network of 394,816 parameters reached 1.921 in 19 minutes.

**For future experiments: use attention blocks with learned positions.** In stage 2.1 they were the best block: with attention in the last two of its six blocks, the network reached a validation loss of 1.921, against 2.048 for the best network of only convolutions and about the same size.

**Stage 2.2 was a mistake, and its result is misleading.** It should have taken the block that won stage 2.1 and grown it in different configurations. Instead it compared one small attention start with convolution starts and chose a convolution start, so stages 3 to 5 did not use what stage 2.1 had found. The comparison does not show that attention is worse: its run only widened the token vector one time less. Convolution runs that stopped at the same width ended at the same loss (3.563 with attention, 3.566 to 3.579 without).

The searches show why the networks stayed small:

- **The best action was to widen the token vector.** Every widening was followed by a large drop of the loss, and no other action was.
- **The search stopped choosing it**, because it trains a candidate too briefly to see the gain: about 80 steps, where we estimate that it needs about 780.
- **The search took 93% of the final run's time**, and 21% of that went into drawing PDFs.

Every setting ran on one seed.

### What was the best action?

**Widening the token vector.** The token vector is the list of values that describes one token; every step of the network reads it and writes back to it. A run starts with 4 values (8 in the width-8 start), and each widening makes the list 1.5 times as long: 4 → 6 → 9 → 13.

![Validation loss of every growth run, by the width of its token vector](/assets/experiments/018-loss-by-width.png)

> [!CAPTION] Figure 7. Validation loss of all 8 growth runs over their first 100 epochs: the runs of stages 2.2 to 5, and an earlier run of the chosen setting that was stopped by hand. The color is the width of the token vector at epoch 100. Gray lines are generation boundaries (10 epochs); an action is applied at each one.

Every large drop in Figure 7 is a widening. The 5 runs that stopped at width 9 did not all have the same settings, and still ended within 0.016 of each other. The run that widened once more ended at 3.366, and the run that stopped at width 6 at 3.832.

| Action | Times chosen | Parameters added | Change of the validation loss in the next 10 epochs |
| --- | ---: | ---: | ---: |
| **Widen the token vector** | 15 | 4,158 to 8,428 | **-0.291 to -0.196** |
| Duplicate a step | 22 | 142 to 420 | -0.041 to -0.007 |
| Widen an inner width | 10 | 68 to 162 | -0.015 to -0.005 |
| Widen a convolution | 3 | 12 to 18 | -0.006 to -0.002 |
| Add a residual linear layer | 50 | 20 to 156 | -0.023 to +0.006 |
| Add a sequential linear layer | 6 | 20 to 90 | -0.007 to +0.001 |

> [!CAPTION] Table 5. Every action chosen in these runs. The change of the loss includes the 10 epochs of training after the action. A step is one half of a block: the mixing step or the feed-forward step.

A widening also adds many more parameters than the other actions, so this is not the gain per parameter. But the small actions do not add up to it: the last 27 actions of the final run, none of them a widening, lowered the loss by 0.151 together. The one widening from 9 to 13 lowered it by 0.196.

**What this means for stages 2.2 to 4:** the attention start, the constant learning rate and the parameter weight 0.1 all stopped at width 9. The chosen setting ended at the same loss in the runs where it stopped there too. So these stages did not show that the three are worse, only that their runs widened one time less.

### Why did the networks stop widening?

**Because the simulation is too short to see the gain.** It trains every candidate for about 80 steps (2 epochs on 5,000 windows). The training after the action has about 780 steps in every epoch.

| Action | Times | Expected by the search, 80 steps | Real, after 1 epoch (780 steps) | Real, after 10 epochs (7,800 steps) |
| --- | ---: | ---: | ---: | ---: |
| Widen the token vector, 4 → 6 | 7 | -0.105 to -0.078 | -0.248 to -0.239 | -0.291 to -0.283 |
| Widen the token vector, 6 → 9 | 6 | -0.049 to -0.034 | -0.198 to -0.188 | -0.252 to -0.237 |
| Widen the token vector, 8 → 12 | 1 | -0.018 | -0.180 | -0.241 |
| Widen the token vector, 9 → 13 | 1 | +0.002 | -0.117 | -0.196 |
| Duplicate a step, in place of 9 → 13 | 3 | -0.013 to -0.006 | -0.015 to -0.009 | -0.032 to -0.028 |

> [!CAPTION] Table 6. Change of the validation loss from just before the search: what the search expected of the action it chose, and what the training after it brought. The expected change is known only for the runs scored by the loss alone. Last row: 3 runs that came to the widening from 9 to 13 with the same network and chose another action.

The wider the network already is, the less the search expects from a widening, until it expects nothing. 4 runs came to the widening from 9 to 13 with the same network. In all of them the search first put the widening on top, but when it measured the 4 best candidates again, a duplicated step won in 3 of them, by at most 0.008. Two measurements of the same candidate already differ by about 0.002.

**How long should the simulation be? Our estimate: about 780 steps, one full epoch, 10 times more than now.** After 80 steps the search saw no clear difference between the widening and the duplicated step. After 780 steps the widening was ahead by 0.10. This is the shortest training for which we can show the gain; nothing was measured between 80 and 780 steps, so less may be enough. About 310 steps were probably not: the width-8 run of Experiment 017 used that many, with another optimizer, and also widened the token vector only twice.

In the settings of the simulation, 780 steps are 20 scoring epochs on 5,000 windows, or 5 on 20,000 windows. One candidate then takes about 11 seconds, so a search over 86 candidates takes about 15 minutes. With 1,332 candidates, as in the last search of Figure 8, it would take about 8 hours, because the network is slower to train by then. So the number of candidates has to go down first.

The learning rate is probably a second reason; this was not tested. Every candidate trains at the starting rate of 0.01, while the final run was already at 0.0046 at the last search of Figure 8. That search expected even the action it chose to raise the loss, by 0.009.

### Why was the final run so slow?

**Because of the search, not the training.** In the 29 generations of Figure 8 the network trained for 1.4 hours and the search took 18.7 hours. Every search was set to 5 minutes; the last one took 66.

![Time and candidates of every generation of the final run](/assets/experiments/018-search-time.png)

> [!CAPTION] Figure 8. The final run. Top: minutes of every generation; the drawing time is from the first to the last candidate file of a search. Bottom: the number of candidate actions in its search.

- **The number of candidates keeps growing**, from 86 to 1,332, and the 5 minutes do not stop a search: Monte Carlo 2 goes on until it has scored every candidate once. 83% of the candidates of the last search add a small linear layer between two layers, and every layer added that way gives the next search more pairs to connect.
- **Drawing PDFs took 3.9 hours, 21% of the search time.** The run drew every candidate, 25,066 in all, and the training uses none of the drawings.
- **Many candidates are copies of the same change.** In the last search one widening of the token vector was listed 11 times, once for every layer that writes the token vector. In the search after generation 20, 1,158 candidates gave only 693 different results.
