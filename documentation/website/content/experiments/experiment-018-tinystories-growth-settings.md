# Experiment 018: training settings for growing a TinyStories language model

Partial: 15 of 17 runs finished, stage 5 of 5 is running (`width4_adamw_lr0.01_550ep_cosine_weight0_seed1`), updated 2026-12-13T18:27:54. 57.74 of the 72 training hours are left.

## Context

In Experiment 017 the grown language models stayed at a test loss of 2.51 and 2.77. This experiment looks for the training settings around the algorithm that let growingnn grow a TinyStories language model from 8,328 parameters into a good one of at most 500,000 parameters.

## Setup

The experiment tests the settings one at a time, in five stages: the optimizer and learning rate (stage 1), the starting network (stage 2, in two parts), the learning rate over the run (stage 3), the weight of the parameter count in the search's score (stage 4), and the final setting on two seeds (stage 5). Each stage's winner is used by every later stage; the rules for choosing a winner were fixed before any run. Stage 1 and stage 2.1 train fixed networks that do not grow; from stage 2.2 on the networks grow.

| Fixed in every run | Value |
| --- | --- |
| Data | all of TinyStories; the validation split's stories split in half into validation and test |
| Tokenizer | byte-level BPE, 1,024 tokens; 1.322 of our tokens for one token of the TinyStories paper |
| Training | windows of 256 tokens, 100,000 new windows per epoch, batch 128, gradient clipping at 1, no weight decay |
| Growth | generations of 10 epochs; growth actions only (no shrinking, no dropout) |
| Search | Monte Carlo, 5 minutes, each candidate scored by its next-token validation loss after 2 epochs on 5,000 training windows |
| Size goal | at most 500,000 parameters, checked at the end; nothing limits the search to it |
| Time | 72 hours of training for the whole experiment |

> [!CAPTION] Table 1. Settings that no stage changes.

## Stage 1: optimizer and learning rate

Stage 1 picks the optimizer and its learning rate. To do it quickly it trains a fixed network that does not grow (378,816 parameters) for 30 epochs, 17 minutes a run, with six settings: SGD with momentum 0.9 at learning rates 0.1, 0.3 and 1.0, and AdamW at 0.001, 0.003 and 0.01. The one with the lowest validation loss wins and is used by every later stage.

![Stage 1 optimizer and learning rate](/assets/experiments/018-stage1-optimizer.png)

> [!CAPTION] Figure 1a. Next-token loss of the fixed network for each optimizer and learning rate; training (bold) and validation (dotted). One training of 30 epochs, no growth, so no generation boundaries.

**AdamW at learning rate 0.01 reached the lowest validation loss, 2.155**; the other settings ended between 2.184 and 2.266. It is the highest learning rate tested for AdamW, so a higher rate may be better still.

The network trained in this stage is an example structure based on the LFM2 model, with six convolution blocks at width 64; it does not come from another experiment.

![Architectures of stage 1 optimizer and learning rate](/assets/experiments/018-stage1-fixed-network-block.png)

> [!CAPTION] Figure 1b. The fixed network of stage 1, drawn by growingnn's graph drawer with one of its six blocks (the input at the top). The real network repeats the part from `norms.0` to the second `add` six times between `embed` and `final_norm`; the [whole network](/assets/experiments/018-stage2-network-six_blocks_kernel3.png) is a very tall image. Blue: the layers of the convolution step. The boxes are explained in the legend under Figure 2a.

**Decision:** adamw at learning rate 0.01.

## Stage 2: starting network

The search can widen a convolution's kernel, but it has no action that adds attention: a grown network has attention only when its starting network has it. So the starting network is chosen in two steps. Stage 2.1 compares the kinds of building block on large fixed networks, to choose the direction for stage 2.2: attention goes on only when it clearly helps there. Stage 2.2 then grows the small starting networks that stage 2.1 lets through and picks the one every later stage uses.

### Stage 2.1: building block type

Four fixed networks of about 380,000 parameters (width 64, six blocks, built as in stage 1), each trained for 30 epochs with the winner of stage 1; nothing grows here. Every block has two steps: a mixing step, the only part that reads earlier tokens, and a feed-forward step that works on each position alone. The four networks differ only in the mixing steps, and so in how many earlier tokens they see. Figure 2a shows the three kinds of block they are made of:

1. **Convolutions, kernel 3.** Each of the six convolutions reads the current token and 2 tokens back, so the whole network sees 13 tokens. This is the network of stage 1, and the kind of block Experiment 017 grew.
2. **Convolutions, kernel 7.** Each convolution reads 6 tokens back, so the network sees 37 tokens.
3. **Attention in the last two blocks.** Blocks 5 and 6 use causal attention in place of the convolution: every position reads all earlier positions, so the network sees the whole window of 256 tokens.
4. **Attention in the last two blocks, with learned positions.** The same, and a learned vector for each position of the window is added to the token embedding, so attention can tell how far back a token is.

What goes on to stage 2.2, by rules fixed before the runs: a start with one attention step runs there only when attention is better here than the best convolution-only network by 0.03 or more, and it gets learned positions only when they lower the validation loss by 0.02 or more. The kernel does not go on: every start keeps kernel 3, because the search can widen a kernel itself.

The whole networks, drawn the same way: [convolutions, kernel 3](/assets/experiments/018-stage2-network-six_blocks_kernel3.png), [convolutions, kernel 7](/assets/experiments/018-stage2-network-six_blocks_kernel7.png), [last two blocks attention](/assets/experiments/018-stage2-network-six_blocks_attention.png), [last two blocks attention, learned positions](/assets/experiments/018-stage2-network-six_blocks_attention_positions.png).

![Architectures of stage 2 context](/assets/experiments/018-stage2-architectures.png)

> [!CAPTION] Figure 2a. The three kinds of block the four architectures are made of, drawn by growingnn's graph drawer from the networks of the experiment script, each as a network with that one block (the input at the top). Colored: the layers of the mixing step, blue for a convolution with kernel 3, orange for kernel 7, green for causal attention; yellow is the learned position. White: the feed-forward step, norms, embedding and output layer, the same in all four. Architectures 1 and 2 have six blocks of their kind; 3 and 4 have four blocks of the first kind and then two attention blocks; only 4 has the learned positions. Drawn by `documentation/website/scripts/generate_experiment_018_architectures.py`.

**How to read Figure 2a.** In the image-classifier graphs of the earlier experiments a box was a convolution or a dense layer. Here most boxes are still dense layers: every name that ends in `_proj` is a linear layer without bias, and `weight (128, 64)` means it maps 64 values to 128. The new part is how they are grouped. The network is a chain of steps, numbered through: `steps.0` is the mixing step of block 1, `steps.1` its feed-forward step, `steps.2` the mixing step of block 2, and so on. A "module" box is a layer with weights, a "function" box is an operation without weights.

| Box | What it is |
| --- | --- |
| `embed` | Token embedding: turns each of the 1,024 tokens into a vector of 64 values. |
| `position_embed` (yellow) | Learned positions: one vector for each of the 256 places in the window, added to the token's vector. Only architecture 4 has it. |
| `norms.N`, `final_norm` | A norm (RMSNorm) before step N and before the output layer. |
| `add` | Residual sum: the step's result is added to what went into the step. The long arrow around each step is that input. |
| `lm_head` | Output layer: turns the 64 values into a score for each of the 1,024 tokens. |
| **Convolution mixing step** (blue, orange) | The gated short convolution of LFM2: `out_proj(c_proj(x) × conv(b_proj(x) × h_proj(x)))`. |
| `b_proj`, `h_proj` | Two linear layers of the input; their results are multiplied (`mul.Tensor`), which is a gate on what goes into the convolution. |
| `conv` | The convolution over the token sequence. `weight (64, 1, 3)`: 64 channels, each with its own kernel of 3, so it reads the current token and 2 before it (kernel 7: 6 before it). This is the only box of the step that reads earlier tokens. |
| `c_proj` | A third linear layer of the input; it is multiplied with the convolution's result, a gate on what comes out. |
| `out_proj` | The linear layer that writes the step's result back. |
| `transpose`, `slice.Tensor`, `sym_size.int` | Bookkeeping without weights: `transpose` turns the data the way the convolution expects and back; `slice` cuts off the extra outputs so no token reads a later token; `sym_size` gives `slice` the window length. |
| **Attention mixing step** (green) | Causal self-attention with one head. |
| `q_proj`, `k_proj`, `v_proj` | Query, key and value: three linear layers of the input. |
| `scaled_dot_product_attention` | Every position reads all earlier positions of the window, weighted by how well its query matches their keys. |
| **Feed-forward step** (white, `steps.1`) | SwiGLU: `out_proj(silu(gate_proj(x)) × up_proj(x))`. It works on each position alone. |
| `gate_proj`, `up_proj` | Two linear layers from 64 to 128 values; `silu` is the activation on the gate, `mul.Tensor` multiplies the two. |

> [!CAPTION] Legend of Figure 2a.

![Stage 2 context](/assets/experiments/018-stage2-context.png)

> [!CAPTION] Figure 2b. Next-token loss of the fixed-size network for each way to see earlier tokens; training (bold) and validation (dotted). One training of 30 epochs, no growth.

| Setting | Parameters | Tokens it sees | Validation loss | Test loss | Test loss per paper token | Test tokens right | Minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| convolutions, kernel 3 | 378,816 | 13 | 2.155 | 2.143 | 2.833 | 49.1% | 17 |
| convolutions, kernel 7 | 380,352 | 37 | 2.048 | 2.032 | 2.687 | 51.4% | 17 |
| last two blocks attention | 378,432 | 256 | 1.998 | 1.984 | 2.623 | 53.0% | 19 |
| **last two blocks attention, learned positions** | 394,816 | 256 | **1.921** | 1.906 | 2.520 | 54.8% | 19 |

> [!CAPTION] Table 2. Stage 2.1: building block type, seed 1 unless a seed is named. Bold: the lowest validation loss. "Per paper token" is the test loss times 1.322, comparable with the TinyStories paper.

**Decision:** attention with learned positions: validation loss 1.9208 against 2.0481 of the best convolution-only network; an attention start runs in stage 2.2.

**What it means for the next stages:** Attention with learned positions passed the rule, so stage 2.2 grows a start with one attention step and learned positions next to the plain convolution start. These fixed networks are not trained again; their losses are the reference for what a fixed network of about the goal size reaches in 30 epochs.

### Stage 2.2: starting architecture

Stage 2.1 let attention with learned positions through, so this stage grows two small starting networks for 100 epochs each (generations of 10 epochs, a 5-minute search after each): a width-4 start with one convolution block (8,328 parameters), and the same with one attention step and learned positions. The width-8 start of Experiment 017 runs as a reference. The attention start replaces the plain one only when its validation loss is lower by 0.02 or more. The width-8 start is not a candidate: the later stages start from width 4 whatever it reaches.

![Stage 3 starting network](/assets/experiments/018-stage3-start.png)

> [!CAPTION] Figure 3. Growth runs from each starting network. Top: next-token loss, training (bold) and validation (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (10 epochs per generation); a search follows each one.

| Run | Epochs | Parameters | Actions | Tokens it sees | Validation loss | Test loss | Test loss per paper token | Hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| width 4, one convolution block | 100 | 8,328 → 28,047 | 9 | 11 | 3.366 | 3.355 | 4.436 | 2.0 |
| width 4, with one attention step and learned positions | 100 | 9,420 → 22,214 | 9 | 256 | 3.563 | 3.554 | 4.698 | 2.2 |
| width 8 (start of Experiment 017) | 100 | 16,880 → 27,064 | 9 | 11 | 3.317 | 3.306 | 4.371 | 2.5 |

> [!CAPTION] Table 3. Stage 2.2: starting architecture, seed 1 unless a seed is named. "Per paper token" is the test loss times 1.322, comparable with the TinyStories paper.

Actions the searches chose. Width 4, one convolution block: 4 × ResidualBlockAction, 3 × AddNeurons, 2 × AddResLinearLayer. Width 4, with one attention step and learned positions: 5 × AddNeurons, 2 × ResidualBlockAction, 2 × AddResLinearLayer. Width 8 (start of experiment 017): 3 × ResidualBlockAction, 3 × AddResLinearLayer, 2 × AddNeurons, 1 × WidenConv.

**Decision:** start from width4.

**What it means for the next stages:** The attention start did not beat the plain convolution start, so every later stage grows the convolution start, without attention.

## Stage 3: learning rate over the run

The start chosen in stage 2.2 again, with a constant learning rate while the network grows and then one final training on a cosine without growth (the last fifth of the epochs), against the one cosine over all epochs of stage 2.2. The new schedule wins only when its validation loss is lower by 0.02 or more.

![Stage 4 learning rate over the run](/assets/experiments/018-stage4-schedule.png)

> [!CAPTION] Figure 4. The two learning-rate schedules. Top: next-token loss, training (bold) and validation (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (10 epochs per generation); the final training of the constant schedule has none.

| Run | Epochs | Parameters | Actions | Tokens it sees | Validation loss | Test loss | Test loss per paper token | Hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| one cosine over all epochs | 100 | 8,328 → 28,047 | 9 | 11 | 3.366 | 3.355 | 4.436 | 2.0 |
| constant while growing, then a final training on a cosine | 100 | 8,328 → 19,278 | 7 | 9 | 3.571 | 3.559 | 4.705 | 1.4 |

> [!CAPTION] Table 4. Stage 3: learning rate over the run, seed 1 unless a seed is named. "Per paper token" is the test loss times 1.322, comparable with the TinyStories paper.

Actions the searches chose. One cosine over all epochs: 4 × ResidualBlockAction, 3 × AddNeurons, 2 × AddResLinearLayer. Constant while growing, then a final training on a cosine: 3 × ResidualBlockAction, 2 × AddNeurons, 2 × AddResLinearLayer.

**Decision:** cosine.

## Stage 4: parameter weight in the search score

The weight of the parameter count in the search's score: 0 (the earlier stages), 0.1 and 0.5. The winner is the smallest network within 0.02 of the best validation loss, among the runs that end with at most 500,000 parameters. A run starts only when the time left covers it and both final runs.

![Stage 5 parameter weight in the search score](/assets/experiments/018-stage5-parameter-weight.png)

> [!CAPTION] Figure 5. Growth runs for each weight of the parameter count in the search's score. Top: next-token loss, training (bold) and validation (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (10 epochs per generation).

| Run | Epochs | Parameters | Actions | Tokens it sees | Validation loss | Test loss | Test loss per paper token | Hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| parameter weight 0 | 100 | 8,328 → 28,047 | 9 | 11 | 3.366 | 3.355 | 4.436 | 2.0 |
| parameter weight 0.1 | 100 | 8,328 → 19,366 | 9 | 9 | 3.569 | 3.557 | 4.702 | 2.1 |
| parameter weight 0.5 | 100 | 8,328 → 12,876 | 9 | 5 | 3.832 | 3.818 | 5.048 | 1.5 |

> [!CAPTION] Table 5. Stage 4: parameter weight in the search score, seed 1 unless a seed is named. "Per paper token" is the test loss times 1.322, comparable with the TinyStories paper.

Actions the searches chose. Parameter weight 0: 4 × ResidualBlockAction, 3 × AddNeurons, 2 × AddResLinearLayer. Parameter weight 0.1: 3 × AddNeurons, 3 × ResidualBlockAction, 3 × AddResLinearLayer. Parameter weight 0.5: 4 × AddResLinearLayer, 2 × AddNeurons, 2 × AddSeqLinearLayer, 1 × ResidualBlockAction.

**Decision:** weight 0: 28047 parameters, validation loss 3.3663.

## Stage 5: final

The chosen setting for 550 epochs on seeds 1 and 2 (100 epochs when the time left does not cover that).

Partial: 0 of 1 started runs of this stage have finished; the stage has no decision yet.

![Stage 6 final](/assets/experiments/018-stage6-final.png)

> [!CAPTION] Figure 6. The final setting on each seed. Top: next-token loss, training (bold) and validation (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (10 epochs per generation).

| Run | Epochs | Parameters | Actions | Tokens it sees | Validation loss | Test loss | Test loss per paper token | Hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| seed 1 | 310 of 550, still training | 8,328 → 20,548 | — | — | 3.504 so far | — | — | — |

> [!CAPTION] Table 6. Stage 5: final, seed 1 unless a seed is named. "Per paper token" is the test loss times 1.322, comparable with the TinyStories paper.

## What the chosen actions added and gained

Every finished growth run of the stages above, 6 so far. An action is applied after a generation; the 10 epochs that follow show what it added and how the loss moved.

Widening the token vector was chosen 11 times, always in the first 3 generations of a run. It added 63,847 of the 69,233 parameters that all actions added (92%).

| Run | Epochs | Widenings of the token vector | Parameters they added | Parameters the other actions added | Parameters at the end | Validation loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| width 8 (start of Experiment 017); cosine; parameter weight 0 | 100 | 1 | 8,428 | 1,756 | 27,064 | 3.317 |
| width 4, one convolution block; cosine; parameter weight 0 | 100 | 3 | 18,711 | 1,008 | 28,047 | 3.366 |
| width 4, with one attention step and learned positions; cosine; parameter weight 0 | 100 | 2 | 11,760 | 1,034 | 22,214 | 3.563 |
| width 4, one convolution block; cosine; parameter weight 0.1 | 100 | 2 | 10,395 | 643 | 19,366 | 3.569 |
| width 4, one convolution block; constant, then cosine; parameter weight 0 | 100 | 2 | 10,395 | 555 | 19,278 | 3.571 |
| width 4, one convolution block; cosine; parameter weight 0.5 | 100 | 1 | 4,158 | 390 | 12,876 | 3.832 |

> [!CAPTION] Table 7. Where the parameters of each finished growth run came from, lowest validation loss first. "Widening the token vector" is adding neurons to a layer that writes the token vector (a step's `out_proj`); it widens every layer on that vector, the embedding and the output layer included.

| Kind of action | Times chosen | Parameters added | Change of the validation loss over the next generation |
| --- | ---: | ---: | ---: |
| Widen the token vector | 11 | 4,158 to 8,428 | -0.291 to -0.196 |
| Duplicate a block | 16 | 142 to 420 | -0.041 to -0.007 |
| Add a residual linear layer | 16 | 20 to 156 | -0.023 to -0.001 |
| Widen an inner width | 6 | 68 to 147 | -0.015 to -0.005 |
| Add a sequential linear layer | 2 | 20 to 42 | -0.005 to -0.001 |
| Widen a convolution's kernel | 1 | 16 | -0.002 |

> [!CAPTION] Table 8. What followed each kind of action, over the same runs. The change of the validation loss is from the end of the generation before the action to the end of the generation after it, so it includes 10 epochs of training. It is not a clean comparison of the kinds: the actions chosen early in a run train at a higher learning rate and from a higher loss.

The width-8 start of stage 2.2 is a reference by the rules fixed before the runs, so the later stages do not use it. It ended at a validation loss of 3.317, 0.049 below the chosen start (3.366).

## Summary

- Stage 1: optimizer and learning rate → adamw at learning rate 0.01.
- Stage 2.1: building block type → attention with learned positions: validation loss 1.9208 against 2.0481 of the best convolution-only network; an attention start runs in stage 2.2.
- Stage 2.2: starting architecture → start from width4.
- Stage 3: learning rate over the run → cosine.
- Stage 4: parameter weight in the search score → weight 0: 28047 parameters, validation loss 3.3663.
- In the 6 finished growth runs, the generation after a widening of the token vector lowered the validation loss by 0.196 to 0.291. The generation after any other action lowered it by at most 0.041.
- The best growth run so far ended at a validation loss of 3.317 with 27,064 parameters after 100 epochs. The fixed networks of stage 2.1, with about 380,000 parameters, reached 1.921 to 2.155 in 30 epochs. The size goal allows 500,000 parameters.

Stages 1 to 4 ran one seed each, so a difference near the 0.02 that the rules ask for can be seed noise, and stage 1 and stage 2.1 chose their winners on a fixed network of about 380,000 parameters, not on a growing one. The experiment is still running: these are the decisions so far, not final conclusions.
