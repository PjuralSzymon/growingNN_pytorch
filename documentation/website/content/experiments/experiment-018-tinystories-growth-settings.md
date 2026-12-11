# Experiment 018: training settings for growing a TinyStories language model

Partial: 9 of 17 runs finished, stage 3 of 6 is running (`width4_adamw_lr0.01_300ep_cosine_weight0_seed1`), updated 2026-12-11T12:37:49. 69.38 of the 72 training hours are left.

## Introduction

In Experiment 017 the grown language models stayed at a test loss of 2.51 and 2.77. Its runs point at the settings around the algorithm: the network saw only three tokens and no action could widen that, one cosine over the whole run left the late growth with almost no learning rate, the search took two thirds of the time, and SGD was the only optimizer.

**Research question:** which training settings let growingnn grow a TinyStories language model from 8,328 parameters into a good one of at most 500,000 parameters?

The experiment tests the settings one at a time, in six stages. Each stage changes one setting and its winner is used by every later stage. The rules for choosing a winner were fixed before any run.

## Setup

| Fixed in every run | Value |
| --- | --- |
| Data | all of TinyStories; the validation split's stories split in half into validation and test |
| Tokenizer | byte-level BPE, 1,024 tokens; 1.322 of our tokens for one token of the TinyStories paper |
| Training | windows of 256 tokens, 100,000 new windows per epoch, batch 128, gradient clipping at 1, no weight decay |
| Growth | generations of 10 epochs; growth actions only (no shrinking, no dropout) |
| Search | Monte Carlo, 5 minutes, each candidate scored by its next-token validation loss after 2 epochs on 5,000 training windows |
| Size goal | at most 500,000 parameters, checked at the end; nothing limits the search to it |
| Time | 72 hours of training for the whole experiment |

> [!CAPTION] Table 0. Settings that no stage changes.

Tested, one per stage: the optimizer and learning rate, how many earlier tokens the network sees, the starting network, the learning rate over the run, and the weight of the parameter count in the search's score. Stages 1 to 5 run one seed; the final setting runs two.

Script: `experiments/exp021_tinystories_growth_settings.py` (it uses only `import growingnn as gnn`). Results: `experiments/output/llm/runs/exp021_tinystories_growth_settings` (`summary.json`, and `run.json` with the board in each run's folder).

## Results

### Stage 1: optimizer and learning rate

The first stage finds the two most important training settings: the optimizer and its learning rate. To do that quickly it trains a fixed network that does not grow, for 30 epochs (17 minutes a run). The network is an example structure based on the LFM2 model, with six convolution blocks at width 64 and 378,816 parameters; it does not come from another experiment. Six settings are compared: SGD with momentum 0.9 at learning rates 0.1, 0.3 and 1.0, and AdamW at 0.001, 0.003 and 0.01. The one with the lowest validation loss wins and is used by every later stage. The structure is below (Figure 1a), then the results.

![Architectures of stage 1 optimizer and learning rate](/assets/experiments/018-stage1-fixed-network-block.png)

> [!CAPTION] Figure 1a. The fixed network of stage 1, drawn by growingnn's graph drawer with one of its six blocks (the input at the top). The real network repeats the part from `norms.0` to the second `add` six times between `embed` and `final_norm`; the [whole network](/assets/experiments/018-stage2-network-six_blocks_kernel3.png) is a very tall image. Blue: the layers of the convolution step. The boxes are explained in the legend under Figure 2a.

![Stage 1 optimizer and learning rate](/assets/experiments/018-stage1-optimizer.png)

> [!CAPTION] Figure 1b. Next-token loss of the fixed network for each optimizer and learning rate; training (bold) and validation (dotted). One training of 30 epochs, no growth, so no generation boundaries.

| Setting | Parameters | Tokens it sees | Validation loss | Test loss | Test loss per paper token | Test tokens right | Minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SGD, learning rate 0.1 | 378,816 | 13 | 2.215 | 2.205 | 2.915 | 47.9% | 17 |
| SGD, learning rate 0.3 | 378,816 | 13 | 2.186 | 2.175 | 2.875 | 48.5% | 17 |
| SGD, learning rate 1 | 378,816 | 13 | 2.266 | 2.258 | 2.986 | 46.7% | 17 |
| AdamW, learning rate 0.001 | 378,816 | 13 | 2.218 | 2.207 | 2.918 | 47.7% | 17 |
| AdamW, learning rate 0.003 | 378,816 | 13 | 2.184 | 2.174 | 2.873 | 48.4% | 17 |
| **AdamW, learning rate 0.01** | 378,816 | 13 | **2.155** | 2.143 | 2.833 | 49.1% | 17 |

> [!CAPTION] Table 1. Stage 1 optimizer and learning rate, seed 1 unless a seed is named. Bold: the lowest validation loss. "Per paper token" is the test loss times 1.322, comparable with the TinyStories paper.

**Decision:** adamw at learning rate 0.01.

### Stage 2: context

This stage compares four architectures. It asks how much a language model of this size gains when it can see more of the earlier tokens. Nothing grows yet: like stage 1, each architecture is a fixed network of about 380,000 parameters (width 64, six blocks, built as in stage 1) that trains for 30 epochs with the winner of stage 1. None of them is a grown network, and none of them is used as a starting network: the starting network of a growth run has about 8,000 parameters and is chosen in stage 3.

Every block has two steps: a mixing step, the only part that reads earlier tokens, and a feed-forward step that works on each position alone. The four architectures differ only in the mixing steps. Figure 2a shows the three kinds of block they are made of:

1. **Convolutions, kernel 3.** Each of the six convolutions reads the current token and 2 tokens back, so the whole network sees 13 tokens. This is the network of stage 1, and the kind of block Experiment 017 grew.
2. **Convolutions, kernel 7.** Each convolution reads 6 tokens back, so the network sees 37 tokens.
3. **Attention in the last two blocks.** Blocks 5 and 6 use causal attention in place of the convolution: every position reads all earlier positions, so the network sees the whole window of 256 tokens.
4. **Attention in the last two blocks, with learned positions.** The same, and a learned vector for each position of the window is added to the token embedding, so attention can tell how far back a token is.

Why it matters for growth: the search has an action that widens a convolution's kernel, but no action that adds attention. A grown network has attention only when its starting network has it. So an attention start runs in stage 3 only when attention is better here than the best convolution-only network by 0.03 or more, and learned positions are kept only when they lower the validation loss by 0.02 or more.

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

> [!CAPTION] Table 2. Stage 2 context, seed 1 unless a seed is named. Bold: the lowest validation loss. "Per paper token" is the test loss times 1.322, comparable with the TinyStories paper.

**Decision:** attention with learned positions: validation loss 1.9208 against 2.0481 of the best convolution-only network; an attention start runs in stage 3.

**What it means for the next stages:** Stage 2 does not choose a network for the later stages; none of these four networks is trained again. Two things go on to stage 3: whether it also tries a starting network with one attention step, and whether that start has learned positions. The kernel is not carried on, although kernel 7 beat kernel 3: every starting network keeps kernel 3, because the search can widen a kernel itself. The losses in Table 2 are also the reference for the grown networks: what a plain fixed network of about the goal size reaches in 30 epochs.

### Stage 3: starting network

Growth runs of 300 epochs (generations of 10 epochs, a 5-minute search after each): a width-4 start with one convolution block (8,328 parameters), the same with one attention step when stage 2 allowed it, and the width-8 start of Experiment 017 for its first 100 epochs as a reference. The attention start replaces the plain one only when its validation loss is lower by 0.02 or more.

Partial: 0 of 1 started runs of this stage have finished; the stage has no decision yet.

![Stage 3 starting network](/assets/experiments/018-stage3-start.png)

> [!CAPTION] Figure 3. Growth runs from each starting network. Top: next-token loss, training (bold) and validation (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (10 epochs per generation); a search follows each one.

| Run | Epochs | Parameters | Actions | Tokens it sees | Validation loss | Test loss | Test loss per paper token | Hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| width 4, one convolution block | 110 of 300, still training | 8,328 → 19,309 | — | — | 3.595 so far | — | — | — |

> [!CAPTION] Table 3. Stage 3 starting network, seed 1 unless a seed is named. "Per paper token" is the test loss times 1.322, comparable with the TinyStories paper.

### Stage 4: learning rate over the run

The winner of stage 3 again, with a constant learning rate while the network grows and then one final training on a cosine without growth (the last fifth of the epochs), against the one cosine over all epochs of stage 3. The new schedule wins only when its validation loss is lower by 0.02 or more.

Pending: no run of this stage has started yet.

### Stage 5: parameter weight in the search score

The weight of the parameter count in the search's score: 0 (the earlier stages), 0.1 and 0.5. The winner is the smallest network within 0.02 of the best validation loss, among the runs that end with at most 500,000 parameters. A run starts only when the time left covers it and both final runs.

Pending: no run of this stage has started yet.

### Stage 6: final

The chosen setting for 550 epochs on seeds 1 and 2 (300 epochs when the time left does not cover that).

Pending: no run of this stage has started yet.

## Limitations

- Stages 1 to 5 run one seed, so a difference near the 0.02 that the rules ask for can be seed noise.
- Stages 1 and 2 measure a fixed network of about 380,000 parameters for 30 epochs. Their winners are then used on a network that starts at 8,328 parameters and grows; the experiment does not test whether the same optimizer and learning rate are best there.
- Each stage keeps the winners of the earlier stages, so combinations of settings that lost alone are never tested together.
- The loss is comparable with the TinyStories paper only through the measured factor of 1.322 tokens.
- The winning learning rate (0.01) is the highest one tested for AdamW, so a higher rate may be better still.
- The experiment is still running; later stages are missing.

## Conclusions

- Stage 1 (optimizer and learning rate): adamw at learning rate 0.01.
- Stage 2 (context): attention with learned positions: validation loss 1.9208 against 2.0481 of the best convolution-only network; an attention start runs in stage 3.
- The experiment is still running: these are the decisions so far, not final conclusions.
