# Analysis: what the algorithm can reach today and which action types are missing

Written on 16 December 2026. An analysis and a proposal: nothing here is implemented and no library code was changed. One script was added, `probe_reachable_operations.py` in this folder. Numbers marked "measured" come from it, run on the CPU without any training, on branch `work/generalization` at commit `dd6213e`; its results are in `probe_results.json`. On branch `work/LLM-adjust` (`0b9f694`) the same script gives the same results for everything that branch's older `transformers` can build. Nothing here was measured in training.

This document stands alone. The older notes are reviewed in section 7.

**This is the first analysis. The designs that followed it are in [attention-actions-analysis.md](../attention-actions-analysis.md); where a design differs from the seven atoms listed here (fewer actions, the norm moved to the backlog), the design is the current plan.**

## Short answer

**Question 1: if we start from a network with only an input layer and an output layer, can the algorithm grow an attention block?** No. It cannot grow an activation function either. Measured: 120 random growth actions from `embedding -> output layer` only ever produced linear layers, sums, LayerNorm and dropout, and the network never read any token other than the current one.

**Why.** The actions can resize, copy, re-wire and delete what a network already holds. They can create only four kinds of new operation: a linear layer (a convolution on images), a sum of branches, a norm, a dropout. So today **the starting network decides which kinds of operation the grown network can ever have**. The search grows the size of a structure. It does not find a structure.

**Question 2: what is missing?** Measured on 12 real architectures (GPT-2, Llama, Mistral, Phi-3, Qwen2, Qwen3, Qwen3.5, Gemma 2, 3 and 4, LFM2, LFM3): every one of them uses kinds of operation that no action can create. All 12 use an activation function and attention, and 11 use a product of two branches. Adding the details that the kinds hide gives seven missing atoms:

| # | Missing atom | What it is | How it starts without changing the output |
| ---: | --- | --- | --- |
| 1 | **Activation function** | a function applied to every value (SiLU, GELU, ReLU) | inside a new branch whose last layer is zero; on an existing path through a blend that starts at 0 |
| 2 | **Branch around one point** | `x + out(in(x))`, with nothing or one operation inside | `out` starts at zero |
| 3 | **Reading other positions** | the average of the earlier positions, or a convolution over positions with an identity kernel | inside a zero branch; identity kernel |
| 4 | **Weights from the data** (scores) | the average becomes a weighted average, weights from `query · key` | queries start at zero: all weights equal |
| 5 | **Position information** | a learned vector per position, a rotation of queries and keys by position (RoPE), or a bias by distance | zeros; rotation scale 0 |
| 6 | **Product of two branches** (gate) | a path multiplied by a second branch | `1 + g(x)` with `g` at zero |
| 7 | **Norm in more places** | RMSNorm as a kind; a norm in front of one reader only | blend that starts at 0 |

Atoms 3 and 4 together are attention. Atoms 1, 2 and 6 are the feed-forward step. None of them is specific to language models, and none of them is a ready block.

Besides the atoms, four rules for sizes are missing (section 4.4), and one problem is not about actions at all: one textbook block is about 8 atoms, and a 100-epoch run has 9 searches (section 8).

## 1. The question, and the rule for an answer

The algorithm should take any starting structure and grow it, step by step, into the structure that fits the problem. Reaching the best structures people have found is a **test** of that, not the goal: if the actions can reach a Qwen or a Llama block from almost nothing, they can also reach structures nobody has tried. So an action must not be "add an attention block". The rule used here:

- An **atom** is one operation (an activation, an average, a product), or one way to join a new part to the network.
- An action adds one atom or changes one size.
- Right after an action the network computes the same function. The new part enters through a value that changes nothing, and training decides what to do with it.

Mixture of experts is left out (it does not fit the graph capture). Section 6 lists what else is left out.

## 2. What the algorithm can build today

### By the code

| Action | New operations it can put into a network |
| --- | --- |
| `AddSeqLinearLayer` | a linear layer (identity) |
| `AddResLinearLayer` | a linear layer and a sum |
| `AddSeqConvLayer` | a `Conv2d` (identity); as an option `Conv2d` + `BatchNorm2d` + ReLU. Images only (4-D tensors) |
| `AddResConvLayer` | a `Conv2d` (zero) and a sum; towards a linear layer with a global pooling and a flatten |
| `AddNormalization` | BatchNorm or LayerNorm after a layer |
| `AddSeqDropoutLayer` | a dropout |
| Residual block duplicate | copies of what the block already holds |
| `AddNeurons`, `DelNeurons`, `WidenConv` (channels, groups, kernel), `DelLayer`, block remove and merge | nothing new: they change sizes or remove |

The only action that creates an activation function is the convolution insert with BatchNorm and ReLU, and it exists only for images.

### Measured

The probe starts from a minimal network and applies random growth actions: 10 walks of 12 actions, the action type drawn first and then the candidate, so every type is used. After every action it records each kind of operation in the graph. The search chooses among the same candidates, so an operation that never appears here cannot be reached by the search either. All 600 actions ran without an error.

| Start | Kinds of operation at the start | Kinds that ever appeared in 120 actions | What the grown networks can compute |
| --- | --- | --- | --- |
| Tokens: embedding → output layer | layers | + sum, LayerNorm, dropout | Context 1 token, before and after growth, also with random weights: a next-token guess from the current token only |
| Tokens: embedding → linear → output layer | layers | + sum, LayerNorm, dropout | Context 1 token |
| Vectors: linear → output layer | layers | + sum, BatchNorm, dropout | All 10 grown networks compute `weights · input + bias` (largest difference from it 8.1e-7) |
| Images: convolution → output layer | layers | + sum, BatchNorm, dropout, ReLU | Non-linear in 9 of 10 walks. Nothing that makes the image smaller inside the network ever appears (the only pooling is the global one in front of a linear layer) |
| Tokens: the start of Experiment 021 (short convolution + feed-forward) | layers, sum, RMSNorm, SiLU, product, convolution | + LayerNorm, dropout | Context 3 tokens at the start. After 12 actions still 3 with the grown weights (new kernel positions start at zero) and at most 13 with random weights |

- "Context" is measured by changing one input token at a time and looking at the last output position. "With random weights" means every weight is drawn at random first, because growth actions start new weights at zero and a structure shows what it can compute only after its weights moved.
- A network grown from two linear layers stays one linear function, however many layers it gets: no action puts an activation between them.
- From the Experiment 021 start, context grows only through the kernel of a convolution that already exists. A kernel grows to at most 7 (`WIDEN_CONV_MAX_KERNEL_SIZE`), so each convolution step adds at most 6 earlier tokens. Seeing a whole window of 256 tokens would take 43 convolution steps with full kernels.

**This also explains a result of the TinyStories runs.** There the extra residual linear layers were 59% to 79% of all candidates and gained almost nothing (`llm-actions-review.md`). A linear layer next to a linear layer computes nothing new. These actions are noise because the atom that would make them useful, an activation between the layers, does not exist.

## 3. What the best open models are made of

### Measured

The probe builds each architecture from its Hugging Face configuration class with random weights (two layers, width 32, `transformers` 5.23.0, nothing downloaded), reads it as the library reads any model, and lists its operations. The big models of a family are the small ones with larger sizes, so a tiny model shows the same kinds of operation.

| Architecture | Norms | Activation | Product of two branches | Attention | Convolution over positions | Kinds no action can create |
| --- | --- | --- | ---: | ---: | ---: | --- |
| GPT-2 | LayerNorm × 5 | GELU | 0 | 2 | 0 | activation, attention |
| Llama, Mistral, Qwen2 | RMSNorm × 5 | SiLU | 2 | 2 | 0 | activation, product, attention |
| Phi-3 | RMSNorm × 5 | SiLU | 2 | 2 | 0 | activation, product, attention |
| Qwen3 | RMSNorm × 9 | SiLU | 2 | 2 | 0 | activation, product, attention |
| Gemma 2 | RMSNorm × 9 | GELU, tanh | 2 | 2 | 0 | activation, product, attention |
| Gemma 3 | RMSNorm × 13 | GELU | 2 | 2 | 0 | activation, product, attention |
| Gemma 4 | RMSNorm × 18 | GELU | 4 | 2 | 0 | activation, product, attention |
| LFM2 | RMSNorm × 7 | SiLU | 4 | 1 | 1 | activation, product, attention, convolution |
| LFM3 | RMSNorm × 11 | SiLU, sigmoid | 5 | 1 | 1 | activation, product, attention, convolution |
| Qwen3.5 | RMSNorm × 7 | SiLU, sigmoid, softplus | 76 | 1 | 1 | the same, and a loop over positions |
| Mamba, xLSTM, RWKV (for comparison) | RMSNorm or LayerNorm | several | 36 to 190 | 0 | 0 to 2 | activation, product, loop over positions |

"Kinds no action can create" compares each model with everything that appeared in the random growth from `embedding -> output layer`.

What the table shows:

- **The dense attention models are almost one architecture.** Llama, Mistral and Qwen2 have exactly the same list of operations. Qwen3 adds a norm on the queries and the keys (9 norms, not 5). Gemma puts a norm before and after each step. LFM swaps some attention steps for a gated short convolution.
- **Three kinds are missing for all of them:** an activation function, a product of two branches (the gate of the feed-forward step; GPT-2 has none) and attention.
- **Norm counts as a kind we can create, but the kind they use we cannot:** `AddNormalization` makes LayerNorm and BatchNorm, never RMSNorm, and only after a layer.
- **Two things the kinds hide.** Positions: GPT-2 adds a learned table to the tokens; every other attention model rotates queries and keys by position (RoPE), seen in the graph as multiplications by constant tables, a `cat` and a `neg`. Heads: the queries, keys and values are split into heads by a reshape, and keys and values are shared by groups of heads (an `expand`).
- **Qwen3.5, Mamba, xLSTM and RWKV contain a loop over the positions.** The capture records such a loop as one copy of its body per position (Qwen3.5: 131 `select` and 64 `copy_` operations in one layer; Mamba: a stack of 16 tensors for the 16 probe tokens). That is a different problem from missing actions; see section 6.

Not measured: DeepSeek-V3 could not be built at this tiny size (a shape error in its configuration). From the published descriptions: DeepSeek-LLM and DeepSeek-Coder follow the Llama layout; DeepSeek-V2 and V3 are mixtures of experts whose attention computes keys and values through a narrow shared layer and rotates only a part of the query and key features.

### One block, operation by operation

A Llama or Qwen block, with what the actions can create today:

```
x                                      the token stream
├─ n = RMSNorm(x)                      norm                 kind and place missing (atom 7)
│  q, k, v = three linear layers of n  layers               exist
│  split q, k, v into heads            units of a width     missing; equal to branches side by side (atom 2)
│  Qwen3, Gemma 3: norm on q and k     norm for one reader  missing (atom 7)
│  rotate q and k by position          positions            missing (atom 5)
│  w = softmax(q · k / √size), causal  weights from data    missing (atom 4)
│  a = weighted average of v           reading positions    missing (atom 3)
│  x = x + out(a)                      layer, sum           exist
├─ n = RMSNorm(x)
│  g = SiLU(gate(n))                   activation           missing (atom 1)
│  u = up(n)                           layer                exists
│  x = x + down(g * u)                 product, layer, sum  product missing (atom 6)
logits = head(RMSNorm(x))
```

## 4. The missing action types

### 4.1 Where the gaps are

Every action that adds something answers two questions: **what** is added, and **how it joins** the network.

| What is added | Joins on a path, between two layers | Joins as a branch, by a sum | Joins by a product | Joins as the weights of an average |
| --- | --- | --- | --- | --- |
| Linear or convolution layer | exists | exists (from layer A into layer B) | **missing (6)** | **missing (4)** |
| Dropout | exists | | | |
| Norm | exists after a layer; **missing in front of one reader, and RMSNorm (7)** | | | |
| Activation function | **missing (1)** | | | |
| Average over positions | **missing (3)** | | | |
| Convolution over positions, on a sequence | **missing (3)** | | | |

Two more gaps are about place and constants: a branch that starts and ends at the same point (2), and position information (5).

### 4.2 How a new atom starts without changing the output

| The new part enters through | It changes nothing when |
| --- | --- |
| a sum | the last layer of the new branch is zero |
| a product | the new factor is 1: `1 + g(x)` with `g` at zero |
| the weights of an average | the queries are zero: all weights are equal, which is the plain average |
| a rotation | the angle is zero |
| a path, and the operation can be the identity (a linear layer, a convolution kernel) | it starts as the identity |
| a path, and the operation cannot be the identity (an activation, a norm, an average) | **blend**: `x + a · (operation(x) − x)` with one learned number `a` that starts at 0 |

Two consequences:

- **Inside a new branch whose last layer is still zero, any operation is free.** That is why "a branch with one operation inside" (atom 2) is the cheapest way to bring a new kind of operation into a network: it needs no blend.
- **The blend is one mechanism for every operation that keeps the shape of its input.** A new kind of operation is then one more entry in a list (a new activation, a maximum over positions), not a new action. For ReLU the blend is a known trick: it is a leaky ReLU whose slope starts at 1.

Checked (the script at the end): every case keeps the output exactly and the new part gets a gradient from the first step. Not checked: whether a blend learns to move away from 0 in training.

### 4.3 The seven atoms

**1. Activation function.** Kinds: ReLU, GELU, SiLU, tanh, sigmoid.

- Where: after a layer that has no activation, on a sequence, a vector or an image.
- Start: free inside a new zero branch; a blend on an existing path.
- What it unlocks: every non-linear network. Without it a grown dense or token network is one linear function (section 2). It also gives the existing linear-layer actions a purpose.

**2. Branch around one point.** `x → x + out(in(x))`, with nothing or one operation between `in` and `out`.

- Today a residual layer goes from layer A into the output of a later layer B, so every term of a sum is the output of a layer. A step of the form "stream plus a branch that reads the stream" cannot be created. The nearest thing takes three actions (checked: a sequential linear layer, a residual linear layer into it, a sequential linear layer in front of that) and gives `skip(x) + out(in(x))`, where the skip is a trainable full matrix.
- Candidates: one after the input layer and one after each sum, so the count grows with the depth and not with its square.
- Also **beside an existing branch**, reading what that branch reads. Several attention branches side by side are several heads: a two-head attention equals the sum of two one-head branches (checked in `attention-from-atomic-actions.md`: difference 1.9e-7). Heads that share keys and values are two branches that read the same keys and values (checked: 3.6e-7). The search could then also grow heads of different sizes.
- Start: `out` at zero. This is the same start the residual block duplicate uses.

**3. Reading other positions.** Two kinds, because there are two simple ways for a position to read others:

- **Average of the earlier positions**: no parameters, reads the whole window. Attention is this average with weights.
- **Convolution over positions with an identity kernel** (kernel 1, depthwise): changes nothing at the start, and the existing kernel widening then grows it by 2 tokens an action. This is the short convolution of LFM and Qwen3.5. Today the convolution insert builds `Conv2d` on images only.
- Not looking ahead: the action must find out by itself whether the model is causal (change the last input token and see whether earlier outputs change), and a test must check the same after the action.

**4. Weights from the data (scores).** The plain average becomes `softmax(query(n) · key(n) / √size)`-weighted: two new linear layers.

- Start: `query` at zero, `key` with default weights. All weights are then equal (checked: difference from the plain average 1.2e-7).
- Candidates: one for each plain average in the network.

**5. Position information.** An average, weighted or not, does not know the order of what it reads. Three kinds, each with a start that changes nothing:

- a learned vector for each position, added to the stream after the embedding, starting at zero (GPT-2);
- a rotation of queries and keys by position with one learned scale on the angles, starting at 0 (checked: output unchanged at scale 0, changed by 0.49 at scale 1, and the scale gets a gradient). At scale 1 this is exactly RoPE, which Llama, Mistral, Qwen, Gemma and LFM use;
- a learned bias for each distance, added to the scores, starting at zero.

**6. Product of two branches (gate).** `h → h · (1 + g(x))` with `g` a linear layer at zero.

- What it unlocks: the gated feed-forward step of every model in the table except GPT-2, the gates of the LFM convolution, and outside language models squeeze-and-excitation.
- The grown form holds the textbook step `SiLU(gate(n)) · up(n)` as a special case, but is not the same graph: it keeps the `1 +`. An exact copy of the textbook layout needs the product to be created while the branch output is still zero.

**7. Norm in more places.** This extends `AddNormalization`:

- RMSNorm as a kind (every model in the table except GPT-2 uses it);
- in front of one reader only: the stream stays as it is and only the branch reads the normed values. The norm before each step and the norm on queries and keys (Qwen3, Gemma 3) are this;
- a start that keeps the output. A LayerNorm added today changes the output in training and evaluation mode. The blend keeps it.

### 4.4 Sizes: actions exist, rules are missing

A block has no sizes of its own kind: head count, head size and inner sizes are all widths. `AddNeurons`, `DelNeurons` and `WidenConv` resize widths. What is missing was found in the earlier notes and still holds:

| Rule | Why |
| --- | --- |
| New features start silent on a width that a norm reads | Today's widening raises the loss at once by 0.21 to 0.65; the silent start keeps it (`most-important-issues-to-fix-now.md`, issue 3) |
| Operations that divide by a size get a correction | The scores are divided by √(query and key size); RMSNorm divides by the mean over all features |
| Only the smallest set of layers that must grow together grows | Queries and keys must match, values need not |
| Widths that grow in whole units | Heads written as a reshape and grouped convolutions are blocked today |

Also open from Experiment 016: a width whose embedding is shared with the output layer cannot grow, and the size limit of 1 million values blocks every layer of a real model.

### 4.5 The way back

Every new atom needs its removal, or the shrink side cannot undo what growth built: delete an activation (exists in `DelLayer`), remove a gate, turn scores back into a plain average, remove a branch (exists as block remove), remove position information, and replace a blend by its operation when `a` reached 1 or delete it when `a` stayed at 0.

## 5. A path from "input layer + output layer" to a Llama or Qwen block

With the atoms of section 4, by construction. Nothing here is built; the last column says whether the step keeps the output.

| Step | Action | The network after it | Output kept |
| ---: | --- | --- | --- |
| 0 | start | `head(embed(tokens))` | |
| 1 | branch with an average (2, 3) | `x + out(average(value(x)))` | exactly |
| 2 | scores (4) | `x + out(attention(query(x), key(x), value(x)))` | exactly |
| 3 | positions by rotation (5) | queries and keys rotated by position | exactly |
| 4 | branch with an activation (1, 2) | `+ down(SiLU(gate(x)))` | exactly |
| 5 | gate (6) | `+ down(SiLU(gate(x)) · (1 + up(x)))` | exactly |
| 6 to 8 | norm for one reader, three times (7) | each branch and the output layer read `RMSNorm(x)` | exactly, with the blend |
| then | a branch beside the attention branch, and scores on it | one more head each time | exactly |
| then | `AddNeurons` on the main and inner widths (exists) | wider | only with the silent start |
| then | residual block duplicate (exists) | more blocks | exactly |

- One block is **8 actions**, plus two for each further head.
- The result is a block of the same family as the textbook one, not the same graph: the gate keeps `1 +`, heads are separate branches, the rotation has a learned scale, norms sit behind a blend. Each of these holds the textbook form as a special case.
- The same atoms in another order give structures nobody uses: a layer with a plain average and no scores, a gate on an attention output, a convolution and an attention branch side by side, heads of different sizes.

## 6. How much of the space of networks this covers

| Family | What it needs beyond today's actions | After atoms 1 to 7 |
| --- | --- | --- |
| Dense networks with activations | activation (1) | reachable |
| Residual dense and convolution networks at one resolution | activation (1), branch around a point (2) | reachable |
| GPT-2 | 1, 2, 3, 4, 5 | reachable; its shared embedding and output weights are not, but separate weights can do everything shared ones can |
| Llama, Mistral, Phi, Qwen2 and 2.5, DeepSeek-LLM | + gate (6), RMSNorm (7), rotation (5) | reachable |
| Qwen3, Gemma 3 | + norm on queries and keys (7) | reachable; Gemma's attention over a local window needs one more kind of scores |
| LFM2, LFM3 | + identity convolution over positions (3) | reachable |
| DeepSeek-V2 and V3 attention, without the experts | narrow layers (possible today: a sequential linear layer, then delete neurons on it; both are offered), rotation on a part of the features | probably; not measured |
| Squeeze-and-excitation, gated convolutions | gate (6), a global average (3) | reachable |
| Networks with resolution stages (ResNet, ConvNeXt), patch embedding of a vision transformer | a stride or a pooling | **not covered**: no action changes the number of positions |
| Encoder with decoder, cross-attention | a second input | **not covered**: the capture holds one input |
| Qwen3.5's linear-attention layers, Mamba, xLSTM, RWKV | a loop over positions | **not covered**: the capture copies the loop body per position, so the graph is tied to the probe's length |
| Mixture of experts | routing by value | left out on purpose |

So the seven atoms cover the dense attention family, the convolution hybrids and the non-linear dense and convolution networks. Three things stay outside: changing the number of positions, loops over positions, and more than one input. The first is an action to design (it is already in the to-do list as the down-sampling idea). The other two are limits of the capture, not of the actions.

## 7. Review of the earlier notes

| Note | What it proposes | Verdict |
| --- | --- | --- |
| `Reports/TODO.md`, "Action that adds attention" | One action inserts a finished attention step: norm, `q`, `k`, `v`, `out` | **Not the way.** It keeps the output and would work, but it is a block chosen by hand: one head, the stream's width, a fixed norm. The search could only find what we already drew. |
| `llm-actions-review.md`, proposal 5 | The same with a kind: add a step of kind attention, feed-forward or convolution | **Not the way,** for the same reason: a list of blocks. Its proposals 1 to 4 (proportional widening, silent widening, one candidate per width, fewer noise candidates) are about sizes and the candidate pool; they are sound and independent of this analysis. Section 2 adds the reason why the linear-layer candidates are noise. |
| `attention-from-atomic-actions.md` | Two atoms, `average` then `scores`; heads as branches side by side; three rules for sizes; a learned position table | **The right direction, and its checks hold.** It is atoms 3 and 4 here. It is incomplete in four ways: it leaves the activation and the gate "not designed", and they are the larger gap (not even a non-linear network is reachable); its positions are the learned table (with a bias by distance as an idea), while every current model uses the rotation; it does not cover a norm on queries and keys or shared keys and values; and its first step is the branch and the average in one, while the branch around a point is a missing atom of its own, needed for the feed-forward step too. |
| `growable-architecture-and-missing-actions.md` | Gaps for image networks | Widening convolutions, a norm after a layer and kernel sizes are done since. Still open, and the same atoms as here: activations on existing paths (1), a residual block from nothing (2), down-sampling (section 6). |
| `most-important-issues-to-fix-now.md` | The search, the score and the learning rate | Not about actions, but it decides whether any new atom is ever chosen: section 8. |

## 8. What this does not solve

- **The search has to choose the atoms, and it cannot see them.** One search picks one action. The score trains a candidate for 78 steps (1% of a generation), and an action that changes nothing scores like "no action". In the TinyStories runs a copied step, which also starts at zero, gained 0.000 to +0.003 in 78 steps. Every atom of section 5 starts the same way.
- **The path is long.** One block is 8 atoms. A 100-epoch run of Experiment 021 has 9 searches. If each atom must win a search on its own, a block takes a whole run, and steps that pay only together (an average before its scores, a branch before its gate) may never be taken.
- **One possible answer keeps the actions atomic: recipes.** A recipe is a short list of atoms offered as one candidate, for example steps 1 to 3 of section 5. It is data, not a new action: single atoms stay in the pool, so unknown structures stay reachable, and known good combinations cost one search. Recipes could later be collected from runs (atom sequences that paid) and not written by hand. This is an idea, not a design; the search's look-ahead (`rollout_depth`) is the other place to look.
- **Size comes first.** At about 20,000 parameters the network with attention and the one without followed the same curve (Experiment 021 stage 3); in hand-made networks of about 380,000 parameters attention gained 0.05 and positions another 0.08. New atoms pay once growth reaches that size, and it does not yet.
- **A grown network was not as good as the same network trained from scratch** (0.10 behind in the best list of Experiment 024). More atoms do not change that.
- **The API has no switch for growth actions**, so runs with and without a new atom cannot be compared yet.

## 9. Order of work

1. **Experiment before any code: does each atom pay by itself?** Hand-made fixed networks through the public API, no search, as in Experiment 021 stage 2: `embedding → output layer`; plus a linear branch; plus an activation in it; plus a gate; plus an average branch; plus scores; plus each kind of positions. The same training for all, several seeds. It shows which atoms pay alone and which only together, which is what decides between single atoms and recipes.
2. **Atom 2 with one operation inside, kinds activation and average.** One action, exact without a blend, and it brings atoms 1 and 3. Then scores (4), positions (5), the gate (6). Each with the tests the `function-preserving-actions` skill asks for, and for 3 and 4 the test that no output changes when a later token changes.
3. **Fixed action lists**, as in Experiment 024: the path of section 5 applied by a list, against the hand-made block trained from scratch.
4. **The blend:** an experiment first (learned, raised by a schedule, or no blend and a changed output), then atoms 1 and 7 on existing paths.
5. **The size rules of section 4.4**, together with the silent widening already planned.
6. Later: changing the number of positions; shared weights; the removal actions of section 4.5 when shrinking is used on such networks.

Open questions for the user: whether a branch with one operation inside counts as atomic enough; whether recipes fit the idea of the algorithm; and whether the blend may stay in a grown network or must be removed once it reached 1.

## 10. How to rerun the checks

The probe (about 90 seconds on the CPU, no training, no GPU). With a `transformers` that does not know an architecture, that architecture is skipped:

```powershell
$env:PYTHONPATH = "."; python documentation\designs\AttentionActions\measurements\probe_reachable_operations.py --output documentation\designs\AttentionActions\measurements\probe_results.json
```

The starts that keep the output (section 4.2). Each line prints the largest change of the output, which must be about zero, and where it applies the gradient of the new part, which must not be zero:

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
B, T, d = 2, 12, 8
x = torch.randn(B, T, d)
Wq, Wk, Wv, Wo, Wg, Wq2 = (torch.randn(d, d) * 0.3 for _ in range(6))
attention = lambda q, k: F.scaled_dot_product_attention(q, k, x @ Wv.T, is_causal=True) @ Wo.T
largest = lambda t: f"{t.abs().max().item():.1e}"
average = lambda t: t.cumsum(1) / torch.arange(1, T + 1).view(1, -1, 1)
rms = lambda t: t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6)

# Scores: zero queries give the plain average of the earlier positions.
print("scores", largest(attention(torch.zeros(B, T, d), x @ Wk.T) - average(x @ Wv.T) @ Wo.T))        # 1.2e-07

# Blend: x + a * (operation(x) - x) with a = 0 keeps the output, and a gets a gradient.
for name, operation in (("SiLU", F.silu), ("RMSNorm", rms), ("average", average)):
    a = torch.zeros((), requires_grad=True)
    y = (x + a * (operation(x) - x)) @ Wo.T
    y.square().sum().backward()
    print("blend", name, largest(y - x @ Wo.T), f"gradient {a.grad.abs().item():.1f}")               # 0.0e+00, gradients 164.3, 11.4, 224.7

# Gate: h * (1 + g(x)) with g = 0 keeps the output, and g gets a gradient.
g = torch.zeros(d, d, requires_grad=True)
h = F.silu(x @ Wg.T)
y = (h * (1 + x @ g.T)) @ Wo.T
y.square().sum().backward()
print("gate", largest(y - h @ Wo.T), f"gradient {g.grad.norm().item():.1f}")                         # 0.0e+00, gradient 129.7

# Positions by rotation with a learned scale on the angles: 0 is no rotation, 1 is RoPE.
def rotate(t, scale):
    half = d // 2
    angles = scale * torch.arange(T).view(T, 1) * (10000 ** (-torch.arange(half) / half)).view(1, half)
    first, second = t[..., :half], t[..., half:]
    return torch.cat([first * angles.cos() - second * angles.sin(), first * angles.sin() + second * angles.cos()], -1)
scale = torch.zeros((), requires_grad=True)
y = attention(rotate(x @ Wq.T, scale), rotate(x @ Wk.T, scale))
y.square().sum().backward()
print("rotation, scale 0", largest(y - attention(x @ Wq.T, x @ Wk.T)), f"gradient {scale.grad.abs().item():.2f}")   # 0.0e+00, gradient 0.31
print("rotation, scale 1", largest(attention(rotate(x @ Wq.T, 1.0), rotate(x @ Wk.T, 1.0)) - attention(x @ Wq.T, x @ Wk.T)))  # 4.9e-01

# Two heads that share keys and values = two one-head branches that read the same keys and values.
Wo2 = torch.randn(d, 2 * d) * 0.3
shared = lambda t: (x @ t.T).unsqueeze(1).expand(B, 2, T, d)
heads = F.scaled_dot_product_attention(torch.stack([x @ Wq.T, x @ Wq2.T], 1), shared(Wk), shared(Wv), is_causal=True)
branch = lambda W, out: F.scaled_dot_product_attention(x @ W.T, x @ Wk.T, x @ Wv.T, is_causal=True) @ out.T
print("shared keys and values", largest(heads.transpose(1, 2).reshape(B, T, 2 * d) @ Wo2.T - branch(Wq, Wo2[:, :d]) - branch(Wq2, Wo2[:, d:])))  # 3.6e-07
```
