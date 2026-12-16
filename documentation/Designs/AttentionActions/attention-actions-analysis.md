# Attention actions: analysis and design

Written on 16 December 2026. Designs only: nothing here is implemented, no library code was changed, and nothing was measured in training.

## The task

GrowingNN should grow any starting network into a structure that fits the problem. Today it cannot: from a network with only an input layer and an output layer it never creates an activation function, and it never lets one position read another, so it can never reach attention ([the measurements](measurements/first-analysis.md)).

The goal is not an action that inserts an attention block. The goal is a small set of atomic actions, each general (useful on tokens, vectors and images), from which attention and the blocks of today's best open models can be reached as a test. The same atoms should also reach structures nobody has drawn yet.

Two limits shape every design here:

1. **The pool of candidates is already too big.** After 12 random actions the search has 21 to 872 candidates to choose from (measured), and in the TinyStories runs 59% to 79% of the pool were residual linear layers that change little. Every new action therefore comes with a rule that says **where it is offered**, and the rule must keep it to a handful of candidates.
2. **We only add what we really need.** Six actions are designed. The norm in more places is moved to the [to-do list](todo.md).

## What was measured

| Start | What 120 random actions ever added | What the grown networks can compute |
| --- | --- | --- |
| Tokens: embedding, output layer | sums, LayerNorm, dropout | reads only the current token |
| Vectors: linear, output layer | sums, BatchNorm, dropout | still one linear function (all 10 networks) |
| Images: convolution, output layer | the same, plus ReLU | non-linear, but the image is never made smaller |

Of 12 attention models read at tiny size (GPT-2, Llama, Mistral, Phi-3, Qwen2, Qwen3, Qwen3.5, Gemma 2/3/4, LFM2, LFM3), all 12 hold an activation function and attention, and 11 hold a product of two branches. No action creates any of the three.

## The documents

| Document | What it is |
| --- | --- |
| [measurements/first-analysis.md](measurements/first-analysis.md) | The long first analysis with all numbers: what the current actions can build (measured), what the best open models are made of, what is missing |
| [01-activation-function.md](01-activation-function.md) | Design: Add Activation, and the rule for where it is offered |
| [02-branch-around-one-point.md](02-branch-around-one-point.md) | Design: a branch `x + out(in(x))`. A new mode of the existing residual linear action |
| [03-average-over-positions.md](03-average-over-positions.md) | Design: a branch in which each position reads the earlier ones. An operation inside a branch, not a new kind of connection point |
| [04-weights-from-the-data.md](04-weights-from-the-data.md) | Design: Add Scores, which turns the plain average into a weighted one. Actions 3 and 4 together are attention |
| [05-position-information.md](05-position-information.md) | Design: one learned vector per position, for tokens and for images |
| [06-product-of-two-branches.md](06-product-of-two-branches.md) | Design: Add Gate, the only action that brings a new kind of connection point (a product) |
| [todo.md](todo.md) | Short list of tasks found during this analysis, for later |

Images are in `images/` and are drawn by `images/generate_figures.py`. The scripts and results behind every "measured" number are in `measurements/`. In every figure blue is what the network already has, green is a layer the action adds, orange is an operation without weights the action adds.

## The six actions in one table

| # | Action | New action or a change of an existing one | New kind of connection point? | Where it is offered | Start that keeps the output |
| --- | --- | --- | --- | --- | --- |
| 1 | Add Activation | new action | no | only between two layers with weights that follow each other directly | blend that starts at 0 |
| 2 | Branch around one point | new mode of the residual linear action | no, the existing sum | at stream points (after the embedding or first layer, and after each sum) | last layer of the branch is zero |
| 3 | Average over positions | the same branch, with one operation without weights inside | no, the existing sum | at stream points whose data has positions | last layer of the branch is zero |
| 4 | Add Scores | new action | no | on an average over positions that has no scores yet | query layer is zero |
| 5 | Add Position Table | new action | no, the existing sum | once per network, and only when something mixes positions | table is zero |
| 6 | Add Gate | new action | **yes, a product** | inside a branch, after its activation, when it has no gate yet | gate layer is zero, so the factor is 1 |

So the answer to "are these new actions, or the residual action with another connection point?" is: actions 2 and 3 are the existing residual action with a new mode, and the connection point stays a sum. Only action 6 brings a new connection point. The average in action 3 is not a connection point at all: it has one input, like an activation.

## How they build attention

Starting from `embedding -> output layer`:

| Step | Action | What the network gains |
| --- | --- | --- |
| 1 | Average over positions (3) | each token can read the earlier tokens, all with the same weight |
| 2 | Add Scores (4) | the weights depend on the data: this is one attention head |
| 3 | Add Position Table (5) | the head can tell near tokens from far ones |
| 4 | Branch around one point (2) | room for a feed-forward step |
| 5 | Add Activation (1) | the feed-forward step is no longer linear |
| 6 | Add Gate (6) | the feed-forward step of Llama, Qwen and Gemma |

After step 5 the network is a small GPT-style block without norms. A second head is step 1 and 2 again beside the first branch.

## Order of work proposed

1. Add Activation. It is the simplest, it is needed by every kind of data, and without it more linear layers compute nothing new.
2. Branch around one point, then average over positions (they share the code).
3. Add Scores.
4. Add Position Table.
5. Add Gate.

Each is a core change, so each needs an experiment that shows it is better than the version without it before it is trusted.

## Experiments that would prove them

| Actions | Experiment |
| --- | --- |
| 1, 2 | on vectors and tokens: the pool with the action against the pool without it, same budget, several seeds |
| 3, 4, 5 | TinyStories, smallest start, fixed list of actions without search, equal size: plain branch, context branch, with scores, with the position table |
| 6 | fixed networks of equal size: branch with an activation against the same branch with a gate |

## Open questions for the discussion

1. Add Activation: is a blend with one learned number acceptable, or should the activation be inserted as it is and the loss jump accepted? ([01](01-activation-function.md))
2. The average over positions must not read later tokens in a language model. The library has no setting for this today; the user would have to say it. Is one new argument in the public API acceptable? ([03](03-average-over-positions.md))
3. Is a branch that holds one operation (the average) atomic enough? The alternative needs a blend in the main stream. ([03](03-average-over-positions.md))
4. The rotation of positions (RoPE), which every current language model uses, is left out because it does not carry over to images. Agreed? ([05](05-position-information.md))
