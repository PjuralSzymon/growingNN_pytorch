# Experiment 016: can growingnn read and change real language models?

## Introduction

Until Experiment 015, growingnn grew small image classifiers built from layer types it knew by name. It now reads, changes and trains any PyTorch network on any kind of data. This experiment checks that on four pretrained language models from Hugging Face: can growingnn read them, which actions does it offer, and does each action keep what the model has learned? Nothing is trained in that check. It ran on 7 December and again on the current code, after the actions changed. Two first attempts to train pretrained models with growingnn follow it.

## What changed in growingnn

| | Before | Now |
| --- | --- | --- |
| Reading a model | `torch.fx` tracing, which fails on most language models | `torch.export`, which reads Hugging Face models |
| Finding layers | a list of known layer classes (`Linear`, `Conv2d`) | any module whose parameters create a width, found from what it does |
| Data | image classification only | a task class that can describe any kind of data; now classification and next-token prediction for text |

> [!CAPTION] Table 1. The main changes. Actions, the search and the training loop are the same algorithm as before.

## Part 1: reading and changing four language models (7 December)

Four pretrained models, from 124 million to 1.7 billion parameters. For each one growingnn lists every action it could apply, then applies three of each type on a copy and measures the next-token loss on a fixed sentence right after the action.

| Model | Parameters | Read by growingnn | Candidate actions | Actions run without an error |
| --- | ---: | --- | ---: | ---: |
| gpt2 | 124M | yes, in 20 s | 1,009 | 18 of 18 |
| Qwen2.5-0.5B | 494M | yes, in 12 s | 24,935 | 21 of 21 |
| Qwen3.5-0.8B | 752M | yes, in 150 s | 16,758 | 18 of 18 |
| LFM3-1.7B | 1,729M | yes, in 18 s | 6,530 | 18 of 18 |

> [!CAPTION] Table 2. Every model is read and every action that is offered runs. "Read" covers loading, `torch.export` and the analysis of the graph.

![Candidate actions per model](/assets/experiments/016-language-model-candidates.png)

> [!CAPTION] Figure 1. Candidate actions per action type for each model, with growingnn's default size limit for new layers (log scale; "0": none). One variant per type: neurons ×1.5, deleting half the neurons, dropout 0.1.

The search would have to choose among thousands of candidates, almost all of them residual linear layers, because a layer can connect to every later layer of the residual stream. Adding neurons gets no candidates at all: the size limit for a weight matrix (1 million values) is smaller than any layer of these models. Widening convolutions gets none either, although LFM3 uses short convolutions.

![Loss change right after one action](/assets/experiments/016-language-model-loss-after-action.png)

> [!CAPTION] Figure 2. Change in next-token loss right after one action, three actions per type and model. Training measurement on one fixed sentence, before any training.

Adding a sequential linear layer or a dropout layer leaves every model exactly as it was, and adding a residual linear layer usually does. Deleting layers and duplicating a residual block can break a model: on Qwen3.5 the loss jumps from 4.1 to about 13. Duplicating a block is not yet exact on blocks with an RMSNorm, the norm most language models use.

## Part 2: the same census on the current code

Since that run, the actions changed:

- Widening convolutions grows any convolution, called as a module or as a function, with one, two or three spatial axes: more channels, fewer groups, or a larger kernel. Fewer groups and a larger kernel keep the output exactly.
- New neurons are added with the quasi-identity, as the original growingnn did, and duplicating a residual block builds on the same quasi-identity.
- The census reads the models and lists the candidates through the public API (`gnn.capture_model`, `gnn.list_candidate_actions`), so it counts exactly what the search would choose from: every neuron ratio and dropout rate the search uses (three each), where the run of 7 December counted one.

| Action type | gpt2 | Qwen2.5-0.5B | Qwen3.5-0.8B | LFM3-1.7B |
| --- | ---: | ---: | ---: | ---: |
| AddNeurons | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| DelNeurons | 12 → 36 | 48 → 144 | 48 → 144 | 48 → 144 |
| WidenConv | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| AddSeqLinearLayer | 337 → 337 | 2,928 → 2,928 | 0 → 0 | 0 → 0 |
| AddResLinearLayer | 600 → 600 | 18,744 → 18,744 | 13,152 → 13,152 | 3,608 → 3,608 |
| AddSeqConvLayer | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| AddResConvLayer | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| AddSeqDropoutLayer | 12 → 36 | 2,928 → 8,784 | 3,318 → 9,954 | 2,603 → 7,809 |
| AddNormalization | 0 → 0 | 120 → 120 | 138 → 138 | 153 → 153 |
| DelLayer | 24 → 0 | 71 → 71 | 48 → 48 | 70 → 22 |
| ResidualBlockAction | 24 → 24 | 96 → 96 | 54 → 54 | 48 → 48 |
| **Actions run without an error** | 18 of 18 → 15 of 15 | 21 of 21 → 21 of 21 | 18 of 18 → 18 of 18 | 18 of 18 → 18 of 18 |

> [!CAPTION] Table 3. Candidate actions per type on 7 December → on the current code, and the sampled actions that ran without an error. Neuron growth, neuron deletion and dropout rows count three variants now and one on 7 December.

The growth candidates did not change: AddSeqLinearLayer, AddResLinearLayer, AddNormalization and ResidualBlockAction offer exactly as many actions as on 7 December. Widening convolutions still has no candidates on any of the four models. LFM3 has 13 short convolutions (depthwise, 2,048 channels), and growingnn recognizes each call as a convolution. But each weight is reshaped (`squeeze`, then `unsqueeze`) before the call instead of being read straight from its parameter, so the action cannot tell which parameter to change. The convolutions are also causal: they pad both sides and cut the output, so a larger kernel would let them see the next tokens. Deleting layers offers fewer candidates (gpt2 24 → 0, LFM3-1.7B 70 → 22): it now offers only layers that create a width (linear and convolution layers), while on 7 December it also offered dropout and norm modules; the three it deleted on GPT-2 then were dropout modules. Every sampled action ran without an error.

![Candidate actions per model on the current code](/assets/experiments/016-language-model-candidates-now.png)

> [!CAPTION] Figure 3. Candidate actions per action type for each model on the current code (log scale; "0": none).

![Loss change right after one action on the current code](/assets/experiments/016-language-model-loss-after-action-now.png)

> [!CAPTION] Figure 4. Change in next-token loss right after one action on the current code, three actions per type and model, on the same fixed sentence as Figure 2.

On the current code, AddSeqLinearLayer and AddSeqDropoutLayer kept every model's loss (within 0.001). Changing the loss by more than 1 on some model: AddResLinearLayer, AddNormalization, DelLayer and ResidualBlockAction. The three actions sampled per type are drawn again from the new candidate lists, so single values differ from Figure 2 even where the action did not change.

## Part 3: first training attempts on pretrained models

| Attempt | What happened |
| --- | --- |
| GPT-2 on TinyStories | Only the starting model was measured (validation loss 2.62, 44.6% of tokens right); the run stopped before the first action. |
| SmolLM2-360M on FineWeb-Edu | 3 of 6 generations of one epoch each; training loss fell from 2.876 to 2.818, validation loss rose from 2.913 to 2.921. No action was applied: the script called the trainer once per generation, and growingnn does not search after the last generation of a call. |

> [!CAPTION] Table 4. Training growingnn on pretrained language models. With one epoch per generation, the three values per measure are the whole training history of the SmolLM2 run.

Neither run gave a growth result. Every candidate needs its own short training, and Part 1 showed a pretrained model has thousands, so Experiment 017 starts from a model small enough to search and train within a day.

## Conclusions

- growingnn reads and changes networks it has never seen, including Hugging Face language models, without code for any specific model.
- Adding sequential linear and dropout layers keeps a language model exactly; deleting layers and duplicating blocks with an RMSNorm can break it.
- On large pretrained models the search is not practical yet: too many candidates, and the size limit blocks adding neurons.
- The general convolution action does not reach LFM3's short convolutions yet: their weights are reshaped before the call. Following a weight through such reshapes is the next step.
