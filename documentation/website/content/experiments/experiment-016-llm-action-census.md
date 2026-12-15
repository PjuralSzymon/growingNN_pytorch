# Experiment 016: can growingnn read and change real language models?

## Context

growingnn used to grow only small image classifiers built from layer types it knew by name. It was changed to read, change and train any PyTorch network on any kind of data. This experiment checks that on four pretrained language models: can growingnn read them, which actions does it offer, and does each action keep what the model has learned?

## Setup

Four pretrained Hugging Face models, from 124 million to 1.7 billion parameters: gpt2, Qwen2.5-0.5B, Qwen3.5-0.8B and LFM3-1.7B, loaded as a user would load them. For each model growingnn lists every action the search could choose from (the candidates). Then, from every action type that has candidates, three are drawn at random (fixed seed 19), and each of them is applied alone to a fresh copy of the pretrained model. Nothing is trained: the next-token loss on one fixed text of 16 tokens is measured before the action and right after it. If the loss does not change, the action kept what the model has learned. Two first attempts to train a pretrained model with growingnn close the report.

| | Before | Now |
| --- | --- | --- |
| Reading a model | `torch.fx` tracing, which fails on most language models | `torch.export`, which reads Hugging Face models |
| Finding layers | a list of known layer classes (`Linear`, `Conv2d`) | any module whose parameters create a width, found from what it does |
| Data | image classification only | a task class that can describe any kind of data; now classification and next-token prediction for text |

> [!CAPTION] Table 1. What changed in growingnn so that it can read any network. Actions, the search and the training loop are the same algorithm as before.

Script: `experiments/llm_exp016_action_census.py`. Result data: `experiments/output/llm/runs/exp016_action_census/v6`.

## Can growingnn read the models and change them without losing what they learned?

**What we check: does growingnn read every model, does every action it offers run, and does the model's loss stay the same right after the action?**

| Model | Parameters | Read by growingnn | Candidate actions | Actions run without an error |
| --- | ---: | --- | ---: | ---: |
| gpt2 | 124M | yes, in 5 s | 1,108 | 18 of 18 |
| Qwen2.5-0.5B | 494M | yes, in 9 s | 30,937 | 21 of 21 |
| Qwen3.5-0.8B | 752M | yes, in 88 s | 23,569 | 21 of 21 |
| LFM3-1.7B | 1,729M | yes, in 12 s | 11,929 | 21 of 21 |

> [!CAPTION] Table 2. "Read" covers loading, `torch.export` and the analysis of the graph. "Actions run without an error": of the sampled actions (three random candidates of every action type that has any), how many ran and still gave an output of the right shape.

![Candidate actions per model](/assets/experiments/016-language-model-candidates-now.png)

> [!CAPTION] Figure 1. Candidate actions per action type for each model, with growingnn's default size limit for new layers (log scale; "0": none). Neuron growth, neuron deletion and dropout count every variant the search uses (three each).

The search would have to choose among thousands of candidates, most of them residual linear layers and dropout layers, because a layer can connect to every later layer of the residual stream. Widening convolutions has candidates only on Qwen3.5-0.8B and LFM3-1.7B, whose short convolutions read their weight through a reshape (`F.conv1d(x, w.squeeze(1).unsqueeze(1))`); GPT-2 and Qwen2.5 have no convolution. Adding neurons gets no candidates at all: the size limit for a new weight matrix (1 million values) is smaller than any layer of these models.

![Loss change right after one action](/assets/experiments/016-language-model-loss-after-action-now.png)

> [!CAPTION] Figure 2. Change in next-token loss right after one action. Each dot is one action: three candidates of each type drawn at random per model, each applied alone to a fresh copy of the pretrained model. Measured on one fixed text of 16 tokens, before any training.

**Answer: growingnn reads all four models and every sampled action runs. Most growth actions keep the model exactly; some shrinking actions do not.** WidenConv, AddSeqLinearLayer and AddSeqDropoutLayer kept every model's loss (within 0.001). Changing the loss by more than 1 on some model: AddResLinearLayer, DelLayer and ResidualBlockAction. For ResidualBlockAction these are removed blocks: every sampled duplicate kept the loss exactly. The other two growth actions change the loss a little: AddResLinearLayer kept it exactly in 5 of 12 sampled actions and changed it by less than 0.1 in 11 of 12, at most by +2.53 (Qwen2.5-0.5B); AddNormalization kept it exactly in 0 of 9 sampled actions and changed it by less than 0.1 in 8 of 9, at most by +0.87 (Qwen3.5-0.8B). The large changes come from deleting a norm or an activation (up to about 9 on Qwen3.5) and from removing a block or a layer: the model loses something it used, and training would have to recover it.

## Can growingnn train a pretrained model?

**What we check: does a growth run on a pretrained model get to its first action?**

| Attempt | What happened |
| --- | --- |
| GPT-2 on TinyStories | Only the starting model was measured (validation loss 2.62, 44.6% of tokens right); the run stopped before the first action. |
| SmolLM2-360M on FineWeb-Edu | 3 of 6 generations of one epoch each; training loss fell from 2.876 to 2.818, validation loss rose from 2.913 to 2.921. No action was applied: the script called the trainer once per generation, and growingnn does not search after the last generation of a call. |

> [!CAPTION] Table 3. Training growingnn on pretrained language models. With one epoch per generation, the three values per measure are the whole training history of the SmolLM2 run.

**Answer: no.** Neither run reached an action: the GPT-2 run stopped before the first search, and the SmolLM2 script never let the search run. Even where it runs, every candidate needs its own short training, and a pretrained model has thousands of candidates, so growing a pretrained model is not practical with this search yet.

## Summary

- **growingnn reads and changes networks it has never seen**, including Hugging Face language models, without code for any specific model.
- **Most growth actions keep a language model exactly:** adding sequential linear and dropout layers, widening convolutions and duplicating a whole residual block. Widening convolutions reaches the short convolutions inside Qwen3.5-0.8B and LFM3-1.7B. Adding a residual linear layer or a norm changes the loss a little, mostly by less than 0.1.
- **Deleting a norm or an activation and removing a block can raise the loss by several points**, which training would have to recover.
- **Growing a large pretrained model is not practical yet:** too many candidates for the search, and the size limit blocks adding neurons.
