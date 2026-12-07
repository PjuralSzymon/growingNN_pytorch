---
title: "Experiment 16: growingnn on small Hugging Face language models"
---

> [!NOTE] **Updated 2026-12-07.** The census was rerun after the resize actions went back to `main`'s candidate rules (commit db2a850). Only the neuron-action counts of the gated MLPs changed; see *Update: resize actions on main's rules*.

## Summary

- **All four models load, capture and analyse** with no model-specific code: GPT-2 (124M), Qwen2.5-0.5B, Qwen3.5-0.8B (linear and full attention) and LFM3-1.7B (convolution and attention). Getting there needed two fixes found by this experiment (see Findings).
- **Every one of the 75 sampled actions executed**, and the model still produced logits of the right shape afterwards.
- **The layers are found by behaviour**: 48 GPT-2 `Conv1D` layers (weights stored transposed), and the `Linear` layers of the other three models.
- **Only the MLP widths can grow or shrink**: one per layer (12 in GPT-2, 24 in each of the others). `AddNeurons` and `DelNeurons` offer each hidden layer that produces such a width: 12 in GPT-2 (`c_fc`) and 48 in the others, whose gated MLPs have two layers producing the same width (gate and up projection).
  - The attention widths are blocked by the reshape into heads.
  - The hidden width is not resizable because all four models share the input and output embedding weights. A new feature would need random values in the embedding and zero values in the output layer, which is the same tensor.
- **Actions that should keep the output did**:
  - an inserted identity linear layer, a zero-initialized residual layer and a dropout changed no logit;
  - growing an MLP width keeps the output exactly in the unit tests on tiny versions of all four architectures.
- **The candidate lists are far too large**: 1,009–24,935 candidates per model with the default size limit, and 2,785–41,154 without it. Most are residual-linear connections between any two layers.
- **The default size limit blocks most growth**: no AddNeurons candidate in any model, and no sequential linear layer in Qwen3.5 or LFM3.

## Purpose

growingnn was developed and tested on image classifiers (MNIST, CIFAR-10). The generalization work on branch `work/generalization` replaced the class and name lists with operation roles found from behaviour and with width groups. This experiment asks whether that is enough for real language models, loaded the way a user loads them:

1. Can growingnn capture each model with `torch.export`, and does the role analysis finish?
2. Which layers and widths does it find, and which are blocked?
3. How many candidate actions does each action type offer, and is that number usable?
4. Do the candidate actions execute, and how much do they change the model's output?

No training or architecture search is done here; this is a census of what the algorithm can see and do.

## Method

- **Models**: GPT-2 (124M), Qwen2.5-0.5B, Qwen3.5-0.8B (text model; 18 of 24 layers use linear attention) and LFM3-1.7B (convolution and attention blocks). Each is loaded with `AutoModelForCausalLM.from_pretrained(..., dtype=float32)` from Hugging Face, with `transformers` 5.23.0 and no code from the model repositories.
- **Capture**: a wrapper takes token ids and returns logits with the key-value cache off; `TracedModel.create(wrapper, (1, 16), torch.long)` captures it with `torch.export`.
- **Candidates**: every action type of `growingnn/actions/registry.py`, generated twice: with the default limit on new layers and without it. The run without the limit replaces the layer factories with an empty placeholder and only counts, so no candidate's new layer is built.
- **Execution**: a seeded sample of up to three default-limit candidates per action type, each executed on a copy of the captured model and compared with the unchanged model on one fixed sentence: "The quick brown fox jumps over the lazy dog. Neural networks can grow while they learn, adding layers and neurons where the data asks for more capacity.".
- **Machine**: CPU only, 8 threads, alongside other experiments.
- Script: `experiments/llm_exp016_action_census.py`. Run files: `experiments/output/llm/runs/exp016_action_census/v2_restored_rules` (`summary.json`, one `result.json` per model, `run.log`); the first run, before the resize rules were restored, is in `experiments/output/llm/runs/exp016_action_census/v1`.

## Loading and capture

| Model | Class | Parameters | Loaded | Captured by torch.export | Roles analysed |
| --- | --- | ---: | --- | --- | --- |
| gpt2 | `GPT2LMHeadModel` | 124,439,808 | yes (15.1 s) | yes (3.6 s) | yes (1.2 s) |
| Qwen2.5-0.5B | `Qwen2ForCausalLM` | 494,032,768 | yes (2.0 s) | yes (7.5 s) | yes (2.2 s) |
| Qwen3.5-0.8B | `Qwen3_5ForCausalLM` | 752,393,024 | yes (3.7 s) | yes (115.4 s) | yes (30.8 s) |
| LFM3-1.7B | `Lfm3ForCausalLM` | 1,728,801,536 | yes (6.2 s) | yes (8.1 s) | yes (4.0 s) |

## Structure seen by the analysis

Layers are modules whose parameters create a width. A width group is the set of axes that must keep one size; it is pinned when it reaches the model input or output, blocked when an operation does not accept another size (a reshape into attention heads), and resizable when a parameter creates it and nothing pins or blocks it.

| Model | Graph nodes | Module calls | Layers | Width groups | Resizable | Pinned | Blocked | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt2 | 356 | 112 | 50 | 38 | 12 | 1 | 13 | 12 |
| Qwen2.5-0.5B | 1,615 | 194 | 169 | 122 | 24 | 1 | 72 | 25 |
| Qwen3.5-0.8B | 18,210 | 224 | 187 | 140 | 24 | 1 | 90 | 25 |
| LFM3-1.7B | 1,501 | 225 | 154 | 97 | 24 | 2 | 46 | 25 |

Layer classes found by their behaviour (no class list is used):

- **gpt2**: `Conv1D` × 48, `Linear` × 1, `Embedding` × 1
- **Qwen2.5-0.5B**: `Linear` × 169
- **Qwen3.5-0.8B**: `Linear` × 187
- **LFM3-1.7B**: `Linear` × 154

Resizable widths (first producing layer, width, number of producing layers, number of reading parameters, per-feature parameters such as norm weights):

- **gpt2**: 12 widths, sizes [3072]; for example `model.transformer.h.0.mlp.c_fc` (3072, 1 producers, 1 readers, 0 per-feature)
- **Qwen2.5-0.5B**: 24 widths, sizes [4864]; for example `model.model.layers.0.mlp.gate_proj` (4864, 2 producers, 1 readers, 0 per-feature)
- **Qwen3.5-0.8B**: 24 widths, sizes [3584]; for example `model.model.layers.0.mlp.gate_proj` (3584, 2 producers, 1 readers, 0 per-feature)
- **LFM3-1.7B**: 24 widths, sizes [7680]; for example `model.model.layers.0.feed_forward.w1` (7680, 2 producers, 1 readers, 0 per-feature)

## Candidate actions

Default limit: a new layer may have at most 1,000,000 weights (`MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE`). Without the limit the new layers are not built, only counted (see Method). Each cell: candidates with the limit / without it.

| Action type | gpt2 | Qwen2.5-0.5B | Qwen3.5-0.8B | LFM3-1.7B |
| --- | ---: | ---: | ---: | ---: |
| AddNeurons x1.5 | 0 / 12 | 0 / 48 | 0 / 48 | 0 / 48 |
| DelNeurons x0.5 | 12 / 12 | 48 / 48 | 48 / 48 | 48 / 48 |
| WidenConv | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| AddSeqLinearLayer | 337 / 349 | 2,928 / 2,976 | 0 / 3,390 | 0 / 2,649 |
| AddResLinearLayer | 600 / 2,352 | 18,744 / 27,864 | 13,152 / 34,110 | 3,608 / 23,076 |
| AddSeqConvLayer | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| AddResConvLayer | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| AddSeqDropoutLayer | 12 / 12 | 2,928 / 2,928 | 3,318 / 3,318 | 2,603 / 2,603 |
| AddNormalization | 0 / 0 | 120 / 120 | 138 / 138 | 153 / 153 |
| DelLayer | 24 / 24 | 71 / 71 | 48 / 48 | 70 / 70 |
| ResidualBlockAction | 24 / 24 | 96 / 96 | 54 / 54 | 48 / 48 |
| **Total** | **1,009 / 2,785** | **24,935 / 34,151** | **16,758 / 41,154** | **6,530 / 28,695** |

![Candidate actions per type and model](/assets/experiments/016-actions-per-model.png)

*Figure 1. Candidate actions per action type for each model, with the default size limit on new layers. Log scale; an action type with zero candidates has no bar.*

Time to generate all candidates with the limit: gpt2 1 s, Qwen2.5-0.5B 10 s, Qwen3.5-0.8B 73 s, LFM3-1.7B 6 s.

## Executed actions

Up to 3 candidates per action type (seed 19, from the default-limit candidates), each executed on a copy of the captured model. *Logit change* is the largest absolute change of any output logit on the fixed text, in evaluation mode; *loss* is the next-token cross-entropy on that text (training measurement on a single sentence, not a validation score).

| Model | Action | Runs after | Largest logit change | Loss before → after | Parameter change |
| --- | --- | --- | ---: | --- | ---: |
| gpt2 | `DelNeurons['model.transformer.h.10.mlp.c_fc', 0.5]` | yes | 48.31 | 5.262 → 5.314 | -2,360,832 |
| gpt2 | `DelNeurons['model.transformer.h.0.mlp.c_fc', 0.5]` | yes | 52.73 | 5.262 → 6.208 | -2,360,832 |
| gpt2 | `DelNeurons['model.transformer.h.8.mlp.c_fc', 0.5]` | yes | 19.87 | 5.262 → 5.252 | -2,360,832 |
| gpt2 | `AddSeqLinearLayer['model.transformer.h.0.mlp.c_proj', 'model.transformer.h.6.mlp.c_fc', 'seq_linear_0']` | yes | 0 | 5.262 → 5.262 | +590,592 |
| gpt2 | `AddSeqLinearLayer['model.transformer.h.6.attn.c_proj', 'model.transformer.h.8.mlp.c_fc', 'seq_linear_0']` | yes | 0 | 5.262 → 5.262 | +590,592 |
| gpt2 | `AddSeqLinearLayer['model.transformer.h.1.mlp.c_proj', 'model.transformer.h.9.attn.c_attn', 'seq_linear_0']` | yes | 0 | 5.262 → 5.262 | +590,592 |
| gpt2 | `AddResLinearLayer['model.transformer.h.4.mlp.c_proj', 'model.transformer.h.8.mlp.c_proj', 'res_linear_EYE_0']` | yes | 9.268 | 5.262 → 5.275 | +590,592 |
| gpt2 | `AddResLinearLayer['model.transformer.h.3.mlp.c_proj', 'model.transformer.h.5.attn.c_proj', 'res_linear_ZERO_0']` | yes | 0 | 5.262 → 5.262 | +590,592 |
| gpt2 | `AddResLinearLayer['model.transformer.h.7.mlp.c_proj', 'model.transformer.h.8.mlp.c_proj', 'res_linear_ZERO_0']` | yes | 0 | 5.262 → 5.262 | +590,592 |
| gpt2 | `AddSeqDropoutLayer['model.transformer.h.4.mlp.c_fc', 'model.transformer.h.4.mlp.c_proj', 'seq_dropout_0']` | yes | 0 | 5.262 → 5.262 | +0 |
| gpt2 | `AddSeqDropoutLayer['model.transformer.h.9.mlp.c_fc', 'model.transformer.h.9.mlp.c_proj', 'seq_dropout_0']` | yes | 0 | 5.262 → 5.262 | +0 |
| gpt2 | `AddSeqDropoutLayer['model.transformer.h.2.mlp.c_fc', 'model.transformer.h.2.mlp.c_proj', 'seq_dropout_0']` | yes | 0 | 5.262 → 5.262 | +0 |
| gpt2 | `DelLayer['model.transformer.h.9.mlp.dropout']` | yes | 18.71 | 5.262 → 5.213 | -4,723,968 |
| gpt2 | `DelLayer['model.transformer.h.4.attn.resid_dropout']` | yes | 9.913 | 5.262 → 5.267 | -2,363,904 |
| gpt2 | `DelLayer['model.transformer.h.1.mlp.dropout']` | yes | 22.85 | 5.262 → 5.190 | -4,723,968 |
| gpt2 | `ResidualBlockAction['remove', 'add_19', 'add_20']` | yes | 9.913 | 5.262 → 5.267 | -2,363,904 |
| gpt2 | `ResidualBlockAction['remove', 'add_28', 'add_31']` | yes | 21.7 | 5.262 → 5.221 | -4,723,968 |
| gpt2 | `ResidualBlockAction['remove', 'add_23', 'add_24']` | yes | 13.29 | 5.262 → 5.329 | -2,363,904 |
| Qwen2.5-0.5B | `DelNeurons['model.model.layers.21.mlp.up_proj', 0.5]` | yes | 20.09 | 3.513 → 3.736 | -6,537,216 |
| Qwen2.5-0.5B | `DelNeurons['model.model.layers.1.mlp.gate_proj', 0.5]` | yes | 10.97 | 3.513 → 3.740 | -6,537,216 |
| Qwen2.5-0.5B | `DelNeurons['model.model.layers.16.mlp.up_proj', 0.5]` | yes | 8.519 | 3.513 → 3.660 | -6,537,216 |
| Qwen2.5-0.5B | `AddSeqLinearLayer['model.model.layers.2.self_attn.o_proj', 'model.model.layers.18.mlp.gate_proj', 'seq_linear_0']` | yes | 0 | 3.513 → 3.513 | +803,712 |
| Qwen2.5-0.5B | `AddSeqLinearLayer['model.model.layers.11.self_attn.o_proj', 'model.model.layers.17.self_attn.q_proj', 'seq_linear_0']` | yes | 0 | 3.513 → 3.513 | +803,712 |
| Qwen2.5-0.5B | `AddSeqLinearLayer['model.model.layers.3.mlp.down_proj', 'model.model.layers.18.self_attn.q_proj', 'seq_linear_0']` | yes | 0 | 3.513 → 3.513 | +803,712 |
| Qwen2.5-0.5B | `AddResLinearLayer['model.model.layers.10.self_attn.v_proj', 'model.model.layers.14.self_attn.q_proj', 'res_linear_ZERO_0']` | yes | 0 | 3.513 → 3.513 | +115,584 |
| Qwen2.5-0.5B | `AddResLinearLayer['model.model.layers.8.mlp.down_proj', 'model.model.layers.19.self_attn.v_proj', 'res_linear_EYE_0']` | yes | 1.153 | 3.513 → 3.517 | +114,816 |
| Qwen2.5-0.5B | `AddResLinearLayer['model.model.layers.17.self_attn.k_proj', 'model.model.layers.18.mlp.up_proj', 'res_linear_EYE_0']` | yes | 1.602 | 3.513 → 3.518 | +627,456 |
| Qwen2.5-0.5B | `AddSeqDropoutLayer['model.model.layers.5.mlp.down_proj', 'model.model.layers.23.self_attn.k_proj', 'seq_dropout_0']` | yes | 0 | 3.513 → 3.513 | +0 |
| Qwen2.5-0.5B | `AddSeqDropoutLayer['model.model.layers.13.mlp.down_proj', 'model.model.layers.16.mlp.gate_proj', 'seq_dropout_0']` | yes | 0 | 3.513 → 3.513 | +0 |
| Qwen2.5-0.5B | `AddSeqDropoutLayer['model.model.layers.2.mlp.down_proj', 'model.model.layers.17.mlp.gate_proj', 'seq_dropout_0']` | yes | 0 | 3.513 → 3.513 | +0 |
| Qwen2.5-0.5B | `AddNormalization['model.model.layers.15.self_attn.k_proj', 'LayerNorm', 128]` | yes | 4.818 | 3.513 → 3.561 | +256 |
| Qwen2.5-0.5B | `AddNormalization['model.model.layers.6.mlp.gate_proj', 'LayerNorm', 4864]` | yes | 11.32 | 3.513 → 3.785 | +9,728 |
| Qwen2.5-0.5B | `AddNormalization['model.model.layers.2.mlp.gate_proj', 'LayerNorm', 4864]` | yes | 11.44 | 3.513 → 3.746 | +9,728 |
| Qwen2.5-0.5B | `DelLayer['model.model.layers.11.self_attn.o_proj']` | yes | 6.519 | 3.513 → 3.521 | -1,836,160 |
| Qwen2.5-0.5B | `DelLayer['model.model.layers.17.mlp.down_proj']` | yes | 11.5 | 3.513 → 3.678 | -13,074,432 |
| Qwen2.5-0.5B | `DelLayer['model.model.layers.14.self_attn.q_proj']` | yes | 7.736 | 3.513 → 3.711 | -803,712 |
| Qwen2.5-0.5B | `ResidualBlockAction['duplicate', 'to_74', 'add_108']` | yes | 20.45 | 3.513 → 6.102 | +1,836,160 |
| Qwen2.5-0.5B | `ResidualBlockAction['duplicate', 'to_32', 'add_44']` | yes | 44.93 | 3.513 → 10.811 | +13,074,432 |
| Qwen2.5-0.5B | `ResidualBlockAction['duplicate', 'to_88', 'add_128']` | yes | 49.84 | 3.513 → 7.530 | +13,074,432 |
| Qwen3.5-0.8B | `DelNeurons['model.model.layers.21.mlp.up_proj', 0.5]` | yes | 5.347 | 4.090 → 4.279 | -5,505,024 |
| Qwen3.5-0.8B | `DelNeurons['model.model.layers.1.mlp.gate_proj', 0.5]` | yes | 7.461 | 4.090 → 4.188 | -5,505,024 |
| Qwen3.5-0.8B | `DelNeurons['model.model.layers.16.mlp.up_proj', 0.5]` | yes | 7.751 | 4.090 → 4.359 | -5,505,024 |
| Qwen3.5-0.8B | `AddResLinearLayer['model.model.layers.1.linear_attn.in_proj_a', 'model.model.layers.3.mlp.gate_proj', 'res_linear_ZERO_0']` | yes | 0 | 4.090 → 4.090 | +60,928 |
| Qwen3.5-0.8B | `AddResLinearLayer['model.model.layers.9.linear_attn.in_proj_b', 'model.model.layers.13.linear_attn.out_proj', 'res_linear_EYE_0']` | yes | 16.96 | 4.090 → 7.038 | +17,408 |
| Qwen3.5-0.8B | `AddResLinearLayer['model.model.layers.2.mlp.up_proj', 'model.model.layers.13.linear_attn.in_proj_a', 'res_linear_EYE_0']` | yes | 0.05828 | 4.090 → 4.090 | +57,360 |
| Qwen3.5-0.8B | `AddSeqDropoutLayer['model.model.layers.6.mlp.down_proj', 'model.model.layers.14.linear_attn.in_proj_qkv', 'seq_dropout_0']` | yes | 0 | 4.090 → 4.090 | +0 |
| Qwen3.5-0.8B | `AddSeqDropoutLayer['model.model.layers.5.mlp.down_proj', 'model.model.layers.10.mlp.up_proj', 'seq_dropout_0']` | yes | 0 | 4.090 → 4.090 | +0 |
| Qwen3.5-0.8B | `AddSeqDropoutLayer['model.model.layers.9.mlp.down_proj', 'model.model.layers.13.linear_attn.in_proj_a', 'seq_dropout_0']` | yes | 0 | 4.090 → 4.090 | +0 |
| Qwen3.5-0.8B | `AddNormalization['model.model.layers.12.mlp.up_proj', 'LayerNorm', 3584]` | yes | 13.88 | 4.090 → 4.837 | +7,168 |
| Qwen3.5-0.8B | `AddNormalization['model.model.layers.6.linear_attn.in_proj_b', 'LayerNorm', 16]` | yes | 1.696 | 4.090 → 4.104 | +32 |
| Qwen3.5-0.8B | `AddNormalization['model.model.layers.11.self_attn.v_proj', 'LayerNorm', 512]` | yes | 1.48 | 4.090 → 4.139 | +1,024 |
| Qwen3.5-0.8B | `DelLayer['model.model.layers.3.self_attn.o_proj']` | yes | 27.18 | 4.090 → 13.317 | -7,340,544 |
| Qwen3.5-0.8B | `DelLayer['model.model.layers.8.linear_attn.out_proj']` | yes | 24.16 | 4.090 → 12.990 | -10,518,528 |
| Qwen3.5-0.8B | `DelLayer['model.model.layers.13.linear_attn.out_proj']` | yes | 24.16 | 4.090 → 12.990 | -10,518,528 |
| Qwen3.5-0.8B | `ResidualBlockAction['duplicate', 'to_332', 'add_1294']` | yes | 28.69 | 4.090 → 13.777 | +11,010,048 |
| Qwen3.5-0.8B | `ResidualBlockAction['duplicate', 'to_288', 'add_1128']` | yes | 25.02 | 4.090 → 13.170 | +11,010,048 |
| Qwen3.5-0.8B | `ResidualBlockAction['remove', 'to_376', 'add_1460']` | yes | 13.24 | 4.090 → 4.627 | -11,010,048 |
| LFM3-1.7B | `DelNeurons['model.model.layers.21.feed_forward.w3', 0.5]` | yes | 6.664 | 3.401 → 3.513 | -23,592,960 |
| LFM3-1.7B | `DelNeurons['model.model.layers.1.feed_forward.w1', 0.5]` | yes | 12.3 | 3.401 → 5.200 | -23,592,960 |
| LFM3-1.7B | `DelNeurons['model.model.layers.16.feed_forward.w3', 0.5]` | yes | 7.73 | 3.401 → 3.498 | -23,592,960 |
| LFM3-1.7B | `AddResLinearLayer['model.model.layers.2.self_attn.g_proj', 'model.model.layers.13.feed_forward.w2', 'res_linear_EYE_0']` | yes | 8.582 | 3.401 → 3.525 | +34,816 |
| LFM3-1.7B | `AddResLinearLayer['model.model.layers.8.self_attn.g_proj', 'model.model.layers.12.self_attn.q_proj', 'res_linear_ZERO_0']` | yes | 0 | 3.401 → 3.401 | +34,816 |
| LFM3-1.7B | `AddResLinearLayer['model.model.layers.3.feed_forward.w2', 'model.model.layers.4.self_attn.g_proj', 'res_linear_ZERO_0']` | yes | 0 | 3.401 → 3.401 | +32,784 |
| LFM3-1.7B | `AddSeqDropoutLayer['model.model.layers.9.conv.out_proj', 'model.model.layers.17.feed_forward.w1', 'seq_dropout_0']` | yes | 0 | 3.401 → 3.401 | +0 |
| LFM3-1.7B | `AddSeqDropoutLayer['model.model.layers.7.feed_forward.w2', 'model.model.layers.12.self_attn.v_proj', 'seq_dropout_0']` | yes | 0 | 3.401 → 3.401 | +0 |
| LFM3-1.7B | `AddSeqDropoutLayer['model.model.layers.14.self_attn.o_proj', 'model.model.layers.20.self_attn.q_proj', 'seq_dropout_0']` | yes | 0 | 3.401 → 3.401 | +0 |
| LFM3-1.7B | `AddNormalization['model.model.layers.11.feed_forward.w2', 'LayerNorm', 2048]` | yes | 0.8732 | 3.401 → 3.409 | +4,096 |
| LFM3-1.7B | `AddNormalization['model.model.layers.23.conv.out_proj', 'LayerNorm', 2048]` | yes | 2.364 | 3.401 → 3.410 | +4,096 |
| LFM3-1.7B | `AddNormalization['model.model.layers.6.self_attn.k_proj', 'LayerNorm', 512]` | yes | 0.3818 | 3.401 → 3.397 | +1,024 |
| LFM3-1.7B | `DelLayer['model.model.layers.11.post_ffn_norm']` | yes | 9.351 | 3.401 → 3.528 | -47,187,968 |
| LFM3-1.7B | `DelLayer['model.model.layers.4.post_ffn_norm']` | yes | 20.31 | 3.401 → 4.289 | -47,187,968 |
| LFM3-1.7B | `DelLayer['model.model.layers.18.self_attn.q_proj']` | yes | 1.899 | 3.401 → 3.429 | -4,194,304 |
| LFM3-1.7B | `ResidualBlockAction['remove', 'to_126', 'add_87']` | yes | 13.58 | 3.401 → 4.729 | -10,520,832 |
| LFM3-1.7B | `ResidualBlockAction['remove', 'to_112', 'add_74']` | yes | 8.591 | 3.401 → 3.666 | -47,187,968 |
| LFM3-1.7B | `ResidualBlockAction['remove', 'to_44', 'add_29']` | yes | 9.206 | 3.401 → 3.373 | -16,779,264 |

| Model | Executed | Ran afterwards | Output unchanged (logit change < 1e-4) | Median logit change |
| --- | ---: | ---: | ---: | ---: |
| gpt2 | 18 | 18 | 8 | 9.59 |
| Qwen2.5-0.5B | 21 | 21 | 7 | 6.52 |
| Qwen3.5-0.8B | 18 | 18 | 4 | 7.61 |
| LFM3-1.7B | 18 | 18 | 5 | 4.51 |


## Findings

**Fixed during this experiment:**

- **GPT-2 widths were all blocked.** `torch.export` computes `x.size()` once and reuses it in later `Conv1D` calls, so those calls seemed to have several inputs or outputs and were not turned back into modules. Their `view(..., 3072)` then fixed every width. Sizes are no longer counted as inputs or outputs of a call. Afterwards GPT-2 has 50 layers and 12 resizable widths. Before, the analysis found 0 resizable widths, and on a tiny GPT-2 only the position embedding and the output layer as layers.
- **Qwen3.5-0.8B failed the capture check.** `torch.export`'s own graph differs from the model by 1.5e-5 on logits of about 18 (reordered floating-point sums), above the fixed float32 tolerance. The check's tolerance now grows with the size of the output.
- **Residual blocks were missed or invented.** The first run found no residual blocks in Qwen2.5 and LFM3, because attention reads rotary tables and masks computed once for every layer, and the discovery required every input of a block to come through its entry. It also found 2,268 regions inside Qwen3.5's unrolled linear-attention loop that hold no parameters. Blocks may now read tables shared by every layer and must contain parameters (`growingnn/actions/residual_block.py`); this run offers 24, 96, 54 and 48 residual-block actions.

**Open:**

- **Candidates grow with the square of the depth.**
  - A sequential pair is any two layers on a path with no layer in between. In a transformer that path is the residual stream, so every layer pairs with the layers of many later blocks: 2,928 AddSeqLinear and 18,744 AddResLinear candidates in Qwen2.5-0.5B.
  - Generating them with the size limit takes 1–73 s per model. The first run took 4–142 s, because every candidate's new layer was built when the candidates were listed; new linear layers are now built only when an action runs.
  - A first attempt without the size limit crashed on Qwen2.5 when layers were still built at listing time. Without the limit the candidates are still only counted here, not built.
- **The size limit is absolute** (1,000,000 weights per new layer). It removes AddNeurons everywhere and sequential linear layers at widths of 1,024 and more.
- **Removal actions are large interventions.** In the samples, DelLayer and DelNeurons raised the next-token loss on the sentence by up to 9 nats (Qwen3.5 `o_proj`: 4.09 → 13.32).
  - DelLayer on the last module of a residual branch (GPT-2's `resid_dropout`, LFM3's `post_ffn_norm`) removes the whole branch, which is why it removes 47M parameters in LFM3.
- **AddNormalization changes the output** (largest logit change up to 13.9). This is the known exception in the function-preserving skill: a new LayerNorm normalizes from the first step.
- **Qwen3.5's graph has 18,210 nodes.** Without `flash-linear-attention` installed, `transformers` runs the linear-attention recurrence in plain PyTorch, and the export unrolls it. That is why its capture takes about 110 s and its role analysis about 30 s.
  - Its linear-attention blocks are not found as residual blocks: that implementation writes the recurrence's results with in-place copies, which the graph's data flow does not show.

## Update: resize actions on main's rules

After this census, a regression check against `main` (Experiment 019) showed that the branch had changed the resize actions beyond what generalization needed. Their candidate rules went back to `main`'s, on top of the width groups: `AddNeurons` and `DelNeurons` offer every hidden layer whose weight is a matrix (any dense layer, whatever its class), and `WidenConv` every convolution, one candidate per layer. The census was rerun with that code.

| Model | `AddNeurons` without the limit, first run → now | `DelNeurons`, first run → now | Other action types |
| --- | --- | --- | --- |
| GPT-2 | 12 → 12 | 12 → 12 | unchanged |
| Qwen2.5-0.5B | 24 → 48 | 24 → 48 | unchanged |
| Qwen3.5-0.8B | 24 → 48 | 24 → 48 | unchanged |
| LFM3-1.7B | 24 → 48 | 24 → 48 | unchanged |

> [!CAPTION] Table: neuron-action candidates per model before and after the rules were restored. With the default size limit `AddNeurons` still has no candidate in any model.

The first run offered one candidate per width. Now each layer that produces the width is a candidate, and a gated MLP has two: the gate and the up projection. Both resize the same width group, so they are two names for the same change. The executed `DelNeurons` samples now name `up_proj` (`w3` in LFM3) where they named `gate_proj` (`w1`) before. They change the logits by exactly the same amounts (5.3–20.1). `WidenConv` still has no candidate: the analysis finds no convolution layer in any of the four models (LFM3's 154 layers are all `Linear`; its short convolutions are not counted as layers). Every other count, structure figure and executed action is the same as in the first run.

## Limitations

- One sentence, one seed and up to three actions per type: the logit and loss changes show whether an action keeps the model working and roughly how much it disturbs it, not how useful it would be after training.
- The loss is measured on the same short sentence before and after; it is not a validation measurement.
- The counts without the size limit come from a run where new layers are placeholders; the candidates are the same, but they were not executed.
- The neuron actions list a gated MLP's width twice (once per producing layer), so their counts overstate the number of distinct changes by a factor of two in Qwen2.5, Qwen3.5 and LFM3.
- Function preservation is checked on output logits only, in evaluation mode.

## Conclusions

- The answer to the main question is yes, with limits. The generalized analysis handles four different language-model architectures from Hugging Face without model-specific code, and every sampled action leaves a working model.
- What the algorithm can usefully do to these models today is narrow:
  - change the MLP widths;
  - insert identity or zero-initialized linear layers and dropout;
  - remove layers or blocks.
- The hidden width and the attention widths are fixed: the first by tied embeddings, the second by the head reshape.
- The action lists are not usable for a search as they are. Tens of thousands of candidates per model, most of them connections between distant layers, would make every simulation step far too expensive.

## Next experiments

1. Restrict candidates for transformers to one per block (next layer only, or one residual connection per block). Repeat this census to measure the reduction.
2. Build a candidate's new layer only when it is executed, and make the size limit relative to the model (for example, a fraction of the largest existing layer).
3. Train after each sampled action on a small text set (a few hundred steps) to see which actions recover or improve the loss, not only whether they keep the output.
4. Allow the hidden width to grow in models with tied embeddings by untying the embeddings first (an action of its own), and allow head widths to grow in multiples of the head size.
