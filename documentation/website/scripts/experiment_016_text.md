---
title: "Experiment 16: growingnn on small Hugging Face language models"
---

{{PARTIAL}}> [!NOTE] **Updated 2026-12-07.** The census was rerun after the resize actions went back to `main`'s candidate rules (commit db2a850). Only the neuron-action counts of the gated MLPs changed; see *Update: resize actions on main's rules*.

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
- **Capture**: a wrapper takes token ids and returns logits with the key-value cache off; `TracedModel.create(wrapper, (1, {{SEQUENCE_LENGTH}}), torch.long)` captures it with `torch.export`.
- **Candidates**: every action type of `growingnn/actions/registry.py`, generated twice: with the default limit on new layers and without it. The run without the limit replaces the layer factories with an empty placeholder and only counts, so no candidate's new layer is built.
- **Execution**: a seeded sample of up to three default-limit candidates per action type, each executed on a copy of the captured model and compared with the unchanged model on one fixed sentence: "{{TEXT}}".
- **Machine**: CPU only, {{THREADS}} threads, alongside other experiments.
- Script: `{{SCRIPT}}`. Run files: `{{RUN}}` (`summary.json`, one `result.json` per model, `run.log`); the first run, before the resize rules were restored, is in `{{FIRST_RUN}}`.

{{TABLES}}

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
