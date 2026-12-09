[[Torch.fx]] · [[TracedModel]]

File: `growingnn/utils/fx/model_export.py`. Function: `export_graph_module(model, example)`.

Every model enters growingnn through `torch.export`. `TracedModel.create` calls it for any `nn.Module`; a ready `fx.GraphModule` is used as it is.

---

## Why torch.export and not fx.symbolic_trace

- `fx.symbolic_trace` passes placeholder values through `forward` and fails on any `if` that looks at a tensor shape. It fails on every Hugging Face language model we tried (Qwen2, Qwen3, Llama).
- Hugging Face's own FX tracer (`transformers.utils.fx`) was removed in transformers v5.0 (PR 41683, October 2025).
- `torch.export` runs the Python code and records it. It is part of PyTorch and Hugging Face supports it for its models. Its result is still an `fx.GraphModule`, so the graph analysis and editing code stays the same.

---

## What the import does

1. **Export** in evaluation mode, with every input dimension allowed to change size (`Dim.AUTO`). The example needs a batch of at least two; `TracedModel.create` builds one.
2. **Restore leaf modules.** The export writes a layer as low-level operations (`aten.linear(x, weight, bias)`). Each call of a leaf module (a module without children: `nn.Linear`, `nn.Conv2d`, norms, dropout, a custom RMSNorm) becomes one `call_module` node again, holding the model's own module. A leaf module with more than one tensor input or output (a rotary embedding, for example) stays as operations.
   Before that, a cast to the dtype a tensor already has (`x.to(torch.float32)` on a float32 tensor) is skipped, because `Tensor.to` returns the tensor itself: Hugging Face's RMSNorm starts with such a cast, the residual sum after the norm reads it, and the norm would otherwise seem to have two outputs and stay as operations.
3. **Read parameters directly.** A parameter read through reshapes that give back its own shape (`w.squeeze(1).unsqueeze(1)`) is read directly. LFM and Qwen3.5 hand `conv.weight.squeeze(1)` to a helper that calls `F.conv1d(x, weight.unsqueeze(1))`; after this pass the convolution reads its own parameter, so convolution actions can find and change it.
4. **Restore torch functions.** `aten.add.Tensor` becomes `operator.add`, `aten.relu.default` becomes `torch.relu`, and so on for the operations listed in `_TORCH_FUNCTIONS`. In-place `add_` and `relu_` (torchvision's ResNet writes `out += identity`) become `operator.add` and `torch.relu` when nothing else reads the tensor they overwrite. Other operations stay as `aten` calls, and the graph analysis treats them as unknown.
5. **Clean up.** The export's input-size guard, unused parameter reads and symbolic shape metadata are removed; `LayerShapeAnalyser` computes shapes afresh.
6. **Check.** The graph's output must equal the model's output on the example, otherwise the import fails.

Parameters stay shared with the original model, as with `fx.symbolic_trace`.

---

## ⚠️ What users must know (the costs of torch.export)

These limits come from capturing a model as one fixed graph. No graph tool avoids them.

| Limit | Example | What happens |
|---|---|---|
| An `if` on tensor **values** cannot be exported | `if x.sum() > 0:`; mixture-of-experts routing; early exit | The import fails with `GuardOnDataDependentSymNode`. Only models whose path depends on the data are affected; CNNs and ordinary transformers (GPT-2, Qwen, LFM) export |
| An `if` inside `forward` on a setting keeps the branch taken during export | `if self.config.use_qk_norm:`, `if mask is None:` | The graph follows the model's settings at import time (not defaults) and always takes that branch. Changing the setting later needs a new import. An `if` in `__init__` runs before export and is not affected |
| The export runs in evaluation mode | `F.dropout(x, training=self.training)` written as a function | Recorded as switched off, then turned into a dropout module (`functional_dropout_N`), so it follows `train()`/`eval()` like `nn.Dropout`. Other code that reads `self.training` keeps its evaluation branch |
| Input dimensions of size one in the example stay fixed | an MNIST input with 1 channel | That dimension cannot change later; other dimensions can unless the model fixes them |
| Some operations stay low-level | `aten.view`, `aten.mul`, `aten.mean` | The graph analysis does not know them: width changes through them are refused or tested on a copy |

The rest of the graph code is unchanged: layers are `call_module` nodes, sums are `operator.add` or `nary_add`.

---

## Tests

- `tests/unit/utils/fx/model_export_test.py`: layers restored, same output, train/eval, shared parameters, other input sizes, value branches fail.
- `tests/unit/core/traced_model_llm_test.py`: graph analysis and actions on `tests/qwen_like_model.py`, a small Qwen-like model with the same kinds of `if` statements as the real one (no download), including a 24-layer model.

