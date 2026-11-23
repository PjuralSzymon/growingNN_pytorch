# TODO: torch.export follow-ups and generalization

Work left after moving graph capture to `torch.export` (see `growingNN/Utils/torchFx/Model export.md`). Items found by the analysis on branch `work/generalization` and by the tests in `tests/unit/core/traced_model_llm_test.py`.

## Documentation (priority)

- [ ] **User-facing guide to model capture.** The limits of `torch.export` (value-dependent `if`, recorded branches, evaluation-mode export, fixed size-one dimensions) decide whether someone's model works at all. Write a short, user-friendly page: how to pass a model, which models work, what an export error means and how to fix it, with examples. Link it from the website and from `General.md`.
- [ ] Review the Obsidian pages that still describe `fx.symbolic_trace` (`Torch.fx.md`, `Training loop.md`, `Actions.md`, `Registry.md`, `Residual Conv Action.md`, regression script pages) and update them.

## Framework

- [ ] **Fallback for parts that cannot be exported.** Keep a submodule whose export fails (value-dependent branch) as one closed node instead of failing the whole import, and report which parts were closed off.
- [ ] **Training loop for token inputs.** `gradient_descent` calls `model(inputs.float())` and measures accuracy with `outputs.max(dim=1)`. Language models need integer inputs, a loss over `(batch, length, vocab)` and a different metric. `train_generations` also passes no input dtype to `TracedModel.create`.
- [ ] **Simulation set for non-class data.** The simulation sampler balances examples per class label; next-token data has no class.
- [ ] Models with several inputs (`input_ids`, `attention_mask`) or keyword inputs: `TracedModel` holds one input shape and dtype.
- [ ] The helpers that still call `fx.symbolic_trace` when given a plain `nn.Module` (`GraphStructureQuery`, `layer_resize`, `add_neurons`, `delete_neurons`, `delete_layer`) have no example input; route them through `TracedModel` or remove the fallback.
- [ ] Text generation from a grown model needs a KV cache. Training does not. Decide how grown models are exported for generation (copy weights back into a Hugging Face class when the change fits its config; otherwise export with a static cache).

## Graph analysis (generalization)

- [ ] **Sequential pairs walk through reshapes.** `module_sequential_pairs` skips every non-editable node, including `view`/`reshape`, so `DelLayer` offers `k_proj`/`v_proj` although the head reshape after them needs their width (strict xfail test in `traced_model_llm_test.py`).
- [ ] **Feature axis.** Shape checks assume features on dimension 1 (`linear_feature_dim` requires 2-D, `conv_channels` 4-D, the regularization factory 2-D or 4-D). Transformers keep features on the last axis of 3-D tensors, so AddResLinear, AddSeqLinear and dropout find no candidates there.
- [ ] **One registry of operation roles** instead of the lists in `config.py` (`EDITABLE_MODULES`, `PASSTHROUGH_*`, `PROPAGATION_RESIZABLE_MODULES`, `DROPOUT_TYPES`), `RESHAPING_OPERATIONS`, `_SUM_TARGETS` and the per-action lists in `residual_block.py` and `add_normalization.py`.
- [ ] Width propagation through `aten.mul` (SwiGLU gate × up) and other operations that stay low-level after the export.
- [ ] Quasi-identity initialization for custom norms (RMSNorm), so the residual block duplicate works on Qwen-like blocks. It is not offered there for now.
- [ ] The output layer is found by name (`output`, `head`, `fc`, `classifier`) in `layer_resize._find_head_linear_name`.
- [ ] `ModuleClassifier.is_hidden_module` compares the string `"placeholder"` with nodes, which is always false.

## Regression scripts

- [ ] `tests/regression/actions/big_models_all_action_test.py` still captures models with `fx.symbolic_trace` and keeps a hand-written ViT forward for it. Switch it to `TracedModel.create` (torch.export) and drop the wrapper. Its Hugging Face models are skipped when `transformers` cannot be imported, as in the current environment, where the installed `huggingface-hub` 2.4 does not match `transformers`.
- [ ] Most regression scripts still build graphs with `fx.symbolic_trace`; the export path is covered by unit tests only.
- [ ] `trainer_generations.py` takes about 11 minutes, almost all of it in the MCTS simulation: `montecarlo_alg` runs at least one rollout per candidate action (about 120 on ResNet18) whatever `simulation_time` says.

## Scale (large language models)

- [ ] `DelLayer`, `AddNeurons` and `DelNeurons` candidate generation grows faster than linearly: about 6 s each on a 24-layer model. `get_input_layers`/`get_output_layers` rebuild all sequential pairs per layer, and the neuron actions test every unknown case on a copy of the whole model.
- [ ] Every simulation candidate deep-copies the whole model. Copy only the modules an action changes.
- [ ] Group candidates over repeated blocks: N identical decoder layers should give one action applied to all of them.
- [ ] Size limits are absolute (`MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE = 1_000_000` blocks every LLM-sized linear layer).
