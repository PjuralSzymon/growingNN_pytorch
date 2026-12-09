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

## User API and task (next discussion)

- [ ] **A more general task.** The task (`growingnn/training/task.py`) really defines training: what the model reads, the loss, the metric, how examples are grouped for the simulation set. Today a user picks `ClassificationTask` or `NextTokenTask`. Idea: keep these as defaults, but let a user pass their own functions (a loss, a metric, a lambda) or a whole task definition. Discuss after the `gnn.*` API (`growingnn/api.py`) settles.

## Action initialization

- [ ] Check every action's initialization with a before/after test in evaluation and training mode: sequential conv/linear with BatchNorm after the identity layer, residual layers, dropout, delete layer, delete neurons. Confirm the output is kept (where it should be) and that the new weights get a non-zero gradient.

## Convolutions (WidenConv: channels, groups, kernel)

- [ ] LFM-style short convolutions get neither new kind yet: the weight goes through `squeeze(1).unsqueeze(1)` before `F.conv1d` (groups cannot change), and the convolution is causal (a kernel that grows on both sides would see ahead). Next: grow a causal kernel on the past side only, which needs the following cut (`[:, :, :L]`) adjusted too.
- [ ] `TracedModel.param_count` counts only parameters of called modules; weights used through function calls (LFM's convolution) are missed, so the score's parameter term is too low for such models.
- [ ] Widening the layer before a depthwise convolution updates its weight and `groups` but leaves `in_channels` and `out_channels` at the old value.
- [ ] Conv inserts (`AddSeqConvLayer`, `AddResConvLayer`) still build `Conv2d` on 4-D activations only.

## Graph analysis (generalization)

Operation roles (`utils/fx/op_roles.py`), width groups (`utils/fx/width_groups.py`) and the generic resize (`actions/utils/layer_output_resize.py`) are in place; see [[generalization-analysis]] for the design.

- [x] **Sequential pairs walk through reshapes.** `DelLayer` now offers a layer that changes the width only when its output width group is neither blocked nor pinned, so `k_proj`/`v_proj` are no longer offered (the strict xfail test passes).
- [x] **Feature axis for linear layers and dropout.** AddSeqLinear and AddResLinear use the axis the layers read and create (`TracedModel.read_axis`/`made_axis`), so they work on `(batch, length, features)`. Dropout fits every rank.
- [ ] **Feature axis for convolutions.** AddSeqConv, AddResConv and the conv→linear bridge still build `nn.Conv2d` and check for rank-4 shapes (`conv_channels`, `find_equal_conv_output_shapes`, `create_zero_conv_before_linear`), so Conv1d/Conv3d networks get no convolution insertions. Proposed fix: insert a copy of the group's own layer, initialized to identity along its read/made axes.
- [ ] **Remaining hand-kept lists**: `_SUM_TARGETS` (`sum_nodes.py`), the norm choice per class (`NormalizationFactory.normalization_kind_and_width_for_layer_output`), the activation/scale-keeping/norm/weight lists (now at the top of `node_analysis.py`), `_TORCH_FUNCTIONS` (`model_export.py`). Removed: `EDITABLE_MODULES`, `DROPOUT_TYPES`, `PASSTHROUGH_*`, `PROPAGATION_RESIZABLE_MODULES`, `RESHAPING_OPERATIONS`.
- [x] Width propagation through `aten.mul` (SwiGLU gate × up): the MLP width of the Qwen-like model is one resizable group.
- [ ] Quasi-identity initialization for custom norms (RMSNorm), so the residual block duplicate works on Qwen-like blocks. It is not offered there for now.
- [x] The output layer is no longer found by name: a width that reaches the model output is pinned.
- [x] `ModuleClassifier.is_hidden_module` compared the string `"placeholder"` with nodes; fixed.
- [ ] Growing a width that a norm averages over (LayerNorm, RMSNorm, e.g. the Qwen residual stream) changes the output: the norm's statistics include the new features. Every other grow tested keeps the output exactly.
- [x] The resize actions keep `main`'s candidate rules on top of width groups: `AddNeurons`/`DelNeurons` on hidden layers whose weight is a matrix (any linear layer, GPT-2's `Conv1D`, home-made dense layers), `WidenConv` on every convolution (weight with three or more axes), one candidate per layer. Growing and shrinking rescale every axis with the quasi-identity (`reproject_axis`), as `AddNeurons` did on `main`; per-feature values are averaged. `WidenConv` uses it too and no longer takes a seed.
- [ ] Layers written as functions on parameters (`get_attr` + `matmul`, not a module call) are resized by the neuron actions but not offered to insertion or delete actions, which work on `call_module` nodes.
- [ ] `TracedModel.create` draws its probe input (`LayerShapeAnalyser.make_probe`, `torch.randn`) from the global random generator, which `fx.symbolic_trace` on `main` did not. A run with the same seed therefore shuffles and augments data differently from `main` from the first epoch (found in Experiment 019, 2026-12-07). Proposed fix: draw the probe from its own seeded `torch.Generator`. Left as is so the running Experiment 019 queue stays one code version.
- [ ] Candidate order depends on the capture: `torch.export` lists layers in another order than `fx.symbolic_trace`, so a seeded random draw (random growth) picks a different action of the same type than on `main` (Experiment 019, seed 1, `WidenConv` after generation 3). Consider a capture-independent order, for example sorted by layer name.
- [ ] `AddNeurons`/`DelNeurons` list a gated MLP's width once per producing layer (gate and up projection), so Qwen-like models get two candidates for the same change (Experiment 016 rerun, 2026-12-07).
- [ ] Role analysis runs real operations on the probe input. It is cached per operation signature (a 24-layer decoder costs about one layer), but every action execution analyses the graph again. Running the probes on `meta` tensors would make each run cheaper.

## Action structure (code placement)

Actions should only decide what to change (params, `generate_all_actions`, a few calls in `_execute`); graph analysis belongs in `utils/fx`, graph edits in `ModelStructureEditor`, weights and new modules in `actions/utils`. `residual_block.py` already follows this. Found in the PR #94 review, left for later:

- [x] **`WidthGroup.size_can_change`** with `TracedModel.layer_output_size_can_change`; `delete_layer._readers_accept_the_input_width` uses it.
- [x] **Bypass checks in one place**: `LayerBypassFinder` (`utils/fx/layer_bypass.py`) with `can_delete_layer_by_connecting_layers_before_to_layers_after` (yes/no); `DelLayer.generate_all_actions` and `ModelStructureEditor.delete_layer` use it. The test-only `explain_delete_layer_blockers` and the text reasons are removed.
- [x] **`add_normalization.py`**: `NodeTypeChecker.is_normalization` (with `NORM_TYPES`), `sum_nodes.layer_output_tail`, `ModelStructureEditor.insert_module_after`, and `NormalizationFactory` in `actions/utils`.
- [x] **`add_seq_conv_layer.py`**: the before-flatten sizing is `LayerBridgeFinder.is_seq_conv_before_flatten` and `find_seq_conv_before_flatten_shape`.
- [x] **`add_res_conv_layer.py`** uses `find_res_conv_before_linear_sizes`.
- [x] Test-only code removed from the action files: `ConvFactory.create_conv`, `Layer_Type.RANDOM` with `create_random_linear` (and the unused `ADDING_RES_LAYERS_WEIGHT_INITIALIZATION_RANGE`).
- [x] `LayerBridgeFinder.find_seq_conv_before_linear_sizes` (test-only) removed; the residual conv-before-linear sizing is one function, `find_res_conv_before_linear_sizes`.
- [x] `utils/fx` clean-up: one evaluation-mode run (`dry_run.evaluation_mode`), one graph walk and path search in `GraphConnectivity`, cached shapes and pairs in `delete_layer` and the residual finder, one `insert_module_after`, `NodeEditor` and unused queries removed, `LayerBridgeFinder` in `layer_bridges.py`, actions use `TracedModel.hidden_layers()` (hidden modules that are layers).
- [ ] `Node analysis.md` still documents `is_passthrough` and `NodeWidthAnalyser`, and `Layer resize.md` the removed `layer_resize.py`; rewrite both from the current code.

## Regression scripts

- [ ] `tests/regression/actions/big_models_all_action_test.py` still captures models with `fx.symbolic_trace` and keeps a hand-written ViT forward for it. Switch it to `TracedModel.create` (torch.export) and drop the wrapper. Its Hugging Face models are skipped when `transformers` cannot be imported, as in the current environment, where the installed `huggingface-hub` 2.4 does not match `transformers`.
- [ ] Most regression scripts still build graphs with `fx.symbolic_trace`; the export path is covered by unit tests only.
- [ ] `trainer_generations.py` takes about 11 minutes, almost all of it in the MCTS simulation: `montecarlo_alg` runs at least one rollout per candidate action (about 120 on ResNet18) whatever `simulation_time` says.

## Scale (large language models)

Found by Experiment 016 (`experiments/llm_exp016_action_census.py`) on GPT-2, Qwen2.5-0.5B, Qwen3.5-0.8B and LFM3-1.7B:

- [ ] **Candidates grow with the square of the depth.** A sequential pair walks along the residual stream past every later layer, so a 24-layer model gets thousands of AddSeqLinear/AddSeqDropout candidates and tens of thousands of AddResLinear candidates. Decide which pairs are meaningful (next layer only, or one per block).
- [ ] **Action generation builds every candidate's new layer at once.** With the size limit removed this does not fit in memory (Qwen2.5-0.5B crashed). Build the layer when the action is executed.
- [ ] DelLayer on the last module of a residual branch (GPT-2's `resid_dropout`) removes the whole branch from the sum. This is intended for branch layers but the action is named after the module, which reads like "delete a dropout".
- [x] `torch.export` reuses one `x.size()` across module calls (GPT-2's `Conv1D`), which stopped those calls from being turned back into modules, so every GPT-2 width was blocked. Sizes are no longer counted as inputs or outputs of a call.

- [x] `DelLayer` candidate generation grows faster than linearly: `get_input_layers`/`get_output_layers` rebuild all sequential pairs per layer. (They now read the cached pairs.) (The neuron actions no longer try resizes on a copy; they read the width groups.)
- [ ] Every simulation candidate deep-copies the whole model. Copy only the modules an action changes.
- [ ] Group candidates over repeated blocks: N identical decoder layers should give one action applied to all of them.
- [ ] Size limits are absolute (`MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE = 1_000_000` blocks every LLM-sized linear layer).
