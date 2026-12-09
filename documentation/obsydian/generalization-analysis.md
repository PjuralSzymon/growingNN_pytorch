# Generalization analysis: where growingnn depends on layer types, names and image shapes

Branch `work/generalization`. Sections 1 to 6 are the analysis and proposal as written before any change; the line references point to that version. Related list of follow-ups: [[generalization-todo]].

## 0. Status (2026-11-23)

Implemented:

- **Operation roles** (`growingnn/utils/fx/op_roles.py`), as proposed in 4.2, probing real values of the example input. It differs from the proposal in these ways:
  - A carried axis must also put its new entries at the end, which separates a concatenation from an activation.
  - New per-feature entries get the value that makes the operation an identity on the new features (BatchNorm: weight 1, bias 0, mean 0, variance 1).
  - Module attributes that hold a width (`LayerNorm.normalized_shape`) grow with it when the module needs them to run.
  - Results are cached per operation signature.
- **Width groups** (`growingnn/utils/fx/width_groups.py`), as in 4.3: pinned at the model boundary, blocked by an operation that refuses another size, resizable when a parameter produces the width.
- **Generic resize** (`growingnn/actions/utils/layer_output_resize.py`), as in 4.4: random producer entries, zero absorber entries, neutral per-feature entries. Size attributes such as `out_features` are kept in step by building the module's class again on `meta` with one constructor argument changed. `AddNeurons`, `DelNeurons` and `WidenConv` use it. `layer_resize.py`, `NodeWidthAnalyser` and the rescale factories are gone.
- **Layers by role**: a module is a layer when its parameters create a width. This replaces `EDITABLE_MODULES`. DelLayer checks the width group of the layer it removes.
- **Linear insertions and dropout**: read the feature axis from the roles, so they work on any rank.

Measured on the four versions of the same network (all actions enabled):

| Model | Before | Now |
|---|---|---|
| MLP with `nn.Linear` | 33 | 44 |
| Same MLP with a home-made dense layer | 0 | 41 |
| Time series, three `nn.Conv1d` | 4 | 32 |
| `nn.Linear` on `(batch, length, features)` | 15 | 44 |

Every neuron action on the home-made MLP, the Conv1d network, the residual MLP and ResNet-18 keeps the output exactly (difference at most 3e-8). The exception is the Qwen-like residual stream, where RMSNorm averages over the new features.

Not done: convolution insertion for Conv1d/Conv3d (insert a copy of the group's layer), the remaining lists (`_SUM_TARGETS`, normalization and residual-block lists, `_TORCH_FUNCTIONS`), and the task object (4.5). See [[generalization-todo]].

## 1. Summary

The algorithm is general, but the code that decides *where an action can go* and *how to resize a layer* recognizes layers by their Python class (`nn.Linear`, `nn.Conv2d`, `nn.BatchNorm2d`, ...), assumes the image layout (features on axis 1, tensors of rank 2 or 4), and assumes a classification task. **144 lines in 17 files** of `growingnn/` check a concrete class, a module attribute (`out_features`, `in_channels`, `kernel_size`, `num_features`), a tensor rank or a layer name.

Measured effect: the same small network written four ways gets very different numbers of candidate actions. All actions in `actions/registry.py` are enabled, with default `RunningConfig`.

| Model (same sizes) | Actions offered | What is missing |
|---|---|---|
| MLP with `nn.Linear` | 33 | — |
| Same MLP with a home-made dense layer (`x @ self.w.T + self.b`) | **0** | everything: no layer is recognized |
| Time series, three `nn.Conv1d` | 4 | no neuron/channel, insertion, residual or dropout actions (only `Conv2d` is editable for them) |
| `nn.Linear` on `(batch, length, features)` | 15 | no sequential/residual layer insertion, no dropout (rank-2 checks) |

Script: `scratchpad/custom_layer_probe.py` (see [Section 6](#6-prototype-evidence)).

The root cause is the same everywhere: **a layer's role is read from its class and attribute names instead of from what it does to tensors.** Section 3 lists every place; Section 4 proposes one replacement for all of them.

## 2. Five kinds of hidden assumption

1. **A layer is an `nn.Module` of a known class.** Editable means `isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d))` (`config.EDITABLE_MODULES`). A functional layer (`F.linear(x, self.w)`, `x @ W`), a custom class, a `Conv1d` in width propagation, or a parameter used directly in `forward` is invisible.
2. **Image layout.** Features on axis 1; linear activations are rank 2; convolutional activations are rank 4; pooling is 2-D; "flatten after global pool" is how features reach the classifier.
3. **Names.** The output layer is looked up by name (`output`, `head`, `fc`, `classifier`); method names like `"view"`, `"flatten"` stand for operations.
4. **Hand-kept operation lists.** Activations, pass-through operations, reshaping operations, normalizations, dropouts and sums are each listed by hand, in several different places, and the lists disagree.
5. **The task is classification.** Training casts inputs with `.float()`, measures accuracy with `outputs.max(dim=1)`, and the simulation set is balanced per class label.

## 3. Inventory

### 3.1 Hand-kept type and operation lists

| Where | What | Problem |
|---|---|---|
| `core/config.py:30` `EDITABLE_MODULES` | Linear, Conv1d/2d/3d | defines "a layer"; custom layers are invisible |
| `core/config.py:31` `DROPOUT_TYPES` | Dropout, Dropout2d | misses Dropout1d/3d, AlphaDropout, `F.dropout` |
| `core/config.py:32-39` `PASSTHROUGH_MODULES` | 19 classes | 1-D/2-D pools only; no 3-D; no custom activation |
| `core/config.py:40` `PASSTHROUGH_MODULES_TO_UPDATE` | BatchNorm1/2/3d | no GroupNorm, InstanceNorm, RMSNorm |
| `core/config.py:41-46` `PASSTHROUGH_FUNCTIONS` | functions **and strings** `"squeeze"`, `"flatten"` | strings are `call_method` names from `symbolic_trace`; export never produces them |
| `core/config.py:48` `PROPAGATION_RESIZABLE_MODULES` | Linear, Conv2d | Conv1d/3d widths cannot propagate |
| `utils/fx/node_analysis.py:23` `RESHAPING_OPERATIONS` | torch functions, one aten op, strings | the "blocks" list; anything not listed is `UNKNOWN` |
| `utils/fx/sum_nodes.py:21` `_SUM_TARGETS` | `operator.add`, `nary_add` | `torch.add`, `aten.add`, `sub`, gating `mul` are not merges |
| `actions/utils/normalization_factory.py` `NormalizationFactory.normalization_kind_and_width_for_layer_output` | norm per layer class | the norm choice; `add_normalization.py` now uses `NORM_TYPES` |
| `utils/fx/node_analysis.py` (top) | `_ACTIVATION_FUNCTIONS/_METHODS/_MODULES`, `_SCALE_KEEPING_*`, `NORM_TYPES`, `WEIGHTED_LAYER_TYPES` | a sixth to tenth list |
| `utils/fx/model_export.py` `_TORCH_FUNCTIONS` | aten op to torch function | exists only so the lists above match; disappears if the lists go |

### 3.2 Class dispatch (`isinstance` on concrete classes)

| Where | Assumption |
|---|---|
| `node_analysis.py:171-208` `node_output_width` | width = `out_features` / `out_channels` / `num_features` / `normalized_shape`; for `nn.Sequential`, last Conv2d/Linear inside |
| `node_analysis.py:111-165` `is_flatten_node`, `is_pool_node`, `two_d_pool_kind` | flatten and 2-D pools by class or function identity |
| `node_analysis.py:222-256` `_sequential_branch_resizable`, `_width_step` | width propagation rules per class |
| `actions/utils/layer_resize.py` (whole file, ~40 checks) | resize chains `(nn.Linear, ...)`, `(nn.Conv2d, ...)`, BN, LayerNorm, Sequential; `_find_conv_submodule`; `_width_is_absorbed` accepts only Linear and ungrouped Conv2d |
| `actions/utils/layer_Factory.py` | builds only `nn.Linear` and `nn.Conv2d`; weight surgery assumes `(out, in)` and `(out, in, kh, kw)` layouts |
| `actions/add_neurons.py:19,50`, `delete_neurons.py:19,50` | only `nn.Linear` can gain or lose neurons |
| `actions/widen_conv.py:30`, `layer_resize.py:533,583` | only ungrouped `nn.Conv2d` can widen |
| `actions/add_seq_conv_layer.py:72,93` | conv insertion only on a Conv2d→…→Linear path |
| `actions/add_res_conv_layer.py:36-58` | reads `out_channels`, `kernel_size`, `padding` from the neighbour |
| `actions/add_normalization.py:26-36` | norm kind chosen per class and rank |
| `actions/residual_block.py:177-206` | quasi-identity init for Linear/ConvNd/norms only (RMSNorm blocked, see TODO) |
| `utils/fx/graph_editor.py:29` | the extra norm after an inserted conv is always `BatchNorm2d` |
| `utils/fx/graph_analysis.py:228` | dropout on a path recognized by `DROPOUT_TYPES` |

### 3.3 Names and strings

| Where | Assumption |
|---|---|
| `layer_resize.py:188-215` `_HEAD_NAME_CANDIDATES` | the classifier is called `output`, `head`, `fc` or `classifier`; otherwise the first `nn.Linear` walking back from the output |
| `config.py:45`, `node_analysis.py:25`, `residual_block.py:49` | operations named by method strings (`"view"`, `"relu"`, ...) |
| `graph_analysis.py:25` | `"placeholder" in node.all_input_nodes` compares a string with nodes: always false (bug) |
| `graph_analysis.py:664` | pool kind is a string prefix `"adaptive"` |

### 3.4 Tensor layout (rank and axis)

| Where | Assumption |
|---|---|
| `graph_analysis.py:484-501` `linear_feature_dim`, `conv_channels` | linear activations rank 2, conv rank 4, features on axis 1 |
| `graph_analysis.py:532-542` `find_equal_conv_output_shapes` | rank 4 |
| `graph_analysis.py:609-684` | 2-D convolution and pooling arithmetic (height, width) |
| `add_seq_conv_layer.py:100,123` | the tensor before flatten is `(B, C, H, W)` |
| `regularization_factory.py:12-15` | dropout only for rank 2 or 4 |
| `layer_Factory.py:193-209` `create_zero_conv_before_linear` | conv→linear bridge is `AdaptivePool2d + Flatten` |
| `node_analysis.py:193-200`, `_width_step` | flatten keeps width only after a global pool or a Linear |

### 3.5 Graph-shape assumptions

| Where | Assumption |
|---|---|
| `graph_analysis.py:95-116` `module_sequential_pairs` | walks through *every* non-editable node, including `view`, reductions and attention, so it pairs layers whose widths are tied by a reshape (`k_proj`/`v_proj` strict-xfail test) |
| `graph_analysis.py:18-33` `is_hidden_module` | "hidden" means "not adjacent to input or output", used instead of "its width is free to change" |
| `graph_analysis.py:263-273, 320-327` | one input placeholder, output wired to a `call_module` |
| `layer_resize.py:401-436` `fix_graph_widths` | up to 32 sweeps over the graph, fixing mismatches by class; the "pinned head" is the named Linear |
| `actions/residual_block.py:73` | a residual region ends in a *binary* add |

### 3.6 Task assumptions

| Where | Assumption |
|---|---|
| `training/gradient_descent.py:66,124` | `model(inputs.float())`: token ids become floats |
| `training/gradient_descent.py:69,135` | accuracy = `outputs.max(dim=1) == targets` (one label per sample; class on axis 1) |
| `training/trainer.py:33` | `TracedModel.create(model, inputs[0:1].shape)`, no dtype, one input |
| `simulation/simulation_sets/base.py:14-120` | simulation set balanced per class label (`dataset.targets`) |
| `simulation/simulation_sets/el2n.py:83` | scores examples with a linear classifier over flattened inputs |
| `simulation/score_functions/score_by_learning.py` | the score is accuracy or a loss transform |

### 3.7 Already general (keep)

- Topology: `path_dst_to_src`, `nodes_reachable_from_output`, residual region discovery (`ResidualRegionFinder._region_for_add` in `utils/fx/residual_regions.py`), `prune_unreachable_nodes`.
- Shape probing: `ShapeProp`, `TracedModel.probe()`, `raise_if_network_output_shapes_changed` (runs the network after a resize).
- Weight rescaling: `get_reshsper` rescales **any** axis; only its callers are class-specific.
- Graph capture: `torch.export` reduces every model, whatever its classes are called, to a closed vocabulary of ATen operations.

## 4. Proposal: infer roles from behaviour, track widths as coupled axes

### 4.1 Principles

1. **Never trust a user's names or classes.** The only vocabulary the analysis may rely on is PyTorch's own: ATen operations and their published metadata. It is closed, versioned and the same for every model. A home-made dense layer is `aten.matmul` on a parameter after the export, and a custom RMSNorm is `pow`/`mean`/`rsqrt`/`mul` (checked, Section 6).
2. **Decide a role from what an operation does to shapes.** Run the operation on *meta* tensors (shapes only, no compute) with one axis made larger, and watch the result.
3. **Track widths, not layers.** The unit of editing is a *width group*: every tensor axis and parameter axis that must have the same size. Growing or shrinking a layer means changing one group.
4. **Edit parameters, not modules.** Resize parameter tensors along the axes the group names. Building a new `nn.Linear` or `nn.Conv2d` is then unnecessary, and so is knowing the class.

### 4.2 Component 1: operation roles (`OpRoles`)

For each operation node in the exported graph and each non-batch axis of its activation input:

| Role | Behavioural test (meta tensors, axis enlarged by k) | Examples found by the prototype |
|---|---|---|
| **carries** | runs, and the same axis grows by k in the output | relu, silu, add of a bias, mean over another axis, transpose, conv's time axis |
| **absorbs** | fails alone, but runs with the output shape unchanged when a matching parameter axis grows too | `linear`/`matmul`/`conv*` input features (the weight's "in" axis) |
| **produces** | growing a parameter axis alone grows an output axis | `linear`/`matmul`/`conv*` output features, `embedding` dimension |
| **carries with resize** | runs and the axis grows when a matching parameter axis grows with it | bias add, norm weights, RMSNorm `x * w` |
| **blocks** | fails whatever grows with it | `view`/`reshape` to a fixed head shape, `layer_norm` with a constant `normalized_shape` (until constants are part of the group, see 4.6) |

PyTorch metadata answers two cases without any probing, and so is a cheap first step:
- `torch.Tag.pointwise` on the op marks element-wise operations (all activations, add, mul, rsqrt, pow...). They carry every axis.
- The op schema's return alias info marks views (`view`, `transpose`, `permute`, `unsqueeze`, `flatten`, `chunk`). Views carry or block depending on whether the new size still fits; the probe decides.
- `torch.Tag.nondeterministic_seeded` marks stochastic operations (dropout).

The probe results depend only on `(operation, input shapes, parameter shapes, constant arguments)`. They are cached under that key, so a 24-layer decoder is probed once per distinct operation, not 24 times.

Higher-level roles the actions need are also behaviour tests, not lists:

| Role | Test |
|---|---|
| layer (editable) | has a **produces** axis and an **absorbs** axis on parameters |
| normalization | output unchanged when the input is scaled and shifted along the axis |
| activation | pointwise, one activation input, not affine (`f(2x) ≠ 2f(x)` for some x) |
| merge (residual sum, gate) | pointwise with two or more activation inputs in the same width group |
| dropout | `nondeterministic_seeded`, identity in eval mode |
| spatial/sequence reduction (pool, mean) | removes or shrinks an axis that is *not* a feature axis |

### 4.3 Component 2: width groups (`WidthGroups`)

Union-find over `(tensor, axis)` and `(parameter, axis)` pairs, built from the roles: **carries** joins input and output axis; **absorbs** and **carries with resize** join the activation axis with the parameter axis; **produces** starts a group at the parameter axis. A merge joins the axes of all its inputs.

What each group knows:
- **producers** (the parameter axes that create it), **absorbers** (the parameter axes that read it), and **per-feature parameters** (biases, norm weights, running statistics);
- **blocked**, if any member blocks;
- **pinned**, if it reaches the model input or output. This replaces the head search by name: the classifier's output width, the vocabulary size and the input channels are pinned because the group touches the graph boundary, whatever the layer is called.

What it replaces:

| Today | With width groups |
|---|---|
| `node_output_width`, `_width_step`, `propagation_verdict`, `_queue_resized_partner` | a lookup of the node's group |
| `fix_graph_widths` (up to 32 sweeps) | resize every member of one group once |
| `_find_head_linear_name`, `_snapshot_pinned_head_out`, `_pin_head_output` | `group.pinned` |
| `module_sequential_pairs` walking through reshapes | pairs `(producer, absorber)` inside one unblocked group |
| `is_hidden_module` | "its output group is not pinned" |
| `RESHAPING_OPERATIONS`, `PASSTHROUGH_*`, `PROPAGATION_RESIZABLE_MODULES`, `_SUM_TARGETS` | the roles of Component 1 |

**Feature axes vs. data axes.** The export already tells them apart. Batch, sequence, time and spatial axes are *dynamic* (`Dim.AUTO` gives them symbolic sizes) and do not touch parameters. Feature axes are *static* and coupled to parameters. So "features on axis 1" becomes "the axis that belongs to a width group", for images `(B, C, H, W)`, time series `(B, C, T)`, sequences `(B, L, F)` and volumes `(B, C, D, H, W)` alike.

### 4.4 Component 3: generic edits

**Change a group's width (AddNeurons, DelNeurons, WidenConv).** For each member parameter axis, rescale with `get_reshsper` along that axis (it already works on any axis). Function-preserving initialization (see the `function-preserving-actions` skill) follows the role, not the class:
- producer axis: new slices keep the default random init;
- absorber axis: new slices are zero, so the new features add nothing;
- per-feature parameter: new slices take the value that makes the slice neutral. Find it by probing: the value where the op leaves that feature unchanged, such as 1 for a scale and 0 for a shift.

This makes `layer_Factory` resize methods, `_OUTPUT_RESIZE_CHAIN`, `_INPUT_RESIZE_CHAIN` and the Sequential helpers unnecessary, and it applies to Conv1d/3d, grouped layers, custom dense layers and LLM projections.

**Insert a layer (AddSeqLayer, AddResLayer, ResidualBlock duplicate).** Copy an existing **layer** of the same group (whatever op it is: linear, matmul, conv1d, conv3d) and initialize it as identity along its absorbs→produces axes. For other spatial or time axes, use the centre of the kernel, which is what `create_eye_conv` already does for 2-D. "Insert a linear after a conv, before flatten" then becomes "insert a copy of the group's layer where the group has the right rank". The family of `find_*_sizes` helpers and the Conv2d→Linear special case go away.

**New normalization or dropout.** Normalize or drop along the feature axis of the group, whatever the rank: `layer_norm` over the feature axis, or `batch_norm` with the feature axis moved to position 1. Element-wise dropout fits every rank.

### 4.5 Component 4: task specification

A small `Task` object passed through `RunningConfig` with input dtype and shape(s), `loss(outputs, batch)`, `metric(outputs, batch)` and `simulation_sampler`. The current behaviour is the `Classification` task. A `NextToken` task covers language models, and `Regression` covers time series. This removes `.float()`, `max(dim=1)` and the class-label assumption from `gradient_descent`, `trainer` and the simulation sets. It is independent of the graph work and can be done first or in parallel.

### 4.6 Hard cases and limits

- **Equal sizes.** When hidden width equals intermediate width (common in tests, e.g. 16×16 weights), a parameter axis matches more than one candidate. The probe tries each matching axis and keeps the combination that runs. Two different enlargements (say +3 and +5) separate the remaining ties.
- **Constants that hold a width.** `view(B, L, 4, 8)` and `layer_norm(x, [32], ...)` carry the width as an integer argument. Treat integer arguments equal to the axis size as group members that can be rewritten. A head reshape is then "resizable in multiples of the head size" instead of "blocked". Until that exists, these groups are blocked, which is the correct, safe answer.
- **Value-dependent behaviour.** The probe sees shapes only. Ops whose output shape depends on values (`nonzero`, masked select) are marked blocked.
- **Parts kept closed.** A submodule that cannot be exported (TODO "fallback for parts that cannot be exported") is one opaque node. Its roles come from the same probe run on the module itself.
- **Verification stays.** The neuron and widening actions run the network after the resize and raise if its output shape changed (`raise_if_network_output_shapes_changed`, against the shapes `TracedModel.create` measured once); the dry run on a copy before an action is offered (`edit_keeps_network_working`) was removed.

### 4.7 Related work

As far as I know, the closest existing design is **DepGraph** ("Towards Any Structural Pruning", Fang et al., CVPR 2023, library Torch-Pruning). It builds the same kind of coupled-axis graph to prune arbitrary networks, and LLM-Pruner uses it for language models. It derives couplings from hand-written per-operation rules plus user-registered pruners for unknown modules. The proposal here derives them from behaviour, so unknown layers need no registration. Worth reading before implementing.

## 5. Suggested order of work

Each step is small, keeps all current tests green, and is checked against the current code on the image models before the old path is deleted.

1. **Task object** (4.5). Independent; unblocks real LLM and time-series training runs.
2. **`OpRoles`** (4.2) as a pure analysis module with unit tests over the prototype's cases: home-made dense, Conv1d, Conv3d, Qwen-like, ResNet. It must agree with the current rules on every ModelFactory model.
3. **`WidthGroups`** (4.3). First use: replace `propagation_verdict` and the head search in `can_resize_linear_output`, so AddNeurons/DelNeurons work for any layer. Compare candidate lists with the current code on all test models.
4. **Generic group resize** (4.4), replacing `layer_resize.py` and the resize half of `layer_Factory.py`. WidenConv and the neuron actions become one "change group width" action with different ratios.
5. **Insertions by copying the group's layer** (4.4), replacing `find_*_sizes`, the Conv2d→Linear special case and `RegularizationFactory`.
6. Delete the lists in `config.py`, `node_analysis.py`, `residual_block.py`, `add_normalization.py`, `sum_nodes.py`, and stop lifting leaf modules back to `call_module` in `model_export.py`. Analysis then runs on the ATen graph directly, so lifting is needed only if a readable graph is wanted for drawing.

Open question for step 6: if lifting stops, actions edit `get_attr` parameters in an ATen-level graph. Training and `train()`/`eval()` must keep working on that graph (dropout and BatchNorm behaviour). This needs a check before committing to it.

## 6. Prototype evidence

Two scratch scripts, not part of the repository:
- `custom_layer_probe.py` gives the counts in Section 1.
- `axis_probe.py` is a ~100-line behaviour probe on meta tensors, with no class or name lists.

Roles it found (axis numbers count the batch as axis 0):

| Model | Operation | Inferred role |
|---|---|---|
| home-made dense MLP | `matmul` with a transposed parameter | axis 1 absorbs and produces: recognized as a layer |
| | bias `add` | axis 1 carries with resize |
| Conv1d time series | `conv1d` | axis 1 absorbs and produces (channels); axis 2 carries (time) |
| | `mean` over time | axis 1 carries |
| Qwen-like decoder | `linear` (q/k/v/o, MLP) | axis 2 absorbs and produces (features); axis 1 carries (sequence) |
| | `embedding` | axis 2 produces |
| | RMSNorm `x * weight` | axis 2 carries with resize |
| | `view` to attention heads | blocks: the reason `k_proj`/`v_proj` must not be resized alone |
| | rotary `mul` by `cos`/`sin` | blocks on the head axis: correctly couples to the head size |

Not finished in the prototype: a sum of two activations is reported as "blocks" because only one input is enlarged. The real version enlarges all inputs of a merge together (4.3).
