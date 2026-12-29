[[Torch.fx]]

File: `growingnn/utils/fx/graph_editor.py`. Class `ModelStructureEditor`. Edits `fx.GraphModule` in place, then `lint` and `recompile`.



Called from grow/shrink actions in `growingnn/actions/`. Layer names must be unique; `ModuleResolver.unique_call_module_name` in [[Node analysis]] handles collisions.



Residual wiring uses `connect_residual_branch` from `sum_nodes.py`. Layer delete uses `remove_layer_from_sums`, `LayerBypassFinder.layer_before_for_each_layer_after`, and `prune_unreachable_nodes`.



---



## Helpers



- `_add_module(gm, name, module)`, `_call_module_after(gm, node, name)` — add a submodule and a `call_module` node right after *node*

- `_path_for_insert(gm, src_name, dst_name)` — `GraphConnectivity.path_between_layers`, ValueError when the layers are equal or not joined

Bypass checks (in `utils/fx/layer_bypass.py`, `LayerBypassFinder`; `how_to_delete(traced, module_id)` gives the `ModuleDeletion` for a module, `LEAVE_THE_SUMS`, `HAND_THE_INPUT_ON` or `CONNECT_THE_LAYERS_AROUND_IT`, or None when it cannot go alone (also for a query or a key of [[Position attention]]: a head needs both), and `delete_layer` raises ValueError then; the checks below are its steps):

- `LayerBypassFinder.output_can_feed_input_directly(pred_shape, succ_shape)` — equal activation tuples

- `LayerBypassFinder.layer_before_for_each_layer_after(input_layers, output_layers, output_shapes, input_shapes)` — map each successor id to one compatible predecessor id

- `LayerBypassFinder.can_feed_layer_input_to_its_readers(layer_node, input_shapes)` — true when a layer with no sequential successor can be skipped via one FX input

- `LayerBypassFinder.is_a_whole_branch_of_a_sum(traced, layer_id)` — a layer that only feeds sums, whose inputs are read elsewhere too and whose sums keep their shape through another term (a residual layer that growth added): leaving the sums removes it and nothing else

- `LayerBypassFinder.keeps_the_shape_of_its_one_input(traced, module_id)` — a module with one tensor input and an output of the same shape (a norm, a dropout, an activation, a square layer): its input can go straight to its readers

- `LayerBypassFinder.call_keeps_the_shape_of_its_one_input(traced, call)` — the same for one call node, for a module called in more than one place

- `_producer_before_layer`, `_rewire_layer_users`, `_hand_the_one_input_to_the_readers` — bypass rewire helpers

- `prune_unreachable_nodes(gm)` — erase nodes not on a path to `output` (see `GraphConnectivity` in [[Graph analysis]])



---



## `add_new_residual_layer(gm, src_name, dst_name, new_layer, name)`



1. `gm.add_module(name, new_layer)`

2. `connect_residual_branch(gm, dst_node, src_node, name)` from `sum_nodes.py`

3. `lint` and `recompile`



Forward meaning: output at `dst` becomes `nary_add(dst, new_layer(src))`.



---



## `add_new_seq_layer(gm, src_name, dst_name, new_layer, name)`



1. Find path from `dst` back to `src`

2. Insert new module after `path[1]` (node just before `dst` on that path)

3. `insert_module_after(gm, path[1], new_layer, name, readers=[dst])` so `dst` reads from the new module



---



## `add_new_attention_branch(gm, node, query, query_name, key, key_name, output, output_name, only_earlier)`



Used by [[Add Res Attention Action]]. Query and key read `node`, `attention_over_positions` from [[Position attention]] reads `node` and both, and the output layer reads the attention. Every reader of `node` reads `nary_add(node, output(...))` instead. Returns the new sum. `add_new_residual_layer` cannot do this, because the branch starts and ends at the same node.



## `add_new_feed_forward_branch(gm, node, inner, inner_name, activation, activation_name, output, output_name)`



Used by [[Add Res Feed Forward Action]]. Every reader of `node` reads `nary_add(node, output(activation(inner(node))))` instead. Returns the new sum.



---



## `delete_layer(traced, layer_id)`



Used by `DelLayer` in `delete_layer.py`.



1. Resolve `layer_node` and shape maps from the cached [[TracedModel]] (`shapes()`, `sequential_pairs()`), and the way to delete it from `LayerBypassFinder.how_to_delete`; ValueError when there is none. A layer that ends a longer branch and changes the width (an MLP's last layer) cannot be deleted alone; `ResidualBlockAction` removes whole branches.

2. `LEAVE_THE_SUMS`: `remove_layer_from_sums(gm, layer_node)` (`sum_nodes.py`).

3. `HAND_THE_INPUT_ON`: `_hand_the_one_input_to_the_readers`. This covers a module that keeps the shape of its one input, also at the end of a residual branch (GPT-2's `resid_dropout`, LFM3's `post_ffn_norm`): only that module goes, not the branch; and a layer with no layer after it whose input fits every reader.

4. `CONNECT_THE_LAYERS_AROUND_IT`: `_rewire_layer_users` with `LayerBypassFinder.layer_before_for_each_layer_after`.

5. `graph.erase_node(layer_node)` and drop submodule when top-level.

6. `prune_unreachable_nodes(gm)` — removes dangling `act` nodes and dead branches not reaching the graph output.

7. `lint` and `recompile`.

## `delete_one_call(traced, module_id, call_name)`

Used by `DelLayer` for a module called in more than one place (torchvision's ResNet reuses one ReLU). It removes one place and keeps the module for the others: the call node `call_name` must call `module_id` and keep the shape of its one input (`call_keeps_the_shape_of_its_one_input`); `_hand_the_one_input_to_the_readers` gives that input to its readers, the node is erased, and the graph is linted and recompiled.



Old behaviour (sum all inputs into one tensor for every user) is replaced by pairwise bypass and merge-branch removal.



---



## Known limitations



1. `delattr(gm, layer_id)` fails for dotted submodule paths; only top-level names are removed today.



2. Prune keeps exactly the subgraph backward-reachable from `output`. It does not merge parallel live paths into one trunk.



3. `LayerBypassFinder.can_feed_layer_input_to_its_readers` rejects layers whose users include sum nodes; those must use the merge-branch path.

