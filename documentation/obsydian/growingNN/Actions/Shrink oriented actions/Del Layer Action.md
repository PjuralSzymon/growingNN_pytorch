[[Actions]]

This page is about `growingnn/actions/delete_layer.py` and the class `DelLayer`.

`DelLayer` removes one hidden module from a traced model, and only that module: a layer (linear, convolution, ...) or a module that keeps the shape of its input (a norm, a dropout, an activation). Removing a whole attention or MLP branch is `ResidualBlockAction`'s job.

---

## How a module is deleted

One function decides whether and how: `LayerBypassFinder.how_to_delete(traced, module_id)` in `utils/fx/layer_bypass.py`. `DelLayer` offers what it allows, and `ModelStructureEditor.delete_layer` does what it returns. The way follows from where the module sits in the graph; it is not a setting.

| `ModuleDeletion` | For | What happens |
| --- | --- | --- |
| `LEAVE_THE_SUMS` | a layer that is a whole branch of a sum (a residual layer that growth added) | `remove_layer_from_sums` drops it from every sum it feeds |
| `HAND_THE_INPUT_ON` | a module that keeps the shape of its one input (a norm, a dropout, an activation, a layer as wide as its input), or a last layer whose input fits every reader | `_hand_the_one_input_to_the_readers`: its readers read its input |
| `CONNECT_THE_LAYERS_AROUND_IT` | any other layer | `_rewire_layer_users`: each layer after it reads a layer before it whose output has the shape it reads now (`layer_before_for_each_layer_after`) |

`how_to_delete` gives None, and the module is not offered, for:

- a module that is not a layer and changes the shape;
- a layer that ends a longer branch (an MLP's `down_proj`): the rest of the branch would go with it;
- a layer whose readers need the width it gives out (`TracedModel.layer_output_size_can_change`);
- a layer with no layer before it, or with no layer before it whose output fits a layer after it.

---

## A module used in more than one place

torchvision's ResNet calls one ReLU module after several layers. Deleting the module would break its other places, so each place (a call node: `act`, `act_1`) is a candidate of its own, `DelLayer([module_id, call])`, offered when that call keeps the shape of its one input (`call_keeps_the_shape_of_its_one_input`). `ModelStructureEditor.delete_one_call` hands the call's input to its readers and erases the call; the module stays for its other places.

---

## Generating and executing actions

`DelLayer.generate_all_actions(traced)` walks the hidden modules (`GraphStructureQuery.get_all_hidden_modules`: modules that only read the input or only feed the output are never listed) and gives `DelLayer([module_id])` for each one `how_to_delete` allows, or one `DelLayer([module_id, call])` per place for a module used in more than one place.

`DelLayer.execute` calls `ModelStructureEditor.delete_layer(traced, module_id)`, or `delete_one_call(traced, module_id, call)` when the action names a call. `delete_layer` rewires as the table says, erases the node and its submodule (`gm.delete_submodule`, nested names too), runs `prune_unreachable_nodes(gm)` (it erases every node not on a path to the output, and orphaned submodules), then `lint` and `recompile`.

---

## Comparison with the original growingNN paper

Chapter DOI 10.1007/978-3-031-63749-0_25 describes architecture moves during search. Layer delete is one shrink operator. The paper can reconnect predecessors to successors in a structured way.

R5 does not sum all predecessors into one tensor for every user. It matches pairs by shape and skips only compatible branches. Residual EYE branches that only feed merges are removed from the sum, not bypassed into the trunk.

After delete, R5 enforces one connected path to the graph output via `prune_unreachable_nodes`. The old repo note about orphan FX noise is addressed for unreachable subgraphs; the live path must stay acyclic and reach `head` (or the current output module).

---

## Known limitations

1. Width-changing trunk layers (`r1_up`, `merge`, `expand`, and similar) often stay blocked because no shape-compatible bypass exists. That is expected; use neuron shrink for width change without removing the module.

2. Output drift. Delete is meant to be low shock when bypass shapes match, but logged `||Δout||` can still grow after many random deletes on a complex residual model.

3. A layer that ends a longer branch and changes the width (an MLP's `down_proj`) cannot be deleted alone; `ResidualBlockAction` removes the whole branch.

4. A live shortcut residual may remain on the only path to output after trunk deletes and prune. It is not a dangling leaf, but it is still extra structure until a later delete or resize removes it.
