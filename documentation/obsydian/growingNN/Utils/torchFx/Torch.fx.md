Package `growingnn.utils.fx` holds all torch.fx helpers for architecture mutations. Import the public API from one place:

```python
from growingnn.utils.fx import (
    ModuleClassifier, GraphStructureQuery, GraphConnectivity, LayerShapeAnalyser,
    LayerBridgeFinder, LayerBypassFinder,
    ModelStructureEditor,
    ModuleResolver, NodeTypeChecker,
)
```

Use this page as the only vault link when an action or core doc needs graph analysis or graph editing. Deeper notes live in child pages under `Utils/torchFx/` (linked below for readers already here). Most actions reach these through the cached [[TracedModel]] (`layers()`, `shapes()`, `sequential_pairs()`, `dependency_pairs()`, `hidden_layers()`).

---

## Read the graph

| Module | File | Role |
|--------|------|------|
| [[Graph analysis]] | `growingnn/utils/fx/graph_analysis.py` | Classify modules, list layer pairs and hidden layers, reachability and paths, run `ShapeProp` |
| [[Layer bridges]] | `growingnn/utils/fx/layer_bridges.py` | Pick sizes for a new layer between two layers |
| [[Node analysis]] | `growingnn/utils/fx/node_analysis.py` | Resolve dotted submodule names, node kinds (activation, normalization, flatten, pool) |
| [[Sum nodes]] | `growingnn/utils/fx/sum_nodes.py` | `nary_add`, residual branch connect, merge-branch delete helpers |
| [[Position attention]] | `growingnn/utils/fx/position_attention.py` | `attention_over_positions`: one head of attention with rotary positions |
| `layer_bypass.py` | `growingnn/utils/fx/layer_bypass.py` | `LayerBypassFinder`: whether and how a layer can be bypassed |
| `dry_run.py` | `growingnn/utils/fx/dry_run.py` | `evaluation_mode(module)`, output shapes from one probe run, `network_output_has_an_axis_of_size` |

Main entry points actions call:

- `GraphStructureQuery.module_dependency_pairs` / `module_sequential_pairs` — residual and sequential add candidates
- `GraphStructureQuery.get_all_hidden_layers`, `get_input_layers`, `get_output_layers` — delete-layer and neuron candidates
- `LayerShapeAnalyser.collect_layer_shapes` — activation shapes after `ShapeProp`
- `GraphConnectivity.path_between_layers` — the FX path between two layers
- `LayerBridgeFinder.find_*` — map probed shapes to new layer widths
- `ModuleResolver.get_layer_module` — `fx.Node` or string target → live `nn.Module`
- `ModuleResolver.unique_call_module_name` — collision-free name for a new module

---

## Edit the graph

| Module | File | Role |
|--------|------|------|
| [[Graph editor]] | `growingnn/utils/fx/graph_editor.py` | Insert residual or sequential layers; insert a module after a node; delete a layer |

Main entry points:

- `ModelStructureEditor.add_new_residual_layer` — `dst + new_layer(src)` rewrite
- `ModelStructureEditor.add_new_seq_layer` / `add_new_seq_layer_before_flatten` — insert on the path from `src` to `dst`
- `ModelStructureEditor.insert_module_after` — add a module, call it on a node's output and rewire the readers
- `ModelStructureEditor.add_new_attention_branch` / `add_new_feed_forward_branch` — a residual step that starts and ends at one point
- `ModelStructureEditor.delete_layer(traced, layer_id)` — bypass one hidden layer

---

## Visualise the graph (debug)

[[FX graph drawer]] — `growingnn/utils/fx_graph_drawer.py`. Writes Graphviz SVG/PNG from a `GraphModule`. Not imported by actions.
