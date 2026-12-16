[[Torch.fx]]

File: `growingnn/utils/fx/graph_analysis.py`. Read-only graph queries. Bridge sizes live in [[Layer bridges]].

---

## ModuleClassifier

Labels `call_module` nodes.

- `is_hidden_module(node)` — middle module, not input-only or output-only. ^7a8eff
- `is_layer(node, layers)` — a call of one of *layers* (module paths from `op_roles.layer_modules`, see [[TracedModel]] `layers()`)

---

## GraphStructureQuery

| Method | Meaning |
|--------|---------|
| `get_all_hidden_modules(model)` | All hidden `call_module` targets, by position only (used by the experiment board) |
| `get_all_hidden_layers(gm, layers)` | Hidden modules that are also layers, once each, in graph order; [[TracedModel]] `hidden_layers()` |
| `module_dependency_pairs(model, layers)` | `(ancestor, descendant)` layer pairs, the descendant hidden; graph order |
| `module_sequential_pairs(model, layers)` | `(a, b)` when `b` is the next layer forward from `a` |
| `layers_reached_from(start, layers)` | First layers met walking forward from *start* nodes |
| `get_input_layers(layer_id, sequential_pairs)` / `get_output_layers(...)` | Predecessors / successors in the sequential pairs |
| `get_amount_of_parameters(model)` | `sum(p.numel() for p in gm.parameters())` |
| `find_flatten_node_on_path_toward_source`, `find_pool_nodes_between_flatten_and_source`, `conv_insert_after_node_before_flatten` | Conv insert before a flatten |
| `path_has_dropout(gm, from_id, to_id)` | Dropout already on the path between two layers |
| `readers_past_linear_operations(gm, node)` | What reads *node*, looking past operations that keep a linear path linear; used by [[Add Seq Activation Action]] |
| `main_path_points(gm, layers)` | The first layer's output and the sums that every path to the output goes through; used by [[Add Res Position Average Action]] |

Example chain `l1 -> l2 -> l3`: dependency pairs include `(l1,l2)`, `(l1,l3)`, `(l2,l3)`; sequential pairs only `(l1,l2)` and `(l2,l3)`.

---

## GraphConnectivity

Reachability over FX graphs. One walk (`_walk`) serves all of them.

| Method | Meaning |
|--------|---------|
| `ancestors(node)` / `descendants(node)` | Every node read by / reading *node*, directly or not |
| `in_graph_order(gm, nodes)` | *nodes* in graph order |
| `nodes_reachable_from_output(gm)` | All nodes on a path to `output`; used by `prune_unreachable_nodes` in [[Graph editor]] |
| `every_path_to_the_output_passes(gm, node)` | The output reads the input only through *node* |
| `path_dst_to_src(dst, src)` | One FX path `[dst, ..., src]`, linear in graph size, or None |
| `path_between_layers(gm, from_id, to_id)` | `path_dst_to_src` between two layers by name; ValueError for unknown layers |

A healthy graph after an edit has `nodes_reachable_from_output(gm) == set(gm.graph.nodes)`.

---

## LayerShapeAnalyser

Runs `torch.fx.passes.shape_prop.ShapeProp` in evaluation mode (`dry_run.evaluation_mode`).

- `collect_layer_shapes(gm, example)` → `(output_shapes, input_shapes)` keyed by `call_module` target; [[TracedModel]] `shapes()` caches it
- `make_probe(gm, input_shape)` — random tensor at the real batch-1 size; used by [[TracedModel]] `probe()`
- `node_shape(node)` — reads `meta["val"]` or `tensor_meta`
- `is_size(node)` — the node gives a size (`x.size(1)`) and not a tensor
- `input_shape_for_layer(node)` — shape of the layer's first input

---

## Known limitations

1. `get_all_hidden_modules` is positional only; actions use `hidden_layers()`, which also needs the module to be a layer.
2. `GraphConnectivity` checks FX reachability to `output`; it does not prove that only one residual path should remain after growth history.
