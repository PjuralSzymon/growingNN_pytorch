# Detailed design: activation, average over positions, attention weights

**Implemented on 16 December 2026.** Not trained yet: [section 12](#12-the-experiment-that-is-needed) names the experiment that is missing. Part of [the attention actions task](attention-actions-analysis.md). It covers only the three most important actions. Where it differs from designs 1, 2, 3 and 4, this document is the newer one ([section 10](#10-where-this-differs-from-the-earlier-designs)).

## 1. The answer in short

| # | New file in `growingnn/actions/` | What the action does | Layers it adds | Output right after it |
| --- | --- | --- | --- | --- |
| 1 | `add_seq_activation_layer.py` | puts an activation after a layer that has none | none (one learned number) | exactly the same |
| 2 | `add_res_position_average_layer.py` | adds a residual layer that reads the **average over positions** | one | exactly the same |
| 3 | `add_attention_weights.py` | turns that average into a **weighted** one: attention | two (query, key) | the same up to rounding |

Four actions take the smallest language model to attention with an activation behind it:

```text
start        embed ───────────────────────────────────────────────► lm_head

action 2     embed ──┬──────────────────────────────► (+) ─────────► lm_head
                     └─► average ─► layer ────────────►┘

action 3     embed ──┬──────────────────────────────► (+) ─────────► lm_head
                     ├─► query ─┐                      │
                     ├─► key ───┤                      │
                     └─► weighted average ─► layer ───►┘

existing     ... (+) ─► linear ─► lm_head                  (AddSeqLinearLayer)
action 1     ... (+) ─► linear ─► activation ─► lm_head
```

**Could one of them be only a change in how residual layers are joined?** No. Three files are needed, and the join stays a plus. The next section says why.

## 2. Joining by a mean instead of a plus

A residual action makes `B(A) + R(A)`: the old path `B` plus the new branch `R`. The idea was to join them by a mean. "Mean" can stand for two different things:

| | Mean of **two branches** | Mean over **positions** |
| --- | --- | --- |
| Formula for token `t` | `(B(A)[t] + R(A)[t]) / 2` | `(A[1] + … + A[t]) / t` |
| Number of inputs | two | one |
| Which tokens does token `t` read? | only token `t` | all tokens up to `t` |
| Can today's network already do it? | yes, it is a sum with halved weights | no |
| Output right after the action | changes: with `R = 0` half of the signal is gone | unchanged, when a zero layer follows it |

Both were checked on a small network. With the mean of two branches the output changed by 50% right after the action, and the last token still did not read the first one. So changing the join gives nothing new and breaks the rule that an action keeps the output.

What we need is the second mean. It has one input, so it is not a join. It is **an operation inside the branch**, and the branch is joined by the same plus as today.

For each action this means:

| Action | Can it be an edit of an existing residual action? |
| --- | --- |
| Activation | No. It has no join: it sits on one line between two layers, like `AddSeqDropoutLayer`. |
| Average over positions | **Almost.** It is a residual linear layer that reads the average of its source. It still gets its own file, see below. |
| Attention weights | No. Query and key are not added to the data. They only set the weights of the average. |

Why action 2 is not one more option of `AddResLinearLayer`:

1. **It connects a point to itself.** `AddResLinearLayer` connects two different layers, `src` and `dst`. Here the branch leaves and returns at the same point. `connect_residual_branch` cannot do that: the branch would read its own sum, which is a cycle.
2. **It has other candidates.** One per point of the main path (at most 7 in the networks grown here), not one per pair of layers. Residual linear layers already fill 59% to 79% of the pool.
3. **It works on images too**, with a 1×1 convolution. The folder already separates these cases: `add_res_linear_layer.py` and `add_res_conv_layer.py`.
4. **It needs its own switch**, so that an experiment can compare with and without it.

## 3. What changes, file by file

Line counts are those of the code as it was built, without tests.

| File | Change | Why there |
| --- | --- | --- |
| `actions/add_seq_activation_layer.py` | new, 48 lines | action 1 |
| `actions/add_res_position_average_layer.py` | new, 47 lines | action 2 |
| `actions/add_attention_weights.py` | new, 44 lines | action 3 |
| `actions/registry.py` | +9 | three imports, three `if` blocks |
| `utils/fx/position_average.py` | new, 50 lines | the operation itself, next to `sum_nodes.py`, which holds the other operation the library puts into graphs |
| `utils/fx/graph_editor.py` | +34 | two edits of the graph, in `ModelStructureEditor` |
| `utils/fx/graph_analysis.py` | +59 | where actions 1 and 2 are offered |
| `utils/fx/node_analysis.py` | +35 | what kind of operation a node is |
| `utils/fx/layer_outputs.py` | +9 | which axis holds the features |
| `utils/fx/dry_run.py` | +8 | a question about the output shape |
| `utils/fx/layer_bypass.py` | +3 | `DelLayer` must not remove a query or a key |
| `actions/utils/layer_Factory.py` | +19 | one function that makes a linear layer or a 1×1 convolution |
| `core/config.py` | +9 | three switches, three limits |

Two files are outside "registry and utils/fx":

- **`core/config.py`**: the registry reads its switches from there, so no action can be registered without it.
- **`actions/utils/layer_Factory.py`**: actions 2 and 3 both need the same choice between a linear layer and a convolution. Without this function that choice would be written twice.

Nothing changes in the public API, the search, the score or the training loop. No existing action changes how it starts its weights.

## 4. Action 1: activation after a layer

### What it adds

`nn.PReLU(init=1.0)`, a standard PyTorch activation with **one learned slope** for negative inputs:

```text
PReLU(x) = x          when x > 0
           slope · x  when x < 0

slope = 1    gives back x: nothing changes (the start)
slope = 0    is a ReLU
```

It is the blend that design 1 asked for, `x + a·(relu(x) − x)` with `a = 1 − slope`. PyTorch already has it, so no new module class is needed. `DelLayer` can already remove it.

### Where it is offered

**After a linear layer or a convolution, when everything that reads it is a linear layer or a convolution too.** Two such layers in a row compute only what one layer can.

- Looking for the readers, the rule **looks past** operations that keep the pair linear: dropout, changes of shape, average pooling, BatchNorm.
- It **stops** at everything else: an activation, a LayerNorm, a max pooling, a sum, the average over positions.
- Not after an embedding: its table is free, so an activation behind it adds nothing.
- When a BatchNorm is the only reader of the layer, the activation goes after the BatchNorm (the usual order).

This gives one candidate per layer at most.

### The file

```python
from typing import List

from torch import fx, nn

from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import GraphStructureQuery, ModelStructureEditor, ModuleClassifier, ModuleResolver, NodeTypeChecker
from .action import Action


class AddSeqActivationLayer(Action):
    """params: [module the activation follows, new activation, name].

    The activation is an ``nn.PReLU`` with slope 1, which gives back its input, so the output is kept
    exactly. Training moves the slope: at 0 it is a ReLU.
    """

    def _execute(self, traced: TracedModel):
        followed_module, activation, name = self.params
        node = ModuleResolver.find_call_module(traced.gm.graph.nodes, followed_module)
        ModelStructureEditor.insert_module_after(traced.gm, node, activation, name)

    @staticmethod
    def generate_all_actions(traced: TracedModel) -> List[Action]:
        """One activation after every linear layer or convolution whose readers are all layers too:
        without it such a pair computes what one layer can."""
        gm = traced.gm
        actions: List[Action] = []
        for node in gm.graph.nodes:
            if not ModuleClassifier.is_layer(node, traced.layers()):
                continue
            if isinstance(ModuleResolver.get_layer_module(node, gm), nn.Embedding):
                continue  # any function of a free table can be learned by the table itself
            readers = GraphStructureQuery.readers_past_linear_operations(gm, node)
            if not readers or not all(ModuleClassifier.is_layer(reader, traced.layers()) for reader in readers):
                continue
            followed = AddSeqActivationLayer._its_batch_norm_or_itself(gm, node)
            name = ModuleResolver.unique_call_module_name("seq_activation", gm)
            actions.append(AddSeqActivationLayer([str(followed.target), nn.PReLU(init=1.0), name]))
        return actions

    @staticmethod
    def _its_batch_norm_or_itself(gm: fx.GraphModule, layer: fx.Node) -> fx.Node:
        """The BatchNorm that alone reads *layer*, else *layer*: the usual order is layer, BatchNorm, activation."""
        readers = list(layer.users)
        return readers[0] if len(readers) == 1 and NodeTypeChecker.is_batch_norm(readers[0], gm) else layer

    def __str__(self):
        return " ( Add Seq Activation Layer Action: " + str(self.params) + " ) "
```

### What it needs from `utils/fx`

In `graph_analysis.py`, class `GraphStructureQuery`:

```python
    @staticmethod
    def readers_past_linear_operations(gm: fx.GraphModule, node: fx.Node) -> list[fx.Node]:
        """The nodes that read *node*, looking past operations that keep a linear path linear
        (``NodeTypeChecker.keeps_a_linear_path_linear``)."""
        found: list[fx.Node] = []
        stack, seen = list(node.users), set()
        while stack:
            reader = stack.pop()
            if reader in seen:
                continue
            seen.add(reader)
            if NodeTypeChecker.keeps_a_linear_path_linear(reader, gm):
                stack.extend(reader.users)
            else:
                found.append(reader)
        return found
```

In `node_analysis.py`, four small sets at the top of the module:

```python
_SHAPE_ONLY_FUNCTIONS = {torch.flatten, torch.reshape, torch.permute, torch.transpose, torch.squeeze,
                         torch.unsqueeze, torch.ops.aten.view.default}
_SHAPE_ONLY_METHODS = {"flatten", "reshape", "view", "permute", "transpose", "contiguous"}
_BATCH_NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
_DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout)
```

and two questions in class `NodeTypeChecker`:

```python
    @staticmethod
    def is_batch_norm(node: fx.Node, gm: fx.GraphModule) -> bool:
        """True for a call of a BatchNorm module, which in evaluation mode only scales and shifts."""
        return node.op == "call_module" and isinstance(ModuleResolver.get_layer_module(node, gm), _BATCH_NORM_TYPES)

    @staticmethod
    def keeps_a_linear_path_linear(node: fx.Node, gm: fx.GraphModule) -> bool:
        """True for an operation after which two layers in a row still compute one linear function
        in evaluation mode: a change of shape, an average pooling, a BatchNorm or a dropout."""
        if node.op == "call_function" and node.target in _SHAPE_ONLY_FUNCTIONS:
            return True
        if node.op == "call_method" and node.target in _SHAPE_ONLY_METHODS:
            return True
        if NodeTypeChecker.two_d_pool_kind(node, gm) in ("windowed_avg", "adaptive_avg"):
            return True
        if NodeTypeChecker.is_flatten_node(node, gm) or NodeTypeChecker.is_batch_norm(node, gm):
            return True
        if node.op != "call_module":
            return False
        module = ModuleResolver.get_layer_module(node, gm)
        return isinstance(module, _DROPOUT_TYPES) or acts_as_dropout(module)  # the first: also with p = 0
```

The graph edit is the existing `ModelStructureEditor.insert_module_after`.

### Details to keep

- **Keep `num_parameters` at 1.** With one slope per channel, PyTorch takes axis 1 as the channel. For text, axis 1 is the positions.
- **Do not add PReLU to `_ACTIVATION_MODULES`.** It would then count as a function without weights, and a copied block would share its slope with the original.
- **Weight decay pulls the slope towards 0**, so towards a ReLU. PyTorch advises against weight decay on this number. The optimizer belongs to the user, so this is only written in the documentation.

## 5. Action 2: residual layer over the average of positions

### What it adds

At a point `x` of the main path: `x + layer(average(x))`. The layer is square and starts at zero.

The average is one function. The same function does attention when it also gets a query and a key, so action 3 only adds two arguments to it. The new file `utils/fx/position_average.py`:

```python
"""The average over positions: the operation that lets one position read others.

A tensor of shape (batch, positions, features), or (batch, channels, height, width) for an image,
has one vector of features per position (a token, a pixel). ``average_over_positions`` replaces each
vector by the average of the vectors it may read. With a query and a key the average is weighted,
and the weights come from the data: that is attention with one head.
"""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn.functional as F


def _positions_then_features(tensor: torch.Tensor, feature_axis: int) -> torch.Tensor:
    """*tensor* as (batch, positions, features), whatever the number of position axes."""
    return tensor.movedim(feature_axis, -1).flatten(1, -2)


def average_over_positions(
    values: torch.Tensor,
    feature_axis: int,
    only_earlier: bool,
    query: torch.Tensor | None = None,
    key: torch.Tensor | None = None,
) -> torch.Tensor:
    """Each position's vector becomes the average of all positions, or with *only_earlier* of itself
    and the positions before it. With *query* and *key* (any width, features on the same axis) the
    average is weighted by ``softmax(query · key / sqrt(width))``. The shape of *values* is kept."""
    vectors = _positions_then_features(values, feature_axis)
    if query is not None:
        averaged = F.scaled_dot_product_attention(_positions_then_features(query, feature_axis),
                                                  _positions_then_features(key, feature_axis),
                                                  vectors, is_causal=only_earlier)
    elif only_earlier:
        vectors_so_far = torch.arange(1, vectors.shape[1] + 1, device=vectors.device)
        averaged = vectors.cumsum(dim=1) / vectors_so_far.unsqueeze(-1)
    else:
        averaged = vectors.mean(dim=1, keepdim=True).expand_as(vectors)
    return averaged.reshape(values.movedim(feature_axis, -1).shape).movedim(-1, feature_axis)


def is_position_average(node: fx.Node) -> bool:
    return node.op == "call_function" and node.target is average_over_positions


def is_plain_position_average(node: fx.Node) -> bool:
    """True for an average over positions without a query and a key: every weight is equal."""
    return is_position_average(node) and len(node.args) == 3
```

The average has no weights and no fixed length: a network captured with 16 tokens also ran with 1, 5 and 40.

### Why one layer and not two

Design 3 had two layers, `value` before the average and `out` after it. But an average is linear, so `out(average(value(x)))` is the same as `(out·value)(average(x))`: **one layer can do all that the two can**. This also holds with attention weights, because there is one head (checked: the difference is 10⁻⁷). One layer is also the more atomic action.

### Where it is offered

**At points of the main path**: the output of the first layer, and every sum, when

- every path from the input to the output goes through the point (so never inside a branch),
- it does not feed the network's output directly, and not only one other sum,
- the data there has positions: (batch, positions, features) or (batch, channels, height, width). Plain vectors have none.

One candidate per point.

**Which axis holds the features** is not guessed from the layout. It is the one axis whose size is made by weights; the width analysis already knows that.

**Earlier positions only, or all of them?** A language model must not read the tokens it predicts. The action recognises such a network by its output: **when the output has one entry per position, only earlier positions are read; otherwise all of them.**

| Network | Output | Average reads |
| --- | --- | --- |
| language model, 16 tokens | (batch, **16**, vocabulary) | earlier positions and itself |
| text classifier, 16 tokens | (batch, classes) | all |
| image classifier | (batch, classes) | all pixels |

If the rule is wrong, it is wrong on the safe side: when the number of classes happens to equal the number of tokens, the network reads less than it could, but it never reads the future.

### The file

```python
from typing import List

from growingnn.actions.utils.layer_Factory import FeatureLayerFactory
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import GraphStructureQuery, LayerShapeAnalyser, ModelStructureEditor, ModuleResolver
from growingnn.utils.fx.dry_run import network_output_has_an_axis_of_size
from .action import Action, Layer_Type


class AddResPositionAverageLayer(Action):
    """params: [graph node, new layer, name, feature axis, only earlier positions].

    A residual layer that reads the average over the positions: the value ``x`` of the node becomes
    ``x + layer(average_over_positions(x))``. The layer starts at zero, so the output is kept exactly.
    """

    def _execute(self, traced: TracedModel):
        node_name, layer, name, feature_axis, only_earlier = self.params
        node = ModuleResolver.find_node(traced.gm, node_name)
        ModelStructureEditor.add_new_position_average_branch(traced.gm, node, layer, name, feature_axis, only_earlier)

    @staticmethod
    def generate_all_actions(traced: TracedModel) -> List[Action]:
        """One per point of the main path (after the first layer and after each sum) whose data has positions."""
        gm = traced.gm
        traced.shapes()  # fills the node shape metadata that node_shape reads
        actions: List[Action] = []
        for node in GraphStructureQuery.main_path_points(gm, traced.layers()):
            shape = LayerShapeAnalyser.node_shape(node)
            feature_axis = traced.layer_outputs().feature_axis(node)
            if feature_axis is None or shape[feature_axis] ** 2 > config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE:
                continue
            position_sizes = [size for axis, size in enumerate(shape) if axis not in (0, feature_axis)]
            if not position_sizes or max(position_sizes) == 1:
                continue
            layer = FeatureLayerFactory.create_layer_over_features(shape, feature_axis, shape[feature_axis], Layer_Type.ZERO)
            if layer is None:
                continue
            # One output per position: a language model, which must not read the tokens it predicts.
            only_earlier = len(position_sizes) == 1 and network_output_has_an_axis_of_size(traced, position_sizes[0])
            name = ModuleResolver.unique_call_module_name("res_position_average", gm)
            actions.append(AddResPositionAverageLayer([node.name, layer, name, feature_axis, only_earlier]))
        return actions

    def __str__(self):
        return " ( Add Res Position Average Layer Action: " + str(self.params) + " ) "
```

### What it needs from `utils/fx`

In `graph_editor.py`, class `ModelStructureEditor`. The join is the existing `sum_nodes`:

```python
    @staticmethod
    def add_new_position_average_branch(gm: fx.GraphModule, node: fx.Node, new_layer, name: str,
                                        feature_axis: int, only_earlier: bool) -> fx.Node:
        """Every reader of *node* reads ``node + new_layer(average_over_positions(node))`` instead.
        Returns the new sum."""
        readers = list(node.users)
        _add_module(gm, name, new_layer)
        with gm.graph.inserting_after(node):
            average = gm.graph.call_function(average_over_positions, args=(node, feature_axis, only_earlier))
        branch = _call_module_after(gm, average, name)
        new_sum = sum_nodes(gm, [node, branch])
        for reader in readers:
            reader.replace_input_with(node, new_sum)
        gm.graph.lint()
        gm.recompile()
        return new_sum
```

In `graph_analysis.py`, classes `GraphStructureQuery`, `GraphConnectivity` and `LayerShapeAnalyser`:

```python
    @staticmethod
    def main_path_points(gm: fx.GraphModule, layers: Collection[str]) -> list[fx.Node]:
        """The points where a new step can start and end: the output of the first layer and of every
        sum, when every path to the network's output goes through it (so never inside a branch).
        Needs the shape metadata of a recent :meth:`LayerShapeAnalyser.collect_layer_shapes`."""
        points: list[fx.Node] = []
        for node in gm.graph.nodes:
            is_first_layer = (ModuleClassifier.is_layer(node, layers)
                              and any(source.op == "placeholder" for source in node.all_input_nodes))
            if not is_first_layer and not is_sum_node(node):
                continue
            readers = list(node.users)
            only_feeds_one_sum = len(readers) == 1 and is_sum_node(readers[0])
            feeds_the_output = any(reader.op == "output" for reader in readers)
            if (not only_feeds_one_sum and not feeds_the_output
                    and GraphConnectivity.every_path_to_the_output_passes(gm, node)):
                points.append(node)
        return points

    @staticmethod
    def every_path_to_the_output_passes(gm: fx.GraphModule, node: fx.Node) -> bool:
        """True when the network's output reads its input only through *node*. Sizes read from the
        input (``x.size(1)``) do not count: they carry no values. They are known after a recent
        :meth:`LayerShapeAnalyser.collect_layer_shapes`; before it they count as a path."""
        stack, seen = [other for other in gm.graph.nodes if other.op == "output"], {node}
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            if current.op == "placeholder":
                return False
            if not LayerShapeAnalyser.is_size(current):
                stack.extend(current.all_input_nodes)
        return True

    @staticmethod
    def is_size(node: fx.Node) -> bool:
        """True for a node that gives a size (``x.size(1)``, ``x.shape``) and not a tensor, by its metadata."""
        return node.meta.get("type") in (int, torch.Size)
```

In `layer_outputs.py`, class `LayerOutputs`:

```python
    def feature_axis(self, node: fx.Node) -> int | None:
        """The axis of *node*'s output that holds the features: the one whose size parameters create
        (the others are positions), if one."""
        shape = self.groups.roles.shapes[node.name][0]
        axes = [axis for axis in range(1, len(shape))
                if shape[axis] > 1 and self.groups.group_of(TensorAxis(node.name, 0, axis)).producers]
        return axes[0] if len(axes) == 1 else None
```

In `dry_run.py`:

```python
def network_output_has_an_axis_of_size(traced: TracedModel, size: int) -> bool:
    """True when an output of the network has an axis of *size* besides the batch axis."""
    shapes = traced.network_output_shapes
    if shapes and not isinstance(shapes[0], tuple):
        shapes = (shapes,)
    return any(size in shape[1:] for shape in shapes)
```

In `node_analysis.py`, class `ModuleResolver`:

```python
    @staticmethod
    def find_node(gm: fx.GraphModule, name: str) -> fx.Node:
        """The node called *name* in the graph. ValueError when it is not there any more."""
        node = next((node for node in gm.graph.nodes if node.name == name), None)
        if node is None:
            raise ValueError(f"No node {name!r} in the graph")
        return node
```

In `actions/utils/layer_Factory.py`, used by actions 2 and 3:

```python
class FeatureLayerFactory:

    @staticmethod
    def create_layer_over_features(
        shape: tuple[int, ...], feature_axis: int, out_features: int, type: Layer_Type,
    ) -> nn.Module | None:
        """A layer that mixes the features of each position of a tensor of *shape* and reads no other
        position: a linear layer when the features are on the last axis, a 1x1 convolution for an
        image (batch, channels, height, width). None for other layouts."""
        in_features = shape[feature_axis]
        if feature_axis == len(shape) - 1:
            return LinearFactory.create_linear(in_features, out_features, type)
        if feature_axis == 1 and len(shape) == 4:
            create = ConvFactory.create_zero_conv if type == Layer_Type.ZERO else ConvFactory.create_eye_conv
            return create(in_features, out_features, kernel_size=1, stride=1, padding=0)
        return None
```

## 6. Action 3: attention weights

### What it adds

Two layers, `query` and `key`, that read what the average reads. The average then weighs the positions by `softmax(query · key / √width)`. That is attention with one head; the layer after the average plays the part of `out`.

- **Start:** the query is zero, so all products are zero and all weights are equal. That is exactly the plain average. The key starts as an identity matrix, so that the query gets a gradient. Nothing is random, so the network that was measured and the network that is applied are the same.
- **Width:** a quarter of the features, at least 2. `AddNeurons` and `DelNeurons` can change it later, and they always change query and key together.

### Where it is offered

At every average that has no query and key yet, when there are at most 1024 positions: attention stores positions × positions numbers per example. An image of 32×32 is exactly at this limit.

### The file

```python
import math
from typing import List

from growingnn.actions.utils.layer_Factory import FeatureLayerFactory
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import LayerShapeAnalyser, ModelStructureEditor, ModuleResolver
from growingnn.utils.fx.position_average import is_plain_position_average
from .action import Action, Layer_Type


class AddAttentionWeights(Action):
    """params: [graph node of the average, query layer, query name, key layer, key name].

    A plain average over positions becomes a weighted one, with weights from the data: attention with
    one head. The query starts at zero, so all weights are equal and the output is kept.
    """

    def _execute(self, traced: TracedModel):
        average_name, query, query_name, key, key_name = self.params
        average = ModuleResolver.find_node(traced.gm, average_name)
        ModelStructureEditor.add_query_and_key_to_position_average(traced.gm, average, query, query_name, key, key_name)

    @staticmethod
    def generate_all_actions(traced: TracedModel) -> List[Action]:
        """One per average over positions that has no query and key yet."""
        gm = traced.gm
        traced.shapes()  # fills the node shape metadata that node_shape reads
        actions: List[Action] = []
        for node in gm.graph.nodes:
            if not is_plain_position_average(node):
                continue
            shape, feature_axis = LayerShapeAnalyser.node_shape(node), node.args[1]
            if math.prod(shape[1:]) // shape[feature_axis] > config.MAX_POSITIONS_FOR_ATTENTION:
                continue
            width = max(config.MIN_ATTENTION_WIDTH, round(shape[feature_axis] * config.ATTENTION_WIDTH_RATIO))
            query = FeatureLayerFactory.create_layer_over_features(shape, feature_axis, width, Layer_Type.ZERO)
            key = FeatureLayerFactory.create_layer_over_features(shape, feature_axis, width, Layer_Type.EYE)
            actions.append(AddAttentionWeights([node.name, query, ModuleResolver.unique_call_module_name("query", gm),
                                                key, ModuleResolver.unique_call_module_name("key", gm)]))
        return actions

    def __str__(self):
        return " ( Add Attention Weights Action: " + str(self.params) + " ) "
```

### What it needs from `utils/fx`

In `graph_editor.py`, class `ModelStructureEditor`:

```python
    @staticmethod
    def add_query_and_key_to_position_average(gm: fx.GraphModule, average: fx.Node, query, query_name: str,
                                              key, key_name: str) -> None:
        """The plain average *average* becomes a weighted one: the new layers *query* and *key* read
        what it averages, and their products give the weights."""
        averaged_node = average.args[0]
        _add_module(gm, query_name, query)
        _add_module(gm, key_name, key)
        query_node = _call_module_after(gm, averaged_node, query_name)
        key_node = _call_module_after(gm, query_node, key_name)
        key_node.args = (averaged_node,)
        average.args = (*average.args, query_node, key_node)
        gm.graph.lint()
        gm.recompile()
```

In `layer_bypass.py`, function `LayerBypassFinder.how_to_delete`, after the check that the module is a layer:

```python
        if any(is_position_average(reader) for reader in node.users):
            return None  # a query or a key: the other one has the same width
```

### Two problems the trial found

| Problem | Cause | Answer in this design |
| --- | --- | --- |
| `DelLayer` was offered for the query alone and crashed | query and key must have the same width | the three lines above |
| `AddNeurons` crashed when query and key had width 1 | the width analysis does not follow an axis of size 1, so it took them for two separate widths | the smallest width is 2; `DelNeurons` does not go below it |

## 7. Registration

In `registry.py`, in the same form as the others:

```python
    if config.ACTIONS_ENABLE_ADD_SEQ_ACTIVATION:
        actions.extend(AddSeqActivationLayer.generate_all_actions(traced))
    if config.ACTIONS_ENABLE_ADD_RES_POSITION_AVERAGE:
        actions.extend(AddResPositionAverageLayer.generate_all_actions(traced))
    if config.ACTIONS_ENABLE_ADD_ATTENTION_WEIGHTS:
        actions.extend(AddAttentionWeights.generate_all_actions(traced))
```

In `core/config.py`: the three switches in `RunningConfig.__init__`, all `True`, the same three in `update_grow_actions`, and the limits at the top of the file:

```python
MAX_POSITIONS_FOR_ATTENTION = 1024  # attention holds positions x positions weights for every example
ATTENTION_WIDTH_RATIO = 0.25  # width of a new query and key, as a part of the features they read
MIN_ATTENTION_WIDTH = 2  # the width analysis never enlarges an axis of size one
```

## 8. What was checked

The numbers below come from a trial before the code was added to `growingnn/`, on the CPU. **Nothing was trained.**

**The three actions on five small starting networks** (the ones from `measurements/probe_reachable_operations.py`), in evaluation and training mode:

| Start | Offered at the start | Largest output change | Parameters, action by action |
| --- | --- | --- | --- |
| embedding → output layer | average | 2.4·10⁻⁷ | 512 → 584 → 620 |
| embedding → linear → output layer | activation, average | 1.2·10⁻⁷ | 584 → 656 → 692 → 693 |
| linear → output layer (vectors) | activation | 0 | 149 → 150 |
| convolution → output layer (images) | activation, average | 6.0·10⁻⁸ | 269 → 341 → 377 |
| Experiment 021 start | average at 3 points | 1.5·10⁻⁷ | 392 → 412 → 432 |

**Random growth.** 50 networks with 12 growing actions each, and 75 networks with 16 actions of every kind, shrinking included:

- No action failed, and no new action changed the output by more than 10⁻⁶ of its size.
- No language model read a later token.
- 28 of 30 and 40 of 45 language models read all 16 tokens at the end. With today's actions, `embedding → output layer` never got past one token. The two numbers are not a fair comparison: here the kind of action was drawn first and then the place, so the new kinds came up more often than in a draw from the whole pool.
- The new kinds add few candidates. After 12 actions there were 0 to 6 for the activation, 0 to 7 for the average and 0 to 5 for the attention weights, in pools of 31 to 863. The other side of this: a search that draws from the whole pool will meet them rarely.

**Larger networks.** A small Qwen-like model is offered the average at its 5 main points and no activation, because it already has them. ResNet-18 and VGG-11 are offered no activation either. MobileNetV2 is offered two, after layers its authors left linear on purpose.

**Existing tests.** The unit tests give the same result in the copy as in the repository: 778 pass, 2 are skipped, 1 fails in both. That one needs a GPU, which was hidden for this check.

**Found while building it.** Three things changed against the trial:

- The check for the main path stopped at every operation without a shape. `chunk` returns a list and has none, so a path around the point through a `chunk` was missed, and the average could have been offered inside a branch. The check now stops only at values known to be sizes.
- A dropout with probability 0 was not recognised as a dropout, so the activation was not offered across it.
- The 75 random networks were grown again with the final code: no failure, no later token read, and the output kept as before. The unit tests now number 866 that pass, 87 of them new. The three actions also keep the output on a GPU.

**Not checked:** training, whether the actions make grown networks better, and the activation rule on the real Hugging Face models (`transformers` does not import in the installed environment).

## 9. Tests and documentation

| Test file | What it must show |
| --- | --- |
| `tests/unit/actions/add_seq_activation_layer_test.py` | output kept in both modes; offered between two layers, also across dropout, BatchNorm, flatten and average pooling; not offered across an activation, a LayerNorm, a max pooling or a sum; not after an embedding; placed after a BatchNorm; deleting it gives back the old network |
| `tests/unit/actions/add_res_position_average_layer_test.py` | output kept; parameters grew; the new layer gets a gradient; a language model does not read later tokens; a classifier reads all positions; nothing offered for vectors or inside a branch; text and images |
| `tests/unit/actions/add_attention_weights_test.py` | output kept; offered once per average; query and key grow and shrink together; `DelLayer` is not offered for them; a copied block keeps the output; not offered above the limit of positions |
| `tests/unit/utils/fx/position_average_test.py` | equal to a loop for earlier and for all positions; with query and key equal to attention written by hand; other lengths than the captured one |
| `graph_analysis_test.py`, `node_analysis_test.py`, `graph_editor_test.py`, `dry_run_test.py` and a new `layer_outputs_test.py` (all in `tests/unit/utils/fx/`) | the new functions on small graphs |

User documentation in `documentation/obsydian/growingNN/`: one new page per action in `Actions/Grow oriented actions/`, links in `Actions/Actions.md`, rows in `Actions/Registry.md`, and the new functions in `Utils/torchFx/`.

## 10. Where this differs from the earlier designs

| Earlier design | Here | Why |
| --- | --- | --- |
| 1: SiLU with a blend number | PReLU with slope 1 | the same idea, already in PyTorch, no new class |
| 1: BatchNorm stops the rule | the rule looks past BatchNorm | layer, BatchNorm, layer is still linear in evaluation (checked) |
| 2: a branch around one point, as its own action | only with the average inside | a branch without the average is close to what `AddResLinearLayer` does |
| 3: two layers, `value` and `out` | one layer | one layer can do the same |
| 3: earlier or all positions left open | decided from the output shape | no new argument for the user |
| 4: query zero, key random | query zero, key identity | nothing random to store |
| 4: the name "Add Scores" | `AddAttentionWeights` | "score" already means the score of a candidate in the search |

## 11. Order of work

Each step works on its own and can be one commit.

1. **Activation.** It needs nothing from the other two.
2. **Average over positions**, with `position_average.py` and its switch.
3. **Attention weights**, with the guard in `layer_bypass.py`.
4. The user documentation, then the experiment below.

## 12. The experiment that is needed

The three actions are on by default, so each one changes how growingnn grows networks. They are listed in `documentation/notes/core-changes-without-an-experiment.md` until an experiment shows that they help.

- **Compare one action at a time:** today's actions; plus activation; plus average; plus attention weights. Nothing else differs, and there are several seeds for each.
- **Use networks of about 380,000 parameters.** In Experiment 018 attention helped at that size (validation loss 2.048 → 1.998, one seed), and did not help at 20,000 to 30,000.
- **Start with fixed action lists**, as in Experiment 024. That script can already pick the new actions by name, without a change in the API.
- **A comparison inside the search needs one API decision first.** `gnn.Actions` can only switch off shrinking and dropout, not a single action.

## 13. Known limits

- **No order among the earlier tokens.** The average and the attention weights see *which* tokens came before, not *where*. In Experiment 018 learned positions helped more than attention did (1.998 → 1.921, one seed). The position table of [design 5](05-position-information.md) is therefore the natural next action.
- **The benefit comes late.** The layer after the average starts at zero, so when attention weights are added before any training, the query gets its first gradient in step 2 and the key in step 3. A short score of a candidate may see no difference.
- **Widening a query and key that are already trained changes the output.** Attention divides by √width, and `AddNeurons` does not correct for that. In the trial the output moved by 23% to 32%.
- **Query and key cannot be deleted alone.** The way back is to delete the whole branch.
- **On images the order matters.** Once the average branch stands right after a convolution, that convolution feeds a sum, and the activation is not offered there any more.
- **Padding counts as tokens.** The average does not know which tokens are padding. With padding at the end of a text, a language model is not affected.
- **One head.** Several heads are a later refinement ([to-do](todo.md)).

## 14. Decisions taken

The code follows these three choices. Each can still be changed later:

1. **PReLU instead of SiLU.** PReLU needs no new class. SiLU is what modern language models use, but it needs its own small module with a blend number.
2. **One layer instead of `value` and `out`.** Less to add and the same abilities, but the branch no longer has all the names known from attention.
3. **Earlier positions only, decided from the output shape.** No new argument. A network that labels every token (one output per token, allowed to read the whole text) would also get the earlier-only version.
