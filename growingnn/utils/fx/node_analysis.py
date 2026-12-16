"""Per-node queries: module resolution and type checks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fx as fx


NORM_TYPES = (
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
    nn.SyncBatchNorm, nn.GroupNorm, nn.LayerNorm,
    nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
)
WEIGHTED_LAYER_TYPES = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)

_ACTIVATION_FUNCTIONS = {F.relu, torch.relu, F.gelu, F.silu, F.leaky_relu, F.elu, torch.tanh, torch.sigmoid}
_ACTIVATION_METHODS = {"relu", "gelu", "tanh", "sigmoid"}
_ACTIVATION_MODULES = (nn.ReLU, nn.GELU, nn.SiLU, nn.LeakyReLU, nn.ELU, nn.Tanh, nn.Sigmoid)
_SHAPE_ONLY_FUNCTIONS = {torch.flatten, torch.reshape, torch.permute, torch.transpose, torch.squeeze,
                         torch.unsqueeze, torch.ops.aten.view.default}
_SHAPE_ONLY_METHODS = {"flatten", "reshape", "view", "permute", "transpose", "contiguous"}
_BATCH_NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
_DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout)
# Parameter-free ops that are positively homogeneous: scaling their input scales their output.
_SCALE_KEEPING_FUNCTIONS = {F.relu, torch.relu, F.dropout, F.dropout2d, F.max_pool2d, F.avg_pool2d}
_SCALE_KEEPING_MODULES = (nn.ReLU, nn.Dropout, nn.Dropout2d, nn.Identity, nn.MaxPool2d, nn.AvgPool2d)


class ModuleResolver:
    """Resolve, find, and generate names for submodules inside an FX GraphModule."""

    @staticmethod
    def get_layer_module(target: fx.Node | str, gm: nn.Module | fx.GraphModule) -> nn.Module | None:
        """Resolve a submodule by FX node or dotted path. Returns None when the path does not exist."""
        name = target.target if isinstance(target, fx.Node) else target
        try:
            return gm.get_submodule(str(name))
        except AttributeError:
            return None

    @staticmethod
    def find_call_module(nodes, target_name: str) -> fx.Node:
        """Return the first call_module node whose target matches *target_name*."""
        for n in nodes:
            if n.op == "call_module" and n.target == target_name:
                return n
        available = sorted({n.target for n in nodes if n.op == "call_module"})
        raise ValueError(
            f"No call_module node with target {target_name!r}. "
            f"Available call_module targets: {available}"
        )

    @staticmethod
    def find_node(gm: fx.GraphModule, name: str) -> fx.Node:
        """The node called *name* in the graph. ValueError when it is not there any more."""
        node = next((node for node in gm.graph.nodes if node.name == name), None)
        if node is None:
            raise ValueError(f"No node {name!r} in the graph")
        return node

    @staticmethod
    def unique_call_module_name(base: str, model: nn.Module | fx.GraphModule) -> str:
        """Pick a non-colliding call_module target name derived from *base*."""
        names: set[str] = set(model._modules.keys())
        if isinstance(model, fx.GraphModule):
            names |= {str(n.target) for n in model.graph.nodes if n.op == "call_module"}

        suffixes: list[int] = []
        for n in names:
            if n == base:
                suffixes.append(0)
            elif n.startswith(base + "_"):
                rest = n[len(base) + 1:]
                if rest.isdigit():
                    suffixes.append(int(rest))

        if not suffixes:
            return base + "_0"
        return base + "_" + str(max(suffixes) + 1)


class NodeTypeChecker:
    """Boolean queries about a single FX node's role in the graph."""

    @staticmethod
    def is_activation(node: fx.Node, gm: fx.GraphModule) -> bool:
        """True for an elementwise activation (ReLU, GELU, tanh, ...) applied to one input."""
        if len(node.all_input_nodes) != 1:
            return False
        if node.op == "call_function":
            return node.target in _ACTIVATION_FUNCTIONS
        if node.op == "call_method":
            return node.target in _ACTIVATION_METHODS
        if node.op == "call_module":
            return isinstance(gm.get_submodule(str(node.target)), _ACTIVATION_MODULES)
        return False

    @staticmethod
    def is_normalization(node: fx.Node, gm: fx.GraphModule) -> bool:
        """True for a call of a normalization module (BatchNorm, LayerNorm, GroupNorm, ...)."""
        return node.op == "call_module" and isinstance(ModuleResolver.get_layer_module(node, gm), NORM_TYPES)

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

    @staticmethod
    def is_scale_keeping_function(node: fx.Node) -> bool:
        """True for a parameter-free function whose output scales with its first input (ReLU,
        dropout, pooling)."""
        return node.op == "call_function" and node.target in _SCALE_KEEPING_FUNCTIONS

    @staticmethod
    def is_scale_keeping_module(module: nn.Module) -> bool:
        """True for a parameter-free module whose output scales with its input."""
        return isinstance(module, _SCALE_KEEPING_MODULES)

    @staticmethod
    def is_flatten_node(node: fx.Node, gm: fx.GraphModule) -> bool:
        """True when the node is a method, module, or function flatten site."""
        if node.op == "call_method" and node.target == "flatten":
            return True
        if node.op == "call_function" and node.target is torch.flatten:
            return True
        if node.op == "call_module":
            module = ModuleResolver.get_layer_module(node, gm)
            return isinstance(module, nn.Flatten)
        return False

    @staticmethod
    def is_pool_node(node: fx.Node, gm: fx.GraphModule) -> bool:
        """True when the node is a functional or module 2-D pooling site."""
        return NodeTypeChecker.two_d_pool_kind(node, gm) is not None

    @staticmethod
    def two_d_pool_kind(node: fx.Node, gm: fx.GraphModule) -> str | None:
        """Return windowed_max/windowed_avg/adaptive_max/adaptive_avg, else None."""
        if node.op == "call_function":
            if node.target is F.max_pool2d:
                return "windowed_max"
            if node.target is F.avg_pool2d:
                return "windowed_avg"
            if node.target is F.adaptive_max_pool2d:
                return "adaptive_max"
            if node.target is F.adaptive_avg_pool2d:
                return "adaptive_avg"
            return None
        if node.op != "call_module":
            return None
        module = ModuleResolver.get_layer_module(node, gm)
        if isinstance(module, nn.MaxPool2d):
            return "windowed_max"
        if isinstance(module, nn.AvgPool2d):
            return "windowed_avg"
        if isinstance(module, nn.AdaptiveMaxPool2d):
            return "adaptive_max"
        if isinstance(module, nn.AdaptiveAvgPool2d):
            return "adaptive_avg"
        return None


# Inputs tried when the activation shape a module receives is not known.
_GENERIC_SHAPES = ((2, 16), (2, 4, 16), (2, 4, 8, 8), (2, 4, 4, 4, 4))


def acts_as_dropout(module: nn.Module | None, shape: tuple[int, ...] | None = None) -> bool:
    """True for a module that passes its input through unchanged in evaluation mode and changes it
    at random in training mode, whatever its class is called. *shape* is the input it receives;
    without it a few small inputs of different ranks are tried."""
    if module is None or any(p.requires_grad for p in module.parameters()):
        return False
    return any(_is_identity_only_in_evaluation(module, example_shape)
               for example_shape in ((shape,) if shape else _GENERIC_SHAPES))


def acts_as_dense_layer(weight: torch.Tensor) -> bool:
    """True for a layer whose output-creating weight is a matrix: every output feature mixes every
    input feature (``nn.Linear``, GPT-2's ``Conv1D``, a home-made dense layer)."""
    return weight.dim() == 2


def acts_as_convolution(weight: torch.Tensor) -> bool:
    """True for a layer whose output-creating weight has three or more axes: one kernel per output
    channel slides over one or more spatial axes (``nn.Conv1d/2d/3d``, whatever the class is
    called)."""
    return weight.dim() >= 3


CONVOLUTION_SETTINGS = ("stride", "padding", "dilation", "groups")


def function_argument_index(node: fx.Node, name: str) -> int | None:
    """Position of argument *name* in the signature of the operation *node* calls, or None when the
    operation has no such argument (or no signature)."""
    schema = getattr(node.target, "_schema", None)
    names = [argument.name for argument in schema.arguments] if schema is not None else []
    return names.index(name) if name in names else None


def function_argument(node: fx.Node, name: str):
    """Argument *name* of the operation call *node*, from its arguments or keyword arguments, or the
    signature's default when the call leaves it out."""
    index = function_argument_index(node, name)
    if index is None:
        raise ValueError(f"{node.target} has no argument {name}")
    if index < len(node.args):
        return node.args[index]
    if name in node.kwargs:
        return node.kwargs[name]
    return node.target._schema.arguments[index].default_value


def _is_convolution_call(node: fx.Node) -> bool:
    """An operation call whose signature takes a weight and the convolution settings (any
    ``aten.conv*`` or ``aten.convolution`` variant), and is not transposed."""
    if node.op != "call_function" or any(function_argument_index(node, name) is None
                                         for name in ("weight", *CONVOLUTION_SETTINGS)):
        return False
    if function_argument_index(node, "transposed") is not None:
        return not function_argument(node, "transposed")
    return function_argument_index(node, "output_padding") is None  # conv_transpose* take output_padding


def convolution_nodes(gm: fx.GraphModule) -> dict[str, fx.Node]:
    """Every convolution of *gm* by name: calls of ``nn.Conv1d/2d/3d`` (named by the module path)
    and ``F.conv*`` calls that take a parameter as the weight (named by the weight's owner, as
    ``F.conv1d(x, self.conv.weight)`` is named ``conv``). Transposed convolutions and weights that
    are reshaped first are left out."""
    found = {}
    for node in gm.graph.nodes:
        if node.op == "call_module":
            module = gm.get_submodule(str(node.target))
            if isinstance(module, nn.modules.conv._ConvNd) and not module.transposed:
                found[str(node.target)] = node
        elif _is_convolution_call(node):
            weight = function_argument(node, "weight")
            if isinstance(weight, fx.Node) and weight.op == "get_attr":
                found[str(weight.target).rpartition(".")[0]] = node
    return found


def convolution_weight_name(node: fx.Node) -> str:
    """The parameter name of a convolution node's weight (see :func:`convolution_nodes`)."""
    return f"{node.target}.weight" if node.op == "call_module" else str(function_argument(node, "weight").target)


def convolution_setting(gm: fx.GraphModule, node: fx.Node, setting: str):
    """A convolution node's stride, padding or dilation (one value per spatial axis, or a padding
    string such as ``"same"``) or groups (an int), whether the model calls the module or the
    function."""
    if node.op == "call_module":
        value = getattr(gm.get_submodule(str(node.target)), setting)
    else:
        value = function_argument(node, setting)
    if setting == "groups" or isinstance(value, str):
        return value if isinstance(value, str) else int(value)
    values = [int(v) for v in value] if isinstance(value, (list, tuple)) else [int(value)]
    spatial_axes = gm.get_parameter(convolution_weight_name(node)).dim() - 2
    return tuple(values * spatial_axes if len(values) == 1 else values)


def _is_identity_only_in_evaluation(module: nn.Module, shape: tuple[int, ...]) -> bool:
    was_training = module.training
    example = torch.rand(shape) + 0.5
    try:
        with torch.no_grad():
            module.eval()
            if not torch.equal(module(example), example):
                return False
            module.train()
            return not torch.equal(module(example), example)
    except Exception:  # noqa: BLE001 - a module that cannot take this input is not a dropout
        return False
    finally:
        module.train(was_training)
