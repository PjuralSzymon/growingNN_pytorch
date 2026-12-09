"""Whether a bridge layer fits between two layers, and what sizes it needs, from activation shapes."""

from __future__ import annotations

import torch.fx as fx
import torch.nn as nn

from growingnn.utils.fx.graph_analysis import GraphConnectivity, GraphStructureQuery, LayerShapeAnalyser
from growingnn.utils.fx.node_analysis import ModuleResolver


class LayerBridgeFinder:
    """From activation shapes, decide if a bridge layer fits and what sizes it needs."""

    @staticmethod
    def linear_feature_dim(shape: tuple[int, ...] | None) -> int | None:
        """Feature dimension from a 2-D (batch, features) shape."""
        if shape is None:
            return None
        if len(shape) != 2:
            return None
        features = int(shape[1])
        return features if features > 0 else None

    @staticmethod
    def conv_channels(shape: tuple[int, ...] | None) -> int | None:
        """Channel dimension from a 4-D (batch, channels, H, W) shape."""
        if shape is None:
            return None
        if len(shape) != 4:
            return None
        channels = int(shape[1])
        return channels if channels > 0 else None

    @staticmethod
    def find_bridge_res_linear_sizes(
        from_output_shape: tuple[int, ...] | None,
        to_output_shape: tuple[int, ...] | None,
        from_feature_axis: int | None,
        to_feature_axis: int | None,
    ) -> tuple[int, int] | None:
        """(in_features, out_features) for a residual nn.Linear from one layer's output to another's.

        nn.Linear works on the last axis, so both layers must create their features there (the
        *feature_axis* arguments) and the two outputs must agree on every other axis.
        """
        source, target = from_output_shape, to_output_shape
        if source is None or target is None or len(source) != len(target) or source[:-1] != target[:-1]:
            return None
        last = len(source) - 1
        if from_feature_axis != last or to_feature_axis != last:
            return None
        return int(source[-1]), int(target[-1])

    @staticmethod
    def find_seq_linear_sizes(
        to_input_shape: tuple[int, ...] | None,
        to_read_axis: int | None,
    ) -> tuple[int, int] | None:
        """(in_features, out_features) for an nn.Linear inserted right before a layer.

        The new layer reads what that layer read and must give it the same back, so both sizes are
        the features the layer reads. They must lie on the last axis, where nn.Linear works:
        (batch, features), (batch, length, features), but not a convolution's channels.
        """
        if to_input_shape is None or to_read_axis != len(to_input_shape) - 1:
            return None
        features = int(to_input_shape[-1])
        return features, features

    @staticmethod
    def find_equal_conv_output_shapes(
        from_output_shape: tuple[int, ...] | None,
        to_output_shape: tuple[int, ...] | None,
    ) -> bool:
        """True when both shapes are 4-D and identical."""
        return (
            from_output_shape is not None
            and to_output_shape is not None
            and len(from_output_shape) == 4
            and from_output_shape == to_output_shape
        )

    @staticmethod
    def find_res_conv_before_linear_sizes(
        conv_output_shape: tuple[int, ...] | None,
        linear_input_shape: tuple[int, ...] | None,
        linear_output_shape: tuple[int, ...] | None,
    ) -> tuple[int, int] | None:
        """(in_channels, out_features) for a residual conv branch from a conv into a linear layer;
        None when the linear input is not a whole number of conv channels."""
        channels = LayerBridgeFinder.conv_channels(conv_output_shape)
        linear_in = LayerBridgeFinder.linear_feature_dim(linear_input_shape)
        linear_out = LayerBridgeFinder.linear_feature_dim(linear_output_shape)
        if channels is None or linear_in is None or linear_out is None or linear_in % channels != 0:
            return None
        return channels, linear_out

    @staticmethod
    def find_seq_conv_bridge_channels(
        from_output_shape: tuple[int, ...] | None,
        to_input_shape: tuple[int, ...] | None,
    ) -> int | None:
        """Channel count for a sequential conv bridge between two 4-D layers."""
        if from_output_shape is None or from_output_shape != to_input_shape:
            return None
        return LayerBridgeFinder.conv_channels(from_output_shape)

    @staticmethod
    def is_seq_conv_before_flatten(
        gm: fx.GraphModule,
        layer_from_id: str,
        layer_to_id: str,
        to_input_shape: tuple[int, ...] | None,
    ) -> bool:
        """True for Conv2d→Linear with a flatten, at least one pool before the flatten, and a 4-D
        value right before it: a sequential conv can then go right before the flatten. Needs the
        shape metadata of a recent :meth:`LayerShapeAnalyser.collect_layer_shapes`."""
        layer_from = ModuleResolver.get_layer_module(layer_from_id, gm)
        layer_to = ModuleResolver.get_layer_module(layer_to_id, gm)
        if not isinstance(layer_from, nn.Conv2d) or not isinstance(layer_to, nn.Linear):
            return False
        if LayerBridgeFinder.linear_feature_dim(to_input_shape) is None:
            return False
        path = GraphConnectivity.path_between_layers(gm, layer_from_id, layer_to_id)
        if path is None:
            return False
        flatten_node = GraphStructureQuery.find_flatten_node_on_path_toward_source(path, gm)
        if flatten_node is None:
            return False
        flatten_index = path.index(flatten_node)
        # The destination must be the first Linear after the flatten.
        for node in path[1:flatten_index]:
            if node.op == "call_module" and isinstance(ModuleResolver.get_layer_module(node, gm), nn.Linear):
                return False
        if not GraphStructureQuery.find_pool_nodes_between_flatten_and_source(path, flatten_node, gm):
            return False
        if flatten_index + 1 >= len(path):
            return False
        shape = LayerShapeAnalyser.node_shape(path[flatten_index + 1])
        return shape is not None and len(shape) == 4

    @staticmethod
    def find_seq_conv_before_flatten_shape(
        gm: fx.GraphModule,
        layer_from_id: str,
        layer_to_id: str,
        to_input_shape: tuple[int, ...] | None,
    ) -> tuple[int, int | tuple[int, ...], int | tuple[int, ...]] | None:
        """(out_channels, kernel_size, padding) of an identity conv right before the flatten that
        keeps the linear layer's input size; the source conv's kernel first, then 1x1. Call only
        when :meth:`is_seq_conv_before_flatten` is True; None when no kernel fits."""
        path = GraphConnectivity.path_between_layers(gm, layer_from_id, layer_to_id)
        flatten_node = GraphStructureQuery.find_flatten_node_on_path_toward_source(path, gm)
        _, channels, height, width = LayerShapeAnalyser.node_shape(path[path.index(flatten_node) + 1])
        linear_in_features = LayerBridgeFinder.linear_feature_dim(to_input_shape)
        source_conv = ModuleResolver.get_layer_module(layer_from_id, gm)
        for kernel_size, padding in LayerBridgeFinder._kernel_padding_candidates(source_conv):
            feature_count = LayerBridgeFinder.get_flatten_feature_count_after_convolution_and_pools(
                channels, height, width, out_channels=channels, kernel_size=kernel_size, stride=1,
                padding=padding, dilation=1, pools_after_insert=[],
            )
            if feature_count is not None and feature_count == linear_in_features:
                return channels, kernel_size, padding
        return None

    @staticmethod
    def _kernel_padding_candidates(source_conv: nn.Conv2d) -> list[tuple]:
        """(kernel_size, padding) pairs to try: the source conv's own, then (1, 0), without repeats."""
        unique, seen = [], set()
        for kernel_size, padding in [(source_conv.kernel_size, source_conv.padding), (1, 0)]:
            key = (LayerBridgeFinder._normalize_to_height_width_pair(kernel_size),
                   LayerBridgeFinder._normalize_to_height_width_pair(padding))
            if key not in seen:
                seen.add(key)
                unique.append((kernel_size, padding))
        return unique

    @staticmethod
    def _normalize_to_height_width_pair(
        value: int | tuple[int, ...] | list[int],
    ) -> tuple[int, int]:
        """Turn an int or (height, width) size into a (height, width) pair for size formulas."""
        if isinstance(value, int):
            return value, value
        return int(value[0]), int(value[1])

    @staticmethod
    def get_convolution_output_height_and_width(
        input_height: int,
        input_width: int,
        kernel_size: int | tuple[int, ...],
        stride: int | tuple[int, ...] = 1,
        padding: int | tuple[int, ...] = 0,
        dilation: int | tuple[int, ...] = 1,
    ) -> tuple[int, int] | None:
        """Return Conv2d output (height, width), or None when the result is invalid."""
        kernel_h, kernel_w = LayerBridgeFinder._normalize_to_height_width_pair(kernel_size)
        stride_h, stride_w = LayerBridgeFinder._normalize_to_height_width_pair(stride)
        pad_h, pad_w = LayerBridgeFinder._normalize_to_height_width_pair(padding)
        dil_h, dil_w = LayerBridgeFinder._normalize_to_height_width_pair(dilation)
        out_h = (input_height + 2 * pad_h - dil_h * (kernel_h - 1) - 1) // stride_h + 1
        out_w = (input_width + 2 * pad_w - dil_w * (kernel_w - 1) - 1) // stride_w + 1
        if out_h < 1 or out_w < 1:
            return None
        return out_h, out_w

    @staticmethod
    def get_flatten_feature_count_after_convolution_and_pools(
        insert_site_channels: int,
        insert_site_height: int,
        insert_site_width: int,
        out_channels: int,
        kernel_size: int | tuple[int, ...],
        stride: int | tuple[int, ...],
        padding: int | tuple[int, ...],
        dilation: int | tuple[int, ...],
        pools_after_insert: list[tuple[str, dict]],
    ) -> int | None:
        """Return C*H*W after a new conv then optional pools before flatten."""
        del insert_site_channels
        spatial = LayerBridgeFinder.get_convolution_output_height_and_width(
            insert_site_height,
            insert_site_width,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
        )
        if spatial is None:
            return None
        height, width = spatial
        channels = out_channels
        for kind, kwargs in pools_after_insert:
            if kind.startswith("adaptive"):
                height, width = LayerBridgeFinder._normalize_to_height_width_pair(
                    kwargs["output_size"],
                )
            else:
                pool_kernel = kwargs["kernel_size"]
                pool_stride = kwargs.get("stride")
                if pool_stride is None:
                    pool_stride = pool_kernel
                spatial = LayerBridgeFinder.get_convolution_output_height_and_width(
                    height,
                    width,
                    pool_kernel,
                    stride=pool_stride,
                    padding=kwargs.get("padding", 0),
                    dilation=kwargs.get("dilation", 1),
                )
                if spatial is None:
                    return None
                height, width = spatial
        return channels * height * width
