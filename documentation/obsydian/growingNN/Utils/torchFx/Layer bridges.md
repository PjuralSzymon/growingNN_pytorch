[[Torch.fx]]

File: `growingnn/utils/fx/layer_bridges.py`. Class `LayerBridgeFinder`: whether a new layer fits between two layers, and what sizes it needs, from probed activation shapes. Paths come from `GraphConnectivity` in [[Graph analysis]].

| Method | Returns | Caller |
|--------|---------|--------|
| `find_bridge_res_linear_sizes` | `(in_f, out_f)` | `add_res_linear_layer.py` |
| `find_seq_linear_sizes` | `(in_f, out_f)` | `add_seq_linear_layer.py` |
| `find_equal_conv_output_shapes` | bool | `add_res_conv_layer.py` conv→conv |
| `find_res_conv_before_linear_sizes` | `(C, out)` | `add_res_conv_layer.py` conv→linear |
| `find_seq_conv_bridge_channels` | channels | `add_seq_conv_layer.py` conv→conv |
| `is_seq_conv_before_flatten` / `find_seq_conv_before_flatten_shape` | bool / eye shape | `add_seq_conv_layer.py` conv before a flatten |
| `get_convolution_output_height_and_width`, `get_flatten_feature_count_after_convolution_and_pools` | sizes | size formulas for the flatten case |

Divisibility: `find_res_conv_before_linear_sizes` returns None when `linear_in % channels != 0`.

Only 2-D linear and 4-D conv shapes are bridged.
