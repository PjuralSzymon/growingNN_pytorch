This page is about `growingnn/actions/utils/layer_Factory.py`. It builds `nn.Linear` and `nn.Conv2d` (and small `nn.Sequential` stacks) for actions.

### `Layer_Type`

Enum: `ZERO`, `EYE`. See [[Base action and Layer Type]].

### `LinearFactory`

`create_linear(in_features, out_features, type)` dispatches at lines 24 to 32.

`create_zero_linear` sets weight and bias to zero (lines 35 to 38).

`create_eye_linear` builds a near-identity map with `quaziIdentity.fill_with_eye_stretch` from [[Quasi identity]]. Used when `Layer_Type.EYE` is selected for residual linear grow.

`create_linear_with_rescaled_neurons` and `create_linear_with_rescaled_connections` reproject weights when `layer_resize.py` changes `out_features` or `in_features`. They call `get_reshsper` from [[Quasi identity]].

### `ConvFactory`

`create_zero_conv` zero initialises weight and bias (lines 70 to 74).

`create_eye_conv` puts the quasi-identity between channels on the centre tap of the kernel (`quaziIdentity.fill_with_eye_stretch`), zeros elsewhere. Used by sequential conv grow.

`create_zero_conv_before_linear` wraps a zero conv with `AdaptiveMaxPool2d(1)` or `AdaptiveAvgPool2d(1)` depending on `RES_CONV_TO_LINEAR_GLOBAL_POOL_TYPE` in [[Config]], then `Flatten` (lines 95 to 111). Used for conv-to-linear residual skips.

### `FeatureLayerFactory`

`create_layer_over_features(shape, feature_axis, out_features, type)` builds a layer that mixes the features of each position and reads no other position: a linear layer when the features are on the last axis, a 1x1 convolution for an image, None for other layouts. Used by [[Add Res Position Average Action]] and [[Add Attention Weights Action]].
