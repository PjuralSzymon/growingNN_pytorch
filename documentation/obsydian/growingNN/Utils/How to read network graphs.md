GrowingNN draws a network as a graph of boxes and arrows ([[FX graph drawer]]). The experiment reports and the experiment board use these drawings. This page explains what is in them.

## The basics

- **Follow the arrows from the input to the output.** The input is at the top, or on the left when the drawing goes from left to right, as in the experiment board.
- **A `module` box is a layer of the network.** Most of them have weights. The second line is the layer's name in the model.
- **A `function` box is an operation without weights**, for example an addition or an activation.
- **`weight (...)` is the shape of the layer's weights**, shown for linear and convolution layers. The output comes first:

| Layer | Shape | Example |
| --- | --- | --- |
| Linear | (values out, values in) | `weight (128, 64)` turns 64 values into 128 |
| Convolution over a sequence | (channels out, channels in per group, kernel) | `weight (64, 1, 3)`: 64 channels, each with its own kernel of 3 |
| Convolution over an image | (channels out, channels in per group, kernel height, kernel width) | `weight (16, 3, 3, 3)` turns 3 channels into 16 with a 3 × 3 kernel |

- **Several arrows into one box** mean the operation uses all of them. `add` sums them, `mul` multiplies them value by value.
- **A long arrow around some boxes is a residual connection.** The input of those boxes is added to their result, so the boxes only have to learn a change.
- **Colors** mark the layers a figure is about. The caption of the figure says what they mean. A white box has no special meaning.

## Language models

The drawing below shows three small language models with one block each. A block has two steps: a **mixing step** (colored), the only part that looks at earlier tokens, and a **feed-forward step** (white), which works on each token alone.

![Three language models with one block each: convolution with kernel 3, convolution with kernel 7, and attention with learned positions](/assets/experiments/018-stage2-architectures.png)

> [!CAPTION] Three language models with one block each. Blue: convolution step with kernel 3. Orange: convolution step with kernel 7. Green: attention step. Yellow: learned positions.

The steps are numbered through the whole network: `steps.0` is the mixing step of block 1, `steps.1` its feed-forward step, `steps.2` the mixing step of block 2, and so on. The numbers below are those of this drawing: 1,024 tokens, and 64 values for each token.

### Around the blocks

| Box | What it does |
| --- | --- |
| `embed` | Token embedding: turns each token into a vector of 64 values, the token vector. |
| `position_embed` | Learned positions: one vector for each place in the window, added to the token vector, so the network can tell how far back a token is. |
| `norms.N`, `final_norm` | Normalization before step N and before the output layer. |
| `add` | Residual connection: adds the result of a step to the token vector that went into it. |
| `lm_head` | Output layer: turns the 64 values into a score for each of the 1,024 tokens. |

### Convolution step

It calculates `out_proj(c_proj(x) × conv(b_proj(x) × h_proj(x)))`. This is the gated short convolution of the LFM2 model.

| Box | What it does |
| --- | --- |
| `b_proj`, `h_proj` | Two linear layers. Their results are multiplied, so one decides how much of the other goes into the convolution. |
| `conv` | The convolution over the tokens. With kernel 3 it reads the current token and the 2 before it, with kernel 7 the 6 before it. |
| `c_proj` | A linear layer that is multiplied with the result of the convolution, and so decides how much of it comes out. |
| `out_proj` | A linear layer that writes the result back into the token vector. |
| `transpose`, `slice`, `sym_size` | Help with the shape of the data, without weights. `slice` also makes sure that no token sees a later one. |

### Attention step

| Box | What it does |
| --- | --- |
| `q_proj`, `k_proj`, `v_proj` | Three linear layers that make the query, the key and the value of every token. |
| `scaled_dot_product_attention` | Every token reads all earlier tokens of the window. The better its query matches their keys, the more it takes of their values. |
| `out_proj` | A linear layer that writes the result back into the token vector. |

### Feed-forward step

It calculates `out_proj(silu(gate_proj(x)) × up_proj(x))`, known as SwiGLU.

| Box | What it does |
| --- | --- |
| `gate_proj`, `up_proj` | Two linear layers, from 64 to 128 values. |
| `silu` | The activation function on the result of `gate_proj`. |
| `mul` | Multiplies the two results. |
| `out_proj` | A linear layer that writes the result back into the token vector. |

## Layers added by growing

A layer that an action added gets a name that says where it comes from. A number at the end only keeps the names different.

| Name starts with | Added by |
| --- | --- |
| `res_linear`, `res_conv` | [[Residual Linear Actions]], [[Residual Conv Action]]: a new layer on a new path next to the existing one |
| `seq_linear`, `seq_conv` | [[Sequential Linear Actions]], [[Sequential Conv Action]]: a new layer between two layers |
| `norm` | a new normalization |

A name that ends in `_block_N` belongs to a copy of a part of the network: `conv_block_0` was copied from `conv`.
