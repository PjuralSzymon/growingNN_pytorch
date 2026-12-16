[[Actions]]

This page is about `growingnn/actions/add_seq_activation_layer.py` and the class `AddSeqActivationLayer`.

It puts an activation after a layer that has none. Two linear layers in a row compute only what one layer can; with an activation between them they can compute more. Enabled when `ACTIONS_ENABLE_ADD_SEQ_ACTIVATION` is true on `RunningConfig` in `growingnn/core/config.py`.

---

## What it adds

`nn.PReLU(init=1.0)`: an activation with one learned slope for negative inputs.

- slope 1 gives back the input, so the network's output is kept exactly. This is the start.
- slope 0 is a ReLU. Training moves the slope.

---

## Where it is offered

After a linear layer or a convolution, when every reader of that layer is a linear layer or a convolution too. `GraphStructureQuery.readers_past_linear_operations` in [[Graph analysis]] finds the readers. It looks past operations that keep the pair linear: dropout, changes of shape, average pooling, BatchNorm.

Not offered:

1. when a reader is anything else: an activation, a LayerNorm, a max pooling, a sum
2. after an embedding, because its table is free and an activation behind it adds nothing

One candidate per layer. When a BatchNorm is the only reader of the layer, the activation goes after the BatchNorm.

---

## Executing actions

`execute` calls `ModelStructureEditor.insert_module_after` from [[Graph editor]] with the new activation. `params` is `[module the activation follows, activation, name]`.

---

## Comparison with the original growingNN paper

The paper does not grow activations on their own. In this repo only `AddSeqConvLayer` brought one, together with a convolution and a BatchNorm.

---

## Known limitations

1. Weight decay pulls the slope towards 0, so towards a ReLU. PyTorch advises against weight decay on this number. Put it in an optimizer group of its own, without weight decay, when that matters.

2. The kind of the activation is fixed. [[Del Layer Action]] can remove it.
