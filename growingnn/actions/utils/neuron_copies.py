"""How ``AddNeurons`` sets up new neurons: as copies of old ones, each with a random change.

1. Every neuron of the layer gets the same number of copies; when that does not come out even, random
   ones get one more. A copy has the weights of its neuron, and whatever reads the layer reads every copy
   with an equal part of the old weight (``layer_output_resize.copy_axis``). So the network computes what
   it did before.
2. Equal copies get equal gradients and stay equal, so they can learn nothing new. So every copy gets a
   random change, *difference* times as long as the weights of its neuron: 0 leaves the copies equal, 0.1
   changes each by 10% of its size. The changes of the copies of one neuron add up to zero, so small ones
   almost cancel out where the copies are read.

``best_difference`` calculates how big the difference should be.
"""

from __future__ import annotations

import torch
import torch.fx as fx

from growingnn.actions.utils.layer_output_resize import copy_axis, copy_features_of_layer_output
from growingnn.utils.fx.op_roles import ParamAxis
from growingnn.utils.fx.width_groups import WidthGroup


class NeuronCopies:
    """The copies that one layer output of *gm* has got, still exact, and the random change of every copy:
    one tensor for every weight that makes the neurons, by its name."""

    def __init__(self, gm: fx.GraphModule, changes: dict[str, torch.Tensor]):
        self.gm = gm
        self.changes = changes

    @classmethod
    def add_to(cls, gm: fx.GraphModule, layer_output: WidthGroup, new_size: int, seed: int | None = None) -> NeuronCopies:
        """Grow *layer_output* of *gm* to *new_size* in place with exact copies of its neurons. The network
        computes what it did before, with two exceptions: a norm over all neurons changes a little when
        only some of them are copied, and queries and keys of an attention that grow together give larger
        scores. The same *seed* gives the same copies and changes."""
        old_size = layer_output.size
        if new_size <= old_size:
            raise ValueError("copying neurons must make the layer output larger")
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        copies = torch.full((old_size,), new_size // old_size)
        copies[torch.randperm(old_size, generator=generator)[:new_size % old_size]] += 1
        copied_from = torch.repeat_interleave(torch.arange(old_size), copies)
        with torch.no_grad():
            changes = changes_of_copies(gm, layer_output, copied_from, generator)
        copy_features_of_layer_output(gm, layer_output, copied_from)
        return cls(gm, changes)

    def make_different(self, difference: float) -> None:
        """Add the change of every copy to its weights, *difference* times as long as its neuron."""
        with torch.no_grad():
            for name, change in self.changes.items():
                self.gm.get_parameter(name).add_(change, alpha=difference)


def changes_of_copies(gm: fx.GraphModule, layer_output: WidthGroup, copied_from: torch.Tensor,
                      generator: torch.Generator | None) -> dict[str, torch.Tensor]:
    """A random change for every copy (copy i is made from the old neuron ``copied_from[i]``), in the new
    shape of every weight that makes the neurons. The changes of the copies of one neuron add up to zero.
    Each is as long as all weights that make the neuron together. A neuron with one copy does not change,
    and neither does a bias."""
    parameters = dict(gm.named_parameters())
    weights = {param: parameters[param.name] for param in sorted(layer_output.producer_params, key=lambda p: (p.name, p.axis))
               if param.name in parameters}
    weights = {param: weight for param, weight in weights.items() if weight.dim() > 1 and weight.dtype.is_floating_point}
    copies = torch.bincount(copied_from)
    random_rows: dict[ParamAxis, torch.Tensor] = {}
    squared_size_of_neuron, squared_size_of_random = torch.zeros(len(copies)), torch.zeros(len(copies))
    for param, weight in weights.items():
        old_rows = weight.movedim(param.axis, 0).flatten(1).float().cpu()
        rows = torch.randn(len(copied_from), old_rows.shape[1], generator=generator)
        mean_of_the_copies = torch.zeros_like(old_rows).index_add_(0, copied_from, rows) / copies[:, None]
        random_rows[param] = rows - mean_of_the_copies[copied_from]
        squared_size_of_neuron += old_rows.square().sum(1)
        squared_size_of_random.index_add_(0, copied_from, random_rows[param].square().sum(1) / copies[copied_from])
    scale = (squared_size_of_neuron / squared_size_of_random.clamp_min(torch.finfo(torch.float32).tiny)).sqrt()
    scale = torch.where(copies > 1, scale, 0.0)[copied_from]

    changes = {}
    for param, weight in weights.items():
        change = (random_rows[param] * scale[:, None]).unflatten(1, weight.movedim(param.axis, 0).shape[1:])
        change = change.movedim(0, param.axis).to(weight.device, weight.dtype)
        for reader in layer_output.absorbers:
            if reader.name == param.name:  # the layer also reads this output, as a residual branch of one layer does
                change = copy_axis(change, reader, layer_output, len(copied_from), copied_from=copied_from)
        changes[param.name] = change
    return changes
