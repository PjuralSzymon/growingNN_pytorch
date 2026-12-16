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
