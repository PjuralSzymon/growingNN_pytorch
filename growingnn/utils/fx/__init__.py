"""General-purpose torch.fx utilities for graph inspection and mutation."""

from growingnn.utils.fx.node_analysis import ModuleResolver, NodeTypeChecker
from growingnn.utils.fx.graph_analysis import (
    ModuleClassifier,
    GraphStructureQuery,
    GraphConnectivity,
    LayerShapeAnalyser,
)
from growingnn.utils.fx.layer_bridges import LayerBridgeFinder
from growingnn.utils.fx.layer_bypass import LayerBypassFinder, ModuleDeletion
from growingnn.utils.fx.graph_editor import ModelStructureEditor
