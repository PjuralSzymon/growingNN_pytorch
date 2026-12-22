"""Read and draw the grown networks of Experiment 020.

The run files say which actions were chosen, but not what the final network looks like. This script loads
the saved networks and

* writes down every convolution and linear layer of the final image networks, with its output size, and
  which time series networks are drawn, for the report generator, which reads only JSON;
* draws those time series networks with growingnn's own drawing tool, one picture each.

It needs torch, the saved networks and Graphviz, whose program ``dot`` must be on the PATH.

    pipenv run python documentation/website/scripts/generate_experiment_020_networks.py
"""

import json
import sys
from pathlib import Path

import torch
from torch import fx, nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
# The drawing tool is not in the public API; the user asked for pictures in the style of the library.
from growingnn.utils.fx_graph_drawer import draw_filtered_fx_graph  # noqa: E402

RUNS = ROOT / "experiments/output/exp025_results"
NETWORKS = ROOT / "documentation/website/data/experiments/experiment-020-networks.json"
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
IMAGE_SHAPES = {  # part folder, dataset -> (channels, height, width)
    ("exp025_1_images", "mnist"): (1, 28, 28),
    ("exp025_1_images", "fashion_mnist"): (1, 28, 28),
    ("exp025_1_images", "cifar10"): (3, 32, 32),
    ("exp025_3_hard_images", "cifar100"): (3, 32, 32),
}
# Time series where growingnn has a higher mean accuracy than ROCKET; of each the most accurate seed is drawn.
DRAWN_DATASETS = ("Earthquakes", "ToeSegmentation2", "Strawberry")
# Layer of the time series start network -> its output channels (the last layer has one output per class).
SERIES_START_CHANNELS = {"convs.0": 32, "blocks.0.conv": 32, "convs.1": 64, "blocks.1.conv": 64, "convs.2": 128, "blocks.2.conv": 128, "head": 2}
START_COLOR, WIDENED_COLOR, ADDED_COLOR = "#dddddd", "#ffbb78", "#9ec5f4"  # gray, orange, blue


def load(network_file: Path) -> nn.Module:
    # These files were written by our own experiment; loading whole modules needs weights_only=False.
    return torch.load(network_file, weights_only=False, map_location="cpu").eval()


class LayerRecorder:
    """A forward hook that writes down one layer: the size of its output image (0 for a linear layer) and
    its parameters."""

    def __init__(self, name: str, layers: dict) -> None:
        self.name, self.layers = name, layers

    def __call__(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        self.layers[self.name] = {
            "image_size": output.shape[-1] if isinstance(module, nn.Conv2d) else 0,
            "parameters": sum(parameter.numel() for parameter in module.parameters()),
        }


def layers_of(network_file: Path, image_shape: tuple[int, int, int]) -> dict:
    """Layer name -> what LayerRecorder writes down, in the order the image goes through them."""
    network, layers = load(network_file), {}
    for name, module in network.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            module.register_forward_hook(LayerRecorder(name, layers))
    with torch.no_grad():
        network(torch.zeros(2, *image_shape))
    return layers


def color_of(layer_name: str, layer: nn.Module) -> str:
    """The color of a layer: it was in the start network, was widened while the network grew, or was added."""
    if layer_name not in SERIES_START_CHANNELS:
        return ADDED_COLOR
    return START_COLOR if layer.weight.shape[0] == SERIES_START_CHANNELS[layer_name] else WIDENED_COLOR


def draw_network(network: fx.GraphModule, picture: Path) -> None:
    """Draw every step of *network* from left to right; only convolutions and linear layers get a color."""
    layers = {node.name: (str(node.target), network.get_submodule(str(node.target))) for node in network.graph.nodes if node.op == "call_module"}
    colors = {node: color_of(name, layer) for node, (name, layer) in layers.items() if isinstance(layer, (nn.Conv2d, nn.Linear))}
    draw_filtered_fx_graph(network, str(picture.with_suffix("")), fmt=picture.suffix[1:], node_colors=colors)


def most_accurate_run(dataset: str) -> tuple[Path, dict]:
    """The folder and result of the seed with the highest test accuracy, the lowest seed when several are equal."""
    folders = [folder for folder in (RUNS / "exp025_2_time_series").glob(f"{dataset}_seed*") if (folder / "run.json").is_file()]
    results = [(folder, json.loads((folder / "run.json").read_text(encoding="utf-8"))) for folder in folders]
    return max(results, key=lambda pair: (pair[1]["test_accuracy"], -pair[1]["seed"]))


def main() -> None:
    layers = {folder.name: layers_of(folder / "final.pt", image_shape)
              for (part, dataset), image_shape in IMAGE_SHAPES.items()
              for folder in sorted((RUNS / part).glob(f"{dataset}_seed*"))}
    pictures = {}  # drawn run -> its picture
    for dataset in DRAWN_DATASETS:
        folder, result = most_accurate_run(dataset)
        pictures[folder.name] = f"020-network-{dataset.lower()}.svg"
        draw_network(load(folder / "final.pt"), ASSETS / pictures[folder.name])
        print(f"{folder.name}: {result['test_accuracy']:.4f}, drawn as {pictures[folder.name]}")
    NETWORKS.write_text(json.dumps({"layers": layers, "pictures": pictures}, indent=1), encoding="utf-8")
    print(f"wrote {NETWORKS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
