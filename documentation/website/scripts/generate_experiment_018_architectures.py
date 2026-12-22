"""Draw the networks of Experiment 018 with the project's own graph drawer.

The networks are built by the experiment script itself (``experiments/exp021_tinystories_growth_settings.py``)
and read as ``train_generations`` reads them, so the drawings show exactly what was trained. The step
that reads earlier tokens is colored: blue for a convolution with kernel 3, orange for kernel 7, green
for causal attention, yellow for the learned positions.

The images:

* ``018-stage2-network-<name>.png``: each whole network (six blocks, about 110 nodes, a very tall image).
* ``018-stage2-architectures.png``: the report's figure, the three kinds of block the four networks are
  made of, each drawn as a network with that one block.
* ``018-stage1-fixed-network-block.png``: the first of those alone, the block of stage 1's fixed network.
* ``018-stage3-starting-networks.png``: the three whole networks that the growth runs start from.

It needs torch and graphviz, so it is separate from the report generator, which reads only run files.
The drawer is not in the public API yet, so it is imported from ``growingnn.utils``.

    pipenv run python documentation/website/scripts/generate_experiment_018_architectures.py
"""

import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
from experiments.exp021_tinystories_growth_settings import (  # noqa: E402
    ATTENTION_BLOCK, BLOCK, NETWORKS, SEQUENCE_LENGTH, SIX_BLOCKS, GrowableLFM)
from growingnn.utils.fx_graph_drawer import draw_filtered_fx_graph  # noqa: E402

ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
STAGE_2_NETWORKS = ("six_blocks_kernel3", "six_blocks_kernel7", "six_blocks_attention",
                    "six_blocks_attention_positions")
KERNEL_3, KERNEL_7, ATTENTION, POSITIONS = "#aecdf2", "#f7c3ad", "#a9e3cc", "#f8dc9a"
# The report's figure: title -> the network with one block of that kind.
BLOCK_KINDS = {
    "Convolution block, kernel 3": {**SIX_BLOCKS, "steps": BLOCK},
    "Convolution block, kernel 7": {**SIX_BLOCKS, "steps": BLOCK, "kernel_size": 7},
    "Attention block, learned positions": {**SIX_BLOCKS, "steps": ATTENTION_BLOCK, "positions": True},
}
# The starting networks of the growth runs, drawn whole: title -> name in the experiment script.
STARTING_NETWORKS = {
    "Width 4, convolution": "width4",
    "Width 4, with attention": "width4_attention_positions",
    "Width 8, convolution": "width8",
}
TITLE_HEIGHT, GAP = 70, 60


def node_colors(captured, network: dict) -> dict[str, str]:
    """Node name -> fill color for every layer of a step that reads earlier tokens."""
    convolution = KERNEL_7 if network.get("kernel_size") == 7 else KERNEL_3
    step_colors = {"conv": convolution, "attention": ATTENTION}
    colors = {}
    for node in captured.gm.graph.nodes:
        target = str(node.target)
        if node.op == "call_module" and target.startswith("steps."):
            color = step_colors.get(network["steps"][int(target.split(".")[1])])
            if color:
                colors[node.name] = color
        elif node.op == "call_module" and target == "position_embed":
            colors[node.name] = POSITIONS
        elif node.op == "call_function" and "scaled_dot_product_attention" in target:
            colors[node.name] = ATTENTION
    return colors


def draw(network: dict, path: Path) -> Image.Image:
    captured = gnn.capture_model(GrowableLFM(**network), (1, SEQUENCE_LENGTH), torch.long)
    draw_filtered_fx_graph(captured.gm, str(path.with_suffix("")), fmt="png",
                           node_colors=node_colors(captured, network), rankdir="TB")
    return Image.open(path).convert("RGB")


def side_by_side(images: dict[str, Image.Image]) -> Image.Image:
    """The drawings next to each other, each under its title."""
    font = ImageFont.truetype("arial.ttf", 26)
    width = sum(image.width for image in images.values()) + GAP * (len(images) - 1)
    sheet = Image.new("RGB", (width, TITLE_HEIGHT + max(image.height for image in images.values())), "white")
    pen, left = ImageDraw.Draw(sheet), 0
    for title, image in images.items():
        pen.text((left + image.width / 2, TITLE_HEIGHT / 2), title, fill="black", font=font, anchor="mm")
        sheet.paste(image, (left, TITLE_HEIGHT))
        left += image.width + GAP
    return sheet


def main() -> None:
    for name in STAGE_2_NETWORKS:
        image = draw(NETWORKS[name], ASSETS / f"018-stage2-network-{name}.png")
        print(f"{name}: {image.width} x {image.height}")
    part = ASSETS / "018-architectures-part.png"
    blocks = {title: draw(network, part) for title, network in BLOCK_KINDS.items()}
    starts = {title: draw(NETWORKS[name], part) for title, name in STARTING_NETWORKS.items()}
    part.unlink()
    for name, images in (("018-stage2-architectures.png", blocks), ("018-stage3-starting-networks.png", starts)):
        figure = side_by_side(images)
        figure.save(ASSETS / name)
        print(f"{name}: {figure.width} x {figure.height}")
    # Stage 1's fixed network is six of the first kind of block.
    blocks[next(iter(blocks))].save(ASSETS / "018-stage1-fixed-network-block.png")


if __name__ == "__main__":
    main()
