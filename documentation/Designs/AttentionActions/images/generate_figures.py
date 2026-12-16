"""Draws the before/after figures of the action designs in this folder.

    python documentation/designs/AttentionActions/images/generate_figures.py

Each figure is a list of panels. A panel is a title, boxes and arrows. A box is
(key, x, y, text, kind); an arrow is (from key, to key) or (from key, to key, text).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FOLDER = Path(__file__).parent
HALF_WIDTH = 1.25
HALF_HEIGHT = 0.3
# kind -> (fill colour, edge colour, line width)
KINDS = {
    "old": ("#dbe9f6", "#3b6ea5", 1.2),      # a layer the network already has
    "new": ("#d5f0d5", "#2e8b2e", 2.4),      # a layer the action adds
    "new_op": ("#ffe3b8", "#d07a00", 2.4),   # an operation without weights the action adds
    "op": ("#f3f3f3", "#666666", 1.2),       # an operation without weights that was there
    "join": ("#ffffff", "#222222", 1.6),     # a sum or a product
    "new_join": ("#ffe3b8", "#d07a00", 2.4),
    "data": ("#ffffff", "#999999", 0.8),     # a tensor
    "note": ("none", "none", 0.0),
    "yes": ("none", "none", 0.0),
    "no": ("none", "none", 0.0),
}
TEXT_COLOURS = {"yes": "#2e8b2e", "no": "#c0392b", "note": "#444444"}
SMALL = ("join", "new_join")


def half_size(kind: str, text: str) -> tuple[float, float]:
    if kind in SMALL:
        return 0.32, 0.32
    if kind == "data":
        return max(0.55, 0.085 * max(len(line) for line in text.split("\n")) + 0.2), 0.28 + 0.17 * text.count("\n")
    return max(HALF_WIDTH, 0.085 * max(len(line) for line in text.split("\n")) + 0.25), HALF_HEIGHT + 0.17 * text.count("\n")


def edge_point(centre: tuple[float, float], size: tuple[float, float], towards: tuple[float, float]) -> tuple[float, float]:
    """Where the line from *centre* towards *towards* leaves a box of half-size *size*."""
    dx, dy = towards[0] - centre[0], towards[1] - centre[1]
    if dx == 0 and dy == 0:
        return centre
    scale = min(size[0] / abs(dx) if dx else float("inf"), size[1] / abs(dy) if dy else float("inf"))
    return centre[0] + dx * scale, centre[1] + dy * scale


def draw_panel(axis, title: str, boxes: list[tuple], arrows: list[tuple]) -> None:
    centres, sizes = {}, {}
    for key, x, y, text, kind in boxes:
        fill, edge, width = KINDS[kind]
        size = half_size(kind, text)
        centres[key], sizes[key] = (x, y), size
        if kind not in ("note", "yes", "no"):
            style = "circle,pad=0.02" if kind in SMALL else "round,pad=0.02,rounding_size=0.12"
            axis.add_patch(FancyBboxPatch((x - size[0], y - size[1]), 2 * size[0], 2 * size[1], boxstyle=style,
                                          facecolor=fill, edgecolor=edge, linewidth=width, zorder=2))
        weight = "bold" if kind in ("new", "new_op", "new_join", "yes", "no") else "normal"
        axis.text(x, y, text, ha="center", va="center", fontsize=10.5, zorder=3, fontweight=weight,
                  color=TEXT_COLOURS.get(kind, "#111111"))
    for arrow in arrows:
        start, end = arrow[0], arrow[1]
        a = edge_point(centres[start], sizes[start], centres[end])
        b = edge_point(centres[end], sizes[end], centres[start])
        axis.annotate("", xy=b, xytext=a, zorder=1,
                      arrowprops=dict(arrowstyle="-|>", color="#333333", linewidth=1.3, shrinkA=1, shrinkB=1))
        if len(arrow) > 2:
            axis.text((a[0] + b[0]) / 2 + 0.12, (a[1] + b[1]) / 2, arrow[2], fontsize=9.5, color="#555555",
                      ha="left", va="center", zorder=3)
    axis.set_xlim(min(centres[key][0] - sizes[key][0] for key in centres) - 0.5,
                  max(centres[key][0] + sizes[key][0] for key in centres) + 0.5)
    axis.set_ylim(min(centres[key][1] - sizes[key][1] for key in centres) - 0.4,
                  max(centres[key][1] + sizes[key][1] for key in centres) + 0.4)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title(title, fontsize=12, fontweight="bold")


def draw_figure(name: str, panels: list[tuple], height: float, legend: bool = True) -> None:
    figure, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), height))
    axes = [axes] if len(panels) == 1 else list(axes)
    for axis, (title, boxes, arrows) in zip(axes, panels):
        draw_panel(axis, title, boxes, arrows)
    # the same scale in every panel, so before and after can be compared by eye
    widest = max(axis.get_xlim()[1] - axis.get_xlim()[0] for axis in axes)
    lowest = min(axis.get_ylim()[0] for axis in axes)
    highest = max(axis.get_ylim()[1] for axis in axes)
    for axis in axes:
        middle = sum(axis.get_xlim()) / 2
        axis.set_xlim(middle - widest / 2, middle + widest / 2)
        axis.set_ylim(lowest, highest)
    if legend:
        figure.text(0.5, 0.01, "blue: already in the network      green: layer added by the action      "
                               "orange: operation added by the action", ha="center", fontsize=9.5, color="#444444")
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(FOLDER / f"{name}.png", dpi=130)
    plt.close(figure)


# 01 Activation function ---------------------------------------------------------------------------

def activation_before_after() -> None:
    before = ("Before", [("in", 0, 4, "x", "data"), ("a", 0, 3, "linear A", "old"), ("b", 0, 1, "linear B", "old"),
                         ("out", 0, 0, "y", "data")],
              [("in", "a"), ("a", "b", "two linear layers in a row\n= one linear layer"), ("b", "out")])
    after = ("After: Add Activation", [("in", 0, 4, "x", "data"), ("a", 0, 3, "linear A", "old"),
                                       ("f", 0, 2, "SiLU (blend starts at 0)", "new_op"), ("b", 0, 1, "linear B", "old"),
                                       ("out", 0, 0, "y", "data")],
             [("in", "a"), ("a", "f"), ("f", "b"), ("b", "out")])
    draw_figure("01-activation-before-after", [before, after], 5.2)


def activation_where() -> None:
    boxes = [
        ("e", 0, 9, "embedding", "old"), ("l1", 0, 7.6, "linear 1", "old"), ("l2", 0, 6.2, "linear 2", "old"),
        ("act", 0, 5.2, "SiLU", "op"), ("l3", 0, 4.2, "linear 3", "old"), ("sum", 0, 3.0, "+", "join"),
        ("l4", 0, 1.8, "linear 4", "old"), ("head", 0, 0.4, "output layer", "old"),
        ("n0", 4.6, 8.3, "no: an embedding is a table,\nit can already hold any values", "no"),
        ("n1", 4.6, 6.9, "YES: two layers in a row", "yes"),
        ("n2", 4.6, 5.2, "no: an activation is already here", "no"),
        ("n3", 4.6, 3.6, "no: this layer writes into a sum", "no"),
        ("n4", 4.6, 1.1, "YES: two layers in a row", "yes"),
        ("n5", 4.6, -0.3, "no: after the output layer", "no"),
        ("skip", -3.2, 5.2, "skip", "note"),
    ]
    arrows = [("e", "l1"), ("l1", "l2"), ("l2", "act"), ("act", "l3"), ("l3", "sum"), ("sum", "l4"), ("l4", "head")]
    figure, axis = plt.subplots(figsize=(8.6, 8.4))
    draw_panel(axis, "Where Add Activation is offered", boxes, arrows)
    axis.annotate("", xy=(-0.32, 3.0), xytext=(-1.25, 9), zorder=1,
                  arrowprops=dict(arrowstyle="-|>", color="#333333", linewidth=1.3, connectionstyle="arc3,rad=0.55"))
    axis.set_xlim(-4.2, 8.2)
    figure.tight_layout()
    figure.savefig(FOLDER / "01-activation-where.png", dpi=130)
    plt.close(figure)


# 02 Branch around one point -----------------------------------------------------------------------

def branch_today_and_new() -> None:
    today = ("Today: residual layer from A into B",
             [("a", 0, 5, "layer A", "old"), ("b", 0, 3, "layer B", "old"), ("r", 3.3, 4, "new layer R", "new"),
              ("sum", 0, 1.8, "+", "new_join"), ("c", 0, 0.6, "layer C", "old"),
              ("t", 1.7, -0.5, "result: B(A) + R(A)\nevery input of the sum went through a layer", "note")],
             [("a", "b"), ("a", "r"), ("b", "sum"), ("r", "sum"), ("sum", "c")])
    new = ("New: branch around one point",
           [("a", 0, 5, "layer A", "old"), ("in", 3.3, 4.2, "in", "new"), ("out", 3.3, 2.8, "out (starts at zero)", "new"),
            ("sum", 0, 1.8, "+", "new_join"), ("c", 0, 0.6, "layer C", "old"),
            ("t", 1.7, -0.5, "result: x + out(in(x))\nx itself goes into the sum, untouched", "note")],
           [("a", "sum", "x"), ("a", "in"), ("in", "out"), ("out", "sum"), ("sum", "c")])
    draw_figure("02-branch-today-and-new", [today, new], 6.0)


def branch_before_after() -> None:
    before = ("Before", [("e", 0, 6, "embedding", "old"), ("head", 0, 0.6, "output layer", "old")], [("e", "head", "x")])
    after = ("After: Add Branch",
             [("e", 0, 6, "embedding", "old"), ("in", 3.3, 5, "in", "new"),
              ("out", 3.3, 2.6, "out (starts at zero)", "new"), ("sum", 0, 1.7, "+", "new_join"),
              ("head", 0, 0.6, "output layer", "old")],
             [("e", "sum", "x"), ("e", "in"), ("in", "out"), ("out", "sum"), ("sum", "head")])
    again = ("Then: Add Activation (its only place)",
             [("e", 0, 6, "embedding", "old"), ("in", 3.3, 5, "in", "old"), ("f", 3.3, 3.8, "SiLU", "new_op"),
              ("out", 3.3, 2.6, "out", "old"), ("sum", 0, 1.7, "+", "join"),
              ("head", 0, 0.6, "output layer", "old")],
             [("e", "sum", "x"), ("e", "in"), ("in", "f"), ("f", "out"), ("out", "sum"), ("sum", "head")])
    draw_figure("02-branch-before-after", [before, after, again], 6.2)


# 03 Average over positions ------------------------------------------------------------------------

def average_what_it_is() -> None:
    sum_point = ("A sum point: joins two branches",
                 [("a", -1.5, 3, "branch 1\ntoken 3", "data"), ("b", 1.5, 3, "branch 2\ntoken 3", "data"),
                  ("sum", 0, 1.5, "+", "join"), ("y", 0, 0.2, "token 3", "data"),
                  ("t", 0, -0.8, "same token, two branches.\nNo token reads another token.", "note")],
                 [("a", "sum"), ("b", "sum"), ("sum", "y")])
    average = ("Average over positions: one branch, tokens mix",
               [("x1", -3, 3, "token 1", "data"), ("x2", -1, 3, "token 2", "data"), ("x3", 1, 3, "token 3", "data"),
                ("x4", 3, 3, "token 4", "data"),
                ("y1", -3, 0.6, "token 1", "data"), ("y2", -1, 0.6, "token 2", "data"), ("y3", 1, 0.6, "token 3", "data"),
                ("y4", 3, 0.6, "token 4", "data"),
                ("t", 0, -0.6, "new token 3 = (token 1 + token 2 + token 3) / 3\nnever a later token", "note")],
               [("x1", "y1"), ("x1", "y2"), ("x2", "y2"), ("x1", "y3", "1/3"), ("x2", "y3", "1/3"), ("x3", "y3", "1/3"),
                ("x1", "y4"), ("x2", "y4"), ("x3", "y4"), ("x4", "y4")])
    draw_figure("03-average-what-it-is", [sum_point, average], 5.0, legend=False)


def average_before_after() -> None:
    before = ("Before", [("e", 0, 6, "embedding", "old"), ("head", 0, 0.6, "output layer", "old"),
                         ("t", 0, -0.3, "each token sees only itself", "note")], [("e", "head", "x")])
    after = ("After: Add Branch, kind context",
             [("e", 0, 6, "embedding", "old"), ("v", 3.3, 5, "value", "new"),
              ("m", 3.3, 3.8, "average of earlier positions", "new_op"),
              ("out", 3.3, 2.6, "out (starts at zero)", "new"), ("sum", 0, 1.7, "+", "new_join"),
              ("head", 0, 0.6, "output layer", "old"), ("t", 1.5, -0.3, "each token can see every earlier token", "note")],
             [("e", "sum", "x"), ("e", "v"), ("v", "m"), ("m", "out"), ("out", "sum"), ("sum", "head")])
    draw_figure("03-average-before-after", [before, after], 6.4)


# 04 Scores ----------------------------------------------------------------------------------------

def scores_weights() -> None:
    plain = ("Before: plain average (equal weights)",
             [("x1", -2.4, 3, "the", "data"), ("x2", 0, 3, "cat", "data"), ("x3", 2.4, 3, "sat", "data"),
              ("y", 2.4, 0.6, "sat", "data"), ("t", 0, -0.4, "weights are fixed: 1 / number of tokens", "note")],
             [("x1", "y", "1/3"), ("x2", "y", "1/3"), ("x3", "y", "1/3")])
    weighted = ("After training: weights from the data",
                [("x1", -2.4, 3, "the", "data"), ("x2", 0, 3, "cat", "data"), ("x3", 2.4, 3, "sat", "data"),
                 ("y", 2.4, 0.6, "sat", "data"),
                 ("t", 0, -0.4, "weight = softmax( query(sat) · key(token) )\nright after the action: still 1/3 each", "note")],
                [("x1", "y", "0.1"), ("x2", "y", "0.7"), ("x3", "y", "0.2")])
    draw_figure("04-scores-weights", [plain, weighted], 4.8, legend=False)


def scores_before_after() -> None:
    before = ("Before: a context branch",
              [("x", 0, 6, "x (the stream)", "data"), ("v", 3.4, 5, "value", "old"),
               ("m", 3.4, 3.4, "average of earlier positions", "op"), ("out", 3.4, 2.2, "out", "old"),
               ("sum", 0, 1.2, "+", "join")],
              [("x", "sum"), ("x", "v"), ("v", "m"), ("m", "out"), ("out", "sum")])
    after = ("After: Add Scores",
             [("x", 0, 6, "x (the stream)", "data"), ("q", 1.5, 4.8, "query\n(zero)", "new"), ("k", 4.5, 4.8, "key", "new"),
              ("v", 7.5, 4.8, "value", "old"), ("m", 4.5, 3.2, "weighted average of earlier positions", "new_op"),
              ("out", 4.5, 2.0, "out", "old"), ("sum", 0, 1.0, "+", "join")],
             [("x", "sum"), ("x", "q"), ("x", "k"), ("x", "v"), ("q", "m"), ("k", "m"), ("v", "m"), ("m", "out"),
              ("out", "sum")])
    draw_figure("04-scores-before-after", [before, after], 6.0)


# 05 Position information --------------------------------------------------------------------------

def positions_before_after() -> None:
    before = ("Before", [("t", 0, 4, "tokens", "data"), ("e", 0, 2.8, "embedding", "old"), ("r", 0, 0.6, "rest of the network", "old")],
              [("t", "e"), ("e", "r")])
    tokens = ("After, on tokens",
              [("t", 0, 4, "tokens", "data"), ("e", 0, 2.8, "embedding", "old"),
               ("p", 4.3, 2.8, "one learned vector\nper position (zeros)", "new"),
               ("sum", 0, 1.6, "+", "new_join"), ("r", 0, 0.6, "rest of the network", "old")],
              [("t", "e"), ("e", "sum"), ("p", "sum"), ("sum", "r")])
    images = ("After, on images",
              [("t", 0, 4, "image", "data"), ("e", 0, 2.8, "first convolution", "old"),
               ("p", 4.3, 2.8, "one learned vector\nper pixel (zeros)", "new"),
               ("sum", 0, 1.6, "+", "new_join"), ("r", 0, 0.6, "rest of the network", "old")],
              [("t", "e"), ("e", "sum"), ("p", "sum"), ("sum", "r")])
    draw_figure("05-positions-before-after", [before, tokens, images], 5.0)


# 06 Gate ------------------------------------------------------------------------------------------

def gate_before_after() -> None:
    before = ("Before: a feed-forward branch",
              [("x", 0, 6, "x (the stream)", "data"), ("in", 3.3, 5, "in", "old"), ("f", 3.3, 3.9, "SiLU", "op"),
               ("out", 3.3, 2.0, "out", "old"), ("sum", 0, 1.0, "+", "join")],
              [("x", "sum"), ("x", "in"), ("in", "f"), ("f", "out"), ("out", "sum")])
    after = ("After: Add Gate",
             [("x", 0, 6, "x (the stream)", "data"), ("in", 3.0, 5, "in", "old"), ("f", 3.0, 3.9, "SiLU", "op"),
              ("g", 6.4, 5, "gate layer (zero)", "new"), ("one", 6.4, 3.9, "1 + gate", "new_op"),
              ("mul", 3.0, 2.9, "×", "new_join"), ("out", 3.0, 1.9, "out", "old"), ("sum", 0, 1.0, "+", "join")],
             [("x", "sum"), ("x", "in"), ("x", "g"), ("in", "f"), ("g", "one"), ("f", "mul"), ("one", "mul"),
              ("mul", "out"), ("out", "sum")])
    draw_figure("06-gate-before-after", [before, after], 6.0)


def main() -> None:
    activation_before_after()
    activation_where()
    branch_today_and_new()
    branch_before_after()
    average_what_it_is()
    average_before_after()
    scores_weights()
    scores_before_after()
    positions_before_after()
    gate_before_after()


if __name__ == "__main__":
    main()
