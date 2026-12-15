---
name: experiments-turn-off-architecture-pdfs
description: Every experiment script sets DRAW_ARCHITECTURE_PDFS at its top, False unless the user asked for architecture PDFs, so it is always clear whether a run draws them. Use when writing a new experiment script in experiments/, or changing one that does not set it yet.
---

# Experiments turn off architecture PDFs

## The rule

Every experiment script in `experiments/` sets `DRAW_ARCHITECTURE_PDFS` at its top, right after the
imports, before anything trains:

```python
import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`
```

- **False by default.** Write it in every new experiment, even when nobody mentioned PDFs.
- **True only when the user asks** for the architecture PDFs (for a report figure, or to look at
  the grown networks). Then write it as `True` with a comment saying why, so the choice is just as
  visible.
- Never leave the line out to fall back on the library default. The line is there so anyone
  reading the script sees at once whether the run draws PDFs.

## Why

The experiment board and the experiment helpers draw the network as PDF files after every
generation, after every search and for every candidate. Drawing takes time a run does not need,
and it needs the Graphviz program `dot`, which a server or cluster often does not have. On the
Eden cluster, Experiment 014.1 crashed at its first graph for that reason (14 December 2026).
All the data (the board's JSON, histories, summaries) is written whether PDFs are on or off.

## What the setting does

`DRAW_ARCHITECTURE_PDFS` in `growingnn/core/config.py` (default True, so the library keeps
drawing for other users). When it is False, `draw_torch_fx_graph` and `draw_filtered_fx_graph`
in `growingnn/utils/fx_graph_drawer.py` return without drawing, and the board's `save_graphs`
and `save_candidate_graph` skip the work (a candidate then has no `graphPdf`, and the board
says the graph was not saved).

## The public-API exception

Experiments otherwise use growingnn only through `import growingnn as gnn` (skill
`use-public-api`). Importing `growingnn.core.config` for this one line is an exception the user
accepted (14 December 2026). Do not take it as permission to set other config values from an
experiment.
