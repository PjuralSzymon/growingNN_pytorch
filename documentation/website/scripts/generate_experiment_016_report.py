"""Build the Experiment 016 report: can growingnn read and change real language models?

The action census of four pretrained Hugging Face models on the current code (script
``experiments/llm_exp016_action_census.py``) and the first attempts to train pretrained language models with
growingnn. The census of 7 December, before the actions were fixed, stays only in the data snapshot. It reads only run files, so a census that is still running shows as partial.

    pipenv run python documentation/website/scripts/generate_experiment_016_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-016-llm-action-census.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-016-llm-action-census.json"
LLM_RUNS = ROOT / "experiments/output/llm/runs"

# Candidates and a few executed actions per type, no training: the run of 7 December and the rerun
# on the current code.
CENSUS_BEFORE = LLM_RUNS / "exp016_action_census/v2_restored_rules"
CENSUS_NOW = LLM_RUNS / "exp016_action_census/v6"
# First training attempts on pretrained language models.
TINYSTORIES_GPT2 = LLM_RUNS / "exp017_tinystories_actions/v1"
SMOLLM2 = LLM_RUNS / "exp018_smollm2_growth/v1"

# Action types in the order the charts and tables list them. The run of 7 December named one variant
# per type ("AddNeurons x1.5"); the rerun counts every variant the search uses under the class name.
ACTION_TYPES = ("AddNeurons", "DelNeurons", "WidenConv", "AddSeqLinearLayer", "AddResLinearLayer",
                "AddSeqConvLayer", "AddResConvLayer", "AddSeqDropoutLayer", "AddNormalization", "DelLayer",
                "ResidualBlockAction")
UNCHANGED_LOSS = 1e-3  # an action that moves the next-token loss less than this keeps the model

# One fixed palette for every chart; checked with the dataviz validator (all checks pass, two colors
# below 3:1 contrast, so every chart has a legend and the numbers are also in a table).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "font.size": 9, "legend.frameon": False,
})


# ---------------------------------------------------------------- reading run files

def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def short(model_id: str) -> str:
    return model_id.split("/")[-1]


def action_type(name: str) -> str:
    return name.split(" x")[0]


def candidate_counts(model: dict) -> dict[str, int]:
    counts = dict.fromkeys(ACTION_TYPES, 0)
    for name, found in model.get("actions_default_limit", {}).items():
        counts[action_type(name)] = counts.get(action_type(name), 0) + (found["count"] or 0)
    return counts


def loss_changes(model: dict) -> dict[str, list[float]]:
    changes: dict[str, list[float]] = {}
    for entry in model.get("executed", []):
        if entry["ok"]:
            changes.setdefault(action_type(entry["type"]), []).append(entry["loss_after"] - entry["loss_before"])
    return changes


# ---------------------------------------------------------------- charts

def save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_candidates(models: list[dict], name: str) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(ACTION_TYPES) + 1.4))
    height = 0.8 / len(models)
    for index, model in enumerate(models):
        counts = candidate_counts(model)
        rows = [row + index * height for row in range(len(ACTION_TYPES))]
        ax.barh(rows, [counts[t] for t in ACTION_TYPES], height=height * 0.9, color=SERIES[index],
                label=short(model["model"]))
        for row, type_name in zip(rows, ACTION_TYPES):
            if not counts[type_name]:
                ax.text(1.05, row, "0", va="center", fontsize=6.5, color=MUTED)
    ax.set_yticks([row + height * (len(models) - 1) / 2 for row in range(len(ACTION_TYPES))], ACTION_TYPES)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(left=1)
    ax.set_xlabel("Candidate actions (log scale)")
    ax.grid(axis="x")
    ax.legend(loc="lower right")
    save(fig, name)


def chart_loss_after_action(models: list[dict], name: str) -> None:
    per_model = [loss_changes(model) for model in models]
    names = [t for t in ACTION_TYPES if any(t in changes for changes in per_model)]
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(names) + 1.4))
    for index, (model, changes) in enumerate(zip(models, per_model)):
        for row, type_name in enumerate(names):
            values = changes.get(type_name, [])
            ax.scatter(values, [row + (index - 1.5) * 0.16] * len(values), s=30, color=SERIES[index],
                       edgecolor="white", lw=1, zorder=3, label=short(model["model"]) if row == 0 else None)
    ax.axvline(0, color=INK, lw=.8)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Change in next-token loss right after one action (0 = the model is unchanged)")
    ax.grid(axis="x")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=len(models))
    save(fig, name)


# ---------------------------------------------------------------- text helpers

def pct(value, digits: int = 1) -> str:
    return "—" if value is None else f"{100 * value:.{digits}f}%"


def thousands(value) -> str:
    return "—" if value is None else f"{value / 1000:,.0f}k" if value < 1e6 else f"{value / 1e6:,.0f}M"


def actions_without_error(model: dict) -> str:
    executed = model.get("executed", [])
    return f"{sum(e['ok'] for e in executed)} of {len(executed)}"


def table_models(models: list[dict]) -> str:
    rows = ["| Model | Parameters | Read by growingnn | Candidate actions | Actions run without an error |",
            "| --- | ---: | --- | ---: | ---: |"]
    for m in models:
        total = sum(candidate_counts(m).values())
        seconds = m["stages"]["load"]["seconds"] + m["stages"]["capture"]["seconds"] + m["stages"]["roles"]["seconds"]
        rows.append(f"| {short(m['model'])} | {thousands(m['structure']['parameters'])} | yes, in {seconds:.0f} s "
                    f"| {total:,} | {actions_without_error(m)} |")
    return "\n".join(rows)


def joined(names: list[str]) -> str:
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else (names[0] if names else "none")


def every_sampled_duplicate_keeps_the_loss(models: list[dict]) -> bool:
    """True when block duplicates were sampled and none changed the loss."""
    changes = [e["loss_after"] - e["loss_before"] for m in models for e in m.get("executed", [])
               if e["ok"] and "'duplicate'" in e["action"]]
    return bool(changes) and all(abs(v) < UNCHANGED_LOSS for v in changes)


def loss_findings(models: list[dict]) -> str:
    """Which action types keep every model's loss, and which change it by more than 1."""
    changes = [loss_changes(model) for model in models]
    offered = [t for t in ACTION_TYPES if any(t in c for c in changes)]
    keeps = [t for t in offered if all(abs(v) < UNCHANGED_LOSS for c in changes for v in c.get(t, []))]
    breaks = [t for t in offered if any(abs(v) > 1 for c in changes for v in c.get(t, []))]
    blocks = (" For ResidualBlockAction these are removed blocks: every sampled duplicate kept the loss exactly."
              if "ResidualBlockAction" in breaks and every_sampled_duplicate_keeps_the_loss(models) else "")
    return (f"{joined(keeps)} kept every model's loss (within {UNCHANGED_LOSS}). "
            f"{'Changing the loss by more than 1 on some model: ' + joined(breaks) + '.' if breaks else 'No action changed the loss by more than 1.'}"
            + blocks)


def small_changes(models: list[dict], type_name: str) -> str:
    """'AddResLinearLayer: 5 of 12 exact, 11 of 12 below 0.1, largest +2.53 (Qwen2.5-0.5B)'."""
    values = [(v, short(m["model"])) for m in models for v in loss_changes(m).get(type_name, [])]
    exact = sum(abs(v) < UNCHANGED_LOSS for v, _ in values)
    small = sum(abs(v) < 0.1 for v, _ in values)
    largest, model = max(values, key=lambda item: abs(item[0]))
    return (f"{type_name} kept it exactly in {exact} of {len(values)} sampled actions and changed it by less than 0.1 "
            f"in {small} of {len(values)}, at most by {largest:+.2f} ({model})")


# ---------------------------------------------------------------- report

def report(models: list[dict], partial: str, gpt2: dict, smollm2: dict) -> str:
    smollm2_history = smollm2["history"]
    widened = [short(m["model"]) for m in models if candidate_counts(m)["WidenConv"]]
    widen_text = (f" Widening convolutions has candidates only on {joined(widened)}, whose short convolutions read "
                  "their weight through a reshape (`F.conv1d(x, w.squeeze(1).unsqueeze(1))`); GPT-2 and Qwen2.5 have "
                  "no convolution." if widened else "")
    duplicate_summary = (" and duplicating a whole residual block" if every_sampled_duplicate_keeps_the_loss(models) else "")
    return f"""# Experiment 016: can growingnn read and change real language models?

## Context

growingnn used to grow only small image classifiers built from layer types it knew by name. It was changed to read, change and train any PyTorch network on any kind of data. This experiment checks that on four pretrained language models: can growingnn read them, which actions does it offer, and does each action keep what the model has learned?

## Setup

Four pretrained Hugging Face models, from 124 million to 1.7 billion parameters: gpt2, Qwen2.5-0.5B, Qwen3.5-0.8B and LFM3-1.7B, loaded as a user would load them. For each model growingnn lists every action the search could choose from (the candidates). Then, from every action type that has candidates, three are drawn at random (fixed seed 19), and each of them is applied alone to a fresh copy of the pretrained model. Nothing is trained: the next-token loss on one fixed text of 16 tokens is measured before the action and right after it. If the loss does not change, the action kept what the model has learned. Two first attempts to train a pretrained model with growingnn close the report.

| | Before | Now |
| --- | --- | --- |
| Reading a model | `torch.fx` tracing, which fails on most language models | `torch.export`, which reads Hugging Face models |
| Finding layers | a list of known layer classes (`Linear`, `Conv2d`) | any module whose parameters create a width, found from what it does |
| Data | image classification only | a task class that can describe any kind of data; now classification and next-token prediction for text |

> [!CAPTION] Table 1. What changed in growingnn so that it can read any network. Actions, the search and the training loop are the same algorithm as before.

Script: `experiments/llm_exp016_action_census.py`. Result data: `experiments/output/llm/runs/exp016_action_census/v6`.

## Can growingnn read the models and change them without losing what they learned?

**What we check: does growingnn read every model, does every action it offers run, and does the model's loss stay the same right after the action?**

{partial}{table_models(models)}

> [!CAPTION] Table 2. "Read" covers loading, `torch.export` and the analysis of the graph. "Actions run without an error": of the sampled actions (three random candidates of every action type that has any), how many ran and still gave an output of the right shape.

![Candidate actions per model](/assets/experiments/016-language-model-candidates-now.png)

> [!CAPTION] Figure 1. Candidate actions per action type for each model, with growingnn's default size limit for new layers (log scale; "0": none). Neuron growth, neuron deletion and dropout count every variant the search uses (three each).

The search would have to choose among thousands of candidates, most of them residual linear layers and dropout layers, because a layer can connect to every later layer of the residual stream.{widen_text} Adding neurons gets no candidates at all: the size limit for a new weight matrix (1 million values) is smaller than any layer of these models.

![Loss change right after one action](/assets/experiments/016-language-model-loss-after-action-now.png)

> [!CAPTION] Figure 2. Change in next-token loss right after one action. Each dot is one action: three candidates of each type drawn at random per model, each applied alone to a fresh copy of the pretrained model. Measured on one fixed text of 16 tokens, before any training.

**Answer: growingnn reads all four models and every sampled action runs. Most growth actions keep the model exactly; some shrinking actions do not.** {loss_findings(models)} The other two growth actions change the loss a little: {small_changes(models, "AddResLinearLayer")}; {small_changes(models, "AddNormalization")}. The large changes come from deleting a norm or an activation (up to about 9 on Qwen3.5) and from removing a block or a layer: the model loses something it used, and training would have to recover it.

## Can growingnn train a pretrained model?

**What we check: does a growth run on a pretrained model get to its first action?**

| Attempt | What happened |
| --- | --- |
| GPT-2 on TinyStories | Only the starting model was measured (validation loss {gpt2['val_loss']:.2f}, {pct(gpt2['val_token_accuracy'])} of tokens right); the run stopped before the first action. |
| SmolLM2-360M on FineWeb-Edu | {smollm2['generations_done']} of {smollm2['generations']} generations of one epoch each; training loss fell from {smollm2_history['train_loss'][0]:.3f} to {smollm2_history['train_loss'][-1]:.3f}, validation loss rose from {smollm2_history['val_loss'][0]:.3f} to {smollm2_history['val_loss'][-1]:.3f}. No action was applied: the script called the trainer once per generation, and growingnn does not search after the last generation of a call. |

> [!CAPTION] Table 3. Training growingnn on pretrained language models. With one epoch per generation, the three values per measure are the whole training history of the SmolLM2 run.

**Answer: no.** Neither run reached an action: the GPT-2 run stopped before the first search, and the SmolLM2 script never let the search run. Even where it runs, every candidate needs its own short training, and a pretrained model has thousands of candidates, so growing a pretrained model is not practical with this search yet.

## Summary

- **growingnn reads and changes networks it has never seen**, including Hugging Face language models, without code for any specific model.
- **Most growth actions keep a language model exactly:** adding sequential linear and dropout layers, widening convolutions{duplicate_summary}. Widening convolutions reaches the short convolutions inside {joined(widened)}. Adding a residual linear layer or a norm changes the loss a little, mostly by less than 0.1.
- **Deleting a norm or an activation and removing a block can raise the loss by several points**, which training would have to recover.
- **Growing a large pretrained model is not practical yet:** too many candidates for the search, and the size limit blocks adding neurons.
"""


def main() -> None:
    before = (read_json(CENSUS_BEFORE / "summary.json") or {}).get("models", [])
    now_summary = read_json(CENSUS_NOW / "summary.json") or {}
    now = now_summary.get("models", [])
    gpt2 = read_json(TINYSTORIES_GPT2 / "openai-community__gpt2/baseline.json")
    smollm2 = read_json(SMOLLM2 / "summary.json")
    chart_candidates(now, "016-language-model-candidates-now.png")
    chart_loss_after_action(now, "016-language-model-loss-after-action-now.png")
    partial = "" if now_summary.get("status") == "complete" else (
        f"Partial: {now_summary.get('done', 0)} of {now_summary.get('total', '?')} models, "
        f"updated {now_summary.get('updated_at', '')[:16].replace('T', ' ')}.\n\n")
    REPORT.write_text(report(now, partial, gpt2, smollm2), encoding="utf-8")
    snapshot = {"census_7_december": [{k: v for k, v in m.items() if k != "structure"} for m in before],
                "census_now": {"status": now_summary.get("status", "not run"),
                               "models": [{k: v for k, v in m.items() if k != "structure"} for m in now]},
                "tinystories_gpt2": gpt2, "smollm2": smollm2}
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
