"""Build the Experiment 016 report: can growingnn read and change real language models?

The action census of four pretrained Hugging Face models (script ``experiments/llm_exp016_action_census.py``),
run on 7 December and again on the current code, and the first attempts to train pretrained language
models with growingnn. It reads only run files, so a census that is still running shows as partial.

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


def table_before_and_now(before: list[dict], now: list[dict]) -> str:
    now_by_model = {m["model"]: m for m in now}
    columns = [m["model"] for m in before]
    rows = ["| Action type | " + " | ".join(short(c) for c in columns) + " |",
            "| --- |" + " ---: |" * len(columns)]
    before_counts = {m["model"]: candidate_counts(m) for m in before}
    now_counts = {model: candidate_counts(m) for model, m in now_by_model.items()}
    for type_name in ACTION_TYPES:
        cells = []
        for model in columns:
            after = f"{now_counts[model][type_name]:,}" if model in now_counts else "—"
            cells.append(f"{before_counts[model][type_name]:,} → {after}")
        rows.append(f"| {type_name} | " + " | ".join(cells) + " |")
    cells = [f"{actions_without_error(m)} → {actions_without_error(now_by_model[m['model']]) if m['model'] in now_by_model else '—'}"
             for m in before]
    rows.append("| **Actions run without an error** | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def joined(names: list[str]) -> str:
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else (names[0] if names else "none")


def count_findings(before: list[dict], now: list[dict]) -> str:
    """What the candidate counts say: types that did not change, convolution widening, deleting layers."""
    now_by_model = {m["model"]: candidate_counts(m) for m in now}
    pairs = [(candidate_counts(m), now_by_model[m["model"]]) for m in before if m["model"] in now_by_model]
    same = [t for t in ACTION_TYPES if t not in ("DelNeurons", "AddSeqDropoutLayer", "AddNeurons")
            and any(b[t] for b, _ in pairs) and all(b[t] == a[t] for b, a in pairs)]
    widen = [short(m["model"]) for m in now if candidate_counts(m)["WidenConv"]]
    deletes = [f"{short(m['model'])} {candidate_counts(m)['DelLayer']} → {now_by_model[m['model']]['DelLayer']}"
               for m in before if m["model"] in now_by_model
               and candidate_counts(m)["DelLayer"] != now_by_model[m["model"]]["DelLayer"]]
    text = (f"The growth candidates did not change: {joined(same)} offer exactly as many actions as on 7 December. "
            + (f"Widening convolutions now has candidates on {joined(widen)}, whose short convolutions read their "
               "weight through a reshape. " if widen else
               "Widening convolutions still has no candidates on any of the four models. "))
    if deletes:
        text += (f"Deleting layers offers other candidates ({', '.join(deletes)}): each one now removes exactly the "
                 "module it names, a layer or a norm, dropout or activation. On 7 December the candidates included "
                 "the last module of an attention or feed-forward part, and deleting it removed the whole part, as "
                 "removing a residual block does: the largest sampled deletion then removed "
                 f"{largest_deletion(before) / 1e6:.1f} million parameters, now {largest_deletion(now) / 1e6:.1f} million. ")
    blocks = [f"{short(m['model'])} {candidate_counts(m)['ResidualBlockAction']} → {now_by_model[m['model']]['ResidualBlockAction']}"
              for m in before if m["model"] in now_by_model
              and candidate_counts(m)["ResidualBlockAction"] != now_by_model[m["model"]]["ResidualBlockAction"]]
    if blocks:
        text += (f"Residual block actions changed too ({', '.join(blocks)}): a block is now duplicated only where "
                 "every path of it ends in a layer that can start at zero (a linear layer such as `o_proj` or "
                 "`down_proj`), so the copy adds nothing. Blocks that end in another module get no duplicate yet: "
                 "GPT-2's `Conv1D`, a Hugging Face class, and LFM3's RMSNorm after the last layer. ")
    failed = sum(not e["ok"] for m in now for e in m.get("executed", []))
    return text + ("Every sampled action ran without an error." if not failed else f"{failed} sampled actions failed.")


def largest_deletion(models: list[dict]) -> int:
    """Parameters removed by the largest sampled layer deletion."""
    return max((-e["parameter_change"] for m in models for e in m.get("executed", [])
                if action_type(e["type"]) == "DelLayer" and e["ok"]), default=0)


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
    blocks = (" For ResidualBlockAction these are removed blocks: every sampled duplicate kept the loss."
              if "ResidualBlockAction" in breaks and every_sampled_duplicate_keeps_the_loss(models) else "")
    return (f"On the current code, {joined(keeps)} kept every model's loss (within {UNCHANGED_LOSS}). "
            f"{'Changing the loss by more than 1 on some model: ' + joined(breaks) + '.' if breaks else 'No action changed the loss by more than 1.'}"
            + blocks)


# ---------------------------------------------------------------- report

def part_now(before: list[dict], now_summary: dict | None) -> str:
    changes = """Since that run, the actions changed:

- Widening convolutions grows any convolution, called as a module or as a function, with one, two or three spatial axes: more channels, fewer groups, or a larger kernel. Fewer groups and a larger kernel keep the output exactly.
- Convolutions that read their weight through a reshape are found too: LFM3 and Qwen3.5 call `F.conv1d(x, w.squeeze(1).unsqueeze(1))`, and growingnn now reads the parameter itself. A causal convolution, which sees only the current and earlier tokens, grows its kernel on the side of the earlier tokens only.
- Deleting a layer removes only the module it names: a layer, or a norm, dropout or activation. On 7 December, deleting the last module of an attention or feed-forward part removed the whole part.
- New neurons are added with the quasi-identity, as the original growingnn did, and duplicating a residual block builds on the same quasi-identity, except the copy's last layer before the residual sum, which starts at zero: the copy adds nothing until training grows it, so the model computes the same function. On 7 December the copy changed the output.
- The census reads the models and lists the candidates through the public API (`gnn.capture_model`, `gnn.list_candidate_actions`), so it counts exactly what the search would choose from: every neuron ratio and dropout rate the search uses (three each), where the run of 7 December counted one.
"""
    now = (now_summary or {}).get("models", [])
    if not now:
        return f"## Part 2: the same census on the current code\n\n{changes}\nNot run yet.\n"
    status = "" if now_summary["status"] == "complete" else (
        f"Partial: {now_summary['done']} of {now_summary['total']} models, updated {now_summary['updated_at'][:16].replace('T', ' ')}.\n\n")
    return f"""## Part 2: the same census on the current code

{status}{changes}
{table_before_and_now(before, now)}

> [!CAPTION] Table 3. Candidate actions per type on 7 December → on the current code, and the sampled actions that ran without an error. Neuron growth, neuron deletion and dropout rows count three variants now and one on 7 December.

{count_findings(before, now)}

![Candidate actions per model on the current code](/assets/experiments/016-language-model-candidates-now.png)

> [!CAPTION] Figure 3. Candidate actions per action type for each model on the current code (log scale; "0": none).

![Loss change right after one action on the current code](/assets/experiments/016-language-model-loss-after-action-now.png)

> [!CAPTION] Figure 4. Change in next-token loss right after one action on the current code, three actions per type and model, on the same fixed sentence as Figure 2.

{loss_findings(now)} The three actions sampled per type are drawn again from the new candidate lists, so single values differ from Figure 2 even where the action did not change.
"""


def report(before: list[dict], now_summary: dict | None, gpt2: dict, smollm2: dict) -> str:
    smollm2_history = smollm2["history"]
    now = (now_summary or {}).get("models", [])
    training_table = 4 if now else 3
    widened = [short(m["model"]) for m in now if candidate_counts(m)["WidenConv"]]
    widen_keeps_loss = all(abs(v) < UNCHANGED_LOSS for m in now for v in loss_changes(m).get("WidenConv", []))
    convolution_conclusion = (f"\n- Widening convolutions now reaches the short convolutions inside {joined(widened)} "
                              "and keeps their loss." if widened and widen_keeps_loss else "")
    duplicate_conclusion = ("\n- Every sampled block duplicate kept the model's loss: a pretrained language model can now "
                            "grow deeper by whole blocks without losing what it learned."
                            if every_sampled_duplicate_keeps_the_loss(now) else "")
    return f"""# Experiment 016: can growingnn read and change real language models?

## Introduction

Until Experiment 015, growingnn grew small image classifiers built from layer types it knew by name. It now reads, changes and trains any PyTorch network on any kind of data. This experiment checks that on four pretrained language models from Hugging Face: can growingnn read them, which actions does it offer, and does each action keep what the model has learned? Nothing is trained in that check. It ran on 7 December and again on the current code, after the actions changed. Two first attempts to train pretrained models with growingnn follow it.

## What changed in growingnn

| | Before | Now |
| --- | --- | --- |
| Reading a model | `torch.fx` tracing, which fails on most language models | `torch.export`, which reads Hugging Face models |
| Finding layers | a list of known layer classes (`Linear`, `Conv2d`) | any module whose parameters create a width, found from what it does |
| Data | image classification only | a task class that can describe any kind of data; now classification and next-token prediction for text |

> [!CAPTION] Table 1. The main changes. Actions, the search and the training loop are the same algorithm as before.

## Part 1: reading and changing four language models (7 December)

Four pretrained models, from 124 million to 1.7 billion parameters. For each one growingnn lists every action it could apply, then applies three of each type on a copy and measures the next-token loss on a fixed sentence right after the action.

{table_models(before)}

> [!CAPTION] Table 2. Every model is read and every action that is offered runs. "Read" covers loading, `torch.export` and the analysis of the graph.

![Candidate actions per model](/assets/experiments/016-language-model-candidates.png)

> [!CAPTION] Figure 1. Candidate actions per action type for each model, with growingnn's default size limit for new layers (log scale; "0": none). One variant per type: neurons ×1.5, deleting half the neurons, dropout 0.1.

The search would have to choose among thousands of candidates, almost all of them residual linear layers, because a layer can connect to every later layer of the residual stream. Adding neurons gets no candidates at all: the size limit for a weight matrix (1 million values) is smaller than any layer of these models. Widening convolutions gets none either, although LFM3 uses short convolutions.

![Loss change right after one action](/assets/experiments/016-language-model-loss-after-action.png)

> [!CAPTION] Figure 2. Change in next-token loss right after one action, three actions per type and model. Training measurement on one fixed sentence, before any training.

Adding a sequential linear layer or a dropout layer leaves every model exactly as it was, and adding a residual linear layer usually does. Deleting layers and duplicating a residual block can break a model: on Qwen3.5 the loss jumps from 4.1 to about 13. Duplicating a block is not yet exact on blocks with an RMSNorm, the norm most language models use.

{part_now(before, now_summary)}
## Part 3: first training attempts on pretrained models

| Attempt | What happened |
| --- | --- |
| GPT-2 on TinyStories | Only the starting model was measured (validation loss {gpt2['val_loss']:.2f}, {pct(gpt2['val_token_accuracy'])} of tokens right); the run stopped before the first action. |
| SmolLM2-360M on FineWeb-Edu | {smollm2['generations_done']} of {smollm2['generations']} generations of one epoch each; training loss fell from {smollm2_history['train_loss'][0]:.3f} to {smollm2_history['train_loss'][-1]:.3f}, validation loss rose from {smollm2_history['val_loss'][0]:.3f} to {smollm2_history['val_loss'][-1]:.3f}. No action was applied: the script called the trainer once per generation, and growingnn does not search after the last generation of a call. |

> [!CAPTION] Table {training_table}. Training growingnn on pretrained language models. With one epoch per generation, the three values per measure are the whole training history of the SmolLM2 run.

Neither run gave a growth result. Every candidate needs its own short training, and Part 1 showed a pretrained model has thousands, so Experiment 017 starts from a model small enough to search and train within a day.

## Conclusions

- growingnn reads and changes networks it has never seen, including Hugging Face language models, without code for any specific model.
- Adding sequential linear and dropout layers keeps a language model exactly; deleting layers and duplicating blocks with an RMSNorm can break it.
- On large pretrained models the search is not practical yet: too many candidates, and the size limit blocks adding neurons.{convolution_conclusion}{duplicate_conclusion}
"""


def main() -> None:
    before = (read_json(CENSUS_BEFORE / "summary.json") or {}).get("models", [])
    now_summary = read_json(CENSUS_NOW / "summary.json")
    now = (now_summary or {}).get("models", [])
    gpt2 = read_json(TINYSTORIES_GPT2 / "openai-community__gpt2/baseline.json")
    smollm2 = read_json(SMOLLM2 / "summary.json")
    chart_candidates(before, "016-language-model-candidates.png")
    chart_loss_after_action(before, "016-language-model-loss-after-action.png")
    if now:
        chart_candidates(now, "016-language-model-candidates-now.png")
        chart_loss_after_action(now, "016-language-model-loss-after-action-now.png")
    REPORT.write_text(report(before, now_summary, gpt2, smollm2), encoding="utf-8")
    snapshot = {"census_7_december": [{k: v for k, v in m.items() if k != "structure"} for m in before],
                "census_now": {"status": (now_summary or {}).get("status", "not run"),
                               "models": [{k: v for k, v in m.items() if k != "structure"} for m in now]},
                "tinystories_gpt2": gpt2, "smollm2": smollm2}
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
