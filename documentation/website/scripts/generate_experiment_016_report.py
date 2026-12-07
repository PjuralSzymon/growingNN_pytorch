"""Build the Experiment 016 report (language-model action census) from the run's summary.json.

Reads only the run files, so it can be rerun while the experiment is still going: a partial run
gets a "Partial" line and the finished models only.

    pipenv run python documentation/website/scripts/generate_experiment_016_report.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "experiments/output/llm/runs/exp016_action_census/v2_restored_rules"
FIRST_RUN = "experiments/output/llm/runs/exp016_action_census/v1"
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-016-llm-action-census.json"
REPORT = ROOT / "documentation/website/content/experiments/experiment-016-llm-action-census.md"
CHART = "016-actions-per-model.png"
SCRIPT = "experiments/llm_exp016_action_census.py"

MODEL_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")  # the palette of the earlier reports
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "font.size": 9.5, "legend.frameon": False,
})


def load() -> dict:
    return json.loads((RUN / "summary.json").read_text(encoding="utf-8"))


def short(model_id: str) -> str:
    return model_id.split("/")[-1]


def number(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return f"{value:,}"


def stage_cell(model: dict, name: str) -> str:
    stage = model["stages"].get(name)
    if stage is None:
        return "not reached"
    if stage["ok"]:
        return f"yes ({stage.get('seconds', '—')} s)"
    return f"**no**: {stage['error']}"


def action_types(models: list[dict]) -> list[str]:
    names: list[str] = []
    for model in models:
        for name in model.get("actions_default_limit", {}):
            if name not in names:
                names.append(name)
    return names


def chart(models: list[dict], names: list[str]) -> None:
    measured = [m for m in models if "actions_default_limit" in m]
    if not measured:
        return
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(names) + 1.4))
    height = 0.8 / len(measured)
    for index, model in enumerate(measured):
        counts = [model["actions_default_limit"].get(name, {}).get("count") or 0 for name in names]
        positions = [row + index * height for row in range(len(names))]
        ax.barh(positions, [max(count, 0.8) if count else 0 for count in counts], height=height * 0.92,
                color=MODEL_COLORS[index % len(MODEL_COLORS)], label=short(model["model"]))
    ax.set_yticks([row + height * (len(measured) - 1) / 2 for row in range(len(names))], names)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Candidate actions with the default size limit (log scale; zero shows no bar)")
    ax.grid(axis="x")
    ax.legend(loc="lower right")
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / CHART, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def tables(data: dict) -> str:
    models = data["models"]
    names = action_types(models)
    lines: list[str] = []
    add = lines.append

    add("## Loading and capture\n")
    add("| Model | Class | Parameters | Loaded | Captured by torch.export | Roles analysed |")
    add("| --- | --- | ---: | --- | --- | --- |")
    for m in models:
        params = m.get("structure", {}).get("parameters")
        add(f"| {short(m['model'])} | `{m.get('model_class', '—')}` | {number(params)} | {stage_cell(m, 'load')} "
            f"| {stage_cell(m, 'capture')} | {stage_cell(m, 'roles')} |")
    add("")

    structured = [m for m in models if "structure" in m]
    if structured:
        add("## Structure seen by the analysis\n")
        add("Layers are modules whose parameters create a width. A width group is the set of axes that "
            "must keep one size; it is pinned when it reaches the model input or output, blocked when an "
            "operation does not accept another size (a reshape into attention heads), and resizable when a "
            "parameter creates it and nothing pins or blocks it.\n")
        add("| Model | Graph nodes | Module calls | Layers | Width groups | Resizable | Pinned | Blocked | Other |")
        add("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for m in structured:
            s, g = m["structure"], m["structure"]["width_groups"]
            add(f"| {short(m['model'])} | {number(s['graph_nodes'])} | {number(s['node_kinds'].get('call_module', 0))} "
                f"| {number(s['layers'])} | {number(g['total'])} | {number(g['resizable'])} | {number(g['pinned'])} "
                f"| {number(g['blocked'])} | {number(g['other'])} |")
        add("")
        add("Layer classes found by their behaviour (no class list is used):\n")
        for m in structured:
            classes = ", ".join(f"`{name}` × {count}" for name, count in m["structure"]["layer_classes"].items())
            add(f"- **{short(m['model'])}**: {classes or 'none'}")
        add("")
        add("Resizable widths (first producing layer, width, number of producing layers, number of reading "
            "parameters, per-feature parameters such as norm weights):\n")
        for m in structured:
            groups = m["structure"]["resizable_groups"]
            sizes = sorted({g["size"] for g in groups})
            add(f"- **{short(m['model'])}**: {len(groups)} widths, sizes {sizes or '—'}"
                + (f"; for example `{groups[0]['layer']}` ({groups[0]['size']}, {groups[0]['producers']} producers, "
                   f"{groups[0]['readers']} readers, {groups[0]['per_feature']} per-feature)" if groups else ""))
        add("")

    counted = [m for m in models if "actions_default_limit" in m]
    if counted:
        add("## Candidate actions\n")
        add(f"Default limit: a new layer may have at most {number(data['settings']['default_limit'])} weights "
            "(`MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE`). Without the limit the new layers are not built, only "
            "counted (see Method). Each cell: candidates with the limit / without it.\n")
        add("| Action type | " + " | ".join(short(m["model"]) for m in counted) + " |")
        add("| --- | " + " | ".join("---:" for _ in counted) + " |")
        for name in names:
            cells = []
            for m in counted:
                with_limit = m["actions_default_limit"].get(name, {})
                without = m.get("actions_no_limit", {}).get(name, {})
                if "error" in with_limit:
                    cells.append(f"error: {with_limit['error'][:60]}")
                else:
                    cells.append(f"{number(with_limit.get('count'))} / {number(without.get('count'))}")
            add(f"| {name} | " + " | ".join(cells) + " |")
        totals = []
        for m in counted:
            limited = sum(v.get("count") or 0 for v in m["actions_default_limit"].values())
            unlimited = sum(v.get("count") or 0 for v in m.get("actions_no_limit", {}).values())
            totals.append(f"**{number(limited)} / {number(unlimited)}**")
        add("| **Total** | " + " | ".join(totals) + " |")
        add("")
        add(f"![Candidate actions per type and model]( /assets/experiments/{CHART})".replace("( ", "("))
        add("")
        add("*Figure 1. Candidate actions per action type for each model, with the default size limit on new "
            "layers. Log scale; an action type with zero candidates has no bar.*\n")
        seconds = []
        for m in counted:
            total = sum(v.get("seconds") or 0 for v in m["actions_default_limit"].values())
            seconds.append(f"{short(m['model'])} {total:.0f} s")
        add("Time to generate all candidates with the limit: " + ", ".join(seconds) + ".\n")

    executed = [m for m in models if m.get("executed")]
    if executed:
        add("## Executed actions\n")
        add(f"Up to {data['settings']['samples_per_type']} candidates per action type (seed "
            f"{data['settings']['seed']}, from the default-limit candidates), each executed on a copy of the "
            "captured model. *Logit change* is the largest absolute change of any output logit on the fixed "
            "text, in evaluation mode; *loss* is the next-token cross-entropy on that text (training "
            "measurement on a single sentence, not a validation score).\n")
        add("| Model | Action | Runs after | Largest logit change | Loss before → after | Parameter change |")
        add("| --- | --- | --- | ---: | --- | ---: |")
        for m in executed:
            for e in m["executed"]:
                if e.get("error"):
                    add(f"| {short(m['model'])} | `{e['action']}` | **no**: {e['error'][:80]} | — | — | — |")
                    continue
                add(f"| {short(m['model'])} | `{e['action']}` | {'yes' if e['ok'] else '**no**'} "
                    f"| {e['max_logit_change']:.4g} | {e['loss_before']:.3f} → {e['loss_after']:.3f} "
                    f"| {e['parameter_change']:+,} |")
        add("")
        add("| Model | Executed | Ran afterwards | Output unchanged (logit change < 1e-4) | Median logit change |")
        add("| --- | ---: | ---: | ---: | ---: |")
        for m in executed:
            runs = m["executed"]
            ok = [e for e in runs if e.get("ok")]
            unchanged = [e for e in ok if e["max_logit_change"] < 1e-4]
            median = statistics.median(e["max_logit_change"] for e in ok) if ok else None
            add(f"| {short(m['model'])} | {len(runs)} | {len(ok)} | {len(unchanged)} | {number(median)} |")
        add("")
    return "\n".join(lines)


def main() -> None:
    data = load()
    models = data["models"]
    chart(models, action_types(models))
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(data, indent=1), encoding="utf-8")

    partial = ""
    if data["status"] != "complete":
        partial = (f"Partial: {data['done']} of {data['total']} models, status `{data['status']}`, "
                   f"updated {data['updated_at']}.\n\n")
    text = (Path(__file__).with_name("experiment_016_text.md").read_text(encoding="utf-8")
            .replace("{{PARTIAL}}", partial)
            .replace("{{TABLES}}", tables(data))
            .replace("{{SCRIPT}}", SCRIPT)
            .replace("{{FIRST_RUN}}", FIRST_RUN)
            .replace("{{RUN}}", str(RUN.relative_to(ROOT)).replace("\\", "/"))
            .replace("{{TEXT}}", data["settings"]["text"])
            .replace("{{SEQUENCE_LENGTH}}", str(data["settings"]["sequence_length"]))
            .replace("{{THREADS}}", str(data["settings"]["cpu_threads"])))
    REPORT.write_text(text, encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)} ({data['done']}/{data['total']} models, {data['status']})")


if __name__ == "__main__":
    main()
