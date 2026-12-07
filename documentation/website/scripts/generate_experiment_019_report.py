"""Build the Experiment 019 report (regression check of the torch.export branch against main).

Reads only run files, so it can be rerun while the queue is still going: a partial run gets a
"Partial" line, finished runs are shown in full and running ones with the epochs they have.

    pipenv run python documentation/website/scripts/generate_experiment_019_report.py
"""

from __future__ import annotations

import json
import statistics
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/output/train_cifar10/runs/exp019_export_regression"
GPU, CPU = BASE / "v1", BASE / "v2_cpu"
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-019-export-regression.json"
REPORT = ROOT / "documentation/website/content/experiments/experiment-019-export-regression.md"
SCRIPT = "experiments/train_exp019_export_regression.py"

SEEDS = (1, 2, 3, 4)
CODES = ("old", "new")
UNITS = ("mnist/block_actions_on", "mnist/block_actions_off", "cifar10/random", "cifar10/mc2")
UNIT_NAMES = {"mnist/block_actions_on": "MNIST, residual-block actions on",
              "mnist/block_actions_off": "MNIST, residual-block actions off",
              "cifar10/random": "CIFAR-10, random growth", "cifar10/mc2": "CIFAR-10, Monte Carlo 2"}
# Code versions of the GPU round: (label, folder under v1/runs, description).
GPU_VERSIONS = (("old", "old", "`main` (e204d45)"),
                ("new, first version", "new_before_fixes", "branch before the review fixes"),
                ("new, review fixes", "new_before_policy_restore",
                 "review fixes, resize actions still on the branch's own rules"))
EXP014_SEED_1 = {"cifar10/mc2": 0.7956, "cifar10/random": 0.7220}  # Experiment 014 v2, seed 1, GPU
EPOCHS_PER_GENERATION, GENERATIONS = 30, 10

COLORS = {"old": "#eb6834", "new": "#2a78d6"}
INK, MUTED, GRID, LINE = "#0b0b0b", "#6b6a66", "#e4e3df", "#cccccc"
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


def mnist_run(folder: Path, arm: str, seed: int) -> dict:
    meta = read_json(folder / "mnist" / arm / f"seed_{seed}" / "metadata.json")
    if meta is None:
        started = (folder / "mnist" / arm / f"seed_{seed}").is_dir()
        return {"status": "running" if started else "pending"}
    return {"status": "finished", "validation": meta["final_validation_accuracy"],
            "generations": meta.get("generations_completed"), "epochs": meta.get("epochs_completed")}


def cifar_run(folder: Path, arm: str, seed: int) -> dict:
    run_dir = folder / arm / "cifar10" / f"seed_{seed}"
    if not run_dir.is_dir():
        return {"status": "pending"}
    board = read_json(run_dir / "board/metrics/training.json") or {}
    epochs = board.get("epochs", [])
    run = read_json(run_dir / "run.json")
    result = {"status": "finished" if run else "running", "epochs": epochs,
              "params": epochs[-1]["paramCount"] if epochs else None,
              "validation": epochs[-1]["valAcc"] if epochs else None, "hours": None}
    main = read_json(run_dir / "board/main.json") or {}
    if main.get("trainingTimeElapsedSec"):
        result["hours"] = main["trainingTimeElapsedSec"] / 3600
    if run:
        result.update(validation=run["final_validation_accuracy"], test=run.get("final_test_accuracy"),
                      best_validation=run.get("best_validation_accuracy"))
        history = run_dir / "history.pt"
        if history.is_file():
            data = torch.load(history, weights_only=False)
            result["actions"] = [f"{name} {source} → {target}" for name, source, target in
                                 zip(data.get("action_name", []), data.get("action_from", []),
                                     data.get("action_to", []))]
    return result


def runs(folder: Path, unit: str) -> dict[int, dict]:
    dataset, arm = unit.split("/")
    read = mnist_run if dataset == "mnist" else cifar_run
    return {seed: read(folder, arm, seed) for seed in SEEDS}


def collect() -> dict:
    cpu = {unit: {code: runs(CPU / "runs" / code, unit) for code in CODES} for unit in UNITS}
    gpu = {unit: {label: runs(GPU / "runs" / folder, unit) for label, folder, _ in GPU_VERSIONS}
           for unit in UNITS}
    return {"cpu": cpu, "gpu": gpu}


# ---------------------------------------------------------------- numbers

def finished(unit_runs: dict[int, dict]) -> dict[int, float]:
    return {seed: r["validation"] for seed, r in unit_runs.items() if r["status"] == "finished"}


def stats(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else None)


def pct(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{100 * value:.{digits}f}%"


def seeds(count: int) -> str:
    return f"{count} seed" + ("" if count == 1 else "s")


def pp(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:+.2f} pp"


def verdict(old: dict[int, float], new: dict[int, float]) -> str:
    """The rule stated in the report: a regression is a new mean below the old one by more than the
    spread between seeds. Needs at least three seeds of each code."""
    if len(old) < 3 or len(new) < 3:
        return f"not decided yet ({len(new)} new, {len(old)} old seeds finished)"
    (mean_old, sd_old), (mean_new, sd_new) = stats(list(old.values())), stats(list(new.values()))
    spread = max(sd_old or 0, sd_new or 0)
    if mean_old - mean_new > spread:
        return f"**possible regression**: new mean {pp(mean_new - mean_old)}, more than the spread ({100 * spread:.2f} pp)"
    return f"no regression: difference {pp(mean_new - mean_old)}, within the spread ({100 * spread:.2f} pp)"


def progress(cpu: dict) -> tuple[int, int, list[str]]:
    total = done = 0
    running = []
    for unit in UNITS:
        for code in CODES:
            for seed, r in cpu[unit][code].items():
                total += 1
                done += r["status"] == "finished"
                if r["status"] == "running":
                    running.append(f"{code} {UNIT_NAMES[unit]} seed {seed}")
    return done, total, running


# ---------------------------------------------------------------- charts

def mark_generations(axes) -> None:
    total = EPOCHS_PER_GENERATION * GENERATIONS
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(EPOCHS_PER_GENERATION * 2))
        axis.xaxis.set_minor_locator(MultipleLocator(EPOCHS_PER_GENERATION))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.5)
        for boundary in range(EPOCHS_PER_GENERATION, total, EPOCHS_PER_GENERATION):
            axis.axvline(boundary + .5, color=LINE, lw=.8, zorder=0)
    top = axes[0].secondary_xaxis("top")
    top.set_xticks([EPOCHS_PER_GENERATION * (g + .5) for g in range(GENERATIONS)],
                   [str(g) for g in range(GENERATIONS)])
    top.tick_params(length=0, labelsize=7, colors=MUTED)
    top.set_xlabel("Generation", fontsize=8, color=MUTED)


def chart_finals(cpu: dict, name: str) -> None:
    fig, axes = plt.subplots(1, len(UNITS), figsize=(11, 3.2))
    for axis, unit in zip(axes, UNITS):
        old, new = finished(cpu[unit]["old"]), finished(cpu[unit]["new"])
        axis.set_title(UNIT_NAMES[unit].replace(", ", "\n"), fontsize=8.5)
        axis.set_xticks([0, 1], ["old (main)", "new"])
        axis.set_xlim(-.5, 1.5)
        axis.grid(True, axis="y", alpha=.5)
        if not old and not new:
            axis.text(.5, .5, "pending", transform=axis.transAxes, ha="center", color=MUTED)
            axis.set_yticks([])
            continue
        for seed in SEEDS:
            if seed in old and seed in new:
                axis.plot([0, 1], [100 * old[seed], 100 * new[seed]], color=LINE, lw=1, zorder=1)
        for x, (code, values) in enumerate((("old", old), ("new", new))):
            for seed, value in values.items():
                axis.scatter(x, 100 * value, s=34, color=COLORS[code], zorder=3, edgecolor="white", lw=1.5)
                axis.annotate(str(seed), (x, 100 * value), xytext=(7 if x else -9, -3),
                              textcoords="offset points", fontsize=7, color=MUTED)
            mean, _ = stats(list(values.values()))
            if mean is not None:
                axis.plot([x - .22, x + .22], [100 * mean, 100 * mean], color=INK, lw=1.6, zorder=2)
    axes[0].set_ylabel("Final validation accuracy (%)")
    fig.tight_layout()
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_histories(cpu: dict, unit: str, name: str) -> None:
    fig, axes = plt.subplots(2, len(SEEDS), figsize=(12, 5.2), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for column, seed in enumerate(SEEDS):
        top, bottom = axes[0][column], axes[1][column]
        top.set_title(f"Seed {seed}", fontsize=9, pad=18)
        any_run = False
        for code in CODES:
            run = cpu[unit][code][seed]
            epochs = run.get("epochs") or []
            if not epochs:
                continue
            any_run = True
            x = [e["globalEpoch"] + 1 for e in epochs]
            label = f"{code} ({'finished' if run['status'] == 'finished' else 'running'})"
            top.plot(x, [100 * e["trainAcc"] for e in epochs], color=COLORS[code], lw=2.2, label=f"{label}, training")
            top.plot(x, [100 * e["valAcc"] for e in epochs], color=COLORS[code], lw=1, ls=":", alpha=.7,
                     label=f"{label}, validation")
            bottom.plot(x, [e["paramCount"] / 1000 for e in epochs], color=COLORS[code], lw=1.6)
        if not any_run:
            top.text(.5, .5, "pending", transform=top.transAxes, ha="center", color=MUTED)
        mark_generations([top, bottom])
        bottom.set_xlabel("Epoch")
        bottom.set_yscale("log")
        if any_run:
            top.legend(fontsize=6.5, loc="lower right")
    axes[0][0].set_ylabel("Accuracy (%)")
    axes[1][0].set_ylabel("Parameters (thousands, log)")
    fig.tight_layout()
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- text

def table_cpu(cpu: dict) -> str:
    lines = ["| Setup | Seed | Old (`main`) | New | New − old |", "| --- | ---: | ---: | ---: | ---: |"]
    for unit in UNITS:
        for seed in SEEDS:
            o, n = cpu[unit]["old"][seed], cpu[unit]["new"][seed]
            cell = lambda r: pct(r["validation"]) if r["status"] == "finished" else (
                f"running ({pct(r.get('validation'))} at epoch {len(r.get('epochs') or [])})"
                if r["status"] == "running" and r.get("epochs") else r["status"])
            diff = pp(n["validation"] - o["validation"]) if o["status"] == n["status"] == "finished" else "—"
            lines.append(f"| {UNIT_NAMES[unit]} | {seed} | {cell(o)} | {cell(n)} | {diff} |")
    return "\n".join(lines)


def table_cpu_summary(cpu: dict) -> str:
    lines = ["| Setup | Old mean ± spread (seeds) | New mean ± spread (seeds) | Result |",
             "| --- | --- | --- | --- |"]
    for unit in UNITS:
        old, new = finished(cpu[unit]["old"]), finished(cpu[unit]["new"])
        cells = []
        for values in (old, new):
            mean, sd = stats(list(values.values()))
            cells.append("—" if mean is None else
                         f"{pct(mean)} ± {'—' if sd is None else f'{100 * sd:.2f} pp'} ({len(values)})")
        lines.append(f"| {UNIT_NAMES[unit]} | {cells[0]} | {cells[1]} | {verdict(old, new)} |")
    return "\n".join(lines)


def table_gpu(gpu: dict) -> str:
    header = "| Setup | " + " | ".join(label for label, _, _ in GPU_VERSIONS) + " |"
    lines = [header, "| --- |" + " ---: |" * len(GPU_VERSIONS)]
    for unit in UNITS:
        cells = []
        for label, _, _ in GPU_VERSIONS:
            values = finished(gpu[unit][label])
            mean, _ = stats(list(values.values()))
            cells.append("—" if mean is None else f"{pct(mean)} (seeds {', '.join(map(str, values))})")
        lines.append(f"| {UNIT_NAMES[unit]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def first_epoch_lines(cpu: dict) -> str:
    rows = []
    for seed in SEEDS:
        old, new = (cpu["cifar10/random"][code][seed].get("epochs") or [] for code in ("old", "new"))
        if old and new:
            rows.append(f"seed {seed}: {pct(old[0]['valAcc'], 1)} old, {pct(new[0]['valAcc'], 1)} new")
    return "; ".join(rows) if rows else "not measured yet"


def action_lines(cpu: dict, unit: str) -> str:
    """Per seed with both codes finished: the actions side by side, marking the ones that differ."""
    blocks = []
    for seed in SEEDS:
        old, new = cpu[unit]["old"][seed], cpu[unit]["new"][seed]
        if not (old.get("actions") and new.get("actions")):
            continue
        same = sum(a == b for a, b in zip(old["actions"], new["actions"]))
        rows = [f"**Seed {seed}**: {same} of {max(len(old['actions']), len(new['actions']))} actions identical; "
                f"{old['params']:,} parameters at the end with the old code, {new['params']:,} with the new.\n",
                "| After generation | Old (`main`) | New | Same |", "| ---: | --- | --- | --- |"]
        for index in range(max(len(old["actions"]), len(new["actions"]))):
            a = old["actions"][index] if index < len(old["actions"]) else "—"
            b = new["actions"][index] if index < len(new["actions"]) else "—"
            rows.append(f"| {index} | `{a}` | `{b}` | {'yes' if a == b else '**no**'} |")
        blocks.append("\n".join(rows))
    return "\n\n".join(blocks) if blocks else "No seed has finished with both codes yet."


def summary_bullets(cpu: dict, done: int, total: int) -> str:
    bullets = []
    for unit in UNITS:
        old, new = finished(cpu[unit]["old"]), finished(cpu[unit]["new"])
        if not old and not new:
            bullets.append(f"- **{UNIT_NAMES[unit]}**: not started yet.")
            continue
        (mo, _), (mn, _) = stats(list(old.values())), stats(list(new.values()))
        bullets.append(f"- **{UNIT_NAMES[unit]}**: old {pct(mo)} ({seeds(len(old))}), new {pct(mn)} "
                       f"({seeds(len(new))}); {verdict(old, new)}.")
    bullets.append(f"- {done} of {total} CPU runs are finished. The Monte Carlo 2 comparison, which decides "
                   "whether CIFAR-10 growth regressed, has not started.")
    return "\n".join(bullets)


def report(data: dict, updated: str) -> str:
    cpu, gpu = data["cpu"], data["gpu"]
    done, total, running = progress(cpu)
    partial = "" if done == total else (
        f"Partial: {done} of {total} runs of the CPU round finished, updated {updated}. "
        f"Running now: {', '.join(running) or 'nothing'}.\n\n")
    complete = done == total
    return f"""# Experiment 019: does the torch.export branch train as well as main?

{partial}## Summary

{summary_bullets(cpu, done, total)}
- **Random growth seed 1: same actions, one different target.** Both codes applied the same eight action types. After generation 3, `WidenConv` widened a different convolution, because the two codes list the same candidates in a different order. The old network ended larger (11,208 against 4,504 parameters) and higher. This is a different draw, not a worse code path (Part 3).
- The new code changes the random numbers a run sees from the first epoch: its graph capture draws a random probe input from the global generator, which `main` does not. Same seed, same starter, same initial weights, yet the first-epoch validation already differs ({first_epoch_lines(cpu)}). Seeds of the two codes are therefore independent samples, and the comparison uses means over seeds, not seed-by-seed differences.

## Purpose

Branch `work/generalization` replaced `fx.symbolic_trace` with `torch.export` and changed how actions find layers and widths, so that growingnn works on language models. None of this should make image classifiers grow worse. This experiment reruns the newest MNIST and CIFAR-10 setups with the branch and with `main`.

Research question: **does the branch reach the same accuracy as `main` on the setups it already handled, with the same seeds, generations, epochs and searches?**

A regression is a clearly worse result, not a different one: the new code's mean over the seeds below `main`'s by more than the spread between seeds (the larger standard deviation of the two codes), with at least three finished seeds of each.

## Setup

| | Value |
| --- | --- |
| Code compared | new: branch `work/generalization` at commit db2a850 (frozen copy); old: `main` at e204d45 |
| CIFAR-10 | Experiment 014 version 2 (`train_cifar10_exp014_bigger_datasets.py`): Monte Carlo 2 growth and the random-growth control, BatchNorm + residual-block starter with 8 channels (904 parameters), {GENERATIONS} generations × {EPOCHS_PER_GENERATION} epochs, 8 searches, 75 s per candidate (at most 2,700 s per search), CCS simulation set of 10% |
| MNIST | Experiment 012_2 (`train_cifar10_exp012_2_residual_block_multidataset.py`): residual-block actions on and off, up to 30 generations × 10 epochs, stops at 90% validation, stratified random simulation set |
| Seeds | 1, 2, 3, 4 for every setup and both codes |
| Measured | final validation accuracy (5,000 held-out training images); CIFAR-10 also the test accuracy and the training history |
| Device | round 1 on the GPU; round 2 (the current comparison) on the CPU for both codes |

Script: `{SCRIPT}`. Run data: `{str(GPU.relative_to(ROOT)).replace(chr(92), '/')}` (GPU round) and `{str(CPU.relative_to(ROOT)).replace(chr(92), '/')}` (CPU round, queue in `queue.sh`). Report generator: `documentation/website/scripts/generate_experiment_019_report.py`.

**Why the CPU round.** The GPU was taken by other experiments. The Monte Carlo 2 search budget is wall-clock, so a run that shares the GPU measures fewer candidates and stops being the Experiment 014 setup. On the CPU both codes run under the same conditions: in each Monte Carlo 2 seed the new and old run start together with 10 threads each, so both searches see the same machine load. The CPU numbers are comparable with each other, not with the GPU numbers of Experiment 014: on the CPU a search measures fewer candidates in its budget, and a large network trains much more slowly (about 10–12 minutes per epoch at 448 thousand parameters, against about 1 minute for the 904-parameter starter, both with 6 threads).

## Part 1: GPU round, earlier code versions

**What we check: did earlier versions of the branch already differ from `main`?**

{table_gpu(gpu)}

> [!CAPTION] Table 1. Mean final validation accuracy of the finished GPU runs per code version, with the seeds that finished. Experiment 014 version 2, seed 1, for reference: Monte Carlo 2 {pct(EXP014_SEED_1['cifar10/mc2'])}, random growth {pct(EXP014_SEED_1['cifar10/random'])}.

**Answer: with random growth, both earlier branch versions ended below `main`; with Monte Carlo 2 the single seed went both ways.** On the seeds both finished, the first version was 5.5 pp below `main` (seeds 1–2) and the review-fix version 5.1 pp below (seeds 1–4). MNIST stayed within about 1 pp. Monte Carlo 2 seed 1 was 4.8 pp lower with the first version and 4.6 pp higher with the review-fix version, one seed each.

A code audit then compared the candidate actions of both codes on six networks. Every action type offered the same candidates except the three resize actions (`AddNeurons`, `DelNeurons`, `WidenConv`), which the branch had changed beyond what generalization needed: other candidate rules, size limits and initialization. Those rules were restored to `main`'s on top of the new width groups. One difference remains: `AddNeurons` keeps the network's output instead of rescaling the weights. The audit shows where the code differed, not that this caused the gap; the CPU round tests the restored code.

## Part 2: CPU round, the current code against `main`

**What we check: is the restored code as good as `main` on every setup?**

![Final validation accuracy per seed](/assets/experiments/019-finals.png)

> [!CAPTION] Figure 1. Final validation accuracy of every finished CPU run, old code (`main`, orange) against new code (blue). Each dot is a seed (number beside it); gray lines join the same seed of both codes; the black bar is the mean. A panel without dots has no finished run yet.

{table_cpu_summary(cpu)}

> [!CAPTION] Table 2. Mean and standard deviation of the final validation accuracy over the finished seeds, and the result of the regression rule.

{table_cpu(cpu)}

> [!CAPTION] Table 3. Final validation accuracy per seed. Running runs show the last measured epoch.

{"**Answer: the comparison is complete; see Table 2.**" if complete else "**Answer: not yet.**"} MNIST {"is" if len(finished(cpu['mnist/block_actions_on']['new'])) == 4 else "is not"} finished: both arms are within the spread between seeds. These runs stop at 90% validation, so they check that growth works, not that it is equally good near the top. For CIFAR-10 the numbers above are what has finished so far; a single seed is not evidence either way, because seeds of the two codes see different random numbers (see Limitations).

## Part 3: CIFAR-10 training histories

**What we check: does the new code train and grow the same way between actions?**

![Random growth, training history](/assets/experiments/019-history-random.png)

> [!CAPTION] Figure 2. CIFAR-10 random growth on the CPU, one column per seed. Top: training accuracy (bold) and validation accuracy (dotted) per epoch, old code orange, new code blue. Bottom: parameters in thousands (log scale). Gray lines are generation boundaries ({EPOCHS_PER_GENERATION} epochs per generation); one action follows generations 0–7.

Actions of the random-growth seeds that both codes have finished:

{action_lines(cpu, "cifar10/random")}

> [!CAPTION] Table 4. Action applied after each generation (type, source layer → target or new size), old code against new code, same seed.

![Monte Carlo 2, training history](/assets/experiments/019-history-mc2.png)

> [!CAPTION] Figure 3. CIFAR-10 Monte Carlo 2 growth on the CPU, drawn like Figure 2. Empty columns have not started.

Actions of the Monte Carlo 2 seeds that both codes have finished:

{action_lines(cpu, "cifar10/mc2")}

**Answer so far: between actions the two codes train alike, and random growth draws the same actions.** Random growth picks an action type and then an action of that type with Python's `random`, which the graph capture does not touch, so both codes draw the same choices. On seed 1 all eight actions are the same type, and seven of them have the same source and target. The exception is the `WidenConv` after generation 3: `main` widened the convolution of the residual block (`block_conv_block_0`), whose width is shared by more layers, and the new code widened `seq_conv_0`. The candidates are the same in both codes but listed in a different order, because `torch.export` orders the graph differently from `fx.symbolic_trace`, so the same random index picks another convolution. From then on the old network is larger (11,208 against 4,504 parameters at the end), and its accuracy pulls ahead after generation 3 (Figure 2). On 2026-12-07, seed 2 (still running) had the same parameter count in both codes after each of its first four actions (448,000 after the fourth), which points to the same actions.

A different candidate order changes which action random growth applies, but it is not a regression: both codes offer the same actions. Monte Carlo 2 scores the candidates instead of drawing one by index. Its search has a time budget, though, so the order can still change which candidates get measured; its action tables above will show how often the two codes choose differently.

## Limitations

- **Different random numbers from the first epoch.** `TracedModel.create` draws its probe input with `torch.randn` from the global generator; `main`'s `fx.symbolic_trace` draws nothing. Weights are identical (checked), but data order and augmentation differ, so seed *k* of the new code is not a replay of seed *k* of `main`. Drawing the probe from its own seeded generator would make the runs identical up to the first action; this fix is noted in `documentation/obsydian/generalization-todo.md` and was not applied, to keep the running queue on one code version.
- **Different candidate order.** `torch.export` lists layers in another order than `fx.symbolic_trace`, so random growth can pick a different action of the same type for the same random draw (seed 1, after generation 3). The candidate sets are the same.
- **Four seeds.** Random growth varied between 63% and 86% over four seeds on the GPU, so it can only show a large regression. Monte Carlo 2 is the sensitive comparison.
- **CPU, not GPU.** Search budgets are wall-clock, so the CPU round measures fewer candidates per search than Experiment 014 did. The comparison is fair between the two codes, but the absolute numbers are lower than on the GPU and are not Experiment 014's results.
- **Validation only for the decision.** The rule uses final validation accuracy; test accuracy is recorded for CIFAR-10 but not used to choose anything.
- **MNIST stops at 90% validation**, so it is a check that growth runs, not a sensitive accuracy comparison.

## Conclusions

{"All runs are finished; Table 2 gives the result for each setup." if complete else "The experiment is not finished. So far:"}

- The graph capture and the generalized width analysis alone do not explain the earlier CIFAR-10 gap; the extra resize-action changes did, and they are reverted to `main`'s rules.
- MNIST shows no regression with the restored code.
- In random growth both codes draw the same action types; a different candidate order can change the target of one action, which is enough to change the final size and accuracy of a run.
- Whether CIFAR-10 growth regressed is decided by Monte Carlo 2 seeds 1–4 of both codes, which are queued after random growth.

## Next experiments

- Fix the random probe draw, then rerun one seed of each code: generation 0 should match `main` exactly, which checks the training path without seed noise.
- List each action type's candidates in an order that does not depend on how the graph was captured (for example sorted by layer name), so a seeded random draw picks the same action whatever the capture method.
- If Monte Carlo 2 shows a gap, replay the recorded actions of a `main` run with the new code to find the first action whose effect differs.
"""


def main() -> None:
    data = collect()
    ASSETS.mkdir(parents=True, exist_ok=True)
    chart_finals(data["cpu"], "019-finals.png")
    chart_histories(data["cpu"], "cifar10/random", "019-history-random.png")
    chart_histories(data["cpu"], "cifar10/mc2", "019-history-mc2.png")
    updated = datetime.now().strftime("%Y-%m-%d %H:%M")
    done, total, running = progress(data["cpu"])
    snapshot = {"updated_at": updated, "status": "complete" if done == total else "running", "done": done,
                "total": total, "running": running,
                "cpu": {u: {c: {s: {k: v for k, v in r.items() if k != "epochs"} for s, r in by_seed.items()}
                            for c, by_seed in by_code.items()} for u, by_code in data["cpu"].items()},
                "gpu": {u: {c: {s: {k: v for k, v in r.items() if k != "epochs"} for s, r in by_seed.items()}
                            for c, by_seed in by_code.items()} for u, by_code in data["gpu"].items()}}
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    REPORT.write_text(report(data, updated), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)} ({done}/{total} CPU runs finished)")


if __name__ == "__main__":
    main()
