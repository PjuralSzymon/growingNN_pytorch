"""Experiment 17: does an architecture action help a language model learn TinyStories?

For GPT-2 and Qwen2.5-0.5B (Hugging Face weights, loaded the way a user loads them):

1. baseline: the pretrained model's next-token loss on held-out TinyStories windows;
2. control: train it on the same windows for a fixed budget, with no action, for several seeds;
3. action: for every sampled candidate of every action type (from the same census as Experiment 16),
   apply it to a copy, measure the loss right after the action, then train with exactly the
   control's budget and seeds.

The simulation set is the generalized one: stratified sampling over TinyStories stories (each
window's story is its stratum), scored by the pretrained model's per-window loss, through the
same ``sample_loaders`` the search uses. Every action is also measured on that set.

Results are written after every unit (``<model>/<unit>.json``, ``progress.json``, ``summary.json``)
so a partial run can be reported. A rerun skips finished units.

    pipenv run python -u experiments/llm_exp017_tinystories_actions.py
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the models and the dataset are cached
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from growingnn.core.traced_model import TracedModel  # noqa: E402
from growingnn.simulation.simulation_sets import StratifiedRandomSimulationSet  # noqa: E402
from growingnn.training.gradient_descent import _evaluate, gradient_descent  # noqa: E402
from growingnn.training.lr_scheduler_action import ActionLearningRateScheduler, ScheduleMode  # noqa: E402
from growingnn.training.task import NextTokenTask  # noqa: E402
from llm_exp016_action_census import TokensToLogits, census, slug  # noqa: E402

OUTPUT = ROOT / "experiments/output/llm/runs/exp017_tinystories_actions/v1"
MODELS = ("openai-community/gpt2", "Qwen/Qwen2.5-0.5B")
TINYSTORIES = "roneneldan/TinyStories"
SEQUENCE_LENGTH = 128
TRAIN_STORIES = 3000
VALIDATION_STORIES = 300
TRAIN_WINDOWS = 2048
VALIDATION_WINDOWS = 512
SIMULATION_SIZE = 256
BATCH_SIZE = {"openai-community/gpt2": 16, "Qwen/Qwen2.5-0.5B": 8}
EPOCHS = 2
LEARNING_RATE = 1e-4
MOMENTUM = 0.9
CONTROL_SEEDS = (0, 1)
SAMPLES_PER_TYPE = 5
SEED = 20


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"{now()} {message}", flush=True)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class Windows(Dataset):
    """Token windows of consecutive TinyStories text, with the story of each window as its group."""

    def __init__(self, inputs: torch.Tensor, targets: torch.Tensor, groups: torch.Tensor):
        self.inputs, self.targets, self.groups = inputs, targets, groups

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]


def read_stories(split_pattern: str, count: int) -> list[str]:
    import glob

    import pyarrow.parquet as pq

    files = sorted(glob.glob(split_pattern))
    if not files:
        raise FileNotFoundError(f"no TinyStories file matches {split_pattern}; is the dataset cached?")
    texts = pq.read_table(files[0], columns=["text"]).column("text").to_pylist()
    return texts[:count]


def build_windows(tokenizer, texts: list[str], max_windows: int) -> Windows:
    """Concatenate the stories (end-of-text between them) and cut non-overlapping windows."""
    eos = tokenizer.eos_token_id
    stream: list[int] = []
    story_of: list[int] = []
    for story, text in enumerate(texts):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"] + [eos]
        stream.extend(ids)
        story_of.extend([story] * len(ids))
    stream_t = torch.tensor(stream, dtype=torch.long)
    story_t = torch.tensor(story_of, dtype=torch.long)
    count = min(max_windows, (len(stream) - 1) // SEQUENCE_LENGTH)
    starts = torch.arange(count) * SEQUENCE_LENGTH
    offsets = torch.arange(SEQUENCE_LENGTH + 1)
    chunks = stream_t[starts[:, None] + offsets[None, :]]
    return Windows(chunks[:, :-1].clone(), chunks[:, 1:].clone(), story_t[starts])


def loader(dataset: Dataset, batch: int, shuffle: bool, seed: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, generator=generator)


def load_model(model_id: str, device: str):
    """Capture the model on the device it trains on: torch.export bakes the device of factory
    operations (such as arange) into the graph, so a CPU capture cannot run on CUDA."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    traced = TracedModel.create(TokensToLogits(model), (1, SEQUENCE_LENGTH), torch.long)
    return traced, tokenizer


def train(gm: nn.Module, train_loader: DataLoader, val_loader: DataLoader, seed: int, device: str):
    """Train with the fixed budget. Returns (model, history) and leaves the model on *device*."""
    torch.manual_seed(seed)
    optimizer = torch.optim.SGD(gm.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)
    scheduler = ActionLearningRateScheduler(ScheduleMode.CONSTANT, alpha=LEARNING_RATE)
    return gradient_descent(
        gm, EPOCHS, train_loader, val_loader, nn.CrossEntropyLoss(), scheduler,
        optimizer=optimizer, quiet=True, device=device, task=NextTokenTask(),
    )


def evaluate(gm: nn.Module, data: DataLoader, device: str) -> tuple[float, float]:
    return _evaluate(gm, data, nn.CrossEntropyLoss(), torch.device(device), NextTokenTask())


def unit_path(output: Path, model_id: str, name: str) -> Path:
    return output / slug(model_id) / f"{name}.json"


def run_model(model_id: str, output: Path, device: str) -> None:
    traced, tokenizer = load_model(model_id, device)
    batch = BATCH_SIZE[model_id]
    stories_train = read_stories(
        os.path.expanduser("~/.cache/huggingface/hub/datasets--roneneldan--TinyStories/snapshots/*/data/train-*.parquet"),
        TRAIN_STORIES)
    stories_val = read_stories(
        os.path.expanduser("~/.cache/huggingface/hub/datasets--roneneldan--TinyStories/snapshots/*/data/validation-*.parquet"),
        VALIDATION_STORIES)
    train_data = build_windows(tokenizer, stories_train, TRAIN_WINDOWS)
    val_data = build_windows(tokenizer, stories_val, VALIDATION_WINDOWS)
    train_loader = loader(train_data, batch, shuffle=True, seed=SEED)
    val_loader = loader(val_data, batch, shuffle=False)
    task = NextTokenTask()
    log(f"  {model_id}: {len(train_data)} train windows from {len(set(train_data.groups.tolist()))} stories, "
        f"{len(val_data)} validation windows")

    base_gm = copy.deepcopy(traced.gm).eval()
    sim_train, sim_val = StratifiedRandomSimulationSet().sample_loaders(
        train_loader, val_loader, SIMULATION_SIZE, seed=SEED, task=task, model=base_gm)
    sim_stories = len(set(NextTokenTask().strata(sim_train.dataset).tolist()))
    log(f"  simulation set: {len(sim_train.dataset)} train windows from {sim_stories} stories, "
        f"{len(sim_val.dataset)} validation windows")

    base_loss, base_acc = evaluate(base_gm, val_loader, device)
    base_sim_loss, _ = evaluate(base_gm, sim_val, device)
    write_json(unit_path(output, model_id, "baseline"), {
        "model": model_id, "val_loss": base_loss, "val_token_accuracy": base_acc,
        "simulation_val_loss": base_sim_loss, "parameters": sum(p.numel() for p in base_gm.parameters()),
        "finished_at": now()})
    log(f"DONE baseline {model_id}: val loss {base_loss:.4f}, token accuracy {base_acc:.4f}")

    control_losses = []
    for seed in CONTROL_SEEDS:
        name = f"control_seed{seed}"
        if unit_path(output, model_id, name).exists():
            control_losses.append(json.loads(unit_path(output, model_id, name).read_text())["val_loss"])
            continue
        log(f"START {name} {model_id}")
        start = time.perf_counter()
        gm = copy.deepcopy(base_gm)
        gm, history = train(gm, train_loader, val_loader, seed, device)
        sim_loss, _ = evaluate(gm, sim_val, device)
        result = {"unit": name, "model": model_id, "seed": seed, "val_loss": history["val_loss"][-1],
                  "train_loss": history["train_loss"][-1], "val_loss_by_epoch": history["val_loss"],
                  "simulation_val_loss": sim_loss, "seconds": round(time.perf_counter() - start, 1),
                  "finished_at": now()}
        write_json(unit_path(output, model_id, name), result)
        control_losses.append(result["val_loss"])
        log(f"DONE {name} {model_id}: val loss {result['val_loss']:.4f} in {result['seconds']} s")

    counts, samples = census(traced, None, SAMPLES_PER_TYPE)
    write_json(output / slug(model_id) / "candidates.json", counts)
    for type_name, actions in samples.items():
        for index, action in enumerate(actions):
            name = f"action_{type_name.replace(' ', '')}_{index}".replace("/", "_")
            if unit_path(output, model_id, name).exists():
                continue
            log(f"START {name} {model_id}: {action}")
            start = time.perf_counter()
            result = {"unit": name, "model": model_id, "type": type_name, "action": str(action),
                      "control_val_loss": sum(control_losses) / len(control_losses),
                      "baseline_val_loss": base_loss}
            try:
                candidate = copy.deepcopy(traced)
                action.execute(candidate)
                gm = candidate.gm
                result["val_loss_right_after_action"], result["token_accuracy_right_after_action"] = evaluate(
                    gm, val_loader, device)
                result["parameters"] = sum(p.numel() for p in candidate.gm.parameters())
                gm, history = train(gm, train_loader, val_loader, CONTROL_SEEDS[0], device)
                result["val_loss"] = history["val_loss"][-1]
                result["train_loss"] = history["train_loss"][-1]
                result["val_loss_by_epoch"] = history["val_loss"]
                result["simulation_val_loss"], _ = evaluate(gm, sim_val, device)
                result["ok"] = True
            except Exception as error:  # noqa: BLE001 - a failing action is a finding
                result["ok"] = False
                result["error"] = f"{type(error).__name__}: {str(error).splitlines()[0][:300] if str(error) else ''}"
                result["trace"] = traceback.format_exc()[-1500:]
            result["seconds"] = round(time.perf_counter() - start, 1)
            result["finished_at"] = now()
            write_json(unit_path(output, model_id, name), result)
            if device == "cuda":
                torch.cuda.empty_cache()
            candidate = gm = None
            if device == "cuda":
                torch.cuda.empty_cache()
            if result["ok"]:
                log(f"DONE {name} {model_id}: after action {result['val_loss_right_after_action']:.4f}, "
                    f"after training {result['val_loss']:.4f} (control {result['control_val_loss']:.4f})")
            else:
                log(f"FAILED {name} {model_id}: {result['error']}")


def summarize(output: Path, status: str, started_at: str, started: float, running: str | None) -> None:
    units = sorted(output.rglob("*.json"))
    units = [u for u in units if u.name not in ("progress.json", "summary.json")]
    progress = {"status": status, "units_done": len(units), "running": running,
                "started_at": started_at, "updated_at": now(),
                "elapsed_seconds": round(time.perf_counter() - started, 1)}
    write_json(output / "progress.json", progress)
    write_json(output / "summary.json", {**progress, "units": [json.loads(u.read_text(encoding="utf-8")) for u in units]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    parser.add_argument("--smoke", action="store_true", help="a few steps of each kind, to test the script")
    args = parser.parse_args()
    if args.smoke:
        global TRAIN_STORIES, VALIDATION_STORIES, TRAIN_WINDOWS, VALIDATION_WINDOWS, SIMULATION_SIZE
        global EPOCHS, SAMPLES_PER_TYPE
        TRAIN_STORIES, VALIDATION_STORIES, TRAIN_WINDOWS, VALIDATION_WINDOWS = 60, 20, 64, 32
        SIMULATION_SIZE, EPOCHS, SAMPLES_PER_TYPE = 16, 1, 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    started, started_at = time.perf_counter(), now()
    status = "failed"
    try:
        for model_id in args.models:
            log(f"START {model_id} on {device}")
            summarize(args.output, "running", started_at, started, model_id)
            run_model(model_id, args.output, device)
            log(f"DONE {model_id}")
        status = "complete"
    finally:
        summarize(args.output, status, started_at, started, None)


if __name__ == "__main__":
    main()
