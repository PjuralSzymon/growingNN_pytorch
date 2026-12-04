"""Experiment 18: grow SmolLM2-360M with growingNN and retrain it on the open data it was trained on.

SmolLM2 (Hugging Face, Apache 2.0) documents its pretraining mix; its largest component is
FineWeb-Edu, which this experiment streams (``HuggingFaceFW/fineweb-edu``, config ``sample-10BT``).
Documents are split into held-out validation documents and training documents, cut into windows
of text (one window is an example, its document is its stratum for the simulation set).

The model is loaded the way a user loads it, captured with torch.export on the GPU, and grown by
``train_generations``: each generation trains, the simulation search chooses one architecture action
(scored on the simulation set with the next-token task), applies it with the function-preserving
edit, and trains again. Every generation is written to disk as it finishes, together with the
architecture (parameter count and the action) so the architecture history is visible.

Setting: GPU. Run from the repo root:

    pipenv run python -u experiments/llm_exp018_smollm2_growth.py --smoke     (a few minutes, checks the pipeline)
    pipenv run python -u experiments/llm_exp018_smollm2_growth.py            (the full run)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from growingnn.core.config import RunningConfig  # noqa: E402
from growingnn.core.traced_model import TracedModel  # noqa: E402
from growingnn.simulation.simulation_algorithms import montecarlo_alg  # noqa: E402
from growingnn.simulation.score_functions.simulation_score import SimulationScore  # noqa: E402
from growingnn.simulation.simulation_schedulers import AlwaysSimulationScheduler  # noqa: E402
from growingnn.training.lr_scheduler_action import ActionLearningRateScheduler, ScheduleMode  # noqa: E402
from growingnn.training.task import NextTokenTask  # noqa: E402
from growingnn.training.trainer import train_generations  # noqa: E402
from llm_exp016_action_census import TokensToLogits  # noqa: E402
from llm_exp017_tinystories_actions import build_windows, loader  # noqa: E402

MODEL = "HuggingFaceTB/SmolLM2-360M"
DATASET = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG = "sample-10BT"
OUTPUT = ROOT / "experiments/output/llm/runs/exp018_smollm2_growth/v1"
SEQUENCE_LENGTH = 256
TRAIN_DOCUMENTS = 4000
VALIDATION_DOCUMENTS = 400
TRAIN_WINDOWS = 8192
VALIDATION_WINDOWS = 1024
BATCH_SIZE = 8
GENERATIONS = 6
EPOCHS_PER_GENERATION = 1
SIMULATION_SIZE = 256
LEARNING_RATE = 1e-4
MOMENTUM = 0.9
SEED = 21


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"{now()} {message}", flush=True)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def stream_documents(skip: int, count: int) -> list[str]:
    """Documents ``skip`` to ``skip + count`` of FineWeb-Edu's first sample shard, read directly from
    its parquet file (no extra library needed)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    shard = sorted(f for f in list_repo_files(DATASET, repo_type="dataset")
                   if f.startswith(f"sample/{DATASET_CONFIG.replace('sample-', '').upper()}/"))[0]
    path = hf_hub_download(DATASET, shard, repo_type="dataset")
    table = pq.read_table(path, columns=["text"])
    texts = table.column("text").to_pylist()
    if skip + count > len(texts):
        raise ValueError(f"{shard} has {len(texts)} documents; need {skip + count}")
    return texts[skip:skip + count]


def architecture(gm: nn.Module) -> dict:
    """What the grown model looks like now: parameters and the sizes of its linear layers."""
    widths = {}
    for name, module in gm.named_modules():
        if isinstance(module, nn.Linear) and module.out_features >= 512:
            widths[name] = module.out_features
    return {"parameters": sum(p.numel() for p in gm.parameters()), "wide_linear_layers": len(widths),
            "largest_linear_out": max(widths.values()) if widths else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--smoke", action="store_true", help="a few generations on small data")
    args = parser.parse_args()

    global TRAIN_DOCUMENTS, VALIDATION_DOCUMENTS, TRAIN_WINDOWS, VALIDATION_WINDOWS, GENERATIONS, SIMULATION_SIZE
    if args.smoke:
        TRAIN_DOCUMENTS, VALIDATION_DOCUMENTS, TRAIN_WINDOWS, VALIDATION_WINDOWS = 40, 10, 64, 16
        GENERATIONS, SIMULATION_SIZE = 2, 16

    if not torch.cuda.is_available():
        raise SystemExit("this experiment needs the GPU")
    device = "cuda"
    torch.manual_seed(SEED)
    started_at = now()
    args.output.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    log(f"loading {MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    hf_model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval().to(device)
    model = TokensToLogits(hf_model)
    traced = TracedModel.create(model, (1, SEQUENCE_LENGTH), torch.long)
    log(f"captured: {architecture(traced.gm)}")

    log(f"streaming {DATASET}/{DATASET_CONFIG}")
    train_texts = stream_documents(0, TRAIN_DOCUMENTS)
    val_texts = stream_documents(TRAIN_DOCUMENTS, VALIDATION_DOCUMENTS)
    train_data = build_windows(tokenizer, train_texts, TRAIN_WINDOWS)
    val_data = build_windows(tokenizer, val_texts, VALIDATION_WINDOWS)
    train_loader = loader(train_data, BATCH_SIZE, shuffle=True, seed=SEED)
    val_loader = loader(val_data, BATCH_SIZE, shuffle=False)
    log(f"{len(train_data)} training windows, {len(val_data)} validation windows")

    config = RunningConfig(
        generations=1,
        epochs=EPOCHS_PER_GENERATION,
        lr_scheduler=ActionLearningRateScheduler(ScheduleMode.CONSTANT, alpha=LEARNING_RATE),
        simulation_alg=montecarlo_alg,
        simulation_scheduler=AlwaysSimulationScheduler(0, GENERATIONS),
        simulation_set_size=SIMULATION_SIZE,
        simulation_score=SimulationScore(weight_acc=0.0, weight_loss=1.0, weight_countW=0.0),
        criterion=nn.CrossEntropyLoss(),
        quiet=False,
        device=device,
        momentum=MOMENTUM,
        task=NextTokenTask(),
    )

    # One call covers every generation: train_generations never simulates on its last generation,
    # so calling it once per generation would switch the search off.
    config.generations = GENERATIONS
    start = time.perf_counter()
    grown, history = train_generations(traced.gm, train_loader, val_loader, config, task=NextTokenTask())
    for generation in sorted(set(history["generation"])):
        rows = [i for i, g in enumerate(history["generation"]) if g == generation]
        last = rows[-1]
        action_rows = [i for i, g in enumerate(history["action_generation"]) if g == generation]
        step = {
            "generation": generation,
            "val_loss": history["val_loss"][last],
            "val_acc": history["val_acc"][last],
            "train_loss": history["train_loss"][last],
            "param_count": history["param_count"][last],
            "action": [{"name": history["action_name"][i], "from": history["action_from"][i],
                        "to": history["action_to"][i]} for i in action_rows],
            "finished_at": now(),
        }
        write_json(args.output / f"generation_{generation}.json", step)
        log(f"generation {generation}: val loss {step['val_loss']:.4f} acc {step['val_acc']:.4f} "
            f"actions {[a['name'] for a in step['action']] or 'none'} params {step['param_count']:,}")
    write_json(args.output / "summary.json", {
        "model": MODEL, "dataset": f"{DATASET}/{DATASET_CONFIG}", "started_at": started_at,
        "finished_at": now(), "seconds": round(time.perf_counter() - start, 1),
        "generations": GENERATIONS, "history": {k: v for k, v in history.items()},
        "final_parameters": sum(p.numel() for p in grown.parameters()),
    })

if __name__ == "__main__":
    main()
