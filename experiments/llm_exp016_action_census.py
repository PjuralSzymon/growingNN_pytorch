"""Experiment 016: can growingnn read Hugging Face language models, and what can it do to them?

For each model, loaded the way a user would (``AutoModelForCausalLM.from_pretrained``, no code
from the model's repository), the run records:

1. capture: whether ``gnn.capture_model`` (torch.export) reads the model on token ids, and how long it takes;
2. structure: parameters, graph nodes, the layers growingnn finds and how many of them can change width;
3. candidates: every action the search could choose (``gnn.list_candidate_actions``), counted per action type;
4. execution: a seeded sample of the candidates of each action type, each executed on a copy of the
   model, with the change in logits and in next-token loss on a fixed text.

Nothing is trained. Runs on CPU only. Results are written after every model (``<model>/result.json``,
``progress.json``, ``summary.json``); a rerun skips the models that already have a result.

    pipenv run python -u experiments/llm_exp016_action_census.py
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import random
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # CPU only; set before torch reads it

import torch
import torch.nn as nn

import growingnn as gnn

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiments/output/llm/runs/exp016_action_census/v3"
MODELS = (
    "openai-community/gpt2",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen3.5-0.8B",
    "LiquidAI/LFM3-1.7B",
)
SEQUENCE_LENGTH = 16
SAMPLES_PER_TYPE = 3
SEED = 19
CPU_THREADS = 8
TEXT = ("The quick brown fox jumps over the lazy dog. Neural networks can grow while they learn, "
        "adding layers and neurons where the data asks for more capacity.")


class TokensToLogits(nn.Module):
    """Token ids in, next-token logits out, without the key-value cache."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, use_cache=False).logits


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"{now()} {message}", flush=True)


def slug(model_id: str) -> str:
    return model_id.replace("/", "__")


def error_text(error: BaseException) -> str:
    return f"{type(error).__name__}: {str(error).splitlines()[0][:300] if str(error) else ''}"


def parameter_count(captured) -> int:
    return sum(p.numel() for p in captured.gm.parameters())


# ----- one model ------------------------------------------------------------------------------

def structure(captured) -> dict:
    return {
        "parameters": parameter_count(captured),
        "graph_nodes": len(captured.gm.graph.nodes),
        "layers": len(captured.layers()),
        "layers_that_can_change_width": len(captured.resizable_layers()),
    }


def candidates_per_type(captured) -> tuple[dict, dict, float]:
    """Candidates the search could choose, counted per action type, and a seeded sample of at most
    SAMPLES_PER_TYPE of each type."""
    start = time.perf_counter()
    by_type: dict[str, list] = collections.defaultdict(list)
    for action in gnn.list_candidate_actions(captured):
        by_type[type(action).__name__].append(action)
    seconds = round(time.perf_counter() - start, 1)
    rng = random.Random(SEED)
    counts = {name: {"count": len(found)} for name, found in by_type.items()}
    samples = {name: rng.sample(found, min(SAMPLES_PER_TYPE, len(found))) for name, found in by_type.items()}
    return counts, samples, seconds


def next_token_loss(gm: nn.Module, tokens: torch.Tensor) -> float:
    with torch.no_grad():
        logits = gm(tokens)
    return float(nn.functional.cross_entropy(logits[0, :-1].float(), tokens[0, 1:]))


def describe(action) -> str:
    params = [p for p in action.params if isinstance(p, (str, int, float))]
    return f"{type(action).__name__}{params[:3]}"


def execute_sample(captured, samples: dict[str, list], tokens: torch.Tensor) -> list[dict]:
    captured.gm.eval()
    with torch.no_grad():
        logits_before = captured.gm(tokens)
    loss_before = next_token_loss(captured.gm, tokens)
    parameters_before = parameter_count(captured)
    results = []
    for name, sample in samples.items():
        for action in sample:
            entry = {"type": name, "action": describe(action)}
            start = time.perf_counter()
            candidate = copy.deepcopy(captured)
            try:
                action.execute(candidate)
                candidate.gm.eval()
                with torch.no_grad():
                    logits = candidate.gm(tokens)
                entry.update(ok=logits.shape == logits_before.shape,
                             max_logit_change=float((logits - logits_before).abs().max()),
                             loss_after=next_token_loss(candidate.gm, tokens),
                             parameter_change=parameter_count(candidate) - parameters_before)
            except Exception as error:  # noqa: BLE001 - a failing action is a finding
                entry.update(ok=False, error=error_text(error))
            entry["seconds"] = round(time.perf_counter() - start, 2)
            entry["loss_before"] = loss_before
            log(f"  execute {entry['action']}: ok={entry['ok']} "
                f"change={entry.get('max_logit_change')} error={entry.get('error')}")
            results.append(entry)
            del candidate
    return results


def run_model(model_id: str) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    result: dict = {"model": model_id, "started_at": now(), "stages": {}}
    stage = result["stages"]
    start = time.perf_counter()
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        result["model_class"] = type(model).__name__
        stage["load"] = {"ok": True, "seconds": round(time.perf_counter() - start, 1)}
    except Exception as error:  # noqa: BLE001
        stage["load"] = {"ok": False, "error": error_text(error), "trace": traceback.format_exc()[-2000:]}
        return result
    log(f"  loaded {type(model).__name__} in {stage['load']['seconds']} s")

    start = time.perf_counter()
    try:
        captured = gnn.capture_model(TokensToLogits(model), (1, SEQUENCE_LENGTH), torch.long)
        stage["capture"] = {"ok": True, "seconds": round(time.perf_counter() - start, 1)}
    except Exception as error:  # noqa: BLE001 - a model torch.export cannot read is a finding
        stage["capture"] = {"ok": False, "seconds": round(time.perf_counter() - start, 1),
                            "error": error_text(error), "trace": traceback.format_exc()[-2000:]}
        return result
    log(f"  captured in {stage['capture']['seconds']} s")

    start = time.perf_counter()
    try:
        result["structure"] = structure(captured)
        stage["roles"] = {"ok": True, "seconds": round(time.perf_counter() - start, 1)}
    except Exception as error:  # noqa: BLE001
        stage["roles"] = {"ok": False, "error": error_text(error), "trace": traceback.format_exc()[-2000:]}
        return result
    log(f"  layers found in {stage['roles']['seconds']} s: {result['structure']}")

    try:
        result["actions_default_limit"], samples, result["candidates_seconds"] = candidates_per_type(captured)
    except Exception as error:  # noqa: BLE001 - a failing generator is a finding
        result["candidates_error"] = error_text(error)
        result["candidates_trace"] = traceback.format_exc()[-2000:]
        return result
    log(f"  candidates: { {name: c['count'] for name, c in result['actions_default_limit'].items()} }")

    tokens = tokenizer(TEXT, return_tensors="pt").input_ids
    result["executed"] = execute_sample(captured, samples, tokens)
    result["finished_at"] = now()
    return result


# ----- run ------------------------------------------------------------------------------------

def summarize(output: Path, models: list[str], status: str, running: str | None, started_at: str,
              started: float) -> None:
    results = [json.loads((output / slug(m) / "result.json").read_text(encoding="utf-8"))
               for m in models if (output / slug(m) / "result.json").exists()]
    progress = {"status": status, "done": len(results), "total": len(models), "running": running,
                "started_at": started_at, "updated_at": now(),
                "elapsed_seconds": round(time.perf_counter() - started, 1)}
    write_json(output / "progress.json", progress)
    write_json(output / "summary.json", {**progress, "models": results,
                                          "settings": {"sequence_length": SEQUENCE_LENGTH,
                                                       "samples_per_type": SAMPLES_PER_TYPE,
                                                       "seed": SEED, "cpu_threads": CPU_THREADS,
                                                       "text": TEXT}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    args = parser.parse_args()

    torch.set_num_threads(CPU_THREADS)
    gnn.seed_all(SEED)
    started, started_at = time.perf_counter(), now()
    status = "failed"
    try:
        for model_id in args.models:
            path = args.output / slug(model_id) / "result.json"
            if path.exists():
                log(f"SKIP {model_id}: already done")
                continue
            summarize(args.output, args.models, "running", model_id, started_at, started)
            log(f"START {model_id}")
            unit_start = time.perf_counter()
            result = run_model(model_id)
            result["seconds"] = round(time.perf_counter() - unit_start, 1)
            write_json(path, result)
            executed = result.get("executed", [])
            log(f"DONE {model_id}: {result['seconds']} s, stages={ {k: v['ok'] for k, v in result['stages'].items()} }, "
                f"executed {sum(e['ok'] for e in executed)}/{len(executed)} ok")
        status = "complete"
    finally:
        summarize(args.output, args.models, status, None, started_at, started)


if __name__ == "__main__":
    main()
