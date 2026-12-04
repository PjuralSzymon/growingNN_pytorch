"""Experiment 016: can growingnn capture small Hugging Face language models and what can it do to them?

For each model, loaded the way a user would (``AutoModelForCausalLM.from_pretrained``, no code
from the model's repository), the run records:

1. capture: whether ``TracedModel.create`` (torch.export) succeeds on token ids, and how long it takes;
2. structure: parameters, graph operations, the layers the operation roles find, and the width
   groups (resizable, pinned, blocked);
3. actions: how many candidates every action type offers, with the default size limit on new
   layers and without it. Action generation builds every candidate's new layer at once, which
   does not fit in memory without the limit, so the count without the limit replaces new layers
   with an empty placeholder;
4. execution: a seeded sample of the default-limit candidates per action type, each executed on a
   copy of the model, with the change in logits and in next-token loss on a fixed text.

Runs on CPU only, so it can share the machine with a GPU experiment. Results are written after
every model (``<model>/result.json``, ``progress.json``, ``summary.json``); a rerun skips the
models that already have a result.

    pipenv run python -u experiments/llm_exp016_action_census.py
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import json
import os
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import growingnn.core.config as growingnn_config
from growingnn.actions.action import Layer_Type
from growingnn.actions.add_neurons import AddNeurons
from growingnn.actions.add_normalization import AddNormalization
from growingnn.actions.add_res_conv_layer import AddResConvLayer
from growingnn.actions.add_res_linear_layer import AddResLinearLayer
from growingnn.actions.add_seq_conv_layer import AddSeqConvLayer
from growingnn.actions.add_seq_dropout_layer import AddSeqDropoutLayer
from growingnn.actions.add_seq_linear_layer import AddSeqLinearLayer
from growingnn.actions.delete_layer import DelLayer
from growingnn.actions.delete_neurons import DelNeurons
from growingnn.actions.residual_block import ResidualBlockAction
from growingnn.actions.utils.layer_Factory import ConvFactory, LinearFactory
from growingnn.actions.widen_conv import WidenConv
from growingnn.core.traced_model import TracedModel, layer_name

OUTPUT = ROOT / "experiments/output/llm/runs/exp016_action_census/v1"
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

# The action types of growingnn.actions.registry, each with its own call so it can be timed.
ACTION_TYPES = (
    ("AddNeurons x1.5", lambda t: AddNeurons.generate_all_actions(t, ratio=1.5)),
    ("DelNeurons x0.5", lambda t: DelNeurons.generate_all_actions(t, ratio=0.5)),
    ("WidenConv", lambda t: WidenConv.generate_all_actions(t)),
    ("AddSeqLinearLayer", lambda t: AddSeqLinearLayer.generate_all_actions(t)),
    ("AddResLinearLayer", lambda t: AddResLinearLayer.generate_all_actions(t, layer_types=(Layer_Type.EYE, Layer_Type.ZERO))),
    ("AddSeqConvLayer", lambda t: AddSeqConvLayer.generate_all_actions(t, add_batchnorm_and_relu=False)),
    ("AddResConvLayer", lambda t: AddResConvLayer.generate_all_actions(t)),
    ("AddSeqDropoutLayer", lambda t: AddSeqDropoutLayer.generate_all_actions(t, p=0.1)),
    ("AddNormalization", lambda t: AddNormalization.generate_all_actions(t)),
    ("DelLayer", lambda t: DelLayer.generate_all_actions(t)),
    ("ResidualBlockAction", lambda t: ResidualBlockAction.generate_all_actions(t, grow=True, shrink=True)),
)
NO_LIMIT = 10**15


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


# ----- one model ------------------------------------------------------------------------------

def structure(traced: TracedModel) -> dict:
    gm = traced.gm
    ops = collections.Counter(node.op for node in gm.graph.nodes)
    functions = collections.Counter(str(node.target) for node in gm.graph.nodes if node.op == "call_function")
    modules = collections.Counter(type(gm.get_submodule(str(node.target))).__name__
                                  for node in gm.graph.nodes if node.op == "call_module")
    layers = traced.layers()
    layer_classes = collections.Counter(type(gm.get_submodule(name)).__name__ for name in layers)
    groups = traced.width_groups().all()
    width_groups = [g for g in groups if g.producers or g.absorbers]
    resizable = traced.resizable_layers()
    return {
        "parameters": sum(p.numel() for p in gm.parameters()),
        "graph_nodes": len(gm.graph.nodes),
        "node_kinds": dict(ops),
        "top_functions": functions.most_common(15),
        "module_calls": dict(modules.most_common()),
        "layers": len(layers),
        "layer_classes": dict(layer_classes.most_common()),
        "width_groups": {
            "total": len(width_groups),
            "resizable": sum(g.resizable for g in width_groups),
            "pinned": sum(g.pinned for g in width_groups),
            "blocked": sum(g.blocked and not g.pinned for g in width_groups),
            "other": sum(not (g.resizable or g.pinned or g.blocked) for g in width_groups),
        },
        "resizable_groups": [
            {"layer": name, "size": g.size, "producers": len(g.producer_nodes),
             "readers": len({p.name for p in g.absorbers}), "per_feature": len(g.features)}
            for name, g in resizable.items()],
        "blocked_examples": sorted({layer_name(node) for node in gm.graph.nodes
                                    for g in [traced.layer_output_group(layer_name(node))]
                                    if node.op == "call_module" and g is not None and g.blocked})[:12],
    }


@contextlib.contextmanager
def new_layers_not_built():
    """Replace the layer factories with an empty placeholder, so candidates can be counted
    without allocating the layer each of them would add."""
    names = {LinearFactory: ("create_linear",),
             ConvFactory: ("create_eye_conv", "create_zero_conv", "create_zero_conv_before_linear")}
    saved = {(cls, name): cls.__dict__[name] for cls, methods in names.items() for name in methods}
    try:
        for cls, name in saved:
            setattr(cls, name, staticmethod(lambda *args, **kwargs: nn.Identity()))
        yield
    finally:
        for (cls, name), method in saved.items():
            setattr(cls, name, method)


def census(traced: TracedModel, limit: int | None, keep: int) -> tuple[dict, dict]:
    """Candidates per action type, with MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE set to *limit*,
    and a seeded sample of at most *keep* candidates per type."""
    saved = growingnn_config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE
    if limit is not None:
        growingnn_config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE = limit
    counts, samples = {}, {}
    rng = random.Random(SEED)
    try:
        for name, generate in ACTION_TYPES:
            start = time.perf_counter()
            try:
                found = generate(traced)
                counts[name] = {"count": len(found), "seconds": round(time.perf_counter() - start, 2)}
                samples[name] = rng.sample(found, min(keep, len(found)))
                del found
            except Exception as error:  # noqa: BLE001 - a failing generator is a finding
                counts[name] = {"count": None, "seconds": round(time.perf_counter() - start, 2),
                                "error": error_text(error)}
            log(f"  {name}: {counts[name]}")
    finally:
        growingnn_config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE = saved
    return counts, samples


def next_token_loss(gm: nn.Module, tokens: torch.Tensor) -> float:
    with torch.no_grad():
        logits = gm(tokens)
    return float(nn.functional.cross_entropy(logits[0, :-1].float(), tokens[0, 1:]))


def describe(action) -> str:
    params = [p for p in action.params if isinstance(p, (str, int, float))]
    return f"{type(action).__name__}{params[:3]}"


def execute_sample(traced: TracedModel, samples: dict[str, list], tokens: torch.Tensor) -> list[dict]:
    traced.gm.eval()
    with torch.no_grad():
        logits_before = traced.gm(tokens)
    loss_before = next_token_loss(traced.gm, tokens)
    params_before = sum(p.numel() for p in traced.gm.parameters())
    results = []
    for name, sample in samples.items():
        for action in sample:
            entry = {"type": name, "action": describe(action)}
            start = time.perf_counter()
            candidate = copy.deepcopy(traced)
            try:
                action.execute(candidate)
                candidate.gm.eval()
                with torch.no_grad():
                    logits = candidate.gm(tokens)
                entry.update(ok=logits.shape == logits_before.shape,
                             max_logit_change=float((logits - logits_before).abs().max()),
                             loss_after=next_token_loss(candidate.gm, tokens),
                             parameter_change=sum(p.numel() for p in candidate.gm.parameters()) - params_before)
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
        traced = TracedModel.create(TokensToLogits(model), (1, SEQUENCE_LENGTH), torch.long)
        stage["capture"] = {"ok": True, "seconds": round(time.perf_counter() - start, 1)}
    except Exception as error:  # noqa: BLE001 - a model torch.export cannot capture is a finding
        stage["capture"] = {"ok": False, "seconds": round(time.perf_counter() - start, 1),
                            "error": error_text(error), "trace": traceback.format_exc()[-2000:]}
        return result
    log(f"  captured in {stage['capture']['seconds']} s")

    start = time.perf_counter()
    try:
        result["structure"] = structure(traced)
        stage["roles"] = {"ok": True, "seconds": round(time.perf_counter() - start, 1)}
    except Exception as error:  # noqa: BLE001
        stage["roles"] = {"ok": False, "error": error_text(error), "trace": traceback.format_exc()[-2000:]}
        return result
    log(f"  roles in {stage['roles']['seconds']} s: {result['structure']['width_groups']}")

    log("  candidates with the default limit")
    result["actions_default_limit"], samples = census(traced, None, SAMPLES_PER_TYPE)
    log("  candidates without the limit (new layers not built)")
    with new_layers_not_built():
        result["actions_no_limit"], _ = census(traced, NO_LIMIT, 0)

    tokens = tokenizer(TEXT, return_tensors="pt").input_ids
    result["executed"] = execute_sample(traced, samples, tokens)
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
                                                       "default_limit": growingnn_config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE,
                                                       "text": TEXT}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only; read when CUDA first initializes
    torch.set_num_threads(CPU_THREADS)
    torch.manual_seed(SEED)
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
