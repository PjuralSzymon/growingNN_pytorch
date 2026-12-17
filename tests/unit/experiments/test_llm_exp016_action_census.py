"""Experiment 016 writes partial results after every model, and its steps work on a small language model."""

import json
import sys
import time
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

with pytest.MonkeyPatch.context() as environment:  # the script hides the GPU; undo it for the other tests
    environment.setenv("CUDA_VISIBLE_DEVICES", "-1")
    import llm_exp016_action_census as experiment  # noqa: E402


def _finished_model(model_id: str) -> dict:
    return {
        "model": model_id, "model_class": "FakeForCausalLM",
        "stages": {"load": {"ok": True, "seconds": 1.0}, "capture": {"ok": True, "seconds": 1.0},
                   "roles": {"ok": True, "seconds": 1.0}},
        "structure": {"parameters": 10, "graph_nodes": 5, "node_kinds": {"call_module": 2}, "layers": 2,
                      "layer_classes": {"Linear": 2},
                      "width_groups": {"total": 3, "resizable": 1, "pinned": 1, "blocked": 1, "other": 0},
                      "resizable_groups": [{"layer": "fc1", "size": 8, "producers": 1, "readers": 1,
                                            "per_feature": 0}]},
        "actions_default_limit": {"AddNeurons x1.5": {"count": 1, "seconds": 0.1}},
        "actions_no_limit": {"AddNeurons x1.5": {"count": 1, "seconds": 0.1}},
        "executed": [{"type": "AddNeurons x1.5", "action": "AddNeurons['fc1', 1.5]", "ok": True,
                      "max_logit_change": 0.0, "loss_before": 2.0, "loss_after": 2.0,
                      "parameter_change": 12, "seconds": 0.1}],
    }


def test_summary_and_progress_hold_finished_models_while_running(tmp_path):
    models = ["org/first", "org/second"]
    experiment.write_json(tmp_path / experiment.slug(models[0]) / "result.json", _finished_model(models[0]))

    experiment.summarize(tmp_path, models, "running", models[1], "2026-11-23T00:00:00+00:00", time.perf_counter())

    progress = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert (progress["status"], progress["done"], progress["total"], progress["running"]) == ("running", 1, 2, models[1])
    assert [m["model"] for m in summary["models"]] == [models[0]]



def test_a_small_gpt2_is_captured_counted_and_changed_through_the_public_api():
    transformers = pytest.importorskip("transformers")

    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        n_layer=2, n_embd=32, n_head=2, vocab_size=100, n_positions=32, bos_token_id=0, eos_token_id=0)).eval()
    captured = experiment.gnn.capture_model(experiment.TokensToLogits(model), (1, 8), torch.long)

    counts, samples, _ = experiment.candidates_per_type(captured)
    executed = experiment.execute_sample(captured, samples, torch.randint(0, 100, (1, 8)))

    assert counts["AddSeqLinearLayer"]["count"] > 0 and counts["AddResLinearLayer"]["count"] > 0
    assert all(len(sample) <= experiment.SAMPLES_PER_TYPE for sample in samples.values())
    assert executed and all(entry["ok"] for entry in executed)
