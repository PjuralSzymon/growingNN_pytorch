"""Experiment 016 writes partial results after every model, and its report shows them as partial."""

import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import llm_exp016_action_census as experiment  # noqa: E402


def _generator():
    path = ROOT / "documentation/website/scripts/generate_experiment_016_report.py"
    spec = importlib.util.spec_from_file_location("generate_experiment_016_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_report_of_a_partial_run_says_so_and_shows_the_finished_model(tmp_path, monkeypatch):
    models = ["org/first", "org/second"]
    experiment.write_json(tmp_path / "run" / experiment.slug(models[0]) / "result.json", _finished_model(models[0]))
    experiment.summarize(tmp_path / "run", models, "running", models[1], "2026-11-23T00:00:00+00:00", time.perf_counter())
    generator = _generator()
    for name, value in (("RUN", tmp_path / "run"), ("ASSETS", tmp_path / "assets"),
                        ("SNAPSHOT", tmp_path / "snapshot.json"), ("REPORT", tmp_path / "report.md"),
                        ("ROOT", tmp_path)):
        monkeypatch.setattr(generator, name, value)

    generator.main()

    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Partial: 1 of 2 models" in report
    assert "| first | `FakeForCausalLM`" in report
    assert "| second |" not in report
