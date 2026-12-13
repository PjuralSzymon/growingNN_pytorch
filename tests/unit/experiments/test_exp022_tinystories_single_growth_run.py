"""Experiment 022 starts from the planned network, downloads the data only when it is missing, and
writes its progress and result files."""

import json
import sys

import pytest
import torch

import experiments.exp022_tinystories_single_growth_run as experiment


def _save_fake_tokens(folder, stories=40, story_length=60):
    folder.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(0)
    for name in experiment.SPLITS:
        stream = torch.randint(0, experiment.VOCABULARY_SIZE, (stories * story_length,), generator=generator)
        starts = torch.arange(stories) * story_length
        torch.save({"stream": stream.to(torch.int16), "story_starts": starts}, folder / f"{name}_tokens.pt")


def test_the_starting_network_has_the_planned_size_and_context():
    model = experiment.GrowableLFM(experiment.START_WIDTH)

    assert sum(parameter.numel() for parameter in model.parameters()) == 8_328
    assert experiment.context_tokens(model) == 3


def test_tokens_already_on_disk_are_not_downloaded_again(monkeypatch, tmp_path):
    _save_fake_tokens(tmp_path)
    monkeypatch.setattr(experiment, "DATA_DIR", tmp_path)
    monkeypatch.setattr(experiment, "download_and_tokenize_tinystories",
                        lambda: pytest.fail("the data was downloaded although it exists"))

    tokens = experiment.tinystories_tokens()

    assert set(tokens) == set(experiment.SPLITS)


def test_a_tiny_run_grows_and_writes_its_result_and_progress(monkeypatch, tmp_path):
    _save_fake_tokens(tmp_path / "data")
    monkeypatch.setattr(experiment, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(experiment, "SEQUENCE_LENGTH", 16)
    monkeypatch.setattr(experiment, "GENERATION_EPOCHS", 1)
    monkeypatch.setattr(experiment, "EPOCH_WINDOWS", 64)
    monkeypatch.setattr(experiment, "BATCH_SIZE", 16)
    monkeypatch.setattr(experiment, "SEARCH_SECONDS", 1.0)
    monkeypatch.setattr(experiment, "SCORING_EPOCHS", 1)
    monkeypatch.setattr(experiment, "SIMULATION_SET_WINDOWS", 32)
    monkeypatch.setattr(sys, "argv", ["exp022", "--epochs", "2", "--output", str(tmp_path / "out")])

    experiment.main()

    folder = tmp_path / "out" / "2ep_seed1"
    result = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    progress = json.loads((folder / "progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == "complete"
    assert result["starting_parameters"] == 8_328
    assert [row["epochs"] for row in result["generations"]] == [1, 2]
    assert result["generations"][0]["action"]  # the search chose an action after the first generation
    assert (folder / "history.pt").is_file()
