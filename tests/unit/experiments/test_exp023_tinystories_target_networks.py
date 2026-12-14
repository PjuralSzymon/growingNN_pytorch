"""Experiment 023 rebuilds the grown network of Experiment 021, grows it along three paths of
growingnn actions to three different sizes, and publishes every trained network as it finishes."""

import json
import sys

import pytest
import torch

import experiments.exp023_tinystories_target_networks as experiment
import growingnn as gnn


def _save_fake_tokens(folder, stories=40, story_length=60):
    folder.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(0)
    for name in experiment.SPLITS:
        stream = torch.randint(0, experiment.VOCABULARY_SIZE, (stories * story_length,), generator=generator)
        torch.save({"stream": stream.to(torch.int16), "story_starts": torch.arange(stories) * story_length},
                   folder / f"{name}_tokens.pt")


@pytest.fixture(scope="module")
def networks():
    torch.manual_seed(0)
    return {name: build() for name, build in experiment.NETWORKS.items()}


def test_each_path_reaches_its_own_size_from_the_grown_network(networks):
    sizes = {name: experiment.parameter_count(model) for name, model in networks.items()}

    assert sizes == {"reference": 27_064, "wide_feed_forward": 54_280, "wide_token_vector": 61_069,
                     "wide_convolutions": 69_664}


def test_the_three_paths_use_different_actions():
    layers = [{layer for _, layer, _ in experiment.NETWORKS[name].actions}
              for name in ("wide_feed_forward", "wide_token_vector", "wide_convolutions")]

    assert not (layers[0] & layers[1] or layers[0] & layers[2] or layers[1] & layers[2])


def test_an_action_growingnn_would_not_offer_is_refused():
    captured = gnn.capture_model(experiment.InitialArchFromExp021(), (1, experiment.SEQUENCE_LENGTH), torch.long)

    with pytest.raises(ValueError):
        experiment.growingnn_action(captured, "AddNeurons", "lm_head", 2.0)


def test_doubled_neurons_start_different_after_the_new_initialization(networks):
    gate = dict(networks["wide_feed_forward"].network.named_parameters())["feed_forwards.0.gate_proj.weight"]

    assert gate.shape == (768, 12)
    assert torch.unique(gate.detach(), dim=0).shape[0] == 768  # no two neurons are copies


@pytest.mark.parametrize("name", list(experiment.NETWORKS))
def test_growingnn_captures_every_network_and_no_token_reads_a_later_one(networks, name):
    model = networks[name].eval()
    tokens = torch.randint(0, experiment.VOCABULARY_SIZE, (2, experiment.SEQUENCE_LENGTH))
    changed = tokens.clone()
    changed[:, 100:] = (changed[:, 100:] + 1) % experiment.VOCABULARY_SIZE

    captured = gnn.capture_model(model, (1, experiment.SEQUENCE_LENGTH), torch.long)

    assert captured.gm(tokens).shape == (2, experiment.SEQUENCE_LENGTH, experiment.VOCABULARY_SIZE)
    with torch.no_grad():
        assert torch.allclose(model(tokens)[:, :100], model(changed)[:, :100])


def test_a_tiny_run_trains_each_network_and_publishes_it(monkeypatch, tmp_path):
    _save_fake_tokens(tmp_path / "data")
    monkeypatch.setattr(experiment, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(experiment, "EPOCH_WINDOWS", 32)
    monkeypatch.setattr(experiment, "BATCH_SIZE", 16)
    monkeypatch.setattr(sys, "argv", ["exp023", "--networks", "reference", "wide_token_vector", "--epochs", "1",
                                      "--output", str(tmp_path / "out")])

    experiment.main()

    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert (summary["status"], summary["done"], summary["total"]) == ("complete", 2, 2)
    assert summary["networks"]["wide_token_vector"]["parameters"] == 61_069
    assert summary["networks"]["wide_token_vector"]["actions"][0] == ["AddNeurons", "convolutions.0.out_proj", 1.5]
