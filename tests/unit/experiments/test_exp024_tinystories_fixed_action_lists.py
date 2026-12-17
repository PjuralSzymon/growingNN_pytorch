"""Experiment 024 grows a small attention network along fixed lists of growingnn actions, trains
the end network of each list from scratch too, and publishes every run as it finishes."""

import json
import sys

import pytest
import torch

import experiments.exp024_tinystories_fixed_action_lists as experiment
import growingnn as gnn


def _save_fake_tokens(folder, stories=200, story_length=60):
    folder.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(0)
    for name in experiment.SPLITS:
        stream = torch.randint(0, experiment.VOCABULARY_SIZE, (stories * story_length,), generator=generator)
        torch.save({"stream": stream.to(torch.int16), "story_starts": torch.arange(stories) * story_length},
                   folder / f"{name}_tokens.pt")


def _layers(network, name_part):
    return [name for name, module in network.named_modules() if name_part in name and hasattr(module, "weight")]


@pytest.fixture(scope="module")
def sizes():
    """The parameter count along every list: of its starting network, then after each action."""
    return {name: experiment.sizes_along(action_list) for name, action_list in experiment.ACTION_LISTS.items()}


def test_each_list_reaches_its_size_with_actions_growingnn_offers(sizes):
    assert {name: along[-1] for name, along in sizes.items()} == {
        "token_vector_x2": 602_124, "token_vector_x1.5": 98_796, "then_wider_attention": 153_612,
        "then_more_attention_steps": 152_716, "then_more_convolution_steps": 152_740,
        "four_widenings": 150_540, "four_widenings_convolution_start": 133_068}


def test_every_list_starts_with_four_token_vector_widenings_that_add_thousands_of_parameters(sizes):
    for name, along in sizes.items():
        gains = [after - before for before, after in zip(along, along[1:])]

        assert experiment.ACTION_LISTS[name].actions[0][:2] == ("AddNeurons", "steps.0.out_proj"), name
        assert all(gain > 4_000 for gain in gains[:4]), name


def test_the_copied_steps_are_the_ones_the_list_names():
    attention = experiment.Run("then_more_attention_steps", seed=1, from_scratch=True).network()
    convolution = experiment.Run("then_more_convolution_steps", seed=1, from_scratch=True).network()

    assert (len(_layers(attention, "q_proj")), len(_layers(attention, "conv"))) == (3, 1)
    assert (len(_layers(convolution, "q_proj")), len(_layers(convolution, "conv"))) == (1, 3)


def test_an_action_growingnn_would_not_offer_is_refused():
    start = experiment.GrowableLFM(**experiment.STARTING_NETWORKS["attention"])
    captured = gnn.capture_model(start, (1, experiment.SEQUENCE_LENGTH), torch.long)

    with pytest.raises(ValueError):
        experiment.growingnn_action(captured, "AddNeurons", "lm_head", 2.0)


def test_a_network_from_scratch_has_the_end_size_and_no_copied_neurons():
    network = experiment.Run("then_wider_attention", seed=1, from_scratch=True).network()
    query = dict(network.named_parameters())["steps.1.q_proj.weight"]

    assert experiment.parameter_count(network) == 153_612
    assert query.shape == (16, 64)
    assert torch.unique(query.detach(), dim=0).shape[0] == 16  # no two neurons are copies


def test_the_first_seed_runs_first_and_only_the_five_lists_are_trained_from_scratch():
    names = [run.name for run in experiment.planned_runs(list(experiment.ACTION_LISTS), [1, 2])]

    assert len(names) == 24
    assert names[:7] == [f"{name}_seed1" for name in experiment.ACTION_LISTS]
    assert names[7:12] == [f"{name}_from_scratch_seed1" for name in list(experiment.ACTION_LISTS)[:5]]
    assert all(name.endswith("seed2") for name in names[12:])


def test_grown_only_plans_every_list_and_no_network_from_scratch():
    runs = experiment.planned_runs(list(experiment.ACTION_LISTS), [1, 2], grown_only=True)

    assert [run.name for run in runs] == [f"{name}_seed{seed}" for seed in (1, 2) for name in experiment.ACTION_LISTS]


def test_the_learning_rate_falls_from_generation_to_generation():
    rates = [experiment.generation_learning_rate(generation) for generation in range(experiment.GENERATIONS)]

    assert rates == sorted(rates, reverse=True)
    assert rates[0] == pytest.approx(0.00994, abs=1e-5)
    assert rates[-1] == pytest.approx(0.00016, abs=1e-5)


def test_a_tiny_run_grows_a_list_trains_its_end_network_and_publishes_both(monkeypatch, tmp_path):
    _save_fake_tokens(tmp_path / "data")
    monkeypatch.setattr(experiment, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(experiment, "EPOCH_WINDOWS", 32)
    monkeypatch.setattr(experiment, "BATCH_SIZE", 16)
    monkeypatch.setattr(sys, "argv", ["exp024", "--lists", "then_more_attention_steps", "--seeds", "1",
                                      "--generation-epochs", "1", "--output", str(tmp_path / "out")])

    experiment.main()

    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    grown = summary["runs"]["then_more_attention_steps_seed1"]
    from_scratch = summary["runs"]["then_more_attention_steps_from_scratch_seed1"]
    history = json.loads((tmp_path / "out" / grown["name"] / "history.json").read_text(encoding="utf-8"))
    assert (summary["status"], summary["done"], summary["total"]) == ("complete", 2, 2)
    assert (grown["starting_parameters"], grown["parameters"]) == (9_420, 152_716)
    assert (from_scratch["starting_parameters"], from_scratch["parameters"]) == (152_716, 152_716)
    assert [row["parameters"] for row in grown["generations"]] == [
        9_420, 18_828, 37_644, 75_276, 150_540, 151_628, 152_716, 152_716, 152_716, 152_716]
    assert [row["action"] is not None for row in grown["generations"]] == [True] * 6 + [False] * 4
    assert all(row["action"] is None for row in from_scratch["generations"])
    assert len(history["validation_loss"]) == experiment.GENERATIONS  # one epoch in each generation
    assert (tmp_path / "out" / "code_version.json").is_file()


def test_an_action_keeps_the_validation_loss_close_to_the_one_before_it(monkeypatch, tmp_path):
    _save_fake_tokens(tmp_path / "data")
    monkeypatch.setattr(experiment, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(experiment, "BATCH_SIZE", 16)
    _, val, _ = experiment.tinystories_loaders(experiment.tinystories_tokens(), seed=1)
    torch.manual_seed(0)
    model = experiment.GrowableLFM(**experiment.STARTING_NETWORKS["attention"])
    before = experiment.validation_loss(model, val)

    model = experiment.apply_action(model, experiment.COPY_ATTENTION_STEP)

    assert experiment.validation_loss(model, val) == pytest.approx(before, abs=1e-3)
