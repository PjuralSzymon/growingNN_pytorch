"""Experiment 046, the grades: how good is every way to add neurons, from the saved networks. Nothing is trained here.

``exp046_fair_comparison_of_the_ways.py`` saves one file for every network. This file reads them and writes ``summary.json``, also
while the experiment runs. A *case* is one hidden layer of one network that got one number of new neurons. A *kind of growth* is the
same case in the networks of all seeds. The zero of every grade is the same network without new neurons, at the same step.

The grades of a way, all but the last four in % of the loss before the growth:

    change            the squared Change of the answers right after the growth (the forgetting of report 022)
    jump              how much higher the loss is right after the growth
    dip               the worst extra loss during the training after the growth, 0 when it is never worse than no new neurons
    break_even        the part of the training after which it stays better than no new neurons; none when it does not at the end
    learning_short    how much lower the loss is after SHORT_TRAINING of the training, about what the short training of a search sees
    learning          how much lower the loss is at the end
    ahead_of_big      how much lower its loss is at the end than that of a network that had the bigger layer from the start
    pays              in % of the cases: better than no new neurons at the end
    accuracy          points of validation accuracy more than no new neurons at the end
    unused, similar   what the new neurons became (see the experiment): % that are not used, and how close each is to another neuron
    seconds           the time to calculate the new weights

Every way was trained with several learning rates. The tables are given for every rate (the network without new neurons has the
same one), and *tuned*: every way with the rate that learned the most on the seeds TUNING_SEEDS of its dataset, and the network without
new neurons with the rate that ended lowest there. The tables use the other seeds, so no way is judged on the networks that chose its
rate. While only tuning seeds are finished, the tables use those and say so.

*against_ours* compares every way with ours, grade by grade and dataset by dataset: the mean lead over the kinds of growth, and the
range of 95% of it when the kinds are drawn again. The rule was fixed before the run: a way is better than ours in a grade when the
whole range is on the better side in all datasets but at most one, and on the worse side in none. *against* does the same against
every way of REFERENCES, with the same rule.

One way of the tables is not trained: ONE_END_AT_ZERO. It is a rule that the rounds 3 to 5 gave, on the tuning seeds: a new neuron
is random and has one end at zero, its outgoing weights where the task trains with Adam (the numbers of random_without_output) and its
incoming weights where the task trains with SGD (the numbers of random_without_input). A round that has both ways gets this way too.
Plain SGD came after the rule (round 7): the rule says the incoming weights for it, as for every SGD.

Round 8 has our adjusted way, OURS_ADJUSTED, which is not trained either: for Adam and for SGD it repeats the way of
WAY_OF_OUR_ADJUSTED_WAY. The way that was chosen for SGD was trained in growing round 6, on the same start networks with the same
seeds and batches as growing round 4, so its numbers are taken from there (growing_networks_with_our_adjusted_way). For one growth
the two new ways of round 8 are not trained: in a single layer each of them is exactly one of the trained kinds (LAYER_HAS_ROOM), so
a round that has those kinds gets their numbers, case by case. The way that was chosen for SGD has shorter weights, which no round of
the single growth trained on the judged seeds, so the single growth has no OURS_ADJUSTED.
"""

from __future__ import annotations

import json
import warnings
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments.exp024_1_difference_of_copied_neurons import write_json

TUNING_SEEDS = (5, 6)
SHORT_TRAINING = 0.1  # of the training after the growth
RESAMPLES = 1000
OURS, WITHOUT_A_PARTNER = "ours", ("random",)  # random neurons destroy the network: they are left out of what a search would choose
REFERENCES = ("gradmax", "gradmax_then_random", "gradmax_then_random_without_input", "random_without_output",
              "input_0_where_there_is_room", "both_kinds_where_there_is_room")  # every way is compared with ours and with each of these
ONE_END_AT_ZERO = "one_end_at_zero"
OUTPUT_0, INPUT_0, BOTH_KINDS = "random_without_output", "random_without_input", "both_kinds"
INPUT_0_WITH_ROOM, BOTH_KINDS_WITH_ROOM = "input_0_where_there_is_room", "both_kinds_where_there_is_room"
INPUT_0_QUIET_WITH_ROOM, BOTH_KINDS_QUIET_WITH_ROOM = "input_0_quiet_where_there_is_room", "both_kinds_quiet_where_there_is_room"
WAY_WHERE_THERE_IS_ROOM = {INPUT_0_WITH_ROOM: INPUT_0, BOTH_KINDS_WITH_ROOM: BOTH_KINDS}  # in a layer without room both are OUTPUT_0
OURS_ADJUSTED = "ours_adjusted"
# which trained way OURS_ADJUSTED repeats: for each kind of optimizer the one of OUTPUT_0, INPUT_0_WITH_ROOM, BOTH_KINDS_WITH_ROOM,
# INPUT_0_QUIET_WITH_ROOM and BOTH_KINDS_QUIET_WITH_ROOM that learned the most at the same rate on the tuning seeds (5 and 6) of the
# growing rounds 4 and 6. The rule was written before these rounds ran; the choice was made on 29 December at 01:57 from all 54
# networks of these seeds: with Adam 44.96 for OUTPUT_0 (next: 44.71), with SGD 31.79 for INPUT_0_QUIET_WITH_ROOM (next: 31.32)
WAY_OF_OUR_ADJUSTED_WAY = {"adam": OUTPUT_0, "sgd": INPUT_0_QUIET_WITH_ROOM, "plain_sgd": INPUT_0_QUIET_WITH_ROOM}
WAY_OF_THE_OPTIMIZER = {"adam": "random_without_output", "sgd": "random_without_input", "plain_sgd": "random_without_input"}  # which trained way ONE_END_AT_ZERO repeats
BETTER_WHEN_HIGHER = {"change": False, "jump": False, "dip": False, "break_even": False, "learning_short": True, "learning": True, "ahead_of_big": True,
                      "pays": True, "accuracy": True, "unused": False, "similar": False, "seconds": False}
SHOWN = ("change", "jump", "dip", "break_even", "learning_short", "learning", "ahead_of_big", "pays", "unused", "similar")


# ---------------------------------------------------------------- the saved networks

def saved_networks(output: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((output / "runs").glob("*/*/seed*.json"))]


def case_with_a_repeated_way(case: dict, name: str, source: str) -> dict:
    """A case of the single growth with the way *name* behind its own ways: the numbers of its way *source*."""
    column = case["ways"].index(source)
    after = {rate: one | {"loss": [row + [row[column]] for row in one["loss"]], "accuracy": [None if row is None else row + [row[column]] for row in one["accuracy"]],
                          "new_neurons": one["new_neurons"] + [one["new_neurons"][column]]} for rate, one in case["after"].items()}
    return case | {"ways": case["ways"] + [name], "seconds": case["seconds"] | {name: case["seconds"][source]}, "change": case["change"] + [case["change"][column]], "after": after}


def with_one_end_at_zero(network: dict) -> dict:
    """A network of the single growth with the way ONE_END_AT_ZERO behind its own ways: the numbers of the way that the rule picks
    for the optimizer of the task. A network that does not have both ways of the rule comes back as it is."""
    source, cases = WAY_OF_THE_OPTIMIZER[network["settings"]["optimizer"]], []
    for case in network["cases"]:
        if not set(WAY_OF_THE_OPTIMIZER.values()) <= set(case["ways"]) or ONE_END_AT_ZERO in case["ways"]:
            return network
        cases.append(case_with_a_repeated_way(case, ONE_END_AT_ZERO, source))
    return network | {"cases": cases}


def layer_has_room(network: dict, case: dict) -> bool:
    """As has_room_for_learned_neurons of the ways: the layer has more inputs than neurons, also after the growth. The first hidden
    layer reads the inputs of the network, every later one the neurons of the layer before."""
    inputs = network["settings"]["inputs"] if case["layer"] == 1 else network["width"]
    return inputs > case["N"] + case["n"]


def with_our_adjusted_way(network: dict) -> dict:
    """A network of the single growth with the two ways of round 8 behind its own ways, and OURS_ADJUSTED when every way of
    WAY_OF_OUR_ADJUSTED_WAY is among them. Only one layer grows, so each of the two ways is one of the trained kinds there. A
    network without those kinds comes back as it is."""
    cases = []
    for case in network["cases"]:
        if not {OUTPUT_0, INPUT_0, BOTH_KINDS} <= set(case["ways"]) or OURS_ADJUSTED in case["ways"]:
            return network
        for name, with_room in WAY_WHERE_THERE_IS_ROOM.items():
            case = case_with_a_repeated_way(case, name, with_room if layer_has_room(network, case) else OUTPUT_0)
        if set(WAY_OF_OUR_ADJUSTED_WAY.values()) <= set(case["ways"]):  # a chosen way that the single growth did not train: no OURS_ADJUSTED in any network
            case = case_with_a_repeated_way(case, OURS_ADJUSTED, WAY_OF_OUR_ADJUSTED_WAY[network["settings"]["optimizer"]])
        cases.append(case)
    return network | {"cases": cases}


def kind_of(network: dict, case: dict) -> tuple:
    return network["dataset"], network["depth"], network["width"], case["layer"], case["n"]


@dataclass
class Rates:
    """With which rate every way trains on, the network without new neurons, and the one that is big from the start, in the networks
    of one dataset."""

    ways: list[str]
    without: str
    big: str


def part_until_it_stays_better(extra: np.ndarray, steps: np.ndarray) -> float:
    """*extra*: the loss above that of the network without new neurons at every record."""
    not_better = np.flatnonzero(extra >= 0)
    if len(not_better) == 0:
        return 0.0
    if not_better[-1] == len(steps) - 1:
        return np.nan
    return float(steps[not_better[-1] + 1] / steps[-1])


def grades_of_a_case(network: dict, case: dict, rates: Rates) -> dict[str, np.ndarray]:
    """One number for every way."""
    without = network["unchanged"][rates.without]
    steps, loss_without = np.array(without["steps"]), np.array(without["loss"])[:, 0]
    before, ways = loss_without[0], range(len(case["ways"]))
    loss = np.stack([np.array(case["after"][rate]["loss"])[:, way] for way, rate in zip(ways, rates.ways)], 1)  # records x ways
    extra = 100 * (loss - loss_without[:, None]) / before
    short = int(np.abs(steps - SHORT_TRAINING * steps[-1]).argmin())
    big = np.full(len(ways), np.nan)  # only the first round trains a network that is big from the start
    if "big_from_the_start" in case:
        big = np.full(len(ways), case["big_from_the_start"][rates.big]["loss"][-1][0])
    new_neurons = [case["after"][rate]["new_neurons"][way] for way, rate in zip(ways, rates.ways)]
    accuracy = np.full(len(ways), np.nan)
    if without["accuracy"][-1] is not None:
        accuracy = 100 * (np.array([case["after"][rate]["accuracy"][-1][way] for way, rate in zip(ways, rates.ways)]) - without["accuracy"][-1][0])
    return {"change": 100 * np.square(case["change"]) / before, "jump": 100 * (loss[0] - before) / before, "dip": np.clip(extra[1:].max(0), 0, None),
            "break_even": np.array([part_until_it_stays_better(extra[:, way], steps) for way in ways]), "learning_short": -extra[short], "learning": -extra[-1],
            "ahead_of_big": 100 * (big - loss[-1]) / before, "pays": 100.0 * (extra[-1] < 0), "accuracy": accuracy,
            "unused": 100 * np.array([one["unused"] for one in new_neurons]), "similar": np.array([one["similar"] for one in new_neurons]),
            "seconds": np.array([case["seconds"][name] for name in case["ways"]])}


# ---------------------------------------------------------------- which rate for which way

def same_rate_everywhere(rate: str, datasets: list[str], ways: int) -> dict[str, Rates]:
    return {dataset: Rates([rate] * ways, rate, rate) for dataset in datasets}


def tuned_rates(networks: list[dict], rates: list[str], ways: int) -> dict[str, Rates]:
    """For every dataset, from the networks of TUNING_SEEDS: the rate with which the network without new neurons ends lowest, the
    same for the network that is big from the start, and for every way the rate with which it learns the most (so with which it
    ends lowest too). A dataset without such a network keeps the first rate."""
    found = {}
    for dataset in sorted({network["dataset"] for network in networks}):
        tuning = [network for network in networks if network["dataset"] == dataset and network["seed"] in TUNING_SEEDS]
        if not tuning:
            found[dataset] = Rates([rates[0]] * ways, rates[0], rates[0])
            continue
        ends = [np.mean([network["unchanged"][rate]["loss"][-1][0] / network["unchanged"][rate]["loss"][0][0] for network in tuning]) for rate in rates]
        without = rates[int(np.argmin(ends))]
        cases = [(network["unchanged"][rates[0]]["loss"][0][0], case) for network in tuning for case in network["cases"]]
        big = without  # a round without big networks does not use it
        if "big_from_the_start" in cases[0][1]:
            big = rates[int(np.argmin([np.mean([case["big_from_the_start"][rate]["loss"][-1][0] / before for before, case in cases]) for rate in rates]))]
        learning = [np.mean([grades_of_a_case(network, case, Rates([rate] * ways, without, big))["learning"] for network in tuning for case in network["cases"]], 0) for rate in rates]
        found[dataset] = Rates([rates[place] for place in np.argmax(learning, 0)], without, big)
    return found


# ---------------------------------------------------------------- tables

def grades_of_every_kind(networks: list[dict], rates_of: dict[str, Rates]) -> tuple[list[tuple], dict[str, np.ndarray]]:
    """The kinds of growth, and for every grade one row for a kind (the mean over its seeds) and one column for a way."""
    cases = defaultdict(list)
    for network in networks:
        for case in network["cases"]:
            cases[kind_of(network, case)].append(grades_of_a_case(network, case, rates_of[network["dataset"]]))
    kinds = sorted(cases)
    return kinds, {grade: np.array([np.nanmean([one[grade] for one in cases[kind]], 0) for kind in kinds]) for grade in BETTER_WHEN_HIGHER}


def table_of(kinds: list[tuple], grades: dict[str, np.ndarray], ways: list[str]) -> dict:
    """For every way and grade: the mean of every dataset, and the mean of those, so that every dataset counts the same."""
    datasets = np.array([kind[0] for kind in kinds])
    table = {}
    for place, way in enumerate(ways):
        table[way] = {}
        for grade, values in grades.items():
            by_dataset = {str(name): float(np.nanmean(values[datasets == name, place])) for name in sorted(set(datasets.tolist()))}
            table[way][grade] = {"mean": float(np.nanmean(list(by_dataset.values()))), "by_dataset": by_dataset}
    return table


def growth_of(kind: tuple) -> str:
    """New neurons for every old one."""
    return f"{kind[4] / kind[2]:g}"


def width_of(kind: tuple) -> str:
    return str(kind[2])


def place_of(kind: tuple) -> str:
    """Whether the layer that grows reads the data."""
    return "first layer" if kind[3] == 1 else "later layer"


def depth_of(kind: tuple) -> str:
    return str(kind[1])


GROUPS = {"new neurons for every old one": growth_of, "neurons of the layer": width_of, "place of the layer": place_of, "hidden layers of the network": depth_of}


def tables_of_the_groups(kinds: list[tuple], grades: dict[str, np.ndarray], ways: list[str]) -> dict:
    """The table again for a part of the kinds of growth: for every number of new neurons, every width, and the first and the later layers."""
    found = {}
    for name, group_of in GROUPS.items():
        groups = [group_of(kind) for kind in kinds]
        found[name] = {}
        for group in sorted(set(groups), key=groups.index):
            own = np.array([one == group for one in groups])
            found[name][group] = table_of([kind for kind, is_own in zip(kinds, own) if is_own], {grade: values[own] for grade, values in grades.items()}, ways)
    return found


def lead_with_its_range(lead: np.ndarray, generator: np.random.Generator) -> list[float]:
    """*lead*: one value for every kind of growth, above 0 where the way is better than ours. The mean, and the range of 95% of it
    when the kinds are drawn again."""
    lead = lead[np.isfinite(lead)]
    if len(lead) == 0:
        return [np.nan, np.nan, np.nan]
    drawn = lead[generator.integers(0, len(lead), (RESAMPLES, len(lead)))].mean(1)
    return [float(lead.mean()), float(np.percentile(drawn, 2.5)), float(np.percentile(drawn, 97.5))]


def verdict_of(leads: dict[str, list[float]]) -> str:
    """The rule that was fixed before the run, see the top of this file."""
    known = [lead for lead in leads.values() if np.isfinite(lead[0])]
    better, worse = sum(low > 0 for _, low, _ in known), sum(high < 0 for _, _, high in known)
    enough = max(len(known) - 1, 1)
    if known and better >= enough and worse == 0:
        return "better than ours"
    if known and worse >= enough and better == 0:
        return "worse than ours"
    return "no clear difference"


def comparison_with(kinds: list[tuple], grades: dict[str, np.ndarray], ways: list[str], reference: str) -> dict:
    """Every other way against the way *reference*: the verdict of the rule and the lead in every dataset."""
    datasets, of_reference, generator = np.array([kind[0] for kind in kinds]), ways.index(reference), np.random.default_rng(0)
    found = {}
    for place, way in enumerate(ways):
        if place == of_reference:
            continue
        found[way] = {}
        for grade, higher in BETTER_WHEN_HIGHER.items():
            lead = (grades[grade][:, place] - grades[grade][:, of_reference]) * (1 if higher else -1)
            leads = {str(name): lead_with_its_range(lead[datasets == name], generator) for name in sorted(set(datasets.tolist()))}
            found[way][grade] = {"verdict": verdict_of(leads).replace(OURS, reference), "lead_by_dataset": leads}
    return found


def comparison_with_ours(kinds: list[tuple], grades: dict[str, np.ndarray], ways: list[str]) -> dict:
    return comparison_with(kinds, grades, ways, OURS)


def comparison_with_the_references(kinds: list[tuple], grades: dict[str, np.ndarray], ways: list[str]) -> dict:
    return {reference: comparison_with(kinds, grades, ways, reference) for reference in REFERENCES if reference in ways}


def places(values: np.ndarray) -> np.ndarray:
    """Ranks from 0."""
    return np.argsort(np.argsort(values))


def what_a_short_training_shows(networks: list[dict], rates_of: dict[str, Rates], ways: list[str]) -> dict:
    """Does the order of the ways after the short training already tell their order at the end? For every case, among the ways that
    a search could choose: the rank correlation of both, and whether the best way is the same one."""
    chosen = [place for place, way in enumerate(ways) if way not in WITHOUT_A_PARTNER]
    by_dataset = defaultdict(list)
    for network in networks:
        for case in network["cases"]:
            grades = grades_of_a_case(network, case, rates_of[network["dataset"]])
            short, end = grades["learning_short"][chosen], grades["learning"][chosen]
            by_dataset[network["dataset"]].append((float(np.corrcoef(places(short), places(end))[0, 1]), float(short.argmax() == end.argmax())))
    means = {dataset: np.mean(values, 0) for dataset, values in by_dataset.items()}
    return {"rank_correlation": float(np.mean([mean[0] for mean in means.values()])), "same_best_way": float(100 * np.mean([mean[1] for mean in means.values()]))}


def loss_above_no_new_neurons(networks: list[dict], rates_of: dict[str, Rates], ways: list[str]) -> dict:
    """For every dataset: the loss of every way above that of the network without new neurons at every record of the training after
    the growth, in % of the loss before, as the mean over the cases of the dataset."""
    found = {}
    for dataset in sorted({network["dataset"] for network in networks}):
        rates, extra = rates_of[dataset], []
        own = [network for network in networks if network["dataset"] == dataset]
        for network in own:
            without = np.array(network["unchanged"][rates.without]["loss"])[:, 0]
            for case in network["cases"]:
                loss = np.stack([np.array(case["after"][rate]["loss"])[:, way] for way, rate in enumerate(rates.ways)], 1)
                extra.append(100 * (loss - without[:, None]) / without[0])
        mean = np.mean(extra, 0)
        found[dataset] = {"steps": own[0]["unchanged"][rates.without]["steps"], "extra": {way: mean[:, place].tolist() for place, way in enumerate(ways)}}
    return found


def state_of_the_networks_before(networks: list[dict], rates: list[str]) -> dict:
    """For every dataset, in % of the loss before the growth: how much the loss still fell in the last 30% of the training before
    (levelled off?), and how much the network without new neurons gains in the training after, with every rate."""
    found = {}
    for dataset in sorted({network["dataset"] for network in networks}):
        own = [network for network in networks if network["dataset"] == dataset]
        fell = []
        for network in own:
            steps, loss = np.array(network["before"]["steps"]), np.array(network["before"]["loss"])[:, 0]
            fell.append(100 * (loss[int(np.abs(steps - 0.7 * steps[-1]).argmin())] - loss[-1]) / loss[-1])
        gains = {rate: float(np.mean([100 * (1 - network["unchanged"][rate]["loss"][-1][0] / network["unchanged"][rate]["loss"][0][0]) for network in own])) for rate in rates}
        found[dataset] = {"networks": len(own), "fell_in_the_last_30_percent": float(np.mean(fell)), "gain_without_new_neurons": gains,
                          "highest_loss_without_new_neurons": highest_loss_without_new_neurons(own, rates)}
    return found


def highest_loss_without_new_neurons(networks: list[dict], rates: list[str]) -> dict:
    """For every number of hidden layers and every rate: how far above the loss before the growth the loss of the network without
    new neurons gets while it trains on, in % of the loss before, the mean of the networks. Far above 0: the training itself is not
    stable with this rate, and a comparison with it is noise."""
    found = {}
    for depth in sorted({network["depth"] for network in networks}):
        own = [network for network in networks if network["depth"] == depth]
        found[str(depth)] = {rate: float(np.mean([100 * (np.max(np.array(network["unchanged"][rate]["loss"])[:, 0]) / network["unchanged"][rate]["loss"][0][0] - 1) for network in own]))
                             for rate in rates}
    return found


# ---------------------------------------------------------------- the summary

def networks_of_the_tables(networks: list[dict]) -> tuple[list[dict], str]:
    """The networks that did not choose the rates. A dataset that has only networks of TUNING_SEEDS so far is judged on those, and the
    text that comes back says so."""
    judged, only_tuning = [], []
    for dataset in sorted({network["dataset"] for network in networks}):
        own = [network for network in networks if network["dataset"] == dataset]
        others = [network for network in own if network["seed"] not in TUNING_SEEDS]
        judged += others or own
        if not others:
            only_tuning.append(dataset)
    said = "the seeds that did not choose the rates"
    return judged, said + (f"; {', '.join(only_tuning)}: the tuning seeds, because no other seed is finished yet" if only_tuning else "")


def summary_of(networks: list[dict]) -> dict:
    """Everything of the summary but its status. Works on a part of the networks too."""
    networks = [with_our_adjusted_way(with_one_end_at_zero(network)) for network in networks]
    ways, rates = networks[0]["cases"][0]["ways"], list(networks[0]["unchanged"])
    datasets = sorted({network["dataset"] for network in networks})
    judged, seeds_of_the_tables = networks_of_the_tables(networks)
    tuned = tuned_rates(networks, rates, len(ways))
    kinds, grades = grades_of_every_kind(judged, tuned)
    found = {"networks": len(networks), "networks_in_the_tables": len(judged), "seeds_of_the_tables": seeds_of_the_tables, "kinds_of_growth": len(kinds), "datasets": datasets,
             "ways": ways, "rates": rates, "before": state_of_the_networks_before(networks, rates),
             "tuned": {"rates": {dataset: {"without new neurons": one.without, "big from the start": one.big, **dict(zip(ways, one.ways))} for dataset, one in tuned.items()},
                       "curves": loss_above_no_new_neurons(judged, tuned, ways),
                       "table": table_of(kinds, grades, ways), "groups": tables_of_the_groups(kinds, grades, ways),
                       "against_ours": comparison_with_ours(kinds, grades, ways), "against": comparison_with_the_references(kinds, grades, ways),
                       "short_training": what_a_short_training_shows(judged, tuned, ways)},
             "by_rate": {}}
    for rate in rates:
        same = same_rate_everywhere(rate, datasets, len(ways))
        kinds, grades = grades_of_every_kind(judged, same)
        found["by_rate"][rate] = {"table": table_of(kinds, grades, ways), "groups": tables_of_the_groups(kinds, grades, ways), "against_ours": comparison_with_ours(kinds, grades, ways),
                                  "against": comparison_with_the_references(kinds, grades, ways), "curves": loss_above_no_new_neurons(judged, same, ways),
                                  "short_training": what_a_short_training_shows(judged, same, ways)}
    return found


def plain(value) -> object:
    """For JSON: nan becomes None."""
    if isinstance(value, dict):
        return {name: plain(one) for name, one in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(one) for one in value]
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return value


def write_summary(output: Path, status: str, done: int, total: int) -> None:
    """*done* and *total* count networks; the grades are from the networks that are saved so far."""
    networks = saved_networks(output)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # a mean of nothing is nan: that grade has no value yet
        found = plain(summary_of(networks)) if networks else {"networks": 0}
    write_json(output / "summary.json", {"status": status, "done": done, "total": total, "updated_at": datetime.now().isoformat(timespec="seconds"), **found})


def shown(value: float | None, digits: int = 2) -> str:
    return "    -" if value is None else f"{value:.{digits}f}"


def lines_of_a_table(part: dict, ways: list[str]) -> list[str]:
    lines = [f"{'':32s}" + "".join(f"{grade:>15s}" for grade in SHOWN)]
    for way in ways:
        lines.append(f"{way:32s}" + "".join(f"{shown(part['table'][way][grade]['mean']):>15s}" for grade in SHOWN))
    return lines


def lines_of_the_summary(output: Path) -> list[str]:
    """The summary as a text for the log."""
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if not summary["networks"]:
        return ["no network is saved yet"]
    ways = summary["ways"]
    lines = [f"{summary['status']}: {summary['networks']} networks, {summary['kinds_of_growth']} kinds of growth, datasets {', '.join(summary['datasets'])}",
             f"the tables use {summary['seeds_of_the_tables']} ({summary['networks_in_the_tables']} networks)", ""]
    for dataset, state in summary["before"].items():
        gains = ", ".join(f"rate {rate}: {shown(gain)}%" for rate, gain in state["gain_without_new_neurons"].items())
        lines.append(f"{dataset}: the loss fell by {shown(state['fell_in_the_last_30_percent'])}% in the last 30% of the training before; without new neurons the training after brings {gains}")
    lines += ["", "TUNED: every way with its best rate"] + lines_of_a_table(summary["tuned"], ways)
    for rate, part in summary["by_rate"].items():
        lines += ["", f"RATE {rate} for all"] + lines_of_a_table(part, ways)
    lines += ["", "AGAINST OURS (tuned)"]
    for way, grades in summary["tuned"]["against_ours"].items():
        clear = [f"{grade}: {one['verdict'].split()[0]}" for grade, one in grades.items() if one["verdict"] != "no clear difference"]
        lines.append(f"{way:32s}" + (", ".join(clear) or "no clear difference in any grade"))
    short = summary["tuned"]["short_training"]
    lines += ["", f"after the short training the order of the ways has a rank correlation of {shown(short['rank_correlation'])} with the order at the end; "
                  f"the best way is the same in {shown(short['same_best_way'], 0)}% of the cases"]
    return lines


# ---------------------------------------------------------------- growing several times

GRADES_OF_GROWING = {"end": False, "learning": True, "ahead_of_big": True, "accuracy": True, "jump": False}
NEVER_GROWS, BIG_FROM_THE_START = "never_grows", "big_from_the_start"


def saved_growing_networks(output: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((output / "runs").glob("*/*/seed*.json"))]


def growing_with_a_repeated_way(network: dict, name: str, source: str) -> dict:
    """A network that grows several times with the way *name* behind its own ways: the numbers of its way *source*."""
    columns = [network["ways"].index(source)]
    after = {rate: one | {"ways": [record_with_more_ways(record, record, columns) for record in one["ways"]]} for rate, one in network["after"].items()}
    return network | {"ways": network["ways"] + [name], "after": after}


def growing_with_one_end_at_zero(network: dict) -> dict:
    """A network that grows several times with the way ONE_END_AT_ZERO behind its own ways, as with_one_end_at_zero."""
    if not set(WAY_OF_THE_OPTIMIZER.values()) <= set(network["ways"]) or ONE_END_AT_ZERO in network["ways"]:
        return network
    return growing_with_a_repeated_way(network, ONE_END_AT_ZERO, WAY_OF_THE_OPTIMIZER[network["settings"]["optimizer"]])


def growing_with_our_adjusted_way(network: dict) -> dict:
    """A network that grows several times with OURS_ADJUSTED behind its own ways. Here the ways of round 8 are trained, because
    all layers grow together. A network without them comes back as it is."""
    if not set(WAY_OF_OUR_ADJUSTED_WAY.values()) <= set(network["ways"]) or OURS_ADJUSTED in network["ways"]:
        return network
    return growing_with_a_repeated_way(network, OURS_ADJUSTED, WAY_OF_OUR_ADJUSTED_WAY[network["settings"]["optimizer"]])


def is_not_a_number(loss: float | None) -> bool:
    return loss is None or not np.isfinite(loss)


def record_capped_at_the_untrained_network(record: dict, untrained_loss: float, untrained_accuracy: float | None) -> dict:
    """One generation in which every loss that is not a number, or higher than that of the untrained start network, is the loss of
    the untrained start network, and its accuracy the accuracy of that network."""
    losses, accuracies = [], []
    for row, accuracy in zip(record["loss"], record["accuracy"]):
        lost = [is_not_a_number(loss) or loss > untrained_loss for loss in row]
        losses.append([untrained_loss if gone else loss for loss, gone in zip(row, lost)])
        accuracies.append(None if accuracy is None else [untrained_accuracy if gone else value for value, gone in zip(accuracy, lost)])
    return record | {"loss": losses, "accuracy": accuracies}


def growing_capped_at_the_untrained_network(network: dict) -> dict:
    """A training that leaves the range of the numbers of the computer ends with a loss that is not a number. Such a network has
    lost everything, and a mean cannot hold it. Here it counts as a network that has learned nothing: every loss that is not a
    number, or higher than that of the untrained start network, becomes the loss of the untrained start network. Leaving such
    networks out of the mean, as before 29 December, made a way look better the more often it failed.

    *not_a_number*: rate -> for every way, whether its loss at the end was not a number."""
    first = network["first_generation"]
    untrained_loss, untrained_accuracy = first["loss"][0][0], None if first["accuracy"][0] is None else first["accuracy"][0][0]
    after, not_a_number = {}, {}
    for rate, one in network["after"].items():
        not_a_number[rate] = [is_not_a_number(loss) for loss in one["ways"][-1]["loss"][-1]]
        after[rate] = {name: [record_capped_at_the_untrained_network(record, untrained_loss, untrained_accuracy) for record in records] for name, records in one.items()}
    return network | {"after": after, "not_a_number": not_a_number}


def end_of(generations: list[dict], copy: int) -> tuple[float, float]:
    """Validation loss and accuracy (nan for numbers) at the end of the last generation."""
    last = generations[-1]
    return last["loss"][-1][copy], np.nan if last["accuracy"][-1] is None else last["accuracy"][-1][copy]


def grades_of_a_growing_network(network: dict, rates: Rates) -> dict[str, np.ndarray]:
    """One number for every way, in % of the loss after the first generation, which all ways share:

    end             the loss at the end
    learning        how much lower the loss is at the end than that of the network that never grows
    ahead_of_big    how much lower it is than that of the network that was big from the start
    accuracy        points of validation accuracy more than the network that never grows
    jump            how much higher the loss is right after a growth than before it, the mean of the growths"""
    unit, ways = network["first_generation"]["loss"][-1][0], range(len(network["ways"]))
    never, never_accuracy = end_of(network["after"][rates.without][NEVER_GROWS], 0)
    big, _ = end_of(network["after"][rates.big][BIG_FROM_THE_START], 0)
    ends = np.array([end_of(network["after"][rate]["ways"], way) for way, rate in zip(ways, rates.ways)])
    jumps = []
    for way, rate in zip(ways, rates.ways):
        generations = network["after"][rate]["ways"]
        before = [unit] + [generation["loss"][-1][way] for generation in generations[:-1]]
        jumps.append(np.mean([generation["loss"][0][way] - loss for generation, loss in zip(generations, before)]))
    return {"end": 100 * ends[:, 0] / unit, "learning": 100 * (never - ends[:, 0]) / unit, "ahead_of_big": 100 * (big - ends[:, 0]) / unit,
            "accuracy": 100 * (ends[:, 1] - never_accuracy), "jump": 100 * np.array(jumps) / unit}


def tuned_rates_of_growing(networks: list[dict], rates: list[str], ways: int) -> dict[str, Rates]:
    """For every dataset, from the networks of TUNING_SEEDS: the rate with which every way, the network that never grows and the one
    that was big from the start end lowest. A dataset without such a network keeps the first rate."""
    found = {}
    for dataset in sorted({network["dataset"] for network in networks}):
        tuning = [network for network in networks if network["dataset"] == dataset and network["seed"] in TUNING_SEEDS]
        if not tuning:
            found[dataset] = Rates([rates[0]] * ways, rates[0], rates[0])
            continue
        of_ways = np.array([[np.mean([end_of(network["after"][rate]["ways"], way)[0] / network["first_generation"]["loss"][-1][0] for network in tuning]) for way in range(ways)]
                            for rate in rates])
        others = {name: rates[int(np.argmin([np.mean([end_of(network["after"][rate][name], 0)[0] / network["first_generation"]["loss"][-1][0] for network in tuning]) for rate in rates]))]
                  for name in (NEVER_GROWS, BIG_FROM_THE_START)}
        found[dataset] = Rates([rates[place] for place in of_ways.argmin(0)], others[NEVER_GROWS], others[BIG_FROM_THE_START])
    return found


def loss_at_every_record(generations: list[dict], copy: int, first: dict, unit: float) -> list[float]:
    """The loss of one network through all generations, in % of *unit*, with the first generation in front."""
    return [100 * loss[0] / unit for loss in first["loss"]] + [100 * loss[copy] / unit for generation in generations for loss in generation["loss"]]


def loss_after_the_first_generation(network: dict) -> float:
    """The unit of the grades: the validation loss of the small start network after its first generation, which all ways share."""
    return network["first_generation"]["loss"][-1][0]


def unit_of_the_loss_itself(network: dict) -> float:
    """100% of this unit is a loss of 1, so a history in % of it is the loss as it is, the same for every network."""
    return 100.0


def history_of_growing(networks: list[dict], tuned: dict, ways: list[str], unit_of=loss_after_the_first_generation) -> dict:
    """For every dataset the mean loss of its networks at every record, in % of *unit_of* a network (the loss after the first
    generation of the start network, or unit_of_the_loss_itself for the loss as it is), with the rates of *tuned*. *steps* counts
    through all generations, and *ends_of_generations* says where each one ends."""
    found = {}
    for dataset, rates in tuned.items():
        own = [network for network in networks if network["dataset"] == dataset]
        first = own[0]["first_generation"]["steps"]
        steps = list(first) + [first[-1] * (generation + 1) + step for generation, record in enumerate(own[0]["after"][rates.without][NEVER_GROWS]) for step in record["steps"]]
        lines = defaultdict(list)
        for network in own:
            unit = unit_of(network)
            for way, rate in enumerate(rates.ways):
                lines[ways[way]].append(loss_at_every_record(network["after"][rate]["ways"], way, network["first_generation"], unit))
            lines[NEVER_GROWS].append(loss_at_every_record(network["after"][rates.without][NEVER_GROWS], 0, network["first_generation"], unit))
            lines[BIG_FROM_THE_START].append(loss_at_every_record(network["after"][rates.big][BIG_FROM_THE_START], 0, network["first_generation_of_big"], unit))
        found[dataset] = {"steps": steps, "ends_of_generations": [first[-1] * (generation + 1) for generation in range(len(own[0]["after"][rates.without][NEVER_GROWS]) + 1)],
                          "loss": {name: np.mean(values, 0).tolist() for name, values in lines.items()}}
    return found


def growing_ways_against(grades: dict[str, np.ndarray], of_dataset: np.ndarray, ways: list[str], datasets: list[str], reference: str) -> dict:
    """Every other way that grows against the way *reference*: the verdict of the rule and the lead in every dataset."""
    found, generator = {}, np.random.default_rng(0)
    for place, way in enumerate(ways):
        if way == reference:
            continue
        found[way] = {}
        for grade, higher in GRADES_OF_GROWING.items():
            lead = (grades[grade][:, place] - grades[grade][:, ways.index(reference)]) * (1 if higher else -1)
            leads = {name: lead_with_its_range(lead[of_dataset == name], generator) for name in datasets}
            found[way][grade] = {"verdict": verdict_of(leads).replace(OURS, reference), "lead_by_dataset": leads}
    return found


def tables_of_growing(judged: list[dict], rates_of_datasets: dict[str, Rates], ways: list[str], datasets: list[str]) -> dict:
    """*table*: the grades of every way as the mean of every dataset. *against_ours* and *against*: every way compared with ours and
    with the ways of REFERENCES."""
    grades, of_dataset = grades_of_growing_networks(judged, rates_of_datasets)
    return {"table": table_of_growing(grades, of_dataset, ways, datasets), "against_ours": growing_ways_against(grades, of_dataset, ways, datasets, OURS),
            "against": {reference: growing_ways_against(grades, of_dataset, ways, datasets, reference) for reference in REFERENCES if reference in ways}}


def grades_of_growing_networks(judged: list[dict], rates_of_datasets: dict[str, Rates]) -> tuple[dict, np.ndarray]:
    """grade -> networks x ways, and the dataset of every network."""
    of_networks = [grades_of_a_growing_network(network, rates_of_datasets[network["dataset"]]) for network in judged]
    return {grade: np.array([one[grade] for one in of_networks]) for grade in GRADES_OF_GROWING}, np.array([network["dataset"] for network in judged])


def table_of_growing(grades: dict, of_dataset: np.ndarray, ways: list[str], datasets: list[str]) -> dict:
    table = {}
    for place, way in enumerate(ways):
        table[way] = {}
        for grade, values in grades.items():
            by_dataset = {name: float(np.nanmean(values[of_dataset == name, place])) for name in datasets}
            table[way][grade] = {"mean": float(np.nanmean(list(by_dataset.values()))), "by_dataset": by_dataset}
    return table


def table_of_every_depth(judged: list[dict], rates_of_datasets: dict[str, Rates], ways: list[str]) -> dict:
    """Number of hidden layers -> the table of the networks that have so many, to see where a way leads."""
    found = {}
    for depth in sorted({network["depth"] for network in judged}):
        of_depth = [network for network in judged if network["depth"] == depth]
        grades, of_dataset = grades_of_growing_networks(of_depth, rates_of_datasets)
        found[str(depth)] = table_of_growing(grades, of_dataset, ways, sorted(set(of_dataset.tolist())))
    return found


def end_of_the_references(judged: list[dict], tuned: dict[str, Rates], datasets: list[str]) -> dict:
    """The loss at the end of the network that never grows and of the one that was big from the start, with their own best rates,
    in % of the loss after the first generation of the small network: the mean of every dataset. *accuracy_by_dataset*: their
    validation accuracy at the end in %, nan where the task has none."""
    found = {}
    for name, rate_of in ((NEVER_GROWS, "without"), (BIG_FROM_THE_START, "big")):
        by_dataset = {dataset: float(np.mean([100 * end_of(network["after"][getattr(tuned[dataset], rate_of)][name], 0)[0] / network["first_generation"]["loss"][-1][0]
                                              for network in judged if network["dataset"] == dataset])) for dataset in datasets}
        accuracy = {dataset: float(np.mean([100 * end_of(network["after"][getattr(tuned[dataset], rate_of)][name], 0)[1] for network in judged if network["dataset"] == dataset]))
                    for dataset in datasets}
        found[name] = {"mean": float(np.mean(list(by_dataset.values()))), "by_dataset": by_dataset, "accuracy_by_dataset": accuracy}
    return found


def loss_itself_at_the_end(judged: list[dict], rates_of_datasets: dict[str, Rates], ways: list[str], datasets: list[str]) -> dict:
    """dataset -> name -> the validation loss at the end of every network of the dataset, as it is and not in % of another loss:
    for every way, for the network that never grows and for the one that was big from the start."""
    found = {}
    for dataset in datasets:
        rates = rates_of_datasets[dataset]
        own = [network for network in judged if network["dataset"] == dataset]
        found[dataset] = {way: [end_of(network["after"][rate]["ways"], place)[0] for network in own] for place, (way, rate) in enumerate(zip(ways, rates.ways))}
        found[dataset][NEVER_GROWS] = [end_of(network["after"][rates.without][NEVER_GROWS], 0)[0] for network in own]
        found[dataset][BIG_FROM_THE_START] = [end_of(network["after"][rates.big][BIG_FROM_THE_START], 0)[0] for network in own]
    return found


FIRST_STEPS_AFTER_A_GROWTH = 100  # a spike right after a growth is looked for in the records up to this step


def rises_at_the_growths(generations: list[dict], copy: int, before: float) -> list[tuple[float, float]]:
    """For every generation of one network, in % of the loss at the end of the generation before: how much higher the loss is at its
    first record, before any training step, and how much higher its highest record of the first FIRST_STEPS_AFTER_A_GROWTH steps
    is. *before*: the loss at the end of the first generation."""
    rises = []
    for generation in generations:
        first = [loss[copy] for step, loss in zip(generation["steps"], generation["loss"]) if step <= FIRST_STEPS_AFTER_A_GROWTH]
        rises.append((100 * (first[0] - before) / before, 100 * (max(first) - before) / before))
        before = generation["loss"][-1][copy]
    return rises


def spikes_after_a_growth(judged: list[dict], rate: str, ways: list[str], datasets: list[str]) -> dict:
    """dataset -> name -> what the loss does at a growth, in % of the loss right before it, the mean of all growths of the networks
    of the dataset, with *rate* for all: *at_adding*, how much higher it is right after the neurons are added, and *highest*, how
    much higher its highest record of the first FIRST_STEPS_AFTER_A_GROWTH steps is. *highest_of_networks*: the same for every
    network of the dataset, the mean of its growths. For every way, and for the network that never grows, which gets a new
    optimizer and new batches at the same steps."""
    found = {}
    for dataset in datasets:
        own = [network for network in judged if network["dataset"] == dataset]
        places = {way: ("ways", place) for place, way in enumerate(ways)} | {NEVER_GROWS: (NEVER_GROWS, 0)}
        found[dataset] = {}
        for name, (part, place) in places.items():
            of_networks = [rises_at_the_growths(network["after"][rate][part], place, loss_after_the_first_generation(network)) for network in own]
            rises = [rise for of_network in of_networks for rise in of_network]
            found[dataset][name] = {"at_adding": float(np.mean([at_adding for at_adding, _ in rises])), "highest": float(np.mean([highest for _, highest in rises])),
                                    "highest_of_networks": [float(np.mean([highest for _, highest in of_network])) for of_network in of_networks]}
    return found


def ends_that_are_not_a_number(judged: list[dict], ways: list[str], rates: list[str]) -> dict:
    """way -> rate -> in how many networks of the tables the loss of the way was not a number at the end, before
    growing_capped_at_the_untrained_network replaced it. Only the ways that have such a network."""
    found = {}
    for network in judged:
        for rate in rates:
            for way, lost in zip(ways, network["not_a_number"][rate]):
                if lost:
                    found.setdefault(way, dict.fromkeys(rates, 0))[rate] += 1
    return found


def datasets_with_ends_that_are_not_a_number(judged: list[dict]) -> list[str]:
    return sorted({network["dataset"] for network in judged if any(any(lost) for lost in network["not_a_number"].values())})


def summary_of_growing(networks: list[dict]) -> dict:
    """*table*, *against_ours* and *against*: every way with its own best rate. *by_rate*: all ways with the same rate. In both, the network
    that never grows and the one that was big from the start have their own best rates, so every number is on the same scale.
    *on_the_tuning_seeds*: the table of every rate for the networks of TUNING_SEEDS, which is what chose WAY_OF_OUR_ADJUSTED_WAY.
    *by_depth* of a rate: its table for the networks with 1, 2 and 4 hidden layers apart. *loss_itself* and
    *history_of_the_loss_itself* of a rate: the validation loss as it is, at the end and at every record. *spikes* of a rate: what
    the loss does right at a growth and in the first steps after it. A network that ended with a loss that is
    not a number counts as one that has learned nothing (growing_capped_at_the_untrained_network); *not_a_number* counts them."""
    networks = [growing_capped_at_the_untrained_network(growing_with_our_adjusted_way(growing_with_one_end_at_zero(network))) for network in networks]
    ways, rates = networks[0]["ways"], list(networks[0]["after"])
    datasets = sorted({network["dataset"] for network in networks})
    judged, seeds_of_the_tables = networks_of_the_tables(networks)
    tuning = [network for network in networks if network["seed"] in TUNING_SEEDS]
    tuned = tuned_rates_of_growing(networks, rates, len(ways))
    by_rate, on_the_tuning_seeds = {}, {}
    for rate in rates:
        same_rate = {dataset: Rates([rate] * len(ways), one.without, one.big) for dataset, one in tuned.items()}
        by_rate[rate] = tables_of_growing(judged, same_rate, ways, datasets) | {
            "by_depth": table_of_every_depth(judged, same_rate, ways), "loss_itself": loss_itself_at_the_end(judged, same_rate, ways, datasets),
            "history_of_the_loss_itself": history_of_growing(judged, same_rate, ways, unit_of_the_loss_itself),
            "spikes": spikes_after_a_growth(judged, rate, ways, datasets)}
        on_the_tuning_seeds[rate] = tables_of_growing(tuning, same_rate, ways, sorted({network["dataset"] for network in tuning}))["table"] if tuning else {}
    return {"networks": len(networks), "networks_in_the_tables": len(judged), "seeds_of_the_tables": seeds_of_the_tables, "datasets": datasets, "ways": ways, "rates": rates,
            "our_adjusted_way": WAY_OF_OUR_ADJUSTED_WAY, "on_the_tuning_seeds": on_the_tuning_seeds, "not_a_number": ends_that_are_not_a_number(judged, ways, rates),
            "datasets_with_ends_that_are_not_a_number": datasets_with_ends_that_are_not_a_number(judged), "tuned_rates": {dataset: {NEVER_GROWS: one.without, BIG_FROM_THE_START: one.big, **dict(zip(ways, one.ways))} for dataset, one in tuned.items()},
            **tables_of_growing(judged, tuned, ways, datasets), "by_rate": by_rate, "references": end_of_the_references(judged, tuned, datasets),
            "history": history_of_growing(judged, tuned, ways)}


def write_summary_of_growing_networks(output: Path, networks: list[dict], status: str, done: int, total: int) -> None:
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        found = plain(summary_of_growing(networks)) if networks else {"networks": 0}
    write_json(output / "summary.json", {"status": status, "done": done, "total": total, "updated_at": datetime.now().isoformat(timespec="seconds"), **found})


def write_summary_of_growing(output: Path, status: str, done: int, total: int) -> None:
    write_summary_of_growing_networks(output, saved_growing_networks(output), status, done, total)


def record_with_more_ways(record: dict, other: dict, columns: list[int]) -> dict:
    """One generation of a network with the ways *columns* of the same generation of another round behind its own."""
    return {"steps": record["steps"], "loss": [row + [more[column] for column in columns] for row, more in zip(record["loss"], other["loss"])],
            "accuracy": [None if row is None else row + [more[column] for column in columns] for row, more in zip(record["accuracy"], other["accuracy"])]}


def growing_networks_of_all_rounds(rounds: list[list[dict]]) -> list[dict]:
    """One network for every dataset, number of layers and seed that all rounds have, with the ways of all rounds side by side. The
    rounds train the same networks with the same seeds and batches, so the start, the network that never grows and the big one are
    the same in all of them. A way that several rounds have is taken from the first of them."""
    by_place = [{(network["dataset"], network["depth"], network["seed"]): network for network in networks} for networks in rounds]
    found = []
    for place in sorted(set.intersection(*(set(one) for one in by_place))):
        network = by_place[0][place]
        for other in (one[place] for one in by_place[1:]):
            columns = [column for column, way in enumerate(other["ways"]) if way not in network["ways"]]
            after = {rate: one | {"ways": [record_with_more_ways(record, more, columns) for record, more in zip(one["ways"], other["after"][rate]["ways"])]}
                     for rate, one in network["after"].items()}
            network = network | {"ways": network["ways"] + [other["ways"][column] for column in columns], "after": after}
        found.append(network)
    return found


def growing_networks_with_our_adjusted_way(networks: list[dict], rounds_with_the_chosen_ways: list[list[dict]]) -> list[dict]:
    """*networks* with OURS_ADJUSTED behind their own ways: the numbers of the way that was chosen for the optimizer of the network.
    Where the network itself did not train that way, they come from the first of *rounds_with_the_chosen_ways* that trained it on the
    same start network (same dataset, number of layers and seed, so the same batches). A network for which no round has the chosen
    way is left out."""
    others = [{(network["dataset"], network["depth"], network["seed"]): network for network in one} for one in rounds_with_the_chosen_ways]
    found = []
    for network in networks:
        chosen, place = WAY_OF_OUR_ADJUSTED_WAY[network["settings"]["optimizer"]], (network["dataset"], network["depth"], network["seed"])
        sources = [network] + [one[place] for one in others if place in one]
        source = next((one for one in sources if chosen in one["ways"]), None)
        if source is None:
            continue
        columns = [source["ways"].index(chosen)]
        after = {rate: one | {"ways": [record_with_more_ways(record, more, columns) for record, more in zip(one["ways"], source["after"][rate]["ways"])]}
                 for rate, one in network["after"].items()}
        found.append(network | {"ways": network["ways"] + [OURS_ADJUSTED], "after": after})
    return found


def summary_with_our_adjusted_way(rounds: list[list[dict]], rounds_with_the_chosen_ways: list[list[dict]]) -> dict:
    """The summary of the networks that all *rounds* have, with the ways of these rounds and with OURS_ADJUSTED, whose numbers may
    come from *rounds_with_the_chosen_ways*. *on_the_tuning_seeds* holds the ways of all these rounds side by side, for the networks
    of TUNING_SEEDS that every one of them has: the table that made the choice."""
    found = summary_of_growing(growing_networks_with_our_adjusted_way(growing_networks_of_all_rounds(rounds), rounds_with_the_chosen_ways))
    of_the_choice = growing_networks_of_all_rounds([[network for network in one if network["seed"] in TUNING_SEEDS] for one in (*rounds, *rounds_with_the_chosen_ways)])
    if of_the_choice:
        found["on_the_tuning_seeds"] = summary_of_growing(of_the_choice)["on_the_tuning_seeds"]
    return found


def write_summary_of_all_rounds(outputs_of_the_rounds: list[Path], output: Path, outputs_with_the_chosen_ways: tuple[Path, ...] = ()) -> None:
    """The summary of the networks that all rounds have, with the ways of all rounds in one table. With *outputs_with_the_chosen_ways*:
    also with OURS_ADJUSTED, as summary_with_our_adjusted_way."""
    rounds = [saved_growing_networks(one) for one in outputs_of_the_rounds]
    if not outputs_with_the_chosen_ways:
        networks = growing_networks_of_all_rounds(rounds)
        write_summary_of_growing_networks(output, networks, "from the saved networks of all rounds", len(networks), len(networks))
        return
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        found = plain(summary_with_our_adjusted_way(rounds, [saved_growing_networks(one) for one in outputs_with_the_chosen_ways]))
    write_json(output / "summary.json", {"status": "from the saved networks of all rounds", "done": found["networks"], "total": found["networks"],
                                         "updated_at": datetime.now().isoformat(timespec="seconds"), **found})


def lines_of_the_summary_of_growing(output: Path) -> list[str]:
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if not summary["networks"]:
        return ["no network is saved yet"]
    lines = [f"{summary['status']}: {summary['networks']} networks, datasets {', '.join(summary['datasets'])}; the table uses {summary['seeds_of_the_tables']}"]
    tables = [("every way with its best rate", summary["table"], summary["against_ours"])]
    tables += [(f"rate {rate} for all ways", one["table"], one["against_ours"]) for rate, one in summary["by_rate"].items()]
    for title, table, against_ours in tables:
        lines += ["", title.upper(), f"{'':32s}" + "".join(f"{grade:>15s}" for grade in GRADES_OF_GROWING) + "   the loss at the end in every dataset"]
        for way, grades in table.items():
            by_dataset = "  ".join(f"{name} {shown(value)}" for name, value in grades["end"]["by_dataset"].items())
            lines.append(f"{way:32s}" + "".join(f"{shown(grades[grade]['mean']):>15s}" for grade in GRADES_OF_GROWING) + "   " + by_dataset)
        for name, one in summary["references"].items():
            lines.append(f"{name:32s}{shown(one['mean']):>15s}" + " " * 15 * (len(GRADES_OF_GROWING) - 1) + "   " + "  ".join(f"{dataset} {shown(value)}" for dataset, value in one["by_dataset"].items()))
        for way, grades in against_ours.items():
            clear = [f"{grade}: {one['verdict'].split()[0]}" for grade, one in grades.items() if one["verdict"] != "no clear difference"]
            lines.append(f"{way:32s}" + (", ".join(clear) or "no clear difference in any grade"))
    return lines
