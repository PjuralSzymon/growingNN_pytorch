"""Experiment 041, the grades: how good every formula set is in the cases measured so far. Nothing is trained here.

``exp041_formula_sets_for_new_neurons.py`` saves one file for every case: one growth (layer, number of new neurons, moment) of one
network. This file reads them and writes ``summary.json`` (also while the experiment runs) and ``rows_in_every_case.csv``.

A *group* is the same growth in the networks of all seeds. Every formula set gets three grades:

    learning      how many times its L is away from the measured L of a group. The measured L is the slope of the function
                  max(0, L ln(d / d0)) that comes closest to the learning at the fixed differences, up to the one with the most
                  learning. d0 is fitted too: no formula gives it. A group whose learning does not rise with d like this has no
                  measured L and is counted apart (NEEDED_FIT)
    forgetting    how many times F d^4 is away from the measured forgetting, at the fixed differences of FORGETTING_RANGE
    difference    the result of the training with its best difference:
                  score      the learning with it, in % of the learning with the best fixed difference of the group (below 0
                             counts as 0; a group in which no fixed difference beats the network without new neurons has none)
                  rank       among the formula sets of one network, 1 for the lowest loss after the training
                  best, worst, better than no new neurons, better than exact copies: in which part of the cases
                  above the best loss: how far its loss ends above the lowest loss of all copies, in % of the loss before

Learning is the loss of the network without new neurons minus the loss of the grown one, after the same training. For the
learning grade it is counted from exact copies, the zero of the function. In every mean each dataset counts the same.

Every grade is given as written in the file, and with one fitted factor for each formula set: on its best difference
(FACTORS), on L or on F. The factor used for a dataset is the best one for the other datasets. The result of a difference that
was not trained is read from the fixed differences, along straight lines over ln d.
"""

from __future__ import annotations

import csv
import json
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments.exp024_1_difference_of_copied_neurons import write_json

FACTORS = np.geomspace(0.1, 10, 41)  # on the best difference
FORGETTING_RANGE = (0.01, 1.0)  # differences at which the forgetting curve is graded
TEST_DIFFERENCE = 0.1
NEEDED_FIT = 0.5  # part of the differences in the learning that the fitted function must explain
POINTS_NEEDED = 3
TRIED_STARTS = 200  # values of d0
LARGEST_DIFFERENCE = 1.0
TABLE_COLUMNS = ["dataset", "depth", "width", "seed", "moment", "layer", "N", "n", "K", "set", "learning_formula", "forgetting_formula", "L", "F", "d_raw", "d_used",
                 "d_trained", "was_clipped", "loss_before", "accuracy_before", "loss_right_after_adding", "accuracy_right_after_adding", "loss_after_training",
                 "accuracy_after_training", "loss_without_new_neurons", "accuracy_without_new_neurons", "loss_exact_copies", "accuracy_exact_copies",
                 "best_fixed_difference", "loss_best_fixed_difference", "forgetting", "learning", "rank", "is_best", "is_worst", "better_than_no_new_neurons"]


# ---------------------------------------------------------------- the saved cases as arrays

def saved_cases(output: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((output / "runs").glob("*/*/*/moment*.json"))]


def numbers(values: list) -> np.ndarray:
    """None stands for "no value" and becomes nan."""
    return np.array([np.nan if value is None else value for value in values], dtype=float)


def group_of(case: dict) -> tuple:
    return case["dataset"], case["depth"], case["width"], case["layer"], case["n"], case["moment"]


def at_the_copies(values: list | None, copy: np.ndarray) -> np.ndarray:
    """One value for every formula set, from the copy that was trained with its difference; nan for a set without a value."""
    if values is None:
        return np.full(len(copy), np.nan)
    return np.where(copy >= 0, np.array(values, dtype=float)[copy], np.nan)


def arrays_of_a_case(case: dict) -> dict:
    """*fixed*: one entry for every fixed difference. *sets*: one for every formula set. The rest are single numbers."""
    sets, fixed, unchanged = case["formula_sets"], case["fixed"], case["unchanged"]
    copy = np.array([-1 if one["copy"] is None else one["copy"] for one in sets])
    loss, forgetting = np.array(case["loss"][-1]), np.square(case["change"])
    raw = numbers([one["d_raw"] for one in sets])
    raw[(copy >= 0) & np.isnan(raw)] = np.inf  # F = 0: the formula gives an endless difference
    has_accuracy = case["accuracy"][-1] is not None
    return {"differences": np.array(case["differences"][1:fixed]), "loss_fixed": loss[1:fixed], "forgetting_fixed": forgetting[1:fixed], "loss_exact": loss[0],
            "loss_unchanged": unchanged["loss"][-1][0], "loss_before": unchanged["loss"][0][0], "lowest_loss": loss.min(),
            "accuracy_unchanged": unchanged["accuracy"][-1][0] if has_accuracy else np.nan, "accuracy_before": unchanged["accuracy"][0][0] if has_accuracy else np.nan,
            "accuracy_exact": case["accuracy"][-1][0] if has_accuracy else np.nan, "has_value": copy >= 0, "d_raw": raw,
            "d_used": numbers([one["d_used"] for one in sets]), "L": numbers([one["L"] for one in sets]), "F": numbers([one["F"] for one in sets]),
            "loss_sets": at_the_copies(case["loss"][-1], copy), "accuracy_sets": at_the_copies(case["accuracy"][-1], copy),
            "loss_sets_right_after": at_the_copies(case["loss"][0], copy), "accuracy_sets_right_after": at_the_copies(case["accuracy"][0], copy),
            "forgetting_sets": at_the_copies(forgetting, copy)}


def ranks(losses: np.ndarray) -> np.ndarray:
    """1 for the lowest loss; sets with the same loss share the mean of their places; nan for a set without a value."""
    lower, equal = (losses[None, :] < losses[:, None]).sum(1), (losses[None, :] == losses[:, None]).sum(1)
    return np.where(np.isnan(losses), np.nan, 1 + lower + (equal - 1) / 2)


def as_a_part(flags: np.ndarray, has_value: np.ndarray) -> np.ndarray:
    return np.where(has_value, flags.astype(float), np.nan)


# ---------------------------------------------------------------- means in which every dataset counts the same

def by_dataset(values: np.ndarray, datasets: np.ndarray, middle=np.nanmean) -> dict[str, np.ndarray]:
    """*values* has one row for every case or group, *datasets* says to which dataset (or other kind) it belongs. *middle*: the mean
    or the median."""
    return {str(name): middle(values[datasets == name], 0) for name in sorted(set(datasets.tolist()))}


def over_the_datasets(values: np.ndarray, datasets: np.ndarray, middle=np.nanmean) -> np.ndarray:
    return np.nanmean(list(by_dataset(values, datasets, middle).values()), 0)


def place_of_the_highest(values: np.ndarray) -> np.ndarray:
    """Along the first axis; nan counts as the lowest."""
    return np.argmax(np.nan_to_num(values, nan=-np.inf), 0)


def plain(value) -> object:
    """For JSON: arrays become lists, and nan becomes None."""
    if isinstance(value, dict):
        return {name: plain(one) for name, one in value.items()}
    if isinstance(value, np.ndarray):
        return [plain(one) for one in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [plain(one) for one in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value.item() if isinstance(value, np.generic) else value


# ---------------------------------------------------------------- the measured curves of a group

def loss_read_from_the_curve(differences: np.ndarray, loss_fixed: np.ndarray, loss_exact: float, wanted: np.ndarray) -> np.ndarray:
    """The loss after the training with the differences *wanted*, which were not trained: along straight lines over ln d between
    the fixed differences, and below the smallest one along a straight line to exact copies."""
    read = np.interp(np.log(np.maximum(wanted, differences[0])), np.log(differences), loss_fixed)
    return np.where(wanted < differences[0], loss_exact + (loss_fixed[0] - loss_exact) * wanted / differences[0], read)


def measured_strength_of_learning(differences: np.ndarray, learning: np.ndarray) -> tuple[float, float]:
    """L and d0 of the function max(0, L ln(d / d0)) that comes closest to *learning*, up to the difference with the most learning.
    (nan, nan) when the learning does not rise like this."""
    peak = int(np.argmax(learning))
    if peak + 1 < POINTS_NEEDED:
        return np.nan, np.nan
    places, values = np.log(differences[:peak + 1]), learning[:peak + 1]
    smallest_error, strength, start = np.inf, np.nan, np.nan
    for tried in np.geomspace(1e-6, differences[peak], TRIED_STARTS, endpoint=False):
        above = np.clip(places - np.log(tried), 0, None)
        slope = above @ values / (above @ above)
        error = np.square(values - slope * above).sum()
        if error < smallest_error:
            smallest_error, strength, start = error, slope, tried
    spread = np.square(values - values.mean()).sum()
    if not strength > 0 or spread == 0 or 1 - smallest_error / spread < NEEDED_FIT:
        return np.nan, np.nan
    return float(strength), float(start)


def times_away(estimate: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """1 when both are equal, 2 when one is twice the other."""
    return np.exp(np.abs(np.log(estimate / measured)))


def factor_from_the_other_datasets(ratios: np.ndarray, datasets: np.ndarray) -> np.ndarray:
    """*ratios*: measured / formula, one row for every group. For every group, the middle ratio of the groups of the other
    datasets: the one factor that would have made the formula right there. nan with a single dataset."""
    logs, found = np.log(ratios), np.full(ratios.shape, np.nan)
    for name in set(datasets):
        if (datasets != name).any():
            found[datasets == name] = np.exp(np.nanmedian(logs[datasets != name], 0))
    return found


# ---------------------------------------------------------------- the grades

def grades_of(cases: list[dict]) -> dict:
    """Everything of the summary but its status. Works on a part of the cases too: every number is from the cases there are."""
    measured, first = [arrays_of_a_case(case) for case in cases], cases[0]["formula_sets"]
    datasets = np.array([case["dataset"] for case in cases])
    stacked = {name: np.stack([one[name] for one in measured]) for name in ("loss_sets", "accuracy_sets", "has_value", "d_raw", "d_used", "L", "F")}
    single = {name: np.array([one[name] for one in measured]) for name in ("loss_unchanged", "loss_exact", "loss_before", "lowest_loss", "accuracy_unchanged")}
    loss_sets, has_value = stacked["loss_sets"], stacked["has_value"]
    lowest, highest = np.nanmin(loss_sets, 1, keepdims=True), np.nanmax(loss_sets, 1, keepdims=True)
    of_cases = {
        "rank": np.stack([ranks(losses) for losses in loss_sets]),
        "best": as_a_part(loss_sets == lowest, has_value), "worst": as_a_part(loss_sets == highest, has_value),
        "better_than_no_new_neurons": as_a_part(loss_sets < single["loss_unchanged"][:, None], has_value),
        "better_than_exact_copies": as_a_part(loss_sets < single["loss_exact"][:, None], has_value),
        "above_the_best_loss": 100 * (loss_sets - single["lowest_loss"][:, None]) / single["loss_before"][:, None],
        "accuracy_gain": 100 * (stacked["accuracy_sets"] - single["accuracy_unchanged"][:, None]),
        "clipped": as_a_part(stacked["d_raw"] > LARGEST_DIFFERENCE, has_value), "no_value": 1.0 - has_value,
    }
    groups = defaultdict(list)
    for index, case in enumerate(cases):
        groups[group_of(case)].append(index)
    keys = sorted(groups)
    group_datasets, depths = np.array([key[0] for key in keys]), np.array([key[1] for key in keys])
    scores, net_scores, with_factor = np.full((len(keys), len(first)), np.nan), np.full((len(keys), len(first)), np.nan), np.full((len(keys), len(FACTORS), len(first)), np.nan)
    learning_formula, forgetting_formula = np.full((len(keys), len(first)), np.nan), np.full((len(keys), len(first)), np.nan)
    learning_measured, learning_starts = np.full(len(keys), np.nan), np.full(len(keys), np.nan)
    forgetting_measured, differences = [], measured[0]["differences"]
    for place, key in enumerate(keys):
        members = [measured[index] for index in groups[key]]
        unchanged, exact = np.array([one["loss_unchanged"] for one in members]), np.array([one["loss_exact"] for one in members])
        loss_fixed, losses = np.stack([one["loss_fixed"] for one in members]), np.stack([one["loss_sets"] for one in members])
        gain_fixed, gain_sets = (unchanged[:, None] - loss_fixed).mean(0), np.nanmean(unchanged[:, None] - losses, 0)
        if gain_fixed.max() > 0:
            scores[place] = 100 * np.clip(gain_sets, 0, None) / gain_fixed.max()
            for number, factor in enumerate(FACTORS):
                read = [loss_read_from_the_curve(differences, one["loss_fixed"], one["loss_exact"], np.minimum(LARGEST_DIFFERENCE, factor * one["d_raw"])) for one in members]
                with_factor[place, number] = 100 * np.clip(np.nanmean(unchanged[:, None] - np.stack(read), 0), 0, None) / gain_fixed.max()
        # as in reports 022 and 026: learning counted from exact copies, minus the forgetting
        net_fixed = (exact[:, None] - loss_fixed - np.stack([one["forgetting_fixed"] for one in members])).mean(0)
        if net_fixed.max() > 0:
            net_scores[place] = 100 * np.clip(np.nanmean(exact[:, None] - losses - np.stack([one["forgetting_sets"] for one in members]), 0), 0, None) / net_fixed.max()
        learning_measured[place], learning_starts[place] = measured_strength_of_learning(differences, (exact[:, None] - loss_fixed).mean(0))
        learning_formula[place], forgetting_formula[place] = np.nanmean([one["L"] for one in members], 0), np.nanmean([one["F"] for one in members], 0)
        forgetting_measured.append(np.stack([one["forgetting_fixed"] for one in members]).mean(0))
    forgetting_measured = np.array(forgetting_measured)

    # the factor on the best difference: for a dataset, the best one for the other datasets
    alone = len(set(group_datasets)) < 2
    best_factor = place_of_the_highest(over_the_datasets(with_factor, group_datasets))
    left_out = np.full((len(keys), len(first)), np.nan)
    for name in set(group_datasets):
        others = group_datasets != name
        if not alone:
            chosen = place_of_the_highest(over_the_datasets(with_factor[others], group_datasets[others]))
            left_out[~others] = with_factor[~others][:, chosen, np.arange(len(first))]
    from_the_curve = with_factor[:, int(np.abs(np.log(FACTORS)).argmin())]

    formula_sets = []
    for number, one in enumerate(first):
        entry = {"set": one["set"], "learning": one["learning"], "forgetting": one["forgetting"],
                 "score": over_the_datasets(scores[:, number], group_datasets), "score_by_dataset": by_dataset(scores[:, number], group_datasets),
                 "score_by_depth": by_dataset(scores[:, number], depths), "score_as_in_earlier_reports": over_the_datasets(net_scores[:, number], group_datasets),
                 "score_read_from_the_curve": over_the_datasets(from_the_curve[:, number], group_datasets),
                 "factor": float(FACTORS[best_factor[number]]), "score_with_factor": over_the_datasets(left_out[:, number], group_datasets),
                 "difference": np.nanmedian(stacked["d_used"][:, number])}
        entry |= {name: over_the_datasets(values[:, number], datasets) for name, values in of_cases.items()}
        entry["rank_by_dataset"] = by_dataset(of_cases["rank"][:, number], datasets)
        formula_sets.append(entry)

    in_range = (differences >= FORGETTING_RANGE[0]) & (differences <= FORGETTING_RANGE[1])
    at_test = int(np.abs(differences - TEST_DIFFERENCE).argmin())
    learning, forgetting = [], []
    for name in sorted({one["learning"] for one in first}):
        formula = learning_formula[:, [one["learning"] for one in first].index(name)]
        away, factor = times_away(formula, learning_measured), factor_from_the_other_datasets(learning_measured / formula, group_datasets)
        learning.append({"learning": name, "times_away": over_the_datasets(away, group_datasets, np.nanmedian), "times_away_by_dataset": by_dataset(away, group_datasets, np.nanmedian),
                         "within_2_times": over_the_datasets(np.where(np.isnan(away), np.nan, away <= 2), group_datasets),
                         "factor": np.exp(np.nanmedian(np.log(learning_measured / formula))),
                         "times_away_with_factor": over_the_datasets(times_away(factor * formula, learning_measured), group_datasets, np.nanmedian)})
    for name in sorted({one["forgetting"] for one in first}):
        formula = forgetting_formula[:, [one["forgetting"] for one in first].index(name)][:, None] * differences**4
        ratio = np.exp(np.nanmedian(np.log(forgetting_measured / formula)[:, in_range], 1))
        factor = factor_from_the_other_datasets(ratio, group_datasets)
        away, calibrated = np.nanmedian(times_away(formula, forgetting_measured)[:, in_range], 1), np.nanmedian(times_away(factor[:, None] * formula, forgetting_measured)[:, in_range], 1)
        forgetting.append({"forgetting": name, "times_away": over_the_datasets(away, group_datasets, np.nanmedian), "times_away_by_dataset": by_dataset(away, group_datasets, np.nanmedian),
                           "times_away_at_the_test_difference": over_the_datasets(times_away(formula, forgetting_measured)[:, at_test], group_datasets, np.nanmedian),
                           "factor": np.exp(np.nanmedian(np.log(ratio))), "times_away_with_factor": over_the_datasets(calibrated, group_datasets, np.nanmedian),
                           "groups_without_a_value": int(np.isnan(away).sum())})
    return {"cases": len(cases), "groups": len(keys), "cases_by_dataset": {str(name): int((datasets == name).sum()) for name in sorted(set(datasets))},
            "groups_in_which_no_fixed_difference_pays": int(np.isnan(scores).all(1).sum()), "groups_without_a_measured_L": int(np.isnan(learning_measured).sum()),
            "measured": [{"group": list(key), "L": learning_measured[place], "d0": learning_starts[place]} for place, key in enumerate(keys)],
            "formula_sets": formula_sets, "learning": learning, "forgetting": forgetting}


# ---------------------------------------------------------------- files

def write_summary(output: Path, status: str, done: int, total: int) -> None:
    """*done* and *total* count networks; the grades are from the cases that are saved so far."""
    cases = saved_cases(output)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # a mean of nothing is nan: that set or group has no value yet
        found = plain(grades_of(cases)) if cases else {"cases": 0}
    write_json(output / "summary.json", {"status": status, "done": done, "total": total, "updated_at": datetime.now().isoformat(timespec="seconds"), **found})


def lines_of_a_case(case: dict) -> list[list]:
    """One line of the table for every formula set."""
    one, sets, fixed = arrays_of_a_case(case), case["formula_sets"], case["fixed"]
    place = ranks(one["loss_sets"])
    best_fixed = int(np.argmin(one["loss_fixed"]))
    lines = []
    for number, formula_set in enumerate(sets):
        loss = one["loss_sets"][number]
        lines.append([case["dataset"], case["depth"], case["width"], case["seed"], case["moment"], case["layer"], case["N"], case["n"], case["K"], formula_set["set"],
                      formula_set["learning"], formula_set["forgetting"], formula_set["L"], formula_set["F"], one["d_raw"][number], formula_set["d_used"], formula_set["d_trained"], formula_set["was_clipped"],
                      one["loss_before"], one["accuracy_before"], one["loss_sets_right_after"][number], one["accuracy_sets_right_after"][number], loss, one["accuracy_sets"][number],
                      one["loss_unchanged"], one["accuracy_unchanged"], one["loss_exact"], one["accuracy_exact"], case["differences"][1:fixed][best_fixed],
                      one["loss_fixed"][best_fixed], one["forgetting_sets"][number], one["loss_unchanged"] - loss, place[number],
                      bool(loss == np.nanmin(one["loss_sets"])), bool(loss == np.nanmax(one["loss_sets"])), bool(loss < one["loss_unchanged"])])
    return lines


def write_table_of_all_rows(output: Path) -> None:
    """Every formula set in every case of every network: what it calculated, and loss and accuracy before, right after adding
    the neurons and after the training, next to the network without new neurons, exact copies and the best fixed difference."""
    with (output / "rows_in_every_case.csv").open("w", encoding="utf-8", newline="") as file, warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        writer = csv.writer(file)
        writer.writerow(TABLE_COLUMNS)
        for case in saved_cases(output):
            writer.writerows(lines_of_a_case(case))
