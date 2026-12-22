"""Experiment 023: which simulation action filter should be the default, and with which settings?

After every generation the search trains every action the network allows, to pick one. The list grows
fast with the network: the small language model of this experiment allows 279 actions with 2 blocks,
2,131 with 6 and 8,149 with 12. A filter shortens the list with what earlier searches measured. The
library has four. ``PlaceBanWithinTypeFilter``, ``PlaceBanFilter`` and ``ActionTypeBanFilter`` leave
out the places or action types that scored worst (Experiment 021, lists of 14 to 44 actions).
``ActionBudgetFilter`` keeps at most a fixed number of actions and has never been used in a run. This
experiment picks one filter and its settings for the library default, or says that none should be it.

Every search here trains each action it is given once, so a search costs as much as its list is long.

1. Lists (no training): how many actions language models of 2 to 12 blocks allow, and how many each
   filter passes to the first and to the fifth search (with made-up scores, to see the size of a cut).
2. Watching: runs without a filter on MNIST (8 seeds) and on TinyStories (4 seeds). In every search
   80 settings of the four filters watch: each says what it would keep and sees only the scores of
   what it kept. A search without a filter has a score for every action, so every setting is graded on
   the same searches, at no cost. This picks ``best_scored_share`` of the budget filter, and the place
   ban filter and its settings that go on. The TinyStories seeds also run with one action picked at
   random instead of a search, to see how much the search's choice is worth here.
3. Filters in real runs: the budget filter switched on, on the TinyStories seeds of stage 2, and the
   place ban filter when it could still win. This picks the filter. The type ban filter only watches
   (stage 2): report 021 already showed that it takes whole action types out of a search.
4. The winner searches half as much, then a quarter (a budget of 32, then 16), in real TinyStories
   runs, as long as the result stays safe. This picks how much it cuts.
5. CIFAR-10 check: runs without a filter (all settings watching), with the chosen filter and with
   one random action, 3 seeds.
6. Larger network: the same three runs for a TinyStories model of 4 blocks (989 actions), 4
   generations, 2 seeds.
7. What the saved time buys (no new runs): where the TinyStories runs without a filter were at the
   moment the runs with the chosen filter had ended.

Rules, fixed before any run:

* Lost share of a search: (best score of all actions - best score of the kept actions) divided by
  (best score - median score), at most 1. It is 0 when the best action was kept and 1 when the best
  kept action is no better than a typical one. Every result also holds the lost share of a cut of the
  same size that ignores scores (the exact mean over all such cuts).
* ``best_scored_share`` (stage 2): a run's lost share is the mean over its searches and over the
  budgets tested on its dataset. Another share replaces the library's 0.5 only when it loses less in
  every TinyStories run, at least 0.01 less on their average, and not 0.01 more on MNIST. Of several
  such shares, the one that loses least on TinyStories.
* Place ban filter (stage 2): of all settings of the two place ban filters that searched at most half
  of the actions in the TinyStories runs, the one with the lowest lost share; when none did, the one
  that searched the fewest.
* What the search is worth (stage 2): how much worse a TinyStories run ends with one random action
  than without a filter of the same seed (validation loss, mean over the seeds).
* A filter is safe (stages 3 and 4) when its validation loss at the end of the run is, on average over
  the seeds, worse than without a filter by at most a tenth of what the search is worth.
* The filter (stage 3) is the safe one that searched the fewest actions. The place ban filter runs
  only when it could be that one: when the budget filter is not safe, or when the place ban filter
  searched fewer actions in stage 2. When no filter is safe there is no default, and the later stages
  do not run.
* Stage 4 keeps the last value that was safe and stops at the first that was not.
* When the search is worth less than 0.05, these runs cannot tell a good filter from a bad one. Stages
  3 and 4 then decide nothing: the budget filter runs with the library's budget, goes on to the
  checks, and the summary says so.
* CIFAR-10 (stage 5) rejects the choice only when the filtered run is worse on every seed and by more
  than 2 points of validation accuracy on average. Three seeds cannot show a small loss, so the summary
  gives the difference of every seed. A budget above 16 is lowered to 16 there, because CIFAR-10 lists
  are short (14 to 77 actions in earlier runs) and the filter would not cut them.
* Stages 6 and 7 decide nothing: the summary gives their numbers.
* The answer (``answer`` in ``summary.json``) is the setting chosen in stage 4, unless stage 5 rejects it.
* Validation loss and accuracy of a run are the mean of its last 3 epochs.
* Time: the experiment should end within 60 hours of training. A run of stages 4 to 6 starts only when
  the time left covers it; stage 4 also leaves time for two CIFAR-10 seeds. A run that does not fit is
  skipped, and the summary says so.

Runs (CPU, one at a time, nothing else on the machine: stage 7 compares wall-clock times):

* MNIST: 50,000 training and 10,000 validation images, a network of one convolution and two linear
  layers, 10 generations of 2 epochs, all kinds of actions, candidates scored by 3 epochs on 1,000
  images.
* TinyStories: the tokenizer and token streams of Experiment 020 (1,024 tokens), windows of 64 tokens,
  an epoch of 20,000 new training windows, the first 4,000 windows of the validation and of the test
  stories. A language model of 2 blocks at width 8 (17,368 parameters, 279 actions), 8 generations of
  10 epochs, AdamW at a constant 0.003, growth actions only, candidates scored by their validation
  loss after 2 epochs on 8,000 windows. Stage 6 starts from 4 blocks (18,344 parameters).
* CIFAR-10: the network and training of ``tests/regression/training/cifar10_growth_regression.py``
  with 10 generations of 20 epochs and candidates scored by 5 epochs on a CCS set of 10% of the
  training images (the CPU recipe of report 021).

The script is written as a user of growingnn would write it: it imports only ``growingnn``, ``torch``,
``torchvision``, ``datasets`` and ``tokenizers``, nothing from other experiment scripts.

Results are written as each run ends: ``<run>/run.json`` and ``history.pt``, and ``progress.json``
and ``summary.json`` (the stages, their decisions, the table of every watched setting and the
comparison of the real runs). ``<run>/searches.jsonl`` gets a line after every search of a running
run. A run whose result exists is not repeated, so a stopped experiment continues where it was.

Run from the repository root:

    python -u -m experiments.exp023_action_filter_default
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler, Subset, random_split
from torchvision import datasets, transforms

import growingnn as gnn
import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "experiments/data"
OUTPUT = ROOT / "experiments/output/filters/runs/exp023_action_filter_default"
BUDGET_HOURS = 60

MNIST_SEEDS = list(range(1, 9))
LANGUAGE_SEEDS = [1, 2, 3, 4]
CIFAR10_SEEDS = [1, 2, 3]
LARGER_SEEDS = [1, 2]  # stage 6

LAST_EPOCHS = 3  # a run's validation loss and accuracy are the mean of this many last epochs
CLEAR_LOST_SHARE = 0.01  # stage 2: another best_scored_share replaces 0.5 only when it loses this much less
MOST_SEARCHED_SHARE = 0.5  # stage 2: a ban filter's setting should search at most this share of the actions
SAFE_SHARE = 0.1  # a filter is safe when it loses at most this share of what the search is worth
LEAST_WORTH = 0.05  # TinyStories validation loss: a search worth less cannot tell filters apart
CLEAR_POINTS = 2.0  # CIFAR-10 validation accuracy, in points
CIFAR10_BUDGET = 16  # stage 5: a larger budget would not cut the short CIFAR-10 lists
CIFAR10_SEEDS_KEPT_FOR = 2  # stage 4 leaves time for this many CIFAR-10 seeds
# Hours of a run without and with a filter in stages 5 and 6, until one of that kind has finished.
FIRST_ESTIMATE_HOURS = {"cifar10": (3.0, 3.0), "tinystories_larger": (4.0, 0.5)}

MNIST_GENERATIONS, MNIST_EPOCHS = 10, 2
MNIST_BATCH_SIZE = 64
MNIST_SIMULATION_SET = 1_000
MNIST_SCORING_EPOCHS = 3

VOCABULARY_SIZE = 1024
SEQUENCE_LENGTH = 64
END_OF_TEXT = "<|endoftext|>"
LANGUAGE_GENERATIONS, LANGUAGE_EPOCHS = 8, 10
LANGUAGE_EPOCH_WINDOWS = 20_000  # a new, non-overlapping slice of the training windows every epoch
LANGUAGE_VALIDATION_WINDOWS = 4_000
LANGUAGE_BATCH_SIZE = 128
LANGUAGE_LEARNING_RATE = 0.003
# With 2,000 windows every action got the same score within noise and the search chose no better than
# at random (pilot); with 8,000 it finds the actions that widen the model.
LANGUAGE_SIMULATION_WINDOWS = 8_000
LANGUAGE_SCORING_EPOCHS = 2
LANGUAGE_WIDTH, LANGUAGE_BLOCKS = 8, 2
LARGER_WIDTH, LARGER_BLOCKS, LARGER_GENERATIONS = 8, 4, 4  # stage 6
LIST_NETWORKS = ((8, 2), (8, 4), (8, 6), (8, 12))  # stage 1: width and blocks

CIFAR10_GENERATIONS, CIFAR10_EPOCHS = 10, 20
CIFAR10_SCHEDULE_EPOCHS = 300  # the learning rate decays as if the run had 15 generations
CIFAR10_BATCH_SIZE = 128
CIFAR10_SIMULATION_SET_FRACTION = 0.10
CIFAR10_SCORING_EPOCHS = 5
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

# New runs planned in each stage; a stage that has ended counts the runs it really made.
STAGES = {
    "1 lists": 1,
    "2 watching": len(MNIST_SEEDS) + 2 * len(LANGUAGE_SEEDS),
    "3 filters in real runs": len(LANGUAGE_SEEDS),
    "4 how much the winner cuts": 2 * len(LANGUAGE_SEEDS),
    "5 CIFAR-10 check": 3 * len(CIFAR10_SEEDS),
    "6 larger network": 3 * len(LARGER_SEEDS),
    "7 what the saved time buys": 0,
}


# Filters ----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FilterSetting:
    """One filter of the library with its settings, for example
    ``ActionBudgetFilter(max_actions=64, best_scored_share=0.5)``."""

    filter: str
    settings: tuple[tuple[str, float], ...]

    @property
    def label(self) -> str:
        return f"{self.filter}({', '.join(f'{name}={value:g}' for name, value in self.settings)})"

    def with_value(self, name: str, value: float) -> FilterSetting:
        return FilterSetting(self.filter, tuple((key, value if key == name else old) for key, old in self.settings))

    def create(self) -> gnn.SimulationActionFilter:
        return getattr(gnn, self.filter)(**dict(self.settings))


def budget_filter(max_actions: int, best_scored_share: float) -> FilterSetting:
    return FilterSetting("ActionBudgetFilter", (("max_actions", max_actions), ("best_scored_share", best_scored_share)))


def ban_filter(name: str, ban_fraction: float, ban_searches: int,
               max_banned_fraction: float | None = None) -> FilterSetting:
    settings = (("ban_fraction", ban_fraction), ("ban_searches", ban_searches))
    if max_banned_fraction is not None:
        settings += (("max_banned_fraction", max_banned_fraction),)
    return FilterSetting(name, settings)


LIBRARY_BUDGET = 64
LIBRARY_SHARE = 0.5
BUDGETS = {"mnist": (8, 12, 16, 24), "cifar10": (8, 12, 16, 24),
           "tinystories": (16, 32, 64, 128), "tinystories_larger": (16, 32, 64, 128)}
SHARES = (0.0, 0.25, 0.5, 0.75, 0.9)  # 0 ignores the scores: places only take turns
BAN_FRACTIONS = (0.25, 0.4, 0.5, 0.75)
BAN_SEARCHES = (1, 3, 5)
MAX_BANNED_FRACTIONS = (0.6, 0.9)
PLACE_BAN_FILTERS = ("PlaceBanWithinTypeFilter", "PlaceBanFilter")


def cutting_more(winner: FilterSetting) -> list[FilterSetting]:
    """Stage 4: the winner with the setting that decides how much it searches at half, then at a
    quarter: the budget, or the share of the places a ban filter may not leave out."""
    settings = dict(winner.settings)
    if winner.filter == "ActionBudgetFilter":
        return [winner.with_value("max_actions", settings["max_actions"] // divisor) for divisor in (2, 4)]
    return [winner.with_value("max_banned_fraction", 1 - (1 - settings["max_banned_fraction"]) / divisor)
            for divisor in (2, 4)]


def watched_settings(dataset: str) -> list[FilterSetting]:
    """Every setting that watches the searches of a run without a filter: 20 of the budget filter, 24
    of each place ban filter and 12 of the type ban filter. Among them are the library defaults, which
    are the settings Experiment 021 tested."""
    settings = [budget_filter(budget, share) for budget in BUDGETS[dataset] for share in SHARES]
    for name in PLACE_BAN_FILTERS:
        settings += [ban_filter(name, fraction, searches, limit) for fraction in BAN_FRACTIONS
                     for searches in BAN_SEARCHES for limit in MAX_BANNED_FRACTIONS]
    settings += [ban_filter("ActionTypeBanFilter", fraction, searches)
                 for fraction in BAN_FRACTIONS for searches in BAN_SEARCHES]
    return settings


def grade_kept_actions(generated: list, kept: list, score_of: dict[int, float]) -> dict:
    """How much of a search's gain a filter that kept *kept* of the *generated* actions would have
    lost, and how much a cut of the same size that ignores scores loses on average. *score_of* holds
    the search's score of every action, by ``id``; higher is better."""
    scores = sorted((score_of[id(action)] for action in generated
                     if math.isfinite(score_of.get(id(action), math.nan))), reverse=True)
    kept_scores = [score_of[id(action)] for action in kept if math.isfinite(score_of.get(id(action), math.nan))]
    grade = {"kept": len(kept), "lost_share": 0.0, "blind_lost_share": 0.0, "kept_best": True,
             "types_lost": len({type(action) for action in generated}) - len({type(action) for action in kept})}
    if len(kept_scores) == len(scores):
        return grade
    gain = scores[0] - statistics.median(scores)

    def lost_share(score: float) -> float:
        return min(1.0, (scores[0] - score) / gain) if gain > 0 else 0.0

    grade["kept_best"] = bool(kept_scores) and max(kept_scores) == scores[0]
    grade["lost_share"] = lost_share(max(kept_scores)) if kept_scores else 1.0
    # A cut that ignores scores keeps each action with the same chance. The chance that the action of
    # rank r is its best kept one: no better action was kept, and this one is.
    chance_no_better_kept = 1.0
    for rank, score in enumerate(scores[:len(scores) - len(kept_scores) + 1] if kept_scores else []):
        chance_kept = len(kept_scores) / (len(scores) - rank)
        grade["blind_lost_share"] += chance_no_better_kept * chance_kept * lost_share(score)
        chance_no_better_kept *= 1 - chance_kept
    if not kept_scores:
        grade["blind_lost_share"] = 1.0
    return grade


class SearchRecorder(gnn.SimulationActionFilter):
    """Writes one line per search to *path*: when it started, how long it took, how many actions the
    network allowed and how many were searched.

    *active* is the filter that really shortens the list; None searches every action. The *watching*
    filters, by label, change nothing: each is asked what it would keep, is shown only the scores of
    what it kept, and the line holds its grade (``grade_kept_actions``). They make sense only without
    an active filter, when every action gets a score.
    """

    def __init__(self, path: Path, active: gnn.SimulationActionFilter | None = None,
                 watching: dict[str, gnn.SimulationActionFilter] | None = None) -> None:
        self.path = Path(path)
        self.active = active
        self.watching = watching or {}

    def filter(self, actions: list, config) -> list:
        self.search_started = time.time()
        self.generated = list(actions)
        self.kept_by_watcher = {label: watcher.filter(list(actions), config)
                                for label, watcher in self.watching.items()}
        return actions if self.active is None else self.active.filter(actions, config)

    def observe(self, root_scores: list[tuple[object, float]], config) -> None:
        if self.active is not None:
            self.active.observe(root_scores, config)
        score_of = {id(action): score for action, score in root_scores}
        finite_scores = [score for _action, score in root_scores if math.isfinite(score)]
        line = {"started": self.search_started, "seconds": time.time() - self.search_started,
                "generated": len(self.generated), "searched": len(root_scores),
                "best_score": max(finite_scores, default=None),
                "median_score": statistics.median(finite_scores) if finite_scores else None, "watching": {}}
        for label, watcher in self.watching.items():
            kept = self.kept_by_watcher[label]
            watcher.observe([(action, score_of[id(action)]) for action in kept if id(action) in score_of], config)
            line["watching"][label] = grade_kept_actions(self.generated, kept, score_of)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(line) + "\n")

    def describe(self) -> dict:
        return {"filter": type(self).__name__, "active": None if self.active is None else self.active.describe(),
                "watching": len(self.watching)}


class OneRandomAction(gnn.SimulationActionFilter):
    """Not a candidate for the default. Gives the search one action picked at random, so nothing is
    chosen: the runs with it show how much the search's choice is worth in this experiment."""

    def __init__(self, seed: int) -> None:
        self.random = random.Random(seed)

    def filter(self, actions: list, config) -> list:
        return [self.random.choice(actions)] if actions else actions

    def observe(self, root_scores: list[tuple[object, float]], config) -> None:
        pass


def search_that_scores_each_action_once(scoring_epochs: int, score: gnn.Score,
                                        recorder: SearchRecorder) -> gnn.MonteCarlo:
    """Monte Carlo 2 trains every action it is given once even when its time is over, and one second is
    over before the first training ends. So a search costs as much as its list is long: each action
    once, then its four best twice more on the whole validation set (the library's finalists)."""
    return gnn.MonteCarlo(seconds=1.0, scoring_epochs=scoring_epochs, ucb_c=1.0,
                          rollout_depth=0,  # score each candidate itself, no random follow-up actions
                          score=score, action_filter=recorder)


# MNIST ------------------------------------------------------------------------------------------

class MnistStarter(nn.Module):
    """conv -> ReLU -> global pooling -> linear -> ReLU -> linear: the MNIST starter of report 021."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3, padding=1, bias=False)
        self.linear = nn.Linear(4, 16)
        self.linear2 = nn.Linear(16, 10, bias=False)

    def forward(self, x):
        x = F.adaptive_avg_pool2d(torch.relu(self.conv1(x)), 1)
        return self.linear2(torch.relu(self.linear(x.flatten(1))))


@functools.cache
def mnist_images() -> tuple[Dataset, Dataset, Dataset]:
    folder = DATA_DIR / "mnist"
    normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    download = not (folder / "MNIST/raw").is_dir()
    images = datasets.MNIST(folder, train=True, download=download, transform=normalize)
    train, val = random_split(images, [50_000, 10_000], generator=torch.Generator().manual_seed(0))
    return train, val, datasets.MNIST(folder, train=False, download=download, transform=normalize)


def train_mnist(seed: int, generations: int, recorder: SearchRecorder) -> dict:
    train, val, test = mnist_images()
    model = MnistStarter()
    _grown, history = gnn.train_generations(
        model, DataLoader(train, batch_size=MNIST_BATCH_SIZE, shuffle=True), DataLoader(val, batch_size=512),
        test=DataLoader(test, batch_size=512),
        generations=generations,
        epochs=MNIST_EPOCHS,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9),
        learning_rate=gnn.Cosine(start=0.05, end=0.0005),
        search=search_that_scores_each_action_once(
            MNIST_SCORING_EPOCHS, gnn.Score(accuracy=1.0, parameters=0.0), recorder),
        simulation_set=gnn.SimulationSet(size=MNIST_SIMULATION_SET, seed=seed),
        quiet=True,
    )
    return history


# TinyStories ------------------------------------------------------------------------------------

def cache_tinystories_tokens() -> None:
    """Train the byte-level BPE tokenizer of Experiment 020 on the train split and write every split
    as one token stream (END_OF_TEXT after each story) with the offset where each story starts. The
    validation split's stories are split in half into validation and test."""
    # Imported here so the script loads without the data packages when the token files exist.
    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    folder = DATA_DIR / "tinystories"
    splits = load_dataset("roneneldan/TinyStories")
    train_stories = splits["train"]["text"]
    validation_stories = splits["validation"]["text"]
    half = len(validation_stories) // 2
    if (folder / "tokenizer.json").is_file():
        tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    else:
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.train_from_iterator(train_stories, trainers.BpeTrainer(
            vocab_size=VOCABULARY_SIZE, special_tokens=[END_OF_TEXT],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        folder.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(folder / "tokenizer.json"))
    end_of_text = tokenizer.token_to_id(END_OF_TEXT)
    for name, stories in (("train", train_stories), ("validation", validation_stories[:half]),
                          ("test", validation_stories[half:])):
        if (folder / f"{name}_tokens.pt").is_file():
            continue
        pieces, lengths = [], []
        for start in range(0, len(stories), 10_000):
            for encoding in tokenizer.encode_batch(stories[start:start + 10_000]):
                ids = encoding.ids + [end_of_text]
                pieces.append(torch.tensor(ids, dtype=torch.int16))  # VOCABULARY_SIZE fits in int16
                lengths.append(len(ids))
        lengths = torch.tensor(lengths, dtype=torch.long)
        torch.save({"stream": torch.cat(pieces), "story_starts": torch.cumsum(lengths, 0) - lengths},
                   folder / f"{name}_tokens.pt")


class TokenWindows(Dataset):
    """Non-overlapping SEQUENCE_LENGTH windows of a token stream, the first *limit* of them when set;
    ``groups`` is each window's story."""

    def __init__(self, tokens: dict[str, torch.Tensor], limit: int | None = None) -> None:
        self.stream = tokens["stream"]
        count = (len(self.stream) - 1) // SEQUENCE_LENGTH
        self.starts = torch.arange(min(count, limit or count)) * SEQUENCE_LENGTH
        self.groups = torch.searchsorted(tokens["story_starts"], self.starts, right=True) - 1

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index):
        start = int(self.starts[index])
        chunk = self.stream[start:start + SEQUENCE_LENGTH + 1].long()
        return chunk[:-1], chunk[1:]


class NonOverlappingEpochSlices(Sampler[int]):
    """Each epoch is the next *epoch_windows* windows of a shuffled order of all windows, so no window
    comes twice before every window has been used (as in Experiment 020). An epoch counts as used only
    when it is iterated to the end, so the trainer's first look at one batch does not skip any windows."""

    def __init__(self, window_count: int, epoch_windows: int, seed: int) -> None:
        self.window_count = window_count
        self.epoch_windows = min(epoch_windows, window_count)
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.epoch_windows

    def _order(self, shuffle: int) -> torch.Tensor:
        return torch.randperm(self.window_count, generator=torch.Generator().manual_seed(self.seed + shuffle))

    def __iter__(self):
        start = self.epoch * self.epoch_windows
        shuffle, offset = divmod(start, self.window_count)
        indices = self._order(shuffle)[offset:offset + self.epoch_windows]
        if len(indices) < self.epoch_windows:
            indices = torch.cat((indices, self._order(shuffle + 1)[:self.epoch_windows - len(indices)]))
        yield from indices.tolist()
        self.epoch += 1


@functools.cache
def tinystories_windows() -> tuple[TokenWindows, TokenWindows, TokenWindows]:
    """Training windows (the whole train split), and the first LANGUAGE_VALIDATION_WINDOWS windows of
    the validation and of the test stories. Read once for all runs."""
    files = [DATA_DIR / "tinystories" / f"{name}_tokens.pt" for name in ("train", "validation", "test")]
    if not all(file.is_file() for file in files):
        cache_tinystories_tokens()
    train, val, test = (torch.load(file) for file in files)
    return (TokenWindows(train), TokenWindows(val, LANGUAGE_VALIDATION_WINDOWS),
            TokenWindows(test, LANGUAGE_VALIDATION_WINDOWS))


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class GrowableShortConv(nn.Module):
    """LFM2's gated short convolution, out_proj(c * causal_depthwise_conv(b * h)), written so the
    search can grow it (as in Experiment 020): three projections, and the causal padding inside the
    convolution with the extra outputs cut off."""

    def __init__(self, hidden: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.b_proj = nn.Linear(hidden, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, hidden, bias=False)
        self.h_proj = nn.Linear(hidden, hidden, bias=False)
        self.conv = nn.Conv1d(hidden, hidden, kernel_size, padding=kernel_size - 1, groups=hidden, bias=False)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        h = (self.b_proj(x) * self.h_proj(x)).transpose(1, 2)
        h = self.conv(h)[..., :x.shape[1]].transpose(1, 2)
        return self.out_proj(self.c_proj(x) * h)


class SwiGLU(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.up_proj = nn.Linear(hidden, hidden, bias=False)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        return self.out_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GrowableLFM(nn.Module):
    """A tiny LFM2-style language model whose every width can grow: token embedding, *blocks* times
    ``x + conv(norm(x))`` and ``x + mlp(norm(x))``, a final norm, and an output layer with its own
    weights. With one block it is the starting network of Experiment 020."""

    def __init__(self, width: int, blocks: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCABULARY_SIZE, width)
        self.norms = nn.ModuleList(RMSNorm(width) for _ in range(2 * blocks))
        self.steps = nn.ModuleList(step(width) for _ in range(blocks) for step in (GrowableShortConv, SwiGLU))
        self.final_norm = RMSNorm(width)
        self.lm_head = nn.Linear(width, VOCABULARY_SIZE, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for step in self.steps:  # residual outputs, as in LFM2 / GPT-2
            nn.init.normal_(step.out_proj.weight, std=0.02 / math.sqrt(2 * blocks))

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for norm, step in zip(self.norms, self.steps):
            x = x + step(norm(x))
        return self.lm_head(self.final_norm(x))


def train_tinystories(seed: int, generations: int, recorder: SearchRecorder,
                      width: int = LANGUAGE_WIDTH, blocks: int = LANGUAGE_BLOCKS) -> dict:
    train, val, test = tinystories_windows()
    slices = NonOverlappingEpochSlices(len(train), LANGUAGE_EPOCH_WINDOWS, seed)
    model = GrowableLFM(width, blocks)
    _grown, history = gnn.train_generations(
        model, DataLoader(train, batch_size=LANGUAGE_BATCH_SIZE, sampler=slices),
        DataLoader(val, batch_size=LANGUAGE_BATCH_SIZE), test=DataLoader(test, batch_size=LANGUAGE_BATCH_SIZE),
        generations=generations,
        epochs=LANGUAGE_EPOCHS,
        task=gnn.NextTokenTask(VOCABULARY_SIZE),
        criterion=nn.CrossEntropyLoss(),
        optimizer=torch.optim.AdamW(model.parameters(), lr=LANGUAGE_LEARNING_RATE, weight_decay=0.0),
        max_grad_norm=1.0,
        learning_rate=LANGUAGE_LEARNING_RATE,  # constant, so runs of 4 and of 8 generations train alike
        search=search_that_scores_each_action_once(
            LANGUAGE_SCORING_EPOCHS, gnn.Score(accuracy=0.0, loss=1.0, parameters=0.0), recorder),
        simulation_set=gnn.SimulationSet("stratified_random", size=LANGUAGE_SIMULATION_WINDOWS, seed=seed),
        actions=gnn.Actions(shrink=False, dropout=False),
        quiet=True,
    )
    return history


def list_sizes() -> list[dict]:
    """Stage 1. For each language model: its actions, and how many of them each filter of the library,
    with its default settings, passes to the first and to the fifth search. The scores shown to the
    filters are made up (falling along the list), so the numbers show the size of a cut, not which
    actions a real search would lose."""
    filters = [ban_filter("PlaceBanWithinTypeFilter", 0.5, 3, 0.6), ban_filter("PlaceBanFilter", 0.4, 3, 0.6),
               ban_filter("ActionTypeBanFilter", 0.5, 1), budget_filter(LIBRARY_BUDGET, LIBRARY_SHARE)]
    rows = []
    for width, blocks in LIST_NETWORKS:
        model = GrowableLFM(width, blocks)
        captured = gnn.capture_model(model, (2, SEQUENCE_LENGTH), torch.long)
        actions = gnn.list_candidate_actions(captured, gnn.Actions(shrink=False, dropout=False))
        row = {"width": width, "blocks": blocks,
               "parameters": sum(parameter.numel() for parameter in model.parameters()),
               "actions": len(actions), "action_types": {}, "filters": {}}
        for action in actions:
            row["action_types"][type(action).__name__] = row["action_types"].get(type(action).__name__, 0) + 1
        for setting in filters:
            action_filter = setting.create()
            searched, started = [], time.time()
            for _search in range(5):
                kept = action_filter.filter(list(actions), None)
                action_filter.observe([(action, -float(position)) for position, action in enumerate(kept)], None)
                searched.append(len(kept))
            row["filters"][setting.label] = {"first_search": searched[0], "fifth_search": searched[4],
                                             "seconds_per_search": (time.time() - started) / 5}
        rows.append(row)
    return rows


# CIFAR-10 ---------------------------------------------------------------------------------------

def cifar10_loaders() -> tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    """Augmented training, validation, un-augmented training (to draw the simulation set from) and test."""
    folder = DATA_DIR / "cifar10"
    normalize = [transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
    augment = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        *normalize,
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0),
    ])
    plain = transforms.Compose(normalize)
    download = not (folder / "cifar-10-batches-py").is_dir()
    augmented = datasets.CIFAR10(folder, train=True, download=download, transform=augment)
    clean = datasets.CIFAR10(folder, train=True, transform=plain)
    test = datasets.CIFAR10(folder, train=False, transform=plain)
    clean_train, val = random_split(clean, [45_000, 5_000], generator=torch.Generator().manual_seed(0))
    train = Subset(augmented, clean_train.indices)

    def loader(dataset, shuffle=False):
        return DataLoader(dataset, batch_size=CIFAR10_BATCH_SIZE, shuffle=shuffle, num_workers=4,
                          persistent_workers=True)

    return loader(train, shuffle=True), loader(val), loader(clean_train), loader(test)


class ResidualStarter(nn.Module):
    """conv -> BatchNorm -> ReLU, one residual block relu(x + BN(conv(x))), global pooling, linear: 904 parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False)
        self.conv1_bn = nn.BatchNorm2d(8)
        self.block_conv = nn.Conv2d(8, 8, kernel_size=3, padding=1, bias=False)
        self.block_bn = nn.BatchNorm2d(8)
        self.linear2 = nn.Linear(8, 10, bias=False)

    def forward(self, x):
        x = torch.relu(self.conv1_bn(self.conv1(x)))
        x = torch.relu(x + self.block_bn(self.block_conv(x)))
        x = F.adaptive_avg_pool2d(x, 1)
        return self.linear2(x.flatten(1))


def train_cifar10(seed: int, generations: int, recorder: SearchRecorder) -> dict:
    train, val, clean_train, test = cifar10_loaders()
    model = ResidualStarter()
    _grown, history = gnn.train_generations(
        model, train, val, test=test,
        generations=generations,
        epochs=CIFAR10_EPOCHS,
        criterion=nn.CrossEntropyLoss(label_smoothing=0.1),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0001),
        max_grad_norm=1.0,
        learning_rate=gnn.Cosine(start=0.1, end=0.001, epochs=CIFAR10_SCHEDULE_EPOCHS),
        search=search_that_scores_each_action_once(
            CIFAR10_SCORING_EPOCHS, gnn.Score(accuracy=1.0, parameters=0.0, average_last_epochs=2), recorder),
        # Drawn from the un-augmented training images.
        simulation_set=gnn.SimulationSet("ccs", fraction=CIFAR10_SIMULATION_SET_FRACTION, source=clean_train,
                                         seed=seed),
        actions=gnn.Actions(shrink=False, dropout=False),
        quiet=True,
    )
    return history


# Runs -------------------------------------------------------------------------------------------

# Each dataset: its training (seed, generations, recorder -> history), generations and epochs of one.
DATASETS = {
    "mnist": (train_mnist, MNIST_GENERATIONS, MNIST_EPOCHS),
    "tinystories": (train_tinystories, LANGUAGE_GENERATIONS, LANGUAGE_EPOCHS),
    "tinystories_larger": (functools.partial(train_tinystories, width=LARGER_WIDTH, blocks=LARGER_BLOCKS),
                           LARGER_GENERATIONS, LANGUAGE_EPOCHS),
    "cifar10": (train_cifar10, CIFAR10_GENERATIONS, CIFAR10_EPOCHS),
}


@dataclass(frozen=True)
class Plan:
    """One training run: *filter* is switched on (None: no filter, and every setting watches), or the
    search gets *one_random_action* instead."""

    dataset: str
    seed: int
    filter: FilterSetting | None = None
    one_random_action: bool = False

    @property
    def filter_label(self) -> str | None:
        if self.one_random_action:
            return "OneRandomAction"
        return self.filter.label if self.filter else None

    @property
    def name(self) -> str:
        parts = [self.dataset, "no_filter"]
        if self.one_random_action:
            parts = [self.dataset, "one_random_action"]
        elif self.filter:
            parts = [self.dataset, self.filter.filter, *(f"{name}{value:g}" for name, value in self.filter.settings)]
        return "_".join([*parts, f"seed{self.seed}"])

    def create_recorder(self, searches_file: Path) -> SearchRecorder:
        if self.one_random_action:
            return SearchRecorder(searches_file, OneRandomAction(self.seed))
        if self.filter:
            return SearchRecorder(searches_file, self.filter.create())
        return SearchRecorder(searches_file, watching={setting.label: setting.create()
                                                       for setting in watched_settings(self.dataset)})


def mean_of_last_epochs(values: list[float]) -> float:
    return statistics.fmean(values[-LAST_EPOCHS:])


def train_run(plan: Plan, folder: Path) -> dict:
    train, generations, epochs = DATASETS[plan.dataset]
    folder.mkdir(parents=True, exist_ok=True)
    searches_file = folder / "searches.jsonl"
    searches_file.unlink(missing_ok=True)  # of a run that was stopped before its end
    recorder = plan.create_recorder(searches_file)
    gnn.seed_all(plan.seed)
    started = time.time()
    history = train(plan.seed, generations, recorder)
    seconds = time.time() - started
    torch.save(history, folder / "history.pt")
    searches = ([json.loads(line) for line in searches_file.read_text(encoding="utf-8").splitlines()]
                if searches_file.is_file() else [])
    by_generation = []
    for generation in range(len(history["val_loss"]) // epochs):
        last_epoch = (generation + 1) * epochs - 1
        # A generation ends when its search starts; the last one ends with the run.
        ended = searches[generation]["started"] - started if generation < len(searches) else seconds
        by_generation.append({"seconds": ended, "parameters": history["param_count"][last_epoch],
                              "validation_loss": mean_of_last_epochs(history["val_loss"][:last_epoch + 1]),
                              "validation_accuracy": mean_of_last_epochs(history["val_acc"][:last_epoch + 1])})
    return {
        "name": plan.name,
        "dataset": plan.dataset,
        "filter": plan.filter_label,
        "seed": plan.seed,
        "generations": generations,
        "parameters": history["param_count"][-1],
        "validation_loss": by_generation[-1]["validation_loss"],
        "validation_accuracy": by_generation[-1]["validation_accuracy"],
        "test_loss": history["test_loss"][-1],
        "test_accuracy": history["test_acc"][-1],
        "actions_generated": sum(search["generated"] for search in searches),
        "actions_searched": sum(search["searched"] for search in searches),
        "search_seconds": sum(search["seconds"] for search in searches),
        "chosen_actions": [f"{name} {start} -> {end}" for name, start, end in
                           zip(history["action_name"], history["action_from"], history["action_to"])],
        "by_generation": by_generation,
        "searches": searches,
    }


# Choosing between settings and runs --------------------------------------------------------------

def watched_table(runs: list[dict], dataset: str) -> dict[str, dict]:
    """Every watched setting over all searches of the runs without a filter on *dataset*: the share of
    the actions it would have searched, its mean lost share, the mean lost share of a cut of the same
    size that ignores scores, in how many of the searches it cut it kept the best action, and how
    often an action type was missing from its list."""
    totals: dict[str, dict] = {}
    for run in runs:
        if run["dataset"] != dataset or run["filter"] is not None:
            continue
        for search in run["searches"]:
            for label, grade in search["watching"].items():
                row = totals.setdefault(label, {"searches": 0, "searches_cut": 0, "generated": 0, "kept": 0,
                                                "lost": 0.0, "blind_lost": 0.0, "kept_best": 0, "types_lost": 0})
                cut = grade["kept"] < search["generated"]
                row["searches"] += 1
                row["searches_cut"] += cut
                row["generated"] += search["generated"]
                row["kept"] += grade["kept"]
                row["lost"] += grade["lost_share"]
                row["blind_lost"] += grade["blind_lost_share"]
                row["kept_best"] += cut and grade["kept_best"]
                row["types_lost"] += grade["types_lost"]
    return {label: {"searches": row["searches"], "searches_cut": row["searches_cut"],
                    "searched_share": row["kept"] / row["generated"],
                    "lost_share": row["lost"] / row["searches"],
                    "blind_lost_share": row["blind_lost"] / row["searches"],
                    "kept_best_in_cut_searches": row["kept_best"], "types_lost": row["types_lost"]}
            for label, row in totals.items()}


def mean_lost_share(runs: list[dict], share: float) -> float:
    """Of the budget filter with this ``best_scored_share``: the mean over the searches of *runs* (all
    of one dataset) and over the budgets tested on that dataset."""
    dataset = runs[0]["dataset"]
    table = watched_table(runs, dataset)
    return statistics.fmean(table[budget_filter(budget, share).label]["lost_share"] for budget in BUDGETS[dataset])


def chosen_share(language_runs: list[dict], mnist_runs: list[dict]) -> float:
    """Another share replaces the library's only when it loses less in every TinyStories run,
    CLEAR_LOST_SHARE less on their average, and not CLEAR_LOST_SHARE more on MNIST. Of several such
    shares, the one that loses least on TinyStories."""

    def clearly_better(share: float) -> bool:
        wins_every_run = all(mean_lost_share([run], share) < mean_lost_share([run], LIBRARY_SHARE)
                             for run in language_runs)
        gain = mean_lost_share(language_runs, LIBRARY_SHARE) - mean_lost_share(language_runs, share)
        loss_on_mnist = mean_lost_share(mnist_runs, share) - mean_lost_share(mnist_runs, LIBRARY_SHARE)
        return wins_every_run and gain >= CLEAR_LOST_SHARE and loss_on_mnist < CLEAR_LOST_SHARE

    better = [share for share in SHARES if share != LIBRARY_SHARE and clearly_better(share)]
    return min(better, key=lambda share: mean_lost_share(language_runs, share), default=LIBRARY_SHARE)


def chosen_place_ban(table: dict[str, dict]) -> FilterSetting:
    """Of all settings of the two place ban filters that searched at most MOST_SEARCHED_SHARE of the
    actions, the one with the lowest lost share; when none did, the one that searched the fewest."""
    settings = [setting for setting in watched_settings("tinystories") if setting.filter in PLACE_BAN_FILTERS]
    cutting_enough = [setting for setting in settings if table[setting.label]["searched_share"] <= MOST_SEARCHED_SHARE]
    if cutting_enough:
        return min(cutting_enough, key=lambda setting: (table[setting.label]["lost_share"],
                                                        table[setting.label]["searched_share"]))
    return min(settings, key=lambda setting: table[setting.label]["searched_share"])


def worse_than(run: dict, reference: dict) -> float:
    """How much worse *run* ended than *reference*: validation loss on TinyStories, points of
    validation accuracy on the image datasets. Negative when it ended better. A run that diverged is
    infinitely worse."""
    if run["dataset"].startswith("tinystories"):
        difference = run["validation_loss"] - reference["validation_loss"]
    else:
        difference = 100 * (reference["validation_accuracy"] - run["validation_accuracy"])
    return difference if math.isfinite(difference) else math.inf


def compare(runs: list[dict], references: list[dict]) -> dict:
    """Runs with a filter (or with one random action) against the runs without one of the same seeds."""
    reference_of = {reference["seed"]: reference for reference in references}
    worse = [worse_than(run, reference_of[run["seed"]]) for run in runs]
    return {"seeds": [run["seed"] for run in runs], "worse_by": worse, "mean_worse_by": statistics.fmean(worse),
            "actions_searched": sum(run["actions_searched"] for run in runs),
            "actions_searched_without_filter": sum(reference_of[run["seed"]]["actions_searched"] for run in runs),
            "search_seconds": sum(run["search_seconds"] for run in runs),
            "search_seconds_without_filter": sum(reference_of[run["seed"]]["search_seconds"] for run in runs),
            "seconds": sum(run["seconds"] for run in runs),
            "seconds_without_filter": sum(reference_of[run["seed"]]["seconds"] for run in runs)}


def is_safe(comparison: dict, search_worth: float) -> bool:
    """The filter lost at most SAFE_SHARE of what the search is worth (*search_worth*: how much worse
    the runs with one random action ended)."""
    return comparison["mean_worse_by"] <= SAFE_SHARE * search_worth


def fewest_actions_among_safe(comparisons: dict[FilterSetting, dict], search_worth: float) -> FilterSetting | None:
    """Of the safe settings, the one that searched the fewest actions. None when no setting is safe."""
    safe = [setting for setting, comparison in comparisons.items() if is_safe(comparison, search_worth)]
    return min(safe, key=lambda setting: comparisons[setting]["actions_searched"], default=None)


def worse_by_text(comparison: dict, unit: str) -> str:
    by_seed = ", ".join(f"{worse:+.4g}" for worse in comparison["worse_by"])
    seeds = ", ".join(str(seed) for seed in comparison["seeds"])
    return (f"{by_seed} {unit} on seeds {seeds} (mean {comparison['mean_worse_by']:+.4g}), searched "
            f"{comparison['actions_searched']} of {comparison['actions_searched_without_filter']} actions")


def validation_loss_at(run: dict, seconds: float) -> float:
    """Of the last generation of *run* that had ended after *seconds* of the run (the first when none had)."""
    ended = [generation for generation in run["by_generation"] if generation["seconds"] <= seconds]
    return (ended[-1] if ended else run["by_generation"][0])["validation_loss"]


# Results ----------------------------------------------------------------------------------------

def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def log(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


class Experiment:
    """Runs one training at a time, keeps every finished run in its own folder, and publishes the
    progress, the stages with their decisions and every table after every step."""

    def __init__(self, output: Path) -> None:
        self.output = output
        self.started = time.time()
        self.runs: dict[str, dict] = {}  # every run a stage asked for, by name
        self.stages = {stage: {"runs": [], "skipped": [], "decision": None} for stage in STAGES}
        self.planned = dict(STAGES)
        self.lists: list[dict] | None = None
        self.comparisons: dict[str, dict] = {}
        self.answer: str | None = None

    def run(self, stage: str, plan: Plan) -> dict:
        """The result of *plan*: read when the run has finished before, trained now otherwise."""
        folder = self.output / plan.name
        self.stages[stage]["runs"].append(plan.name)
        if (folder / "run.json").is_file():
            log(f"REUSE stage {stage}: {plan.name} already finished")
            result = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        else:
            self.publish("running", running=plan.name)
            log(f"START stage {stage}: {plan.name}")
            started = time.time()
            result = {"stage": stage, **train_run(plan, folder), "seconds": round(time.time() - started)}
            write_json(folder / "run.json", result)
            log(f"DONE stage {stage}: {plan.name}: validation loss {result['validation_loss']:.4f}, accuracy "
                f"{result['validation_accuracy']:.4f}, {result['parameters']} parameters, searched "
                f"{result['actions_searched']} of {result['actions_generated']} actions, "
                f"{result['seconds'] / 60:.0f} minutes ({result['search_seconds'] / 60:.0f} of them searching)")
        self.runs[plan.name] = result
        self.publish("running")
        return result

    def check(self, stage: str, dataset: str, seeds: list[int], setting: FilterSetting) -> str:
        """Seed by seed, while the time left covers them: the run without a filter (every setting
        watching), the run with *setting* and the run with one random action. Returns the comparison
        of the last two with the first, in words."""
        plain, filtered, random_choice = [], [], []
        for seed in seeds:
            if self.hours_left() < self.seed_hours(dataset):
                self.skip(stage, f"seed {seed}", f"{self.hours_left():.1f} hours left, a seed needs about "
                                                 f"{self.seed_hours(dataset):.1f}")
                continue
            plain.append(self.run(stage, Plan(dataset, seed)))
            filtered.append(self.run(stage, Plan(dataset, seed, setting)))
            random_choice.append(self.run(stage, Plan(dataset, seed, one_random_action=True)))
        if not plain:
            return "not run: no time was left"
        unit = "validation loss" if dataset.startswith("tinystories") else "points of validation accuracy lost"
        text = (f"{setting.label}: {worse_by_text(self.compare(filtered, plain), unit)}. One random action "
                f"instead of a search: {worse_by_text(self.compare(random_choice, plain), unit)}")
        watched = watched_table(plain, dataset).get(setting.label)
        if watched:
            text += (f". Watching the searches without a filter, the filter lost {watched['lost_share']:.3f} of "
                     f"the gain (a cut of the same size that ignores scores: {watched['blind_lost_share']:.3f})")
        return text

    def compare(self, runs: list[dict], references: list[dict]) -> dict:
        """Keeps and returns the comparison of *runs* with the runs without a filter of the same seeds."""
        comparison = compare(runs, references)
        self.comparisons[f"{runs[0]['dataset']} {runs[0]['filter']}"] = comparison
        self.publish("running")
        return comparison

    def list_actions(self, stage: str) -> None:
        file = self.output / "lists.json"
        if not file.is_file():
            log(f"START stage {stage}: lists")
            write_json(file, list_sizes())
        self.lists = json.loads(file.read_text(encoding="utf-8"))
        for row in self.lists:
            log(f"DONE stage {stage}: width {row['width']}, {row['blocks']} blocks: {row['actions']} actions; "
                + "; ".join(f"{label} {counts['first_search']} then {counts['fifth_search']}"
                            for label, counts in row["filters"].items()))
        self.publish("running")

    def skip(self, stage: str, what: str, reason: str) -> None:
        self.stages[stage]["skipped"].append({"run": what, "reason": reason})
        log(f"SKIP stage {stage}: {what}: {reason}")
        self.publish("running")

    def decide(self, stage: str, decision: str) -> None:
        """Ends *stage* with its decision."""
        self.stages[stage]["decision"] = decision
        self.planned[stage] = len(self.stages[stage]["runs"])
        log(f"DECISION stage {stage}: {decision}")
        self.publish("running")

    def conclude(self, answer: str) -> None:
        self.answer = answer
        log(f"ANSWER {answer}")
        self.publish("running")

    def hours_left(self) -> float:
        """Of the budget, counting the training time of the runs used so far."""
        return BUDGET_HOURS - sum(run["seconds"] for run in self.runs.values()) / 3600

    def seed_hours(self, dataset: str) -> float:
        """Hours the three runs of one seed in ``check`` need. A run takes about as long as the longest
        finished run of its dataset without, or with, a filter; before one has finished, its first estimate."""
        longest = [max((run["seconds"] / 3600 for run in self.runs.values()
                        if run["dataset"] == dataset and (run["filter"] is not None) == with_filter),
                       default=FIRST_ESTIMATE_HOURS[dataset][with_filter])
                   for with_filter in (False, True)]
        return longest[0] + 2 * longest[1]

    def publish(self, status: str, running: str | None = None) -> None:
        done = len(self.runs) + (self.lists is not None)
        progress = {"status": status, "done": done, "total": max(sum(self.planned.values()), done),
                    "running": running,
                    "started_at": datetime.fromtimestamp(self.started).isoformat(timespec="seconds"),
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                    "elapsed_seconds": round(time.time() - self.started),
                    "budget_hours_left": round(self.hours_left(), 2)}
        write_json(self.output / "progress.json", progress)
        runs = list(self.runs.values())
        watching = {dataset: watched_table(runs, dataset) for dataset in DATASETS}
        write_json(self.output / "summary.json", {
            **progress, "answer": self.answer, "stages": self.stages, "lists": self.lists,
            "watching": {dataset: table for dataset, table in watching.items() if table},
            "comparisons": self.comparisons,
            # The searches of every run stay in its own run.json.
            "runs": {name: {key: value for key, value in run.items() if key != "searches"}
                     for name, run in self.runs.items()},
        })


def run_stages(experiment: Experiment) -> None:
    # 1. Lists.
    stage = "1 lists"
    experiment.list_actions(stage)

    # 2. Watching: runs without a filter, where every setting of every filter is graded on the same
    # searches, and runs with one random action instead of a search.
    stage = "2 watching"
    mnist = [experiment.run(stage, Plan("mnist", seed)) for seed in MNIST_SEEDS]
    unfiltered = [experiment.run(stage, Plan("tinystories", seed)) for seed in LANGUAGE_SEEDS]
    share = chosen_share(unfiltered, mnist)
    place_ban = chosen_place_ban(watched_table(unfiltered, "tinystories"))
    search_worth = experiment.compare(
        [experiment.run(stage, Plan("tinystories", seed, one_random_action=True)) for seed in LANGUAGE_SEEDS],
        unfiltered)["mean_worse_by"]
    can_tell_filters_apart = search_worth >= LEAST_WORTH
    lost_shares = ", ".join(f"{mean_lost_share(unfiltered, tested):.3f} at {tested:g}" for tested in SHARES)
    lost_shares_on_mnist = ", ".join(f"{mean_lost_share(mnist, tested):.3f}" for tested in SHARES)
    decision = (f"best_scored_share {share:g} (mean lost share on TinyStories {lost_shares}; on MNIST "
                f"{lost_shares_on_mnist}). Place ban filter: {place_ban.label}. The search is worth "
                f"{search_worth:.4f} validation loss: a filter is safe when it loses at most "
                f"{SAFE_SHARE * search_worth:.4f}")
    if not can_tell_filters_apart:
        decision += f". That is less than {LEAST_WORTH}: these runs cannot tell a good filter from a bad one"
    experiment.decide(stage, decision)

    # 3. The budget filter switched on, on the TinyStories seeds of stage 2, and the place ban filter
    # when it could win: when the budget filter is not safe, or searched more actions in stage 2.
    stage = "3 filters in real runs"
    budget = budget_filter(LIBRARY_BUDGET, share)
    runs_with = {budget: [experiment.run(stage, Plan("tinystories", seed, budget)) for seed in LANGUAGE_SEEDS]}
    comparisons = {budget: experiment.compare(runs_with[budget], unfiltered)}
    watched = watched_table(unfiltered, "tinystories")
    searched_share = {setting: watched[setting.label]["searched_share"] for setting in (budget, place_ban)}
    winner = budget
    if can_tell_filters_apart:
        if not is_safe(comparisons[budget], search_worth) or searched_share[place_ban] < searched_share[budget]:
            runs_with[place_ban] = [experiment.run(stage, Plan("tinystories", seed, place_ban))
                                    for seed in LANGUAGE_SEEDS]
            comparisons[place_ban] = experiment.compare(runs_with[place_ban], unfiltered)
        winner = fewest_actions_among_safe(comparisons, search_worth)
    decision = "; ".join(f"{setting.label}: {worse_by_text(comparison, 'validation loss')}"
                         for setting, comparison in comparisons.items())
    if place_ban not in comparisons:
        decision += (f"; {place_ban.label} was not run: in stage 2 it searched {searched_share[place_ban]:.0%} of "
                     f"the actions, the budget filter {searched_share[budget]:.0%}")
    if not can_tell_filters_apart:
        decision += ". Nothing decided, the search is worth too little: the budget filter goes on"
    elif winner:
        decision += f". Winner: {winner.label}"
    else:
        decision += ". No filter is safe: no default"
    experiment.decide(stage, decision)
    if winner is None:
        for later in list(STAGES)[3:]:
            experiment.planned[later] = 0
        experiment.conclude("No default: no filter was safe in the TinyStories runs.")
        return

    # 4. The winner searching half as much, then a quarter, while the result stays safe and the time
    # left also covers the CIFAR-10 check.
    stage = "4 how much the winner cuts"
    chosen, tried = winner, []
    for setting in (cutting_more(winner) if can_tell_filters_apart else []):
        hours_needed = comparisons[winner]["seconds"] / 3600 + CIFAR10_SEEDS_KEPT_FOR * experiment.seed_hours("cifar10")
        if experiment.hours_left() < hours_needed:
            experiment.skip(stage, setting.label, f"{experiment.hours_left():.1f} hours left, these runs and "
                            f"{CIFAR10_SEEDS_KEPT_FOR} CIFAR-10 seeds need about {hours_needed:.1f}")
            break
        runs_with[setting] = [experiment.run(stage, Plan("tinystories", seed, setting)) for seed in LANGUAGE_SEEDS]
        comparison = experiment.compare(runs_with[setting], unfiltered)
        tried.append(f"{setting.label}: {worse_by_text(comparison, 'validation loss')}")
        if not is_safe(comparison, search_worth):
            break
        chosen = setting
    experiment.decide(stage, ("; ".join(tried) if tried else "nothing tried") + f". Chosen: {chosen.label}")

    # 5. CIFAR-10 and 6. a larger language model, seed by seed: without a filter (every setting
    # watching), with the chosen filter, and with one random action.
    stage = "5 CIFAR-10 check"
    on_cifar10 = chosen
    if chosen.filter == "ActionBudgetFilter" and dict(chosen.settings)["max_actions"] > CIFAR10_BUDGET:
        on_cifar10 = chosen.with_value("max_actions", CIFAR10_BUDGET)
    result = experiment.check(stage, "cifar10", CIFAR10_SEEDS, on_cifar10)
    comparison = experiment.comparisons.get(f"cifar10 {on_cifar10.label}")
    rejected = bool(comparison) and min(comparison["worse_by"]) > 0 and comparison["mean_worse_by"] > CLEAR_POINTS
    if comparison:
        result += (f". Rejected: worse on every seed and by more than {CLEAR_POINTS:g} points on average" if rejected
                   else ". Not rejected")
    experiment.decide(stage, result)
    if rejected:
        experiment.conclude(f"No default: {on_cifar10.label} was rejected on CIFAR-10.")
    else:
        experiment.conclude(
            (f"Default: {chosen.label}." if can_tell_filters_apart else
             f"Not decided: the search was worth too little to tell filters apart. {chosen.label} was only checked.")
            + ("" if comparison else " The CIFAR-10 check did not run."))

    stage = "6 larger network"
    experiment.decide(stage, experiment.check(stage, "tinystories_larger", LARGER_SEEDS, chosen))

    # 7. Equal time, from the runs above: where the run without a filter was when the run with the
    # chosen filter of the same seed had ended.
    stage = "7 what the saved time buys"
    filtered = runs_with[chosen]
    behind = [validation_loss_at(reference, run["seconds"]) - run["validation_loss"]
              for run, reference in zip(filtered, unfiltered)]
    minutes = [statistics.fmean(run["seconds"] for run in runs) / 60 for runs in (filtered, unfiltered)]
    experiment.decide(stage, (
        f"the runs with {chosen.label} ended after {minutes[0]:.0f} minutes on average, the runs without a filter "
        f"after {minutes[1]:.0f}. At the moment the run with the filter ended, the run without one of the same "
        "seed was " + ", ".join(f"{loss:+.4f}" for loss in behind)
        + f" validation loss behind (mean {statistics.fmean(behind):+.4f}; positive: the filter is ahead)"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    experiment = Experiment(args.output)
    status = "failed"
    try:
        run_stages(experiment)
        status = "complete"
    finally:
        experiment.publish(status)


if __name__ == "__main__":
    main()
