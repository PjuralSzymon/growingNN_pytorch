"""Experiment 020: does growingnn grow a better TinyStories language model with the attention step and the feed-forward step?

growingnn got two new actions for language models. ``AddResAttentionLayer`` adds one head of
attention as a residual step, so a token can read every earlier token. ``AddResFeedForwardLayer``
adds a feed-forward residual step with an activation. Both keep the network's output and both are
off by default (``gnn.Actions(attention=True, feed_forward=True)`` turns them on). No experiment has
shown yet that they help. This one compares the same growing training without and with them, and
nothing else differs:

    old_actions    the actions of Experiment 018 (``gnn.Actions(shrink=False, dropout=False)``)
    new_actions    the same and both new actions

from three start networks, the same three seeds for each (18 runs):

    start                 network                                                        parameters
    one_token_width4      token vector 4 wide, a norm and the output layer. It reads
                          only the current token: the smallest language model there is        8,196
    convolution_width4    the convolution start of Experiment 018: token vector 4 wide,
                          one gated convolution over 3 tokens and one feed-forward step       8,328
    convolution_width32   the same network with a token vector 32 wide: a medium start       72,896

The search starts with 1 action to choose from on ``one_token_width4`` without the new actions (a
linear layer between the token vector and the output) and 3 with them; 86 and 92 on
``convolution_width4``; 93 and 99 on ``convolution_width32`` (counted, ``--build-only``). No old
action lets a token read another one, so from ``one_token_width4`` the runs without the new actions
can hardly grow. That start shows what the new actions make possible; the two convolution starts,
where the old actions have many ways to grow, are the closer comparison.

All three are far too small for the task (the fixed lists of Experiment 021 still gained at 133,068
parameters), so every run has room to grow, and the history shows what each action brought: the
parameters and the validation loss of every epoch, and the action after every generation.

Questions:

1. Does a network grown with the new actions end with a lower validation loss than one grown
   without them, from each start?
2. Does the search choose the new actions by itself, and when?

Rules, fixed before any run:

* A network is judged by its validation loss after the last epoch. 0.02 is the smallest difference
  that counts, as in Experiment 018.
* For one start, the new actions help when the runs with them end lower than the runs without them
  by 0.02 or more on average over the seeds, and lower with every seed.
* The new actions should be on by default only when they help from every start. A start where they
  do not help is reported as it is.
* The summary counts how often the search chose a new action. An action the search never chooses
  cannot help.
* Nothing limits the size of a network or tells the search what to choose. The networks of the two
  kinds of runs may end with different sizes: the summary gives the parameters next to the loss.

Training, the same for every run and as in Experiments 018 and 021: all of TinyStories, the
1,024-token byte-level BPE tokenizer, windows of 256 tokens, 100,000 new windows an epoch, batch 128,
AdamW at 0.01 without weight decay, gradient clipping at 1, one cosine from 0.01 to 0.0001 over the
whole run. A run is 10 generations of 10 epochs. After every generation but the last the search
chooses one action: Monte Carlo for 5 minutes, or longer until every candidate is scored once. A
candidate is scored by its next-token validation loss after 2 epochs on a simulation set of 5,000
windows (78 steps); the parameter count has no weight. The experiment board in ``<run>/board`` shows
the training epoch by epoch.

Every step a new action adds brings layers that the older actions can attach to, so the searches of
the runs with the new actions have more candidates and may take longer.

Results. Every job (one start of this script) writes into its own folder ``<output>/<job>``:
``<run>/run.json`` and ``<run>/history.json`` when a run ends, ``progress.json`` after every run and
``code_version.json``. After every run the job also rewrites ``<output>/summary.json`` from the
finished runs of all jobs: every run, the comparison for each start and what the rules above say so
far. A run whose ``run.json`` exists is not trained again, so a stopped job continues where it was.

Run from the repository root. One job trains its runs one after the other on one GPU; jobs with
different ``--job`` names can run at the same time. The tokenized TinyStories of Experiment 018 in
``experiments/data/tinystories`` is used; when it is missing, the first start downloads and
tokenizes it (needs ``datasets`` and ``tokenizers``), so start one job first and the others when the
data is there.

    python -u -m experiments.exp020_tinystories_attention_and_feed_forward_actions --job seed1 --seeds 1
    python -u -m experiments.exp020_tinystories_attention_and_feed_forward_actions --job one_token_seed1 --starts one_token_width4 --seeds 1

``--quick-check`` trains every chosen run for a few minutes (3 generations of 1 short epoch, short
searches) into ``<output>/quick_check``, to see that everything works before the long jobs.
``--build-only`` prints the size of each start network and how many actions the search may choose
from at the start, and trains nothing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

import growingnn as gnn
import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "experiments/data/tinystories"  # the same files as Experiments 018 and 021
OUTPUT = ROOT / "experiments/output/llm/runs/exp044_tinystories_attention_and_feed_forward_actions"
SEEDS = (1, 2, 3)

VOCABULARY_SIZE = 1024
SEQUENCE_LENGTH = 256
END_OF_TEXT = "<|endoftext|>"
TOKENS_PER_PAPER_TOKEN = 1.322  # measured on the validation stories against the paper's tokenizer
SPLITS = ("train", "validation", "test")

BATCH_SIZE = 128
LEARNING_RATE = 0.01
LEARNING_RATE_FALL = 100  # the cosine ends at its start divided by this
MAX_GRADIENT_NORM = 1.0
SCORING_EPOCHS = 2  # on the simulation set: 78 steps for each candidate
SMALLEST_DIFFERENCE_THAT_COUNTS = 0.02  # of the validation loss, as in Experiment 018

OLD_ACTIONS = "old_actions"  # the runs with the new actions are compared with these
NEW_ACTIONS = "new_actions"
ACTIONS = {
    OLD_ACTIONS: gnn.Actions(shrink=False, dropout=False),  # the actions of Experiments 018 and 021
    NEW_ACTIONS: gnn.Actions(shrink=False, dropout=False, attention=True, feed_forward=True),
}
NEW_ACTION_KINDS = ("AddResAttentionLayer", "AddResFeedForwardLayer")


@dataclass(frozen=True)
class Settings:
    """How long a run trains and how long its searches are."""

    generations: int
    generation_epochs: int
    epoch_windows: int  # a new, non-overlapping slice of the training windows every epoch
    search_seconds: float
    simulation_set_windows: int


FULL_LENGTH = Settings(generations=10, generation_epochs=10, epoch_windows=100_000, search_seconds=300.0,
                       simulation_set_windows=5_000)
QUICK_CHECK = Settings(generations=3, generation_epochs=1, epoch_windows=12_800, search_seconds=30.0,
                       simulation_set_windows=640)


# Data -------------------------------------------------------------------------------------------

def token_file(name: str) -> Path:
    return DATA_DIR / f"{name}_tokens.pt"


def download_and_tokenize_tinystories() -> None:
    """Downloads TinyStories, trains the tokenizer and saves the tokens of each split. Skips every
    file that already exists."""
    try:
        from datasets import load_dataset
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as error:
        raise SystemExit(f"{error}. Install the data packages: pip install datasets tokenizers") from error

    log("DATA downloading TinyStories (Hugging Face roneneldan/TinyStories)")
    splits = load_dataset("roneneldan/TinyStories")
    train_stories = splits["train"]["text"]
    validation_stories = splits["validation"]["text"]
    half = len(validation_stories) // 2
    stories = {"train": train_stories, "validation": validation_stories[:half], "test": validation_stories[half:]}

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer_path = DATA_DIR / "tokenizer.json"
    if tokenizer_path.is_file():
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    else:
        log("DATA training the tokenizer")
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.train_from_iterator(train_stories, trainers.BpeTrainer(
            vocab_size=VOCABULARY_SIZE, special_tokens=[END_OF_TEXT],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        tokenizer.save(str(tokenizer_path))

    end_of_text = tokenizer.token_to_id(END_OF_TEXT)
    for name in SPLITS:
        if token_file(name).is_file():
            continue
        log(f"DATA tokenizing {name} ({len(stories[name]):,} stories)")
        pieces, lengths = [], []
        for start in range(0, len(stories[name]), 10_000):
            for encoding in tokenizer.encode_batch(stories[name][start:start + 10_000]):
                ids = encoding.ids + [end_of_text]
                pieces.append(torch.tensor(ids, dtype=torch.int16))  # VOCABULARY_SIZE fits in int16
                lengths.append(len(ids))
        lengths = torch.tensor(lengths, dtype=torch.long)
        torch.save({"stream": torch.cat(pieces), "story_starts": torch.cumsum(lengths, 0) - lengths}, token_file(name))


def tinystories_tokens() -> dict[str, dict[str, torch.Tensor]]:
    """The tokens of each split: read from DATA_DIR, downloaded and tokenized first when missing."""
    if not all(token_file(name).is_file() for name in SPLITS):
        download_and_tokenize_tinystories()
    else:
        log(f"DATA found the tokenized TinyStories in {DATA_DIR}")
    return {name: torch.load(token_file(name)) for name in SPLITS}


class TokenWindows(Dataset):
    """Non-overlapping SEQUENCE_LENGTH windows of a token stream; ``groups`` is each window's story."""

    def __init__(self, tokens: dict[str, torch.Tensor]) -> None:
        self.stream = tokens["stream"]
        count = (len(self.stream) - 1) // SEQUENCE_LENGTH
        self.starts = torch.arange(count) * SEQUENCE_LENGTH
        self.groups = torch.searchsorted(tokens["story_starts"], self.starts, right=True) - 1

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index):
        start = int(self.starts[index])
        chunk = self.stream[start:start + SEQUENCE_LENGTH + 1].long()
        return chunk[:-1], chunk[1:]


class NonOverlappingEpochSlices(Sampler[int]):
    """Each epoch is the next *epoch_windows* windows of a shuffled order of all windows; a new order
    starts when every window has been used once. An epoch counts as used only when it is iterated to
    the end, so the generations of one run, each its own training, go on through the same order."""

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
        shuffle, offset = divmod(self.epoch * self.epoch_windows, self.window_count)
        indices = self._order(shuffle)[offset:offset + self.epoch_windows]
        if len(indices) < self.epoch_windows:
            indices = torch.cat((indices, self._order(shuffle + 1)[:self.epoch_windows - len(indices)]))
        yield from indices.tolist()
        self.epoch += 1


def tinystories_loaders(tokens: dict[str, dict[str, torch.Tensor]], seed: int,
                        epoch_windows: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    train, val, test = (TokenWindows(tokens[name]) for name in SPLITS)
    pin_memory = torch.cuda.is_available()
    return (DataLoader(train, batch_size=BATCH_SIZE, pin_memory=pin_memory,
                       sampler=NonOverlappingEpochSlices(len(train), epoch_windows, seed)),
            DataLoader(val, batch_size=BATCH_SIZE, pin_memory=pin_memory),
            DataLoader(test, batch_size=BATCH_SIZE, pin_memory=pin_memory))


# The start networks -----------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class GrowableShortConv(nn.Module):
    """LFM2's gated short convolution, out_proj(c * causal_depthwise_conv(b * h)), written as in
    Experiment 018 so growingnn can grow it."""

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


class OneTokenStart(nn.Module):
    """The smallest start: token embedding, a norm and an output layer with its own weights. It sees
    only the token it reads, so alone it can learn no more than which token follows which."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCABULARY_SIZE, width)
        self.final_norm = RMSNorm(width)
        self.lm_head = nn.Linear(width, VOCABULARY_SIZE, bias=False)
        initialize_as_new_network(self)

    def forward(self, input_ids):
        return self.lm_head(self.final_norm(self.embed(input_ids)))


class ConvolutionStart(nn.Module):
    """The convolution start of Experiment 018: token embedding, a gated short convolution and a
    SwiGLU feed-forward step, each as a residual step ``x + step(norm(x))``, a final norm and an
    output layer with its own weights. It sees 3 tokens."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCABULARY_SIZE, width)
        self.norms = nn.ModuleList((RMSNorm(width), RMSNorm(width)))
        self.steps = nn.ModuleList((GrowableShortConv(width), SwiGLU(width)))
        self.final_norm = RMSNorm(width)
        self.lm_head = nn.Linear(width, VOCABULARY_SIZE, bias=False)
        initialize_as_new_network(self)

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for norm, step in zip(self.norms, self.steps):
            x = x + step(norm(x))
        return self.lm_head(self.final_norm(x))


def initialize_as_new_network(network: nn.Module) -> None:
    """Every linear layer and embedding normal with std 0.02, the layers that write the token vector
    (``out_proj``) divided by the square root of their count, as in LFM2 / GPT-2; convolutions with
    torch's default; norms one."""
    token_vector_writers = [name for name, module in network.named_modules()
                            if isinstance(module, nn.Linear) and "out_proj" in name]
    for name, module in network.named_modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            std = 0.02 / math.sqrt(len(token_vector_writers)) if name in token_vector_writers else 0.02
            nn.init.normal_(module.weight, std=std)
        elif isinstance(module, nn.Conv1d):
            module.reset_parameters()
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


@dataclass(frozen=True)
class Start:
    """A start network: its class and the width of its token vector."""

    network: type[nn.Module]
    width: int

    def build(self) -> nn.Module:
        return self.network(self.width)


STARTS = {
    "one_token_width4": Start(OneTokenStart, 4),
    "convolution_width4": Start(ConvolutionStart, 4),  # the start of Experiments 018 and 021
    "convolution_width32": Start(ConvolutionStart, 32),
}


def candidate_count(start: Start, actions: gnn.Actions) -> int:
    """How many actions the search may choose from for the start network."""
    captured = gnn.capture_model(start.build(), (1, SEQUENCE_LENGTH), torch.long)
    return len(gnn.list_candidate_actions(captured, actions))


# One growing training ------------------------------------------------------------------------------

def generation_rows(history: dict, generation_epochs: int) -> list[dict]:
    """The network at the end of each generation of a growing training: its size, its losses and the
    action the search chose after it."""
    actions = {generation: f"{name} {source} -> {target}".strip() for generation, name, source, target
               in zip(history["action_generation"], history["action_name"], history["action_from"],
                      history["action_to"])}
    rows = []
    for generation in history["generation"]:
        last_epoch = (generation + 1) * generation_epochs - 1
        rows.append({"generation": generation, "epochs": last_epoch + 1,
                     "learning_rate": history["lr"][last_epoch],
                     "parameters": history["param_count"][last_epoch],
                     "validation_loss": history["val_loss"][last_epoch],
                     "test_loss": history["test_loss"][generation],
                     "action": actions.get(generation)})
    return rows


def is_new_action(action: str | None) -> bool:
    return action is not None and action.split()[0] in NEW_ACTION_KINDS


def train_growing_run(run: Run, tokens: dict, folder: Path, settings: Settings) -> dict:
    """One growing training from the run's start network: after every generation but the last the
    search chooses an action among the ones the run's kind allows."""
    gnn.seed_all(run.seed)
    model = STARTS[run.start].build()
    train, val, test = tinystories_loaders(tokens, run.seed, settings.epoch_windows)
    model, history = gnn.train_generations(
        model, train, val, test=test,
        generations=settings.generations,
        epochs=settings.generation_epochs,
        task=gnn.NextTokenTask(VOCABULARY_SIZE),
        criterion=nn.CrossEntropyLoss(),
        optimizer=torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0),
        max_grad_norm=MAX_GRADIENT_NORM,
        learning_rate=gnn.Cosine(start=LEARNING_RATE, end=LEARNING_RATE / LEARNING_RATE_FALL),
        search=gnn.MonteCarlo(seconds=settings.search_seconds, scoring_epochs=SCORING_EPOCHS, ucb_c=1.0,
                              rollout_depth=0,  # score each candidate itself, no random follow-up actions
                              score=gnn.Score(accuracy=0.0, loss=1.0, parameters=0.0)),
        simulation_set=gnn.SimulationSet("stratified_random", size=settings.simulation_set_windows, seed=run.seed),
        actions=ACTIONS[run.actions],
        board=gnn.Board(folder / "board", name=f"Experiment 020 ({run.name})", dataset="tinystories",
                        experiment_id=f"exp044_{run.name}"),
    )
    generations = generation_rows(history, settings.generation_epochs)
    write_json(folder / "history.json", {
        "name": run.name, "generations": generations, "train_loss": history["train_loss"],
        "validation_loss": history["val_loss"], "validation_token_accuracy": history["val_acc"],
        "learning_rate": history["lr"], "parameters": history["param_count"]})
    return {"generations": generations, "parameters": parameter_count(model),
            "final_validation_loss": history["val_loss"][-1], "final_test_loss": history["test_loss"][-1],
            "new_actions_chosen": sum(is_new_action(row["action"]) for row in generations)}


# Runs and their results ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Run:
    """One growing training: the start network, the actions the search may choose and the seed."""

    start: str
    actions: str
    seed: int

    @property
    def name(self) -> str:
        return f"{self.start}_{self.actions}_seed{self.seed}"

    def train(self, tokens: dict, folder: Path, settings: Settings) -> dict:
        """Trains the run and returns its result, as it is written into ``run.json``."""
        started = time.time()
        starting_parameters = parameter_count(STARTS[self.start].build())
        result = train_growing_run(self, tokens, folder, settings)
        return {
            "name": self.name, "start": self.start, "actions": self.actions, "seed": self.seed,
            "starting_parameters": starting_parameters,
            **result,
            "final_test_perplexity": math.exp(result["final_test_loss"]),
            "final_test_loss_per_paper_token": result["final_test_loss"] * TOKENS_PER_PAPER_TOKEN,
            "seconds": round(time.time() - started),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }


def planned_runs(starts: list[str], actions: list[str], seeds: list[int]) -> list[Run]:
    """Seed by seed and start by start, so the two kinds of runs that are compared come one after
    the other."""
    return [Run(start, kind, seed) for seed in seeds for start in starts for kind in actions]


def differences_by_seed(runs: list[dict], reference: list[dict]) -> dict[int, float]:
    """For every seed that both have: the final validation loss of the run minus the reference's."""
    reference_loss = {run["seed"]: run["final_validation_loss"] for run in reference}
    return {run["seed"]: run["final_validation_loss"] - reference_loss[run["seed"]]
            for run in runs if run["seed"] in reference_loss}


def compared_with_the_reference(runs: list[dict], reference: list[dict], seeds: tuple[int, ...]) -> dict:
    """The mean of *runs* and how they compare with *reference* by the rule fixed before the run:
    lower by SMALLEST_DIFFERENCE_THAT_COUNTS or more on average, and lower with every seed. The
    verdict ``is_better`` stays None until every one of *seeds* has both runs."""
    differences = differences_by_seed(runs, reference)
    complete = all(seed in differences for seed in seeds)
    mean_difference = statistics.mean(differences.values()) if differences else None
    return {
        "seeds": sorted(run["seed"] for run in runs),
        "mean_final_validation_loss": statistics.mean(run["final_validation_loss"] for run in runs),
        "mean_parameters": statistics.mean(run["parameters"] for run in runs),
        "new_actions_chosen_by_seed": {run["seed"]: run["new_actions_chosen"] for run in runs},
        "validation_loss_minus_reference_by_seed": differences,
        "mean_validation_loss_minus_reference": mean_difference,
        "is_better": (mean_difference <= -SMALLEST_DIFFERENCE_THAT_COUNTS
                      and all(difference < 0 for difference in differences.values())) if complete else None,
    }


def comparison_by_start(runs: dict[str, dict]) -> dict:
    """For each start that has a finished run: the runs of each kind, those with the new actions
    compared with those without (which are compared with nothing)."""
    comparison: dict[str, dict] = {}
    for start in STARTS:
        by_kind = {kind: [run for run in runs.values() if run["start"] == start and run["actions"] == kind]
                   for kind in ACTIONS}
        for kind in ACTIONS:
            if by_kind[kind]:
                reference = by_kind[OLD_ACTIONS] if kind != OLD_ACTIONS else []
                comparison.setdefault(start, {})[kind] = compared_with_the_reference(by_kind[kind], reference, SEEDS)
    return comparison


def new_actions_help_from_every_start(comparison: dict) -> bool | None:
    """False as soon as one start is finished and the new actions did not help there; True when
    they helped from every start; None while that is still open."""
    verdicts = [comparison.get(start, {}).get(NEW_ACTIONS, {}).get("is_better") for start in STARTS]
    if False in verdicts:
        return False
    return None if None in verdicts else True


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    """Atomic, also when several jobs write the same file: each writes its own temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def log(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


def git_output(*arguments: str) -> str | None:
    """What ``git <arguments>`` prints in the repository; None where git is not available."""
    try:
        return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, check=True, encoding="utf-8",
                              errors="replace").stdout  # the diff is UTF-8 whatever the system's encoding is
    except (OSError, subprocess.CalledProcessError):
        return None


def code_version() -> dict:
    """The commit the job runs from and its uncommitted changes, to trace a result to its code."""
    commit = git_output("rev-parse", "HEAD")
    return {"commit": commit.strip() if commit else None, "uncommitted_changes": git_output("diff", "HEAD")}


def write_summary(output: Path) -> dict:
    """``<output>/summary.json`` from what all jobs have written so far: every finished run, each
    job's progress, the comparison for each start and what the rules say."""
    runs = {path.parent.name: read_json(path) for path in sorted(output.glob("*/*/run.json"))}
    jobs = {path.parent.name: read_json(path) for path in sorted(output.glob("*/progress.json"))}
    states = {job["status"] for job in jobs.values()}
    status = next((state for state in ("failed", "running") if state in states), "complete")
    comparison = comparison_by_start(runs)
    summary = {
        "status": status, "done": len(runs), "total": sum(job["total"] for job in jobs.values()),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "smallest_difference_that_counts": SMALLEST_DIFFERENCE_THAT_COUNTS,
        "new_actions_help_from_every_start": new_actions_help_from_every_start(comparison),
        "starts": comparison,
        "jobs": jobs, "runs": runs,
    }
    write_json(output / "summary.json", summary)
    return summary


class Job:
    """Trains its runs one at a time and publishes its progress and the summary after each one."""

    def __init__(self, output: Path, name: str, runs: list[Run], settings: Settings) -> None:
        self.output, self.name, self.runs, self.settings = output, name, runs, settings
        self.folder = output / name
        self.started = time.time()
        self.done: list[str] = []

    def run(self) -> None:
        write_json(self.folder / "code_version.json", code_version())
        tokens = None
        for run in self.runs:
            folder = self.folder / run.name
            if (folder / "run.json").is_file():
                log(f"REUSE {run.name}: already trained")
                self.done.append(run.name)
                continue
            tokens = tokens or tinystories_tokens()
            self.publish("running", running=run.name)
            log(f"START {run.name}: {self.settings.generations} generations of "
                f"{self.settings.generation_epochs} epochs")
            result = run.train(tokens, folder, self.settings)
            write_json(folder / "run.json", result)
            self.done.append(run.name)
            log(f"DONE {run.name}: validation loss {result['final_validation_loss']:.4f}, test loss "
                f"{result['final_test_loss']:.4f}, {result['parameters']:,} parameters, "
                f"{result['new_actions_chosen']} new actions chosen, {result['seconds'] / 60:.0f} minutes")
            self.publish("running")

    def publish(self, status: str, running: str | None = None) -> None:
        write_json(self.folder / "progress.json", {
            "status": status, "done": len(self.done), "total": len(self.runs), "running": running,
            "planned_runs": [run.name for run in self.runs],
            "generations": self.settings.generations, "generation_epochs": self.settings.generation_epochs,
            "started_at": datetime.fromtimestamp(self.started).isoformat(timespec="seconds"),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_seconds": round(time.time() - self.started)})
        write_summary(self.output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--starts", nargs="+", choices=list(STARTS), default=list(STARTS),
                        help="the start networks (default: all three)")
    parser.add_argument("--actions", nargs="+", choices=list(ACTIONS), default=list(ACTIONS),
                        help="without the new actions, with them, or both (default: both)")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--job", default="all", help="the name of this job's folder in the output folder")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--quick-check", action="store_true",
                        help="a few minutes for each run, into <output>/quick_check, to see that everything works")
    parser.add_argument("--build-only", action="store_true",
                        help="print each start network's size and its number of candidate actions, train nothing")
    args = parser.parse_args()
    if args.build_only:
        for name in args.starts:
            start = STARTS[name]
            log(f"{name}: {parameter_count(start.build()):,} parameters; the search may choose from "
                + ", ".join(f"{candidate_count(start, ACTIONS[kind])} actions with {kind}" for kind in args.actions))
        return
    output = args.output / "quick_check" if args.quick_check else args.output
    job = Job(output, args.job, planned_runs(args.starts, args.actions, args.seeds),
              QUICK_CHECK if args.quick_check else FULL_LENGTH)
    status = "failed"
    try:
        job.run()
        status = "complete"
    finally:
        job.publish(status)


if __name__ == "__main__":
    main()
