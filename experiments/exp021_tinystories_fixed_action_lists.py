"""Experiment 021: where does growth get to when it keeps adding parameters, along five fixed lists of actions?

In Experiment 018 the search widened the token vector two or three times and then
chose only small actions: the grown networks stayed below 30,000 parameters, at a validation loss
above 3.3. Bigger networks the search could have reached were much better (2.85 at 61,000 parameters,
exp023_tinystories_target_networks.py on the branch work/LLM-adjust). This experiment does not search. It grows the network along a
fixed list of actions, one action after each of the first generations, to see where each list ends.
Every action is taken from ``gnn.list_candidate_actions``, so each list is a path the search itself
could have taken. The lists are chosen by hand: the experiment shows what these paths give, not
what the search does.

The start is a small network with the block that won stage 2.1 of Experiment 018: one convolution
step, one attention step with learned positions and one feed-forward step, all 4 wide (9,420
parameters).

Only one kind of action adds many parameters here: widening the token vector (the embedding, the
positions and the output layer widen with it, about 2,300 parameters for each unit of width). Every
other action adds at most about 2,000, even at width 64. So every list widens the token vector
first, and the lists differ in what comes after:

    list                         actions                                          parameters at the end
    token_vector_x2              token vector x2 six times, 4 -> 256                            602,124
    token_vector_x1.5            token vector x1.5 six times, 4 -> 42 (the step the search
                                 of Experiment 018 chose)                                        98,796
    then_wider_attention         token vector x2 four times (4 -> 64), then the attention's
                                 inside x2 twice (4 -> 16)                                      153,612
    then_more_attention_steps    token vector x2 four times, then the attention step copied
                                 twice                                                          152,716
    then_more_convolution_steps  token vector x2 four times, then the convolution step copied
                                 twice (the shape of the stage 2.1 winner: convolutions first,
                                 attention last)                                                152,740

Three more kinds of runs help to read them:

* ``four_widenings`` (150,540 parameters): the four widenings and nothing after them. It shows what
  the last two actions of the three ``then_...`` lists add.
* ``four_widenings_convolution_start`` (133,068 parameters): the same four widenings from the
  convolution start of Experiment 018, which has no attention. It shows whether attention helps
  while the network grows.
* ``<list>_from_scratch``: the end network of each of the five lists, initialized as a new network
  and trained for the same epochs without growth. It shows whether growing loses anything.

Training, the same for every run and as in Experiment 018: all of TinyStories, the 1,024-token
byte-level BPE tokenizer, windows of 256 tokens, 100,000 new windows an epoch, batch 128, AdamW at
0.01 without weight decay, gradient clipping at 1. A run is 10 generations of 10 epochs. The actions
come after the first generations (six, or four in the two ``four_widenings`` runs); the generations
after the last action only train.

growingnn's API has no way to give a run a list of actions. So a run trains one generation at a
time (``gnn.train_generations(..., generations=1)``) and applies the next action itself, the way
the trainer applies the search's choice: ``action.execute`` on the trained network. Two things
differ from one growing run of Experiment 018. The learning rate is one value for each generation:
what a cosine from 0.01 to 0.0001 over the whole run gives in the middle of that generation (the
trainer does not go below 0.001, so the last two generations train at 0.001). And there is no
experiment board: each run's ``history.json`` holds every epoch instead.

For every action the run also measures the validation loss right before and right after it, which
shows how much of what the network learned the action keeps.

Results: ``<run>/history.json`` after every generation, ``<run>/run.json`` when a run ends, and
``progress.json`` and ``summary.json`` after every run. A run whose ``run.json`` exists is not
trained again, so a stopped experiment continues where it was. The runs of the first seed come
first: the five lists and the two ``four_widenings`` runs, then the networks from scratch.

Run from the repository root (one training at a time on the GPU). The tokenized TinyStories of
Experiment 018 in ``experiments/data/tinystories`` is used; when it is missing, the first start
downloads and tokenizes it (needs ``datasets`` and ``tokenizers``).

    python -u -m experiments.exp021_tinystories_fixed_action_lists
    python -u -m experiments.exp021_tinystories_fixed_action_lists --lists token_vector_x2 --generation-epochs 1

``--build-only`` prints the size of each list's network after every action and trains nothing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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
DATA_DIR = ROOT / "experiments/data/tinystories"  # the same files as Experiment 018
OUTPUT = ROOT / "experiments/output/llm/runs/exp024_tinystories_fixed_action_lists"
SEEDS = (1, 2)

VOCABULARY_SIZE = 1024
SEQUENCE_LENGTH = 256
END_OF_TEXT = "<|endoftext|>"
TOKENS_PER_PAPER_TOKEN = 1.322  # measured on the validation stories against the paper's tokenizer
SPLITS = ("train", "validation", "test")

GENERATIONS = 10
GENERATION_EPOCHS = 10
EPOCH_WINDOWS = 100_000  # a new, non-overlapping slice of the training windows every epoch
BATCH_SIZE = 128
LEARNING_RATE = 0.01
LEARNING_RATE_FALL = 100  # the cosine the generations' learning rates follow ends at its start divided by this
MAX_GRADIENT_NORM = 1.0
GROWTH_ACTIONS = gnn.Actions(shrink=False, dropout=False)  # the actions of Experiment 018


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
    """Each epoch is the next EPOCH_WINDOWS windows of a shuffled order of all windows; a new order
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


def tinystories_loaders(tokens: dict[str, dict[str, torch.Tensor]],
                        seed: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    train, val, test = (TokenWindows(tokens[name]) for name in SPLITS)

    def loader(dataset, sampler=None):
        return DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, pin_memory=torch.cuda.is_available())

    return loader(train, NonOverlappingEpochSlices(len(train), EPOCH_WINDOWS, seed)), loader(val), loader(test)


# Networks ---------------------------------------------------------------------------------------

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


class CausalAttention(nn.Module):
    """Self-attention with one head: every position reads all earlier positions of the window."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        attended = F.scaled_dot_product_attention(self.q_proj(x), self.k_proj(x), self.v_proj(x), is_causal=True)
        return self.out_proj(attended)


class SwiGLU(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.up_proj = nn.Linear(hidden, hidden, bias=False)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        return self.out_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GrowableLFM(nn.Module):
    """The tiny LFM2-style language model of Experiment 018: token embedding, residual steps
    ``x + step(norm(x))``, a final norm and an output layer with its own weights.

    *steps* names the steps in order: ``"conv"`` (gated short convolution), ``"attention"`` (causal
    self-attention) or ``"mlp"`` (SwiGLU feed-forward). With *positions* a learned vector for each
    position of the window is added to the token embedding.
    """

    def __init__(self, width: int, steps: tuple[str, ...], positions: bool = False) -> None:
        super().__init__()
        create_step = {"conv": GrowableShortConv, "attention": CausalAttention, "mlp": SwiGLU}
        self.embed = nn.Embedding(VOCABULARY_SIZE, width)
        self.position_embed = nn.Embedding(SEQUENCE_LENGTH, width) if positions else None
        self.register_buffer("position_ids", torch.arange(SEQUENCE_LENGTH), persistent=False)
        self.norms = nn.ModuleList(RMSNorm(width) for _ in steps)
        self.steps = nn.ModuleList(create_step[step](width) for step in steps)
        self.final_norm = RMSNorm(width)
        self.lm_head = nn.Linear(width, VOCABULARY_SIZE, bias=False)
        initialize_as_new_network(self)

    def forward(self, input_ids):
        x = self.embed(input_ids)
        if self.position_embed is not None:
            x = x + self.position_embed(self.position_ids)  # every input is a whole window
        for norm, step in zip(self.norms, self.steps):
            x = x + step(norm(x))
        return self.lm_head(self.final_norm(x))


def initialize_as_new_network(network: nn.Module) -> None:
    """Every linear layer and embedding normal with std 0.02, the layers that write the token vector
    (``out_proj``) divided by the square root of their count, as in LFM2 / GPT-2; convolutions with
    torch's default; norms one. Also for a network built by actions: their own initialization keeps
    a trained network's function, and on a new network a x2 widening would only copy random neurons."""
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


STARTING_NETWORKS = {
    "attention": {"width": 4, "steps": ("conv", "attention", "mlp"), "positions": True},  # 9,420 parameters
    "convolution": {"width": 4, "steps": ("conv", "mlp")},  # 8,328 parameters, Experiment 018's start
}


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


# Action lists -----------------------------------------------------------------------------------

# The actions of the lists as growingnn names them: the kind, then its first parameters.
WIDEN_TOKEN_VECTOR_X2 = ("AddNeurons", "steps.0.out_proj", 2.0)  # a layer that writes the token vector
WIDEN_TOKEN_VECTOR_X1_5 = ("AddNeurons", "steps.0.out_proj", 1.5)
WIDEN_ATTENTION_X2 = ("AddNeurons", "steps.1.q_proj", 2.0)  # the attention's inside: query, key and value together
# A residual step is named by the two sums of the captured network it lies between.
COPY_CONVOLUTION_STEP = ("ResidualBlockAction", "duplicate", "add", "add_2")
COPY_ATTENTION_STEP = ("ResidualBlockAction", "duplicate", "add_2", "add_4")


@dataclass(frozen=True)
class ActionList:
    """A growth path: the starting network and the actions, one after each of the first generations.
    With *from_scratch* its end network is also trained as a new network, without growth."""

    start: str
    actions: tuple[tuple, ...]
    from_scratch: bool = True


FOUR_WIDENINGS = (WIDEN_TOKEN_VECTOR_X2,) * 4  # the token vector 4 -> 64, the width of Experiment 018's fixed networks
ACTION_LISTS = {
    "token_vector_x2": ActionList("attention", (WIDEN_TOKEN_VECTOR_X2,) * 6),
    "token_vector_x1.5": ActionList("attention", (WIDEN_TOKEN_VECTOR_X1_5,) * 6),
    "then_wider_attention": ActionList("attention", FOUR_WIDENINGS + (WIDEN_ATTENTION_X2,) * 2),
    "then_more_attention_steps": ActionList("attention", FOUR_WIDENINGS + (COPY_ATTENTION_STEP,) * 2),
    "then_more_convolution_steps": ActionList("attention", FOUR_WIDENINGS + (COPY_CONVOLUTION_STEP,) * 2),
    "four_widenings": ActionList("attention", FOUR_WIDENINGS, from_scratch=False),
    "four_widenings_convolution_start": ActionList("convolution", FOUR_WIDENINGS, from_scratch=False),
}


def growingnn_action(captured, kind: str, *parameters):
    """The action of *kind* whose first parameters are *parameters*, among those the search could
    choose for *captured* now; an error when the search would not offer it."""
    for action in gnn.list_candidate_actions(captured, GROWTH_ACTIONS):
        if type(action).__name__ == kind and tuple(action.params[:len(parameters)]) == parameters:
            return action
    raise ValueError(f"growingnn does not offer {kind} {parameters} for this network")


def apply_action(model: nn.Module, action: tuple) -> nn.Module:
    """*model* after *action* (a kind and its first parameters), applied the way the trainer applies
    the search's choice: on the network as it is, keeping its weights."""
    captured = gnn.capture_model(model, (1, SEQUENCE_LENGTH), torch.long)
    growingnn_action(captured, *action).execute(captured)
    return captured.gm


def sizes_along(action_list: ActionList) -> list[int]:
    """The parameter count of the list's starting network and after each of its actions."""
    model = GrowableLFM(**STARTING_NETWORKS[action_list.start])
    sizes = [parameter_count(model)]
    for action in action_list.actions:
        model = apply_action(model, action)
        sizes.append(parameter_count(model))
    return sizes


# Runs -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Run:
    """One training: a list grown from its starting network, or (*from_scratch*) the list's end
    network trained as a new network."""

    action_list: str
    seed: int
    from_scratch: bool = False

    @property
    def name(self) -> str:
        return f"{self.action_list}{'_from_scratch' if self.from_scratch else ''}_seed{self.seed}"

    def actions(self) -> tuple[tuple, ...]:
        """The actions applied during the run, one after each of its first generations."""
        return () if self.from_scratch else ACTION_LISTS[self.action_list].actions

    def network(self) -> nn.Module:
        """The network the run starts to train."""
        action_list = ACTION_LISTS[self.action_list]
        model = GrowableLFM(**STARTING_NETWORKS[action_list.start])
        if self.from_scratch:
            for action in action_list.actions:
                model = apply_action(model, action)
            initialize_as_new_network(model)
        return model


def planned_runs(lists: list[str], seeds: list[int], grown_only: bool = False) -> list[Run]:
    """Seed by seed: every list grown, then, unless *grown_only*, the end networks from scratch."""
    runs = []
    for seed in seeds:
        runs += [Run(name, seed) for name in lists]
        if not grown_only:
            runs += [Run(name, seed, from_scratch=True) for name in lists if ACTION_LISTS[name].from_scratch]
    return runs


def generation_learning_rate(generation: int) -> float:
    """One value for each generation: what one cosine over the whole run, from LEARNING_RATE to
    LEARNING_RATE / LEARNING_RATE_FALL, gives in the middle of that generation."""
    end = LEARNING_RATE / LEARNING_RATE_FALL
    return end + (LEARNING_RATE - end) * (1 + math.cos(math.pi * (generation + 0.5) / GENERATIONS)) / 2


@torch.no_grad()
def validation_loss(model: nn.Module, val: DataLoader) -> float:
    """The mean next-token loss of *model* over all validation tokens."""
    device = next(model.parameters()).device
    model.eval()
    loss_sum, tokens = 0.0, 0
    for inputs, targets in val:
        logits = model(inputs.to(device))
        loss_sum += F.cross_entropy(logits.flatten(0, 1), targets.to(device).flatten(), reduction="sum").item()
        tokens += targets.numel()
    return loss_sum / tokens


def train_run(run: Run, tokens: dict, folder: Path, generation_epochs: int) -> dict:
    gnn.seed_all(run.seed)
    model = run.network()
    starting_parameters = parameter_count(model)
    actions = run.actions()
    train, val, test = tinystories_loaders(tokens, run.seed)
    started = time.time()
    epochs = {"train_loss": [], "validation_loss": [], "validation_token_accuracy": [], "learning_rate": [],
              "parameters": []}
    generations = []
    for generation in range(GENERATIONS):
        learning_rate = generation_learning_rate(generation)
        model, history = gnn.train_generations(
            model, train, val, test=test,
            generations=1,  # one generation; the next action is applied below
            epochs=generation_epochs,
            task=gnn.NextTokenTask(VOCABULARY_SIZE),
            criterion=nn.CrossEntropyLoss(),
            optimizer=torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0),
            max_grad_norm=MAX_GRADIENT_NORM,
            learning_rate=learning_rate,
            simulation_set=gnn.SimulationSet("stratified_random", size=BATCH_SIZE, seed=run.seed),  # no search runs
        )
        for name, recorded in (("train_loss", "train_loss"), ("validation_loss", "val_loss"),
                               ("validation_token_accuracy", "val_acc"), ("learning_rate", "lr"),
                               ("parameters", "param_count")):
            epochs[name] += history[recorded]
        row = {"generation": generation, "epochs": len(epochs["train_loss"]),
               "learning_rate": history["lr"][-1], "parameters": history["param_count"][-1],
               "validation_loss": history["val_loss"][-1], "validation_token_accuracy": history["val_acc"][-1],
               "test_loss": history["test_loss"][-1], "test_token_accuracy": history["test_acc"][-1], "action": None}
        if generation < len(actions):
            loss_before = validation_loss(model, val)
            model = apply_action(model, actions[generation])
            row.update(action=list(actions[generation]), validation_loss_before_action=loss_before,
                       validation_loss_after_action=validation_loss(model, val),
                       parameters_after_action=parameter_count(model))
        generations.append(row)
        write_json(folder / "history.json", {"name": run.name, "generations": generations, **epochs})
        log(f"GENERATION {generation} of {run.name}: validation loss {row['validation_loss']:.4f}, "
            f"{row['parameters']:,} parameters, learning rate {row['learning_rate']:.4g}"
            + (f"; then {' '.join(map(str, row['action']))}: {row['parameters_after_action']:,} parameters, "
               f"validation loss {row['validation_loss_before_action']:.4f} -> "
               f"{row['validation_loss_after_action']:.4f}" if row["action"] else ""))
    final = generations[-1]
    action_list = ACTION_LISTS[run.action_list]
    return {
        "name": run.name,
        "list": run.action_list,
        "from_scratch": run.from_scratch,
        "seed": run.seed,
        "start": action_list.start,
        "actions": [list(action) for action in action_list.actions],
        "starting_parameters": starting_parameters,
        "parameters": parameter_count(model),
        "final_validation_loss": final["validation_loss"],
        "final_validation_token_accuracy": final["validation_token_accuracy"],
        "final_test_loss": final["test_loss"],
        "final_test_perplexity": math.exp(final["test_loss"]),
        "final_test_token_accuracy": final["test_token_accuracy"],
        "final_test_loss_per_paper_token": final["test_loss"] * TOKENS_PER_PAPER_TOKEN,
        "generations": generations,
        "seconds": round(time.time() - started),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def log(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


def code_version() -> dict:
    """The commit the experiment runs from and its uncommitted changes, to trace a result to its
    code; empty where git is not available."""
    def git(*arguments: str) -> str | None:
        try:
            return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return None

    commit = git("rev-parse", "HEAD")
    return {"commit": commit.strip() if commit else None, "uncommitted_changes": git("diff", "HEAD")}


class Experiment:
    """Trains the runs one at a time and publishes the progress and every finished run after each one."""

    def __init__(self, output: Path, runs: list[Run], generation_epochs: int) -> None:
        self.output, self.runs, self.generation_epochs = output, runs, generation_epochs
        self.started = time.time()
        self.results: dict[str, dict] = {}

    def run(self) -> None:
        write_json(self.output / "code_version.json", code_version())
        tokens = None
        for run in self.runs:
            folder = self.output / run.name
            if (folder / "run.json").is_file():
                log(f"REUSE {run.name}: already trained")
                self.results[run.name] = json.loads((folder / "run.json").read_text(encoding="utf-8"))
                continue
            tokens = tokens or tinystories_tokens()
            self.publish("running", running=run.name)
            log(f"START {run.name}: {GENERATIONS} generations of {self.generation_epochs} epochs")
            result = train_run(run, tokens, folder, self.generation_epochs)
            write_json(folder / "run.json", result)
            self.results[run.name] = result
            log(f"DONE {run.name}: validation loss {result['final_validation_loss']:.4f}, test loss "
                f"{result['final_test_loss']:.4f}, {result['parameters']:,} parameters, "
                f"{result['seconds'] / 60:.0f} minutes")
            self.publish("running")

    def publish(self, status: str, running: str | None = None) -> None:
        progress = {"status": status, "done": len(self.results), "total": len(self.runs), "running": running,
                    "started_at": datetime.fromtimestamp(self.started).isoformat(timespec="seconds"),
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                    "elapsed_seconds": round(time.time() - self.started)}
        write_json(self.output / "progress.json", progress)
        write_json(self.output / "summary.json", {
            **progress, "generations": GENERATIONS, "generation_epochs": self.generation_epochs,
            "planned_runs": [run.name for run in self.runs], "runs": self.results})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lists", nargs="+", choices=list(ACTION_LISTS), default=list(ACTION_LISTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--generation-epochs", type=int, default=GENERATION_EPOCHS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--grown-only", action="store_true",
                        help="train only the grown networks, not the end networks from scratch")
    parser.add_argument("--build-only", action="store_true",
                        help="print each list's size after every action, train nothing")
    args = parser.parse_args()
    if args.build_only:
        for name in args.lists:
            log(f"{name}: {' -> '.join(f'{size:,}' for size in sizes_along(ACTION_LISTS[name]))} parameters")
        return
    experiment = Experiment(args.output, planned_runs(args.lists, args.seeds, args.grown_only), args.generation_epochs)
    status = "failed"
    try:
        experiment.run()
        status = "complete"
    finally:
        experiment.publish(status)


if __name__ == "__main__":
    main()
