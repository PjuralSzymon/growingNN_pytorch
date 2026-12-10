"""Experiment 021: which training settings let growingnn grow a TinyStories language model from
8,328 parameters into a good one of at most 500,000?

In Experiment 020 the grown models stayed at a test loss above 2.5. Its runs point at the settings
around the algorithm: the network saw only three tokens and no action could widen that, one cosine
over the whole run left the late growth with almost no learning rate, the search took two thirds of
the time, and SGD was the only optimizer. This experiment tests those settings one at a time, in six
stages. Each stage changes one setting; its winner is used by every later stage. Stages 1 to 5 run
one seed, the final setting runs two.

1. Optimizer and learning rate: SGD (momentum 0.9) at 0.1, 0.3 and 1.0; AdamW at 0.001, 0.003 and
   0.01. A fixed network (width 64, six convolution blocks, 378,816 parameters), 30 epochs, no growth.
2. Context, on the same fixed size with the best optimizer and learning rate: convolution kernel 3
   (the network sees 13 tokens), kernel 7 (37 tokens), and the last two blocks as causal attention
   (the whole 256-token window), without and with learned positions.
3. Starting network of a growth run of 300 epochs: width 4 with one convolution block (8,328
   parameters), and the same with one attention step (8,396; 9,420 with positions). The attention
   start runs only when attention gained at least 0.03 in stage 2. Width 8 (16,880 parameters, the
   start of Experiment 020) runs the first 100 epochs as a reference.
4. Learning rate over the run: one cosine over all epochs, or constant while the network grows and
   then one final training on a cosine without growth (the last fifth of the epochs).
5. Weight of the parameter count in the search's score: 0, 0.1 and 0.5.
6. Final: the chosen setting for 550 epochs, seeds 1 and 2.

Rules, fixed before any run:

* A stage's winner is the run with the lowest final validation loss. In stages 3 and 4 the new
  value (attention start, constant learning rate) replaces the plain one only when its validation
  loss is lower by 0.02 or more; the same holds for learned positions in stage 2.
* Stage 5 takes the smallest network whose validation loss is within 0.02 of the best, among the
  runs that end with at most 500,000 parameters. When no run ends that small it takes the smallest
  network, and the size goal is reported as missed.
* 500,000 parameters is a goal that is checked at the end, never a limit: nothing stops the search
  from growing past it. Only the algorithm controls the size (stage 5 tests its setting for that).
* Time: the experiment should end within 72 hours of training. A final run is estimated from the
  longest growth run so far. A stage 5 run starts only when the time left covers it and both final
  runs; when the time left does not cover two final runs of 550 epochs, the final is the 300-epoch
  setting, whose seed 1 already exists.

Fixed in every run, as in Experiment 020: the data (all of TinyStories; the validation split's
stories split in half into validation and test), the byte-level BPE tokenizer of 1,024 tokens,
windows of 256 tokens, an epoch of 100,000 new training windows, batch 128, gradient clipping at 1,
growth actions only, a search that scores each candidate itself by its next-token validation loss.
Changed from 020 and not tested here: generations of 10 epochs (30 in 020), and a search of 5
minutes on a simulation set of 5,000 training and 1,250 validation windows (20 minutes on 20,000
and 5,000), so three times as many actions fit in a run. A search that has not scored every
candidate once after 5 minutes goes on until it has. No weight decay: the training set has 625
million tokens.

Our tokens are shorter than those of the TinyStories paper (1.322 of ours for one of theirs), so
every result also holds the loss per paper token (ours times 1.322). Every result also holds how
many tokens back the grown network sees, counted from its layers.

The script is written as a user of growingnn would write it: it imports only ``growingnn``,
``torch``, ``datasets`` and ``tokenizers``, nothing from other experiment scripts.

Results are written as each run ends: ``<run>/run.json`` and ``history.pt``, and ``progress.json``
and ``summary.json`` (the stages, their decisions and every finished run). The experiment board in
``<run>/board`` shows a running training epoch by epoch. A run whose result exists is not repeated,
so a stopped experiment continues where it was.

Run from the repository root (one training at a time on the GPU):

    python -u -m experiments.exp021_tinystories_growth_settings
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import statistics
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

import growingnn as gnn

if TYPE_CHECKING:
    from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "experiments/data/tinystories"
OUTPUT = ROOT / "experiments/output/llm/runs/exp021_tinystories_growth_settings"
SEEDS = [1, 2]  # of the final setting; stages 1 to 5 run the first one

VOCABULARY_SIZE = 1024
SEQUENCE_LENGTH = 256
END_OF_TEXT = "<|endoftext|>"
TOKENS_PER_PAPER_TOKEN = 1.322  # measured on the validation stories against the paper's tokenizer

EPOCH_WINDOWS = 100_000  # a new, non-overlapping slice of the training windows every epoch
BATCH_SIZE = 128
FIXED_NETWORK_EPOCHS = 30  # stages 1 and 2: one training without growth
GENERATION_EPOCHS = 10
GROWTH_EPOCHS = 300  # stages 3 to 5
REFERENCE_EPOCHS = 100  # the width-8 reference stops here
FINAL_EPOCHS = 550  # stage 6
FINAL_TRAINING_SHARE = 0.2  # "constant then cosine": this share of the epochs is the final training
LEARNING_RATE_FALL = 100  # a cosine ends at its start divided by this
SIMULATION_SET_WINDOWS = 5_000
SCORING_EPOCHS = 2
SEARCH_SECONDS = 5 * 60.0

PARAMETER_GOAL = 500_000  # checked at the end; nothing limits the search to it
CLEAR_GAIN = 0.02  # validation loss: a new value replaces the plain one only when it is this much lower
ATTENTION_GAIN = 0.03  # validation loss: the attention start runs only when attention gained this much
BUDGET_HOURS = 72

MAX_GRADIENT_NORM = 1.0
# Called with a network's parameters and the learning rate. No weight decay (torch's AdamW has 0.01).
OPTIMIZERS = {
    "sgd": functools.partial(torch.optim.SGD, momentum=0.9),
    "adamw": functools.partial(torch.optim.AdamW, weight_decay=0.0),
}
LEARNING_RATES = {"sgd": (0.1, 0.3, 1.0), "adamw": (0.001, 0.003, 0.01)}
PARAMETER_WEIGHTS = (0.1, 0.5)  # stage 5, next to the 0 of the earlier stages

# New runs planned in each stage; a run of an earlier stage is used again, not repeated.
STAGES = {
    "1 optimizer and learning rate": 6,
    "2 context": 3,
    "3 starting network": 3,
    "4 learning rate over the run": 1,
    "5 parameter weight in the search score": 2,
    "6 final": 2,
}


# Data -------------------------------------------------------------------------------------------

def train_tokenizer(stories: list[str]) -> Tokenizer:
    """Byte-level BPE with VOCABULARY_SIZE tokens, END_OF_TEXT included."""
    # Imported here, like load_dataset below, so the script (and its tests) loads without the data packages.
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    path = DATA_DIR / "tokenizer.json"
    if path.is_file():
        return Tokenizer.from_file(str(path))
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(stories, trainers.BpeTrainer(
        vocab_size=VOCABULARY_SIZE, special_tokens=[END_OF_TEXT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))
    return tokenizer


def tokenize(tokenizer: Tokenizer, stories: list[str], name: str) -> dict[str, torch.Tensor]:
    """All stories as one token stream (END_OF_TEXT after each) and the offset where each story starts."""
    path = DATA_DIR / f"{name}_tokens.pt"
    if path.is_file():
        return torch.load(path)
    end_of_text = tokenizer.token_to_id(END_OF_TEXT)
    pieces, lengths = [], []
    for start in range(0, len(stories), 10_000):
        for encoding in tokenizer.encode_batch(stories[start:start + 10_000]):
            ids = encoding.ids + [end_of_text]
            pieces.append(torch.tensor(ids, dtype=torch.int16))  # VOCABULARY_SIZE fits in int16
            lengths.append(len(ids))
    lengths = torch.tensor(lengths, dtype=torch.long)
    tokens = {"stream": torch.cat(pieces), "story_starts": torch.cumsum(lengths, 0) - lengths}
    torch.save(tokens, path)
    return tokens


class NonOverlappingEpochSlices(Sampler[int]):
    """Each epoch is the next EPOCH_WINDOWS windows of a shuffled order of all windows.

    Slices never overlap until every window has been used once: with 2,000,000 windows, epochs 1-20
    cover all of them. Then a new shuffled order starts, so epoch 21 begins the second pass (an epoch
    that crosses the end takes the last windows of one order and the first of the next). An epoch
    counts as used only when it is iterated to the end, so the trainer's first look at one batch
    (to read the input shape) does not skip any windows.
    """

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


@functools.cache
def tinystories_windows() -> tuple[TokenWindows, TokenWindows, TokenWindows]:
    """Training windows (the whole train split), validation and test windows (each half of the
    validation split's stories). Read once for all runs."""
    from datasets import load_dataset

    splits = load_dataset("roneneldan/TinyStories")
    train_stories = splits["train"]["text"]
    validation_stories = splits["validation"]["text"]
    half = len(validation_stories) // 2
    tokenizer = train_tokenizer(train_stories)
    return (TokenWindows(tokenize(tokenizer, train_stories, "train")),
            TokenWindows(tokenize(tokenizer, validation_stories[:half], "validation")),
            TokenWindows(tokenize(tokenizer, validation_stories[half:], "test")))


def tinystories_loaders(seed: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Training (EPOCH_WINDOWS new windows per epoch, from the first slice of the seed's order),
    validation and test."""
    train, val, test = tinystories_windows()

    def loader(dataset, sampler=None):
        return DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, pin_memory=torch.cuda.is_available())

    slices = NonOverlappingEpochSlices(len(train), EPOCH_WINDOWS, seed)
    return loader(train, slices), loader(val), loader(test)


# Networks ---------------------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class GrowableShortConv(nn.Module):
    """LFM2's gated short convolution, out_proj(c * causal_depthwise_conv(b * h)), written so the
    search can grow it: three projections instead of one cut in three (the cut fixes the channel
    count), and the causal padding inside the convolution with the extra outputs cut off, so the
    library sees the convolution is causal and never widens its kernel into the future."""

    def __init__(self, hidden: int, kernel_size: int) -> None:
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
    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.out_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.out_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GrowableLFM(nn.Module):
    """A tiny LFM2-style language model whose every width can grow: token embedding, residual steps
    ``x + step(norm(x))``, a final norm, and an output layer with its own weights (a weight shared
    with the embedding cannot grow).

    *steps* names the steps in order: ``"conv"`` (gated short convolution), ``"attention"`` (causal
    self-attention) or ``"mlp"`` (SwiGLU feed-forward). With *positions* a learned vector for each
    position of the window is added to the token embedding. ``steps=("conv", "mlp")`` is the
    starting network of Experiment 020.
    """

    def __init__(self, width: int, steps: tuple[str, ...], intermediate: int | None = None,
                 kernel_size: int = 3, positions: bool = False) -> None:
        super().__init__()
        create_step = {"conv": lambda: GrowableShortConv(width, kernel_size),
                       "attention": lambda: CausalAttention(width),
                       "mlp": lambda: SwiGLU(width, intermediate or width)}
        self.embed = nn.Embedding(VOCABULARY_SIZE, width)
        self.position_embed = nn.Embedding(SEQUENCE_LENGTH, width) if positions else None
        self.register_buffer("position_ids", torch.arange(SEQUENCE_LENGTH), persistent=False)
        self.norms = nn.ModuleList(RMSNorm(width) for _ in steps)
        self.steps = nn.ModuleList(create_step[step]() for step in steps)
        self.final_norm = RMSNorm(width)
        self.lm_head = nn.Linear(width, VOCABULARY_SIZE, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for step in self.steps:  # residual outputs, as in LFM2 / GPT-2
            nn.init.normal_(step.out_proj.weight, std=0.02 / math.sqrt(len(steps)))

    def forward(self, input_ids):
        x = self.embed(input_ids)
        if self.position_embed is not None:
            x = x + self.position_embed(self.position_ids)  # every input is a whole window
        for norm, step in zip(self.norms, self.steps):
            x = x + step(norm(x))
        return self.lm_head(self.final_norm(x))


BLOCK = ("conv", "mlp")
ATTENTION_BLOCK = ("attention", "mlp")
SIX_BLOCKS = {"width": 64, "intermediate": 128}  # stages 1 and 2: about 380,000 parameters
NETWORKS = {
    "six_blocks_kernel3": {**SIX_BLOCKS, "steps": BLOCK * 6},
    "six_blocks_kernel7": {**SIX_BLOCKS, "steps": BLOCK * 6, "kernel_size": 7},
    "six_blocks_attention": {**SIX_BLOCKS, "steps": BLOCK * 4 + ATTENTION_BLOCK * 2},
    "six_blocks_attention_positions": {**SIX_BLOCKS, "steps": BLOCK * 4 + ATTENTION_BLOCK * 2, "positions": True},
    "width4": {"width": 4, "steps": BLOCK},
    "width4_attention": {"width": 4, "steps": ("conv", "attention", "mlp")},
    "width4_attention_positions": {"width": 4, "steps": ("conv", "attention", "mlp"), "positions": True},
    "width8": {"width": 8, "steps": BLOCK},
}


def context_tokens(model: nn.Module, network: str) -> int:
    """How many tokens back the network sees: the whole window when it has attention; otherwise the
    current token and, for every convolution (they all follow each other), the earlier tokens its
    kernel covers."""
    if "attention" in NETWORKS[network]["steps"]:
        return SEQUENCE_LENGTH
    kernels = [module.kernel_size[0] for module in model.modules() if isinstance(module, nn.Conv1d)]
    return min(SEQUENCE_LENGTH, 1 + sum(kernel - 1 for kernel in kernels))


# Runs -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Setting:
    """Everything that differs between the runs. *epochs* are all epochs of the run; a run that
    *grows* is made of generations of GENERATION_EPOCHS epochs with a search after each. *schedule*
    is ``"cosine"`` (one cosine over all epochs) or ``"constant_then_cosine"``. *stops_after* ends a
    cosine run early, at that many epochs of its schedule."""

    network: str
    optimizer: str
    learning_rate: float
    epochs: int
    grows: bool = True
    schedule: str = "cosine"
    parameters_weight: float = 0.0
    seed: int = 1
    stops_after: int | None = None

    @property
    def name(self) -> str:
        parts = [self.network, self.optimizer, f"lr{self.learning_rate:g}", f"{self.epochs}ep"]
        if self.grows:
            parts += [self.schedule, f"weight{self.parameters_weight:g}"]
        if self.stops_after:
            parts.append(f"first{self.stops_after}ep")
        return "_".join([*parts, f"seed{self.seed}"])

    def trainings(self) -> list[tuple[int, int, float | gnn.Cosine]]:
        """The calls of ``gnn.train_generations`` the run is made of: generations, epochs of a
        generation and the learning rate of each. The last generation of a call has no search."""
        cosine = gnn.Cosine(start=self.learning_rate, end=self.learning_rate / LEARNING_RATE_FALL)
        if not self.grows:
            return [(1, self.epochs, cosine)]
        if self.schedule == "constant_then_cosine":
            final_training = round(self.epochs * FINAL_TRAINING_SHARE)
            return [((self.epochs - final_training) // GENERATION_EPOCHS, GENERATION_EPOCHS, self.learning_rate),
                    (1, final_training, cosine)]
        return [((self.stops_after or self.epochs) // GENERATION_EPOCHS, GENERATION_EPOCHS,
                 replace(cosine, epochs=self.epochs))]


BOARD_FOLDERS = ("board", "board_final_training")  # one for each training of a run


def generation_rows(history: dict, epochs: int, epochs_before: int) -> list[dict]:
    """The network at the end of each generation of one training: its size, its losses and the
    action the search chose after it."""
    actions = {generation: f"{name} {source} -> {target}".strip() for generation, name, source, target
               in zip(history["action_generation"], history["action_name"], history["action_from"],
                      history["action_to"])}
    rows = []
    for generation in history["generation"]:
        last_epoch = (generation + 1) * epochs - 1
        rows.append({"epochs": epochs_before + last_epoch + 1,
                     "parameters": history["param_count"][last_epoch],
                     "validation_loss": history["val_loss"][last_epoch],
                     "test_loss": history["test_loss"][generation],
                     "action": actions.get(generation)})
    return rows


def train_run(setting: Setting, folder: Path) -> dict:
    gnn.seed_all(setting.seed)
    model = GrowableLFM(**NETWORKS[setting.network])
    starting_parameters = sum(parameter.numel() for parameter in model.parameters())
    train, val, test = tinystories_loaders(setting.seed)
    histories, generations = [], []
    for board_folder, (generation_count, epochs, learning_rate) in zip(BOARD_FOLDERS, setting.trainings()):
        model, history = gnn.train_generations(
            model, train, val, test=test,
            generations=generation_count,
            epochs=epochs,
            task=gnn.NextTokenTask(VOCABULARY_SIZE),
            criterion=nn.CrossEntropyLoss(),
            optimizer=OPTIMIZERS[setting.optimizer](model.parameters(), lr=setting.learning_rate),
            max_grad_norm=MAX_GRADIENT_NORM,
            learning_rate=learning_rate,
            search=gnn.MonteCarlo(seconds=SEARCH_SECONDS, scoring_epochs=SCORING_EPOCHS, ucb_c=1.0,
                                  rollout_depth=0,  # score each candidate itself, no random follow-up actions
                                  score=gnn.Score(accuracy=0.0, loss=1.0, parameters=setting.parameters_weight)),
            simulation_set=gnn.SimulationSet("stratified_random", size=SIMULATION_SET_WINDOWS, seed=setting.seed),
            actions=gnn.Actions(shrink=False, dropout=False),
            board=gnn.Board(folder / board_folder, name=f"Experiment 021 ({setting.name})",
                            dataset="tinystories", experiment_id=f"exp021_{setting.name}_{board_folder}"),
        )
        generations += generation_rows(history, epochs, generations[-1]["epochs"] if generations else 0)
        histories.append(history)
    torch.save(histories, folder / "history.pt")
    final = histories[-1]
    return {
        "name": setting.name,
        "setting": asdict(setting),
        "starting_parameters": starting_parameters,
        "parameters": generations[-1]["parameters"],
        "within_parameter_goal": generations[-1]["parameters"] <= PARAMETER_GOAL,
        "context_tokens": context_tokens(model, setting.network),
        "final_validation_loss": final["val_loss"][-1],
        "final_validation_token_accuracy": final["val_acc"][-1],
        "final_test_loss": final["test_loss"][-1],
        "final_test_perplexity": math.exp(final["test_loss"][-1]),
        "final_test_token_accuracy": final["test_acc"][-1],
        "final_test_loss_per_paper_token": final["test_loss"][-1] * TOKENS_PER_PAPER_TOKEN,
        "generations": generations,
    }


# Choosing between runs --------------------------------------------------------------------------

def validation_loss(run: dict) -> float:
    """Of the trained network; infinite for a run that diverged, so it loses every comparison."""
    loss = run["final_validation_loss"]
    return loss if math.isfinite(loss) else math.inf


def lowest_validation_loss(runs: list[dict]) -> dict:
    return min(runs, key=validation_loss)


def clearly_better(new: dict, plain: dict, gain: float = CLEAR_GAIN) -> bool:
    """A new value replaces the plain one only when its validation loss is lower by *gain* or more."""
    return validation_loss(plain) - validation_loss(new) >= gain


def smallest_network_near_the_best(runs: list[dict]) -> dict:
    """Of the runs that end within the parameter goal, the smallest network whose validation loss is
    within CLEAR_GAIN of the best of them; the smallest network when no run ends within the goal."""
    within_goal = [run for run in runs if run["within_parameter_goal"]]
    if not within_goal:
        return min(runs, key=lambda run: run["parameters"])
    highest_loss = validation_loss(lowest_validation_loss(within_goal)) + CLEAR_GAIN
    return min((run for run in within_goal if validation_loss(run) <= highest_loss),
               key=lambda run: run["parameters"])


# Results ----------------------------------------------------------------------------------------

def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def log(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


class Experiment:
    """Runs one setting at a time, keeps every finished run in its own folder, and publishes the
    progress, the stages with their decisions and all finished runs after every step."""

    def __init__(self, output: Path) -> None:
        self.output = output
        self.started = time.time()
        self.runs: dict[str, dict] = {}  # every run a stage asked for, by name
        self.stages = {stage: {"runs": [], "skipped": [], "decision": None} for stage in STAGES}

    def run(self, stage: str, setting: Setting) -> dict:
        """The result of *setting*: read when the run has finished before (in an earlier stage or
        before a restart), trained now otherwise."""
        folder = self.output / setting.name
        self.stages[stage]["runs"].append(setting.name)
        if (folder / "run.json").is_file():
            log(f"REUSE stage {stage}: {setting.name} already finished")
            result = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        else:
            self.publish("running", running=setting.name)
            log(f"START stage {stage}: {setting.name}")
            started = time.time()
            result = {"stage": stage, **train_run(setting, folder), "seconds": round(time.time() - started)}
            write_json(folder / "run.json", result)
            log(f"DONE stage {stage}: {setting.name}: validation loss {result['final_validation_loss']:.4f}, "
                f"test loss {result['final_test_loss']:.4f}, {result['parameters']} parameters, "
                f"sees {result['context_tokens']} tokens, {result['seconds'] / 60:.0f} minutes")
        self.runs[setting.name] = result
        self.publish("running")
        return result

    def skip(self, stage: str, setting: Setting, reason: str) -> None:
        self.stages[stage]["skipped"].append({"run": setting.name, "reason": reason})
        log(f"SKIP stage {stage}: {setting.name}: {reason}")
        self.publish("running")

    def decide(self, stage: str, decision: str) -> None:
        self.stages[stage]["decision"] = decision
        log(f"DECISION stage {stage}: {decision}")
        self.publish("running")

    def hours_left(self) -> float:
        """Of the budget, counting the training time of the runs used so far."""
        return BUDGET_HOURS - sum(run["seconds"] for run in self.runs.values()) / 3600

    def growth_run_hours(self) -> float:
        """Of the longest growth run of GROWTH_EPOCHS so far."""
        return max(run["seconds"] for run in self.runs.values()
                   if run["setting"]["grows"] and run["setting"]["epochs"] == GROWTH_EPOCHS) / 3600

    def final_run_hours(self) -> float:
        """A final run takes about as long as the longest growth run so far, scaled to its epochs."""
        return self.growth_run_hours() * FINAL_EPOCHS / GROWTH_EPOCHS

    def publish(self, status: str, running: str | None = None) -> None:
        skipped = sum(len(stage["skipped"]) for stage in self.stages.values())
        progress = {"status": status, "done": len(self.runs), "total": sum(STAGES.values()) - skipped,
                    "running": running,
                    "started_at": datetime.fromtimestamp(self.started).isoformat(timespec="seconds"),
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                    "elapsed_seconds": round(time.time() - self.started),
                    "budget_hours_left": round(self.hours_left(), 2)}
        write_json(self.output / "progress.json", progress)
        final = [self.runs[name] for name in self.stages["6 final"]["runs"] if name in self.runs]
        test = [run["final_test_loss"] for run in final]
        write_json(self.output / "summary.json", {
            **progress, "stages": self.stages, "runs": self.runs,
            "mean_final_test_loss": statistics.mean(test) if test else None,
            "stdev_final_test_loss": statistics.stdev(test) if len(test) > 1 else None,
            "final_within_parameter_goal": all(run["within_parameter_goal"] for run in final) if final else None,
        })


def run_stages(experiment: Experiment, seeds: list[int]) -> None:
    stage_seed = seeds[0]

    # 1. Optimizer and learning rate, on a fixed network.
    stage = "1 optimizer and learning rate"
    recipes = [experiment.run(stage, Setting("six_blocks_kernel3", optimizer, learning_rate, FIXED_NETWORK_EPOCHS,
                                             grows=False, seed=stage_seed))
               for optimizer, learning_rates in LEARNING_RATES.items() for learning_rate in learning_rates]
    recipe = Setting(**lowest_validation_loss(recipes)["setting"])
    experiment.decide(stage, f"{recipe.optimizer} at learning rate {recipe.learning_rate:g}")

    # 2. Context, on the same fixed size. The kernel-3 network is the winner of stage 1.
    stage = "2 context"
    kernel3, kernel7, attention, attention_positions = (
        experiment.run(stage, replace(recipe, network=network))
        for network in ("six_blocks_kernel3", "six_blocks_kernel7", "six_blocks_attention",
                        "six_blocks_attention_positions"))
    positions = clearly_better(attention_positions, attention)
    best_attention = attention_positions if positions else attention
    best_convolution = lowest_validation_loss([kernel3, kernel7])
    attention_start = clearly_better(best_attention, best_convolution, ATTENTION_GAIN)
    experiment.decide(stage, f"attention {'with' if positions else 'without'} learned positions: validation loss "
                             f"{validation_loss(best_attention):.4f} against {validation_loss(best_convolution):.4f} "
                             f"of the best convolution-only network; an attention start "
                             f"{'runs' if attention_start else 'does not run'} in stage 3")

    # 3. Starting network of a growth run. The search has an action that widens kernels, so every
    # start keeps kernel 3.
    stage = "3 starting network"
    growth = replace(recipe, network="width4", epochs=GROWTH_EPOCHS, grows=True)
    start = experiment.run(stage, growth)
    with_attention = replace(growth, network="width4_attention_positions" if positions else "width4_attention")
    if not attention_start:
        experiment.skip(stage, with_attention, f"attention gained less than {ATTENTION_GAIN} in stage 2")
    else:
        attention_run = experiment.run(stage, with_attention)
        if clearly_better(attention_run, start):
            start = attention_run
    experiment.run(stage, replace(growth, network="width8", stops_after=REFERENCE_EPOCHS))
    experiment.decide(stage, f"start from {start['setting']['network']}")

    # 4. Learning rate over the run.
    stage = "4 learning rate over the run"
    constant = experiment.run(stage, replace(Setting(**start["setting"]), schedule="constant_then_cosine"))
    scheduled = constant if clearly_better(constant, start) else start
    experiment.decide(stage, scheduled["setting"]["schedule"])

    # 5. Weight of the parameter count in the search's score, while the time left covers the final.
    stage = "5 parameter weight in the search score"
    weighted = [scheduled]
    for weight in PARAMETER_WEIGHTS:
        setting = replace(Setting(**scheduled["setting"]), parameters_weight=weight)
        hours_needed = experiment.growth_run_hours() + len(seeds) * experiment.final_run_hours()
        if experiment.hours_left() >= hours_needed:
            weighted.append(experiment.run(stage, setting))
        else:
            experiment.skip(stage, setting, f"{experiment.hours_left():.1f} hours left, this run and the final "
                                            f"need about {hours_needed:.1f}")
    chosen = smallest_network_near_the_best(weighted)
    experiment.decide(stage, f"weight {chosen['setting']['parameters_weight']:g}: {chosen['parameters']} parameters, "
                             f"validation loss {validation_loss(chosen):.4f}"
                             + ("" if chosen["within_parameter_goal"]
                                else f"; no run ended within {PARAMETER_GOAL} parameters, the size goal is missed"))

    # 6. Final: the chosen setting on every seed, for FINAL_EPOCHS when the time left covers it.
    stage = "6 final"
    final = replace(Setting(**chosen["setting"]), epochs=FINAL_EPOCHS)
    hours_needed = len(seeds) * experiment.final_run_hours()
    if experiment.hours_left() < hours_needed:
        experiment.skip(stage, final, f"{experiment.hours_left():.1f} hours left, {len(seeds)} runs of "
                                      f"{FINAL_EPOCHS} epochs need about {hours_needed:.1f}; the final is the "
                                      f"{GROWTH_EPOCHS}-epoch setting")
        final = replace(final, epochs=GROWTH_EPOCHS)
    results = [experiment.run(stage, replace(final, seed=seed)) for seed in seeds]
    experiment.decide(stage, "; ".join(
        f"seed {run['setting']['seed']}: test loss {run['final_test_loss']:.4f} "
        f"({run['final_test_loss_per_paper_token']:.4f} per paper token), {run['parameters']} parameters, "
        f"{'within' if run['within_parameter_goal'] else 'over'} the goal of {PARAMETER_GOAL}" for run in results))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    experiment = Experiment(args.output)
    status = "failed"
    try:
        run_stages(experiment, args.seeds)
        status = "complete"
    finally:
        experiment.publish(status)


if __name__ == "__main__":
    main()
