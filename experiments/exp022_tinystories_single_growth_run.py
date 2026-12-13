"""Experiment 022: one growth run of a TinyStories language model with the best settings found so far.

A plain version of Experiment 021: no stages and no comparisons, only the setting that has won so
far, run once. It is meant to be run anywhere (a Kaggle notebook, for example) to see how long a
run takes and what it needs, and it will be changed later.

The setting, from the report of Experiment 021 (documentation/website/content/experiments/
experiment-018-tinystories-growth-settings.md), stages 1 to 5:

* AdamW at learning rate 0.01, no weight decay, gradient clipping at 1 (stage 1).
* Start: width 4 with one convolution block, 8,328 parameters (stage 3).
* One cosine over all epochs, from 0.01 to 0.0001 (stage 4).
* Parameter count not in the search's score, weight 0 (stage 5, best so far).
* 100 epochs by default, the length of the growth runs of stages 3 to 5 (2 hours there on our GPU).

Fixed as in Experiment 021: all of TinyStories (the validation split's stories split in half into
validation and test), a byte-level BPE tokenizer of 1,024 tokens, windows of 256 tokens, an epoch
of 100,000 new training windows, batch 128, generations of 10 epochs, a 5-minute Monte Carlo search
after each that scores every candidate by its validation loss after 2 epochs on 5,000 windows,
growth actions only.

The first start downloads TinyStories (Hugging Face ``datasets``), trains the tokenizer and
tokenizes the stories into ``experiments/data/tinystories``; that takes a while on the CPU before
the GPU starts. A later start finds those files and skips all of it.

Results: ``progress.json`` (status, elapsed time) when the run starts and ends, the experiment
board in ``board/`` epoch by epoch while it runs, and ``run.json`` and ``history.pt`` at the end.
``run.json`` also holds the time, the GPU and its peak memory, to judge the resources a run needs.

Needs ``torch``, ``datasets`` and ``tokenizers`` (``pip install datasets tokenizers``) next to the
packages in requirements.txt. Run from the repository root:

    python -u -m experiments.exp022_tinystories_single_growth_run
    python -u -m experiments.exp022_tinystories_single_growth_run --epochs 20   # a short test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

import growingnn as gnn

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "experiments/data/tinystories"  # the same files as Experiment 021
OUTPUT = ROOT / "experiments/output/llm/runs/exp022_tinystories_single_growth_run"

VOCABULARY_SIZE = 1024
SEQUENCE_LENGTH = 256
END_OF_TEXT = "<|endoftext|>"
TOKENS_PER_PAPER_TOKEN = 1.322  # measured on the validation stories against the paper's tokenizer
SPLITS = ("train", "validation", "test")

EPOCHS = 100
GENERATION_EPOCHS = 10
EPOCH_WINDOWS = 100_000
BATCH_SIZE = 128
LEARNING_RATE = 0.01
LEARNING_RATE_FALL = 100  # the cosine ends at its start divided by this
MAX_GRADIENT_NORM = 1.0
PARAMETERS_WEIGHT = 0.0
SEARCH_SECONDS = 5 * 60.0
SCORING_EPOCHS = 2
SIMULATION_SET_WINDOWS = 5_000
START_WIDTH = 4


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
    the end."""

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


def tinystories_loaders(seed: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    tokens = tinystories_tokens()
    train, val, test = (TokenWindows(tokens[name]) for name in SPLITS)

    def loader(dataset, sampler=None):
        return DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, pin_memory=torch.cuda.is_available())

    return loader(train, NonOverlappingEpochSlices(len(train), EPOCH_WINDOWS, seed)), loader(val), loader(test)


# Network ----------------------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class GrowableShortConv(nn.Module):
    """LFM2's gated short convolution, out_proj(c * causal_depthwise_conv(b * h)), with three
    projections and the causal padding inside the convolution, so the search can grow it."""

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
    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.out_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.out_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class GrowableLFM(nn.Module):
    """A tiny LFM2-style language model with one block (a convolution step and a feed-forward step),
    each as ``x + step(norm(x))``, and an output layer with its own weights. The search grows it."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCABULARY_SIZE, width)
        self.norms = nn.ModuleList(RMSNorm(width) for _ in range(2))
        self.steps = nn.ModuleList([GrowableShortConv(width), SwiGLU(width, width)])
        self.final_norm = RMSNorm(width)
        self.lm_head = nn.Linear(width, VOCABULARY_SIZE, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for step in self.steps:  # residual outputs, as in LFM2 / GPT-2
            nn.init.normal_(step.out_proj.weight, std=0.02 / math.sqrt(len(self.steps)))

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for norm, step in zip(self.norms, self.steps):
            x = x + step(norm(x))
        return self.lm_head(self.final_norm(x))


def context_tokens(model: nn.Module) -> int:
    """How many tokens back the network sees: the current one and what every convolution adds."""
    kernels = [module.kernel_size[0] for module in model.modules() if isinstance(module, nn.Conv1d)]
    return min(SEQUENCE_LENGTH, 1 + sum(kernel - 1 for kernel in kernels))


# Run --------------------------------------------------------------------------------------------

def generation_rows(history: dict, epochs: int) -> list[dict]:
    """The network at the end of each generation: its size, its losses and the action chosen after it."""
    actions = {generation: f"{name} {source} -> {target}".strip() for generation, name, source, target
               in zip(history["action_generation"], history["action_name"], history["action_from"],
                      history["action_to"])}
    return [{"epochs": (generation + 1) * epochs,
             "parameters": history["param_count"][(generation + 1) * epochs - 1],
             "validation_loss": history["val_loss"][(generation + 1) * epochs - 1],
             "test_loss": history["test_loss"][generation],
             "action": actions.get(generation)} for generation in history["generation"]]


def gpu_description() -> dict:
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return {"gpu": None, "peak_gpu_memory_gb": None}
    return {"gpu": torch.cuda.get_device_name(0),
            "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def train_run(epochs: int, seed: int, folder: Path) -> dict:
    gnn.seed_all(seed)
    model = GrowableLFM(START_WIDTH)
    starting_parameters = sum(parameter.numel() for parameter in model.parameters())
    train, val, test = tinystories_loaders(seed)
    log(f"START {epochs} epochs, {starting_parameters:,} parameters, seed {seed}")
    started = time.time()
    model, history = gnn.train_generations(
        model, train, val, test=test,
        generations=epochs // GENERATION_EPOCHS,
        epochs=GENERATION_EPOCHS,
        task=gnn.NextTokenTask(VOCABULARY_SIZE),
        criterion=nn.CrossEntropyLoss(),
        optimizer=torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0),
        max_grad_norm=MAX_GRADIENT_NORM,
        learning_rate=gnn.Cosine(start=LEARNING_RATE, end=LEARNING_RATE / LEARNING_RATE_FALL),
        search=gnn.MonteCarlo(seconds=SEARCH_SECONDS, scoring_epochs=SCORING_EPOCHS, ucb_c=1.0,
                              rollout_depth=0,  # score each candidate itself, no random follow-up actions
                              score=gnn.Score(accuracy=0.0, loss=1.0, parameters=PARAMETERS_WEIGHT)),
        simulation_set=gnn.SimulationSet("stratified_random", size=SIMULATION_SET_WINDOWS, seed=seed),
        actions=gnn.Actions(shrink=False, dropout=False),
        board=gnn.Board(folder / "board", name="Experiment 022 (single growth run)",
                        dataset="tinystories", experiment_id=f"exp022_{epochs}ep_seed{seed}"),
    )
    seconds = round(time.time() - started)
    torch.save(history, folder / "history.pt")
    generations = generation_rows(history, GENERATION_EPOCHS)
    return {
        "epochs": epochs,
        "seed": seed,
        "starting_parameters": starting_parameters,
        "parameters": generations[-1]["parameters"],
        "context_tokens": context_tokens(model),
        "final_validation_loss": history["val_loss"][-1],
        "final_validation_token_accuracy": history["val_acc"][-1],
        "final_test_loss": history["test_loss"][-1],
        "final_test_perplexity": math.exp(history["test_loss"][-1]),
        "final_test_token_accuracy": history["test_acc"][-1],
        "final_test_loss_per_paper_token": history["test_loss"][-1] * TOKENS_PER_PAPER_TOKEN,
        "seconds": seconds,
        **gpu_description(),
        "generations": generations,
    }


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def log(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


def write_progress(folder: Path, status: str, started: float) -> None:
    write_json(folder / "progress.json", {
        "status": status, "done": int(status == "complete"), "total": 1,
        "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.time() - started)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--epochs", type=int, default=EPOCHS, help=f"a multiple of {GENERATION_EPOCHS}")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.epochs < GENERATION_EPOCHS or args.epochs % GENERATION_EPOCHS:
        parser.error(f"--epochs must be a multiple of {GENERATION_EPOCHS}")

    folder = args.output / f"{args.epochs}ep_seed{args.seed}"
    started = time.time()
    write_progress(folder, "running", started)
    status = "failed"
    try:
        result = train_run(args.epochs, args.seed, folder)
        write_json(folder / "run.json", result)
        status = "complete"
        log(f"DONE validation loss {result['final_validation_loss']:.4f}, test loss {result['final_test_loss']:.4f}, "
            f"{result['parameters']:,} parameters, {result['seconds'] / 60:.0f} minutes of training, "
            f"{time.time() - started:.0f} seconds in all, GPU {result['gpu']}, "
            f"peak GPU memory {result['peak_gpu_memory_gb']} GB")
    finally:
        write_progress(folder, status, started)


if __name__ == "__main__":
    main()
