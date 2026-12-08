"""Experiment 020: grow a tiny LFM2-style language model on the full TinyStories dataset.

Can growingnn start a language model at the smallest size that still has the parts of a modern one
and grow it into a better one? The starting model follows LFM2 (Liquid AI): token embedding, one
pre-norm block with a gated short convolution and a SwiGLU feed-forward, a final RMSNorm, and an
output layer that shares its weights with the embedding. It has 106,880 parameters, about a tenth
of the 1M-parameter miniLFM3 it is cut down from (6 blocks, hidden size 128). The search then picks
one growth action after every generation.

The script is written as a user of growingnn would write it: it imports only ``growingnn``,
``torch``, ``datasets`` and ``tokenizers``, nothing from other experiment scripts.

* Data: all of TinyStories (``roneneldan/TinyStories``): the train split for training; the
  validation split's stories are split in half, by story, into validation and test (the test half
  is only for reporting).
* Tokenizer: byte-level BPE with 1,024 tokens, trained on the train split. The tokenizer and the
  tokenized splits are cached in ``experiments/data/tinystories`` after the first run.
* Examples: non-overlapping windows of 256 tokens from the stories joined with an end-of-text token;
  the target is the same window shifted by one token. Each window's story is its stratum.
* An epoch is 100,000 training windows: the next slice of a shuffled order of all windows. Slices do
  not overlap until every window has been used once (about 20 epochs for 2 million windows); then a
  new shuffled order starts.
* 10 generations of 30 epochs (300 epochs, about 15 passes over the training set). SGD with momentum
  0.9 and gradient clipping; the learning rate falls from 0.3 to 0.003 on a cosine over the 300 epochs.
* After every generation a Monte Carlo 2 search picks one growth action. Each candidate is scored
  by its next-token validation loss after 2 epochs on the simulation set: 20,000 training windows,
  one from each of 20,000 randomly drawn stories, and 5,000 validation windows. Each search gets
  20 minutes.
* The simulation set is drawn at random per story (``stratified_random``). The library's default
  (Moderate) needs a feature row for every window, which is too slow for millions of windows.

Results are written as each seed ends: ``seed_<n>/run.json`` and ``history.pt``, ``progress.json``
and ``summary.json``. The experiment board in ``seed_<n>/board`` shows a running seed epoch by epoch.

Run from the repository root (one training at a time on the GPU):

    python -u -m experiments.exp020_tinystories_lfm_growth --seeds 1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

import growingnn as gnn
# growingnn/__init__.py does not export these yet, so each module used below is imported once; that
# makes it reachable as gnn.<package>.<module>.
import growingnn.board.experiment_board
import growingnn.core.config
import growingnn.simulation.score_functions.simulation_score
import growingnn.simulation.simulation_algorithms.montecarlo_alg_2
import growingnn.simulation.simulation_schedulers
import growingnn.simulation.simulation_set
import growingnn.training.lr_scheduler_action
import growingnn.training.lr_scheduler_global
import growingnn.training.task
import growingnn.training.trainer
import growingnn.utils.seed

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "experiments/data/tinystories"
OUTPUT = ROOT / "experiments/output/llm/runs/exp020_tinystories_lfm_growth/v1"
SEEDS = [1]

VOCABULARY_SIZE = 1024
SEQUENCE_LENGTH = 256
END_OF_TEXT = "<|endoftext|>"

GENERATIONS = 10
EPOCHS = 30
EPOCH_WINDOWS = 100_000  # a new, non-overlapping slice of the training windows every epoch
BATCH_SIZE = 128
INITIAL_LEARNING_RATE = 0.3
FINAL_LEARNING_RATE = 0.003
SIMULATION_SET_WINDOWS = 20_000
SCORING_EPOCHS = 2
SEARCH_SECONDS = 20 * 60.0


# Data -------------------------------------------------------------------------------------------

def train_tokenizer(stories: list[str]) -> Tokenizer:
    """Byte-level BPE with VOCABULARY_SIZE tokens, END_OF_TEXT included."""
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


def tinystories_loaders(seed: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Training (the whole train split, EPOCH_WINDOWS new windows per epoch), validation and test
    (each half of the validation split's stories)."""
    splits = load_dataset("roneneldan/TinyStories")
    train_stories = splits["train"]["text"]
    validation_stories = splits["validation"]["text"]
    half = len(validation_stories) // 2
    tokenizer = train_tokenizer(train_stories)
    train = TokenWindows(tokenize(tokenizer, train_stories, "train"))
    val = TokenWindows(tokenize(tokenizer, validation_stories[:half], "validation"))
    test = TokenWindows(tokenize(tokenizer, validation_stories[half:], "test"))

    def loader(dataset, sampler=None):
        return DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, pin_memory=torch.cuda.is_available())

    slices = NonOverlappingEpochSlices(len(train), EPOCH_WINDOWS, seed)
    return loader(train, slices), loader(val), loader(test)


# Starting network -------------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class ShortConv(nn.Module):
    """LFM2's gated short convolution: out_proj(c * causal_depthwise_conv(b * x))."""

    def __init__(self, hidden: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.in_proj = nn.Linear(hidden, 3 * hidden, bias=False)
        self.conv = nn.Conv1d(hidden, hidden, kernel_size, groups=hidden, bias=False)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        b, c, h = self.in_proj(x).chunk(3, dim=-1)
        h = (b * h).transpose(1, 2)
        h = self.conv(F.pad(h, (self.kernel_size - 1, 0))).transpose(1, 2)
        return self.out_proj(c * h)


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.out_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.out_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyLFM(nn.Module):
    """Embedding, one block x + conv(norm(x)), x + mlp(norm(x)), final norm, tied output layer: 106,880 parameters."""

    def __init__(self, hidden: int = 64, intermediate: int = 128) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCABULARY_SIZE, hidden)
        self.mixer_norm = RMSNorm(hidden)
        self.mixer = ShortConv(hidden)
        self.mlp_norm = RMSNorm(hidden)
        self.mlp = SwiGLU(hidden, intermediate)
        self.final_norm = RMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, VOCABULARY_SIZE, bias=False)
        self.lm_head.weight = self.embed.weight
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for projection in (self.mixer.out_proj, self.mlp.out_proj):  # residual outputs, as in LFM2 / GPT-2
            nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2))

    def forward(self, input_ids):
        x = self.embed(input_ids)
        x = x + self.mixer(self.mixer_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return self.lm_head(self.final_norm(x))


# Search -----------------------------------------------------------------------------------------

def use_growth_actions_only(config: gnn.core.config.RunningConfig) -> None:
    """No dropout, no deleting layers or neurons, no shrinking residual blocks."""
    config.update_shrink_actions(False)
    config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01 = False
    config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02 = False
    config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05 = False


# The search's tree settings are module-level values in growingnn.core.config.
gnn.core.config.MCTS_UCB1_C = 1.0
gnn.core.config.MCTS_ROLLOUT_DEPTH = 0  # score each candidate itself, no random follow-up actions


# Training ---------------------------------------------------------------------------------------

def cosine_learning_rate() -> gnn.training.lr_scheduler_global.ComposedLearningRateScheduler:
    """Cosine from INITIAL_LEARNING_RATE down to FINAL_LEARNING_RATE over the run, not changed by growth actions.

    ``ComposedLearningRateScheduler`` is the library's adapter from a curve to a scheduler; its
    factor that recovers after growth actions is a constant 1.0 here (see Experiment 019).
    """
    schedules = gnn.training.lr_scheduler_global
    total_epochs = GENERATIONS * EPOCHS
    no_recovery = gnn.training.lr_scheduler_action.ActionLearningRateScheduler(
        gnn.training.lr_scheduler_action.ScheduleMode.CONSTANT, alpha=1.0)
    return schedules.ComposedLearningRateScheduler(
        schedules.CosineAnnealingLearningRate(
            t_max=total_epochs - 1, eta_min=FINAL_LEARNING_RATE, initial_lr=INITIAL_LEARNING_RATE),
        no_recovery,
        total_epochs=total_epochs,
    )


def train_seed(seed: int, folder: Path) -> dict:
    gnn.utils.seed.seed_all(seed)
    model = TinyLFM()
    train, val, test = tinystories_loaders(seed)
    task = gnn.training.task.NextTokenTask(VOCABULARY_SIZE)
    sim_train, sim_val = gnn.simulation.simulation_set.sample_loaders(
        train, val, SIMULATION_SET_WINDOWS, seed=seed, method="stratified_random", task=task)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    config = gnn.core.config.RunningConfig(
        generations=GENERATIONS,
        epochs=EPOCHS,
        lr_scheduler=cosine_learning_rate(),
        simulation_alg=gnn.simulation.simulation_algorithms.montecarlo_alg_2,
        simulation_scheduler=gnn.simulation.simulation_schedulers.AlwaysSimulationScheduler(
            SEARCH_SECONDS, SCORING_EPOCHS),
        simulation_score=gnn.simulation.score_functions.simulation_score.SimulationScore(
            weight_acc=0.0, weight_loss=1.0, weight_countW=0.0),
        simulation_set_size=SIMULATION_SET_WINDOWS,
        criterion=nn.CrossEntropyLoss(),
        device=device,
        momentum=0.9,
        max_grad_norm=1.0,
        task=task,
        enable_experiment_board=True,
        experiment_board=gnn.board.experiment_board.ExperimentBoard(
            folder / "board", experiment_id=f"exp020_tinystories_seed{seed}",
            experiment_name="Experiment 020 (TinyStories, tiny LFM growth)", dataset="tinystories",
            device=device),
    )
    use_growth_actions_only(config)

    _grown, history = gnn.training.trainer.train_generations(
        model, train, val, config, sim_train_loader=sim_train, sim_val_loader=sim_val, test_loader=test,
        task=task)
    torch.save(history, folder / "history.pt")
    return {
        "seed": seed,
        "final_validation_loss": history["val_loss"][-1],
        "final_validation_perplexity": math.exp(history["val_loss"][-1]),
        "final_validation_token_accuracy": history["val_acc"][-1],
        "final_test_loss": history["test_loss"][-1],
        "final_test_perplexity": math.exp(history["test_loss"][-1]),
        "final_test_token_accuracy": history["test_acc"][-1],
        "parameters": history["param_count"][-1],
        "actions": [f"{name} {source} -> {target}".strip() for name, source, target
                    in zip(history["action_name"], history["action_from"], history["action_to"])],
    }


# Results ----------------------------------------------------------------------------------------

def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def finished_runs(output: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("seed_*/run.json"))]


def write_summary(output: Path, status: str, seeds: list[int], running: int | None, started: float) -> None:
    runs = finished_runs(output)
    done = sum(run["seed"] in seeds for run in runs)
    progress = {"status": status, "done": done, "total": len(seeds), "running": running,
                "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "elapsed_seconds": round(time.time() - started)}
    write_json(output / "progress.json", progress)
    test = [run["final_test_loss"] for run in runs]
    write_json(output / "summary.json", {
        **progress, "runs": runs,
        "mean_final_test_loss": statistics.mean(test) if test else None,
        "stdev_final_test_loss": statistics.stdev(test) if len(test) > 1 else None,
    })


def log(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    started = time.time()
    status = "failed"
    try:
        for seed in args.seeds:
            folder = args.output / f"seed_{seed}"
            if (folder / "run.json").is_file():
                log(f"SKIP seed {seed}: already finished")
                continue
            write_summary(args.output, "running", args.seeds, seed, started)
            log(f"START seed {seed}")
            result = train_seed(seed, folder)
            write_json(folder / "run.json", result)
            log(f"DONE seed {seed}: test loss {result['final_test_loss']:.4f} "
                f"(perplexity {result['final_test_perplexity']:.1f}), "
                f"{result['parameters']} parameters, {len(result['actions'])} actions")
        status = "complete"
    finally:
        write_summary(args.output, status, args.seeds, None, started)


if __name__ == "__main__":
    main()
