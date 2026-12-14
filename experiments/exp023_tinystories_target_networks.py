"""Experiment 023: how good are the networks growth could reach from the best grown TinyStories network?

The best grown network of Experiment 021 (report 018: the width-8 start, validation loss 3.317)
stopped at 27,064 parameters. Its search widened the token vector in the first generations, then
only duplicated convolution steps and added small layers. This experiment starts from that network
(``InitialArchFromExp021``) and grows it along three paths, each a fixed list of growingnn actions
of one kind, to 54,000-70,000 parameters. Every action is taken from ``gnn.list_candidate_actions``,
so each path is one the search itself could have taken. Each network then trains from scratch
without growth. It shows which of the reachable bigger states is worth growing towards.

The grown network (``reference``, 27,064 parameters), as the replay of its 9 actions gives it:

    x0 = embed(tokens)                                 token vector, width 12
    conv step A, kernel 3:  x1 = x0 + yA               yA = out(c(n) * conv(b(n) * h(n))), n = norm(x0)
    conv step B, kernel 3:  x2 = x1 + yB               a duplicate of A
    conv step C, kernel 5:  x3 = x2 + yC               a duplicate; its b input also gets skip_b(c of B)
    conv step D, kernel 3:  x4 = x3 + yD               a duplicate
    SwiGLU step:            x5 = x4 + yF + skip_out(yB) + skip_c(c of A)
    logits = lm_head(norm(x5))

The convolution steps are 8 wide inside, the SwiGLU 12, the token vector 12. The three skip
layers are the residual linear layers the search added.

The three growth paths, each a different kind of widening, so each ends at a different size:

1. ``WideFeedForward`` (54,280 parameters, 6 actions): ``AddNeurons`` x2.0 on the SwiGLU's
   ``gate_proj`` six times, its inside 12 -> 768. This is how Experiment 020's best grown network
   (388k parameters, test loss 2.512) grew: its feed-forward inside went from about 128 to 924.
2. ``WideTokenVector`` (61,069 parameters, 2 actions): ``AddNeurons`` x1.5 on a layer that writes
   the token vector twice, 12 -> 18 -> 27. This is what the search chose in generations 0-2 of
   every Experiment 021 run, the action with by far the largest gain (report 018, Table 8: -0.20 to
   -0.29 validation loss in the generation after it).
3. ``WideConvolutions`` (69,664 parameters, 16 actions): ``AddNeurons`` x2.0 on each convolution
   step's ``c_proj`` four times, each step's inside 8 -> 128 (the skip layer between steps B and C
   grows with them). This is how Experiment 020's best small run (17k to 79k parameters, test loss
   2.774) grew: its convolution's inside went from 8 to 406.

A deeper network (a SwiGLU after every convolution, as in LFM2's blocks) is not reachable: the
duplicate of a residual step always goes right after the step it copies.

After its actions every network is initialized as a new one: every linear layer and embedding
normal with std 0.02 (the layers that write the token vector divided by the square root of their
count, as in LFM2 / GPT-2), biases zero, convolutions with torch's default, norms one. The actions'
own initialization keeps a trained network's function; on a new network a x2.0 widening would only
copy random neurons, and copies that start equal stay equal.

Training, the same for every network and as in Experiment 022: all of TinyStories, the 1,024-token
byte-level BPE tokenizer, windows of 256 tokens, 100,000 new windows an epoch, batch 128, AdamW at
0.01 without weight decay, gradient clipping at 1, one cosine to 0.0001 over 100 epochs (the length
of the grown runs), no growth. ``reference`` trains the grown network itself from scratch, to tell
the structure apart from the way it was grown.

Results: ``<network>/run.json`` and ``history.pt`` when a network has trained, ``progress.json`` and
``summary.json`` after every network, and each network's experiment board in ``<network>/board``.
A network whose ``run.json`` exists is not trained again. The first start downloads and tokenizes
TinyStories into ``experiments/data/tinystories`` (the same files as Experiments 021 and 022).

Run from the repository root (needs ``datasets`` and ``tokenizers``):

    python -u -m experiments.exp023_tinystories_target_networks
    python -u -m experiments.exp023_tinystories_target_networks --networks wide_token_vector --epochs 20

Built networks can be checked without training: ``--build-only`` prints each one's size.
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
DATA_DIR = ROOT / "experiments/data/tinystories"
OUTPUT = ROOT / "experiments/output/llm/runs/exp023_tinystories_target_networks"

VOCABULARY_SIZE = 1024
SEQUENCE_LENGTH = 256
END_OF_TEXT = "<|endoftext|>"
TOKENS_PER_PAPER_TOKEN = 1.322  # measured on the validation stories against the paper's tokenizer
SPLITS = ("train", "validation", "test")

EPOCHS = 100
EPOCH_WINDOWS = 100_000
BATCH_SIZE = 128
LEARNING_RATE = 0.01
LEARNING_RATE_FALL = 100  # the cosine ends at its start divided by this
MAX_GRADIENT_NORM = 1.0
SEED = 1

GROWN_KERNELS = (3, 3, 5, 3)  # convolution steps A, B, C, D of the grown network
GROWN_TOKEN_WIDTH, GROWN_CONVOLUTION_WIDTH, GROWN_FEED_FORWARD_WIDTH = 12, 8, 12
GROWTH_ACTIONS = gnn.Actions(shrink=False, dropout=False)  # the actions of Experiments 021 and 022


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


def tinystories_loaders(tokens: dict[str, dict[str, torch.Tensor]], seed: int) -> tuple[DataLoader, DataLoader, DataLoader]:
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


class GatedShortConvolution(nn.Module):
    """LFM2's gated short convolution, out_proj(c_proj(x) * causal_depthwise_conv(b * h_proj(x))),
    written as in Experiments 021 and 022 so the search can grow it. ``forward`` returns the step's
    output and its gate ``c_proj(x)``, which the grown network also reads elsewhere; *extra_b* is
    added to ``b_proj(x)`` (the skip layer that feeds step C)."""

    def __init__(self, token_width: int, inner_width: int, kernel_size: int) -> None:
        super().__init__()
        self.b_proj = nn.Linear(token_width, inner_width, bias=False)
        self.h_proj = nn.Linear(token_width, inner_width, bias=False)
        self.c_proj = nn.Linear(token_width, inner_width, bias=False)
        self.conv = nn.Conv1d(inner_width, inner_width, kernel_size, padding=kernel_size - 1,
                              groups=inner_width, bias=False)
        self.out_proj = nn.Linear(inner_width, token_width, bias=False)

    def forward(self, x, extra_b=None):
        b = self.b_proj(x) if extra_b is None else self.b_proj(x) + extra_b
        h = (b * self.h_proj(x)).transpose(1, 2)
        h = self.conv(h)[..., :x.shape[1]].transpose(1, 2)
        gate = self.c_proj(x)
        return self.out_proj(gate * h), gate


class SwiGLU(nn.Module):
    def __init__(self, token_width: int, inner_width: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(token_width, inner_width, bias=False)
        self.up_proj = nn.Linear(token_width, inner_width, bias=False)
        self.out_proj = nn.Linear(inner_width, token_width, bias=False)

    def forward(self, x):
        return self.out_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class InitialArchFromExp021(nn.Module):
    """The network Experiment 021's width-8 run grew, 27,064 parameters (see the module docstring).

    Four gated convolution steps A to D with the grown kernels and a SwiGLU step, each
    ``x + step(norm(x))``, and the three skip layers the search added: *skip_b* from step B's gate
    into step C's ``b`` input, *skip_out* from step B's output and *skip_c* from step A's gate, both
    added to the last residual sum.
    """

    def __init__(self) -> None:
        super().__init__()
        token, convolution, feed_forward = GROWN_TOKEN_WIDTH, GROWN_CONVOLUTION_WIDTH, GROWN_FEED_FORWARD_WIDTH
        self.embed = nn.Embedding(VOCABULARY_SIZE, token)
        self.convolution_norms = nn.ModuleList(RMSNorm(token) for _ in GROWN_KERNELS)
        self.convolutions = nn.ModuleList(GatedShortConvolution(token, convolution, kernel) for kernel in GROWN_KERNELS)
        self.feed_forward_norms = nn.ModuleList([RMSNorm(token)])
        self.feed_forwards = nn.ModuleList([SwiGLU(token, feed_forward)])
        self.skip_b = nn.Linear(convolution, convolution)
        self.skip_out = nn.Linear(token, token)
        self.skip_c = nn.Linear(convolution, token)
        self.final_norm = RMSNorm(token)
        self.lm_head = nn.Linear(token, VOCABULARY_SIZE, bias=False)
        initialize_as_new_network(self)

    def forward(self, input_ids):
        x = self.embed(input_ids)
        gates, outputs = [], []
        for index, (norm, convolution) in enumerate(zip(self.convolution_norms, self.convolutions)):
            extra_b = self.skip_b(gates[1]) if index == 2 else None  # step C reads step B's gate
            output, gate = convolution(norm(x), extra_b)
            gates.append(gate)
            outputs.append(output)
            x = x + output
        x = x + self.feed_forwards[0](self.feed_forward_norms[0](x))
        x = x + self.skip_out(outputs[1]) + self.skip_c(gates[0])
        return self.lm_head(self.final_norm(x))


def initialize_as_new_network(network: nn.Module) -> None:
    """Every linear layer and embedding normal with std 0.02, the layers that write the token vector
    (``out_proj``) divided by the square root of their count, as in LFM2 / GPT-2; biases zero;
    convolutions with torch's default; norms one."""
    modules = dict(network.named_modules())
    token_vector_writers = [name for name in modules if name.endswith("out_proj")]
    for name, module in modules.items():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            std = 0.02 / math.sqrt(len(token_vector_writers)) if name in token_vector_writers else 0.02
            nn.init.normal_(module.weight, std=std)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv1d):
            module.reset_parameters()
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)


def growingnn_action(captured, kind: str, layer: str, ratio: float):
    """The action of *kind* on *layer* with *ratio* among those the search could choose for
    *captured* now; an error when the search would not offer it."""
    for action in gnn.list_candidate_actions(captured, GROWTH_ACTIONS):
        if type(action).__name__ == kind and action.params[:2] == [layer, ratio]:
            return action
    raise ValueError(f"growingnn does not offer {kind} on {layer} x{ratio} for this network")


class GrownByActions(nn.Module):
    """``InitialArchFromExp021`` grown by the growingnn actions in *actions* (kind, layer, ratio),
    applied in order, then initialized as a new network."""

    actions: tuple[tuple[str, str, float], ...] = ()

    def __init__(self) -> None:
        super().__init__()
        base_model = gnn.capture_model(InitialArchFromExp021(), (1, SEQUENCE_LENGTH), torch.long)
        for kind, layer, ratio in self.actions:
            growingnn_action(base_model, kind, layer, ratio).execute(base_model)
        self.network = base_model.gm
        initialize_as_new_network(self.network)

    def forward(self, input_ids):
        return self.network(input_ids)


class WideFeedForward(GrownByActions):
    """The SwiGLU's inside doubled six times, 12 -> 768: 54,280 parameters."""

    actions = (("AddNeurons", "feed_forwards.0.gate_proj", 2.0),) * 6


class WideTokenVector(GrownByActions):
    """The token vector widened twice by 1.5, 12 -> 18 -> 27: 61,069 parameters."""

    actions = (("AddNeurons", "convolutions.0.out_proj", 1.5),) * 2


class WideConvolutions(GrownByActions):
    """Each convolution step's inside doubled four times, 8 -> 128: 69,664 parameters."""

    actions = tuple(("AddNeurons", f"convolutions.{step}.c_proj", 2.0)
                    for step in range(len(GROWN_KERNELS)) for _ in range(4))


NETWORKS = {
    "reference": InitialArchFromExp021,
    "wide_feed_forward": WideFeedForward,
    "wide_token_vector": WideTokenVector,
    "wide_convolutions": WideConvolutions,
}


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def context_tokens() -> int:
    """How many tokens back every network sees: the current one and what each convolution adds."""
    return 1 + sum(kernel - 1 for kernel in GROWN_KERNELS)


# Run --------------------------------------------------------------------------------------------

def gpu_description() -> dict:
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return {"gpu": None, "peak_gpu_memory_gb": None}
    return {"gpu": torch.cuda.get_device_name(0),
            "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def train_network(name: str, tokens: dict, epochs: int, folder: Path) -> dict:
    gnn.seed_all(SEED)
    model = NETWORKS[name]()
    train, val, test = tinystories_loaders(tokens, SEED)
    started = time.time()
    model, history = gnn.train_generations(
        model, train, val, test=test,
        generations=1,  # one training, no growth
        epochs=epochs,
        task=gnn.NextTokenTask(VOCABULARY_SIZE),
        criterion=nn.CrossEntropyLoss(),
        optimizer=torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0),
        max_grad_norm=MAX_GRADIENT_NORM,
        learning_rate=gnn.Cosine(start=LEARNING_RATE, end=LEARNING_RATE / LEARNING_RATE_FALL),
        board=gnn.Board(folder / "board", name=f"Experiment 023 ({name})", dataset="tinystories",
                        experiment_id=f"exp023_{name}_{epochs}ep"),
    )
    seconds = round(time.time() - started)
    torch.save(history, folder / "history.pt")
    return {
        "network": name,
        "actions": [list(action) for action in getattr(NETWORKS[name], "actions", ())],
        "epochs": epochs,
        "seed": SEED,
        "parameters": parameter_count(model),
        "context_tokens": context_tokens(),
        "final_validation_loss": history["val_loss"][-1],
        "final_validation_token_accuracy": history["val_acc"][-1],
        "final_test_loss": history["test_loss"][-1],
        "final_test_perplexity": math.exp(history["test_loss"][-1]),
        "final_test_token_accuracy": history["test_acc"][-1],
        "final_test_loss_per_paper_token": history["test_loss"][-1] * TOKENS_PER_PAPER_TOKEN,
        "seconds": seconds,
        **gpu_description(),
    }


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def log(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


class Experiment:
    """Trains the networks one at a time and publishes the progress and every finished network
    after each one."""

    def __init__(self, output: Path, networks: list[str], epochs: int) -> None:
        self.output, self.networks, self.epochs = output, networks, epochs
        self.started = time.time()
        self.results: dict[str, dict] = {}

    def run(self) -> None:
        tokens = None
        for name in self.networks:
            folder = self.output / name
            if (folder / "run.json").is_file():
                log(f"REUSE {name}: already trained")
                self.results[name] = json.loads((folder / "run.json").read_text(encoding="utf-8"))
                continue
            tokens = tokens or tinystories_tokens()
            self.publish("running", running=name)
            log(f"START {name}: {self.epochs} epochs")
            result = train_network(name, tokens, self.epochs, folder)
            write_json(folder / "run.json", result)
            self.results[name] = result
            log(f"DONE {name}: validation loss {result['final_validation_loss']:.4f}, test loss "
                f"{result['final_test_loss']:.4f}, {result['parameters']:,} parameters, "
                f"{result['seconds'] / 60:.0f} minutes, GPU {result['gpu']}, peak GPU memory "
                f"{result['peak_gpu_memory_gb']} GB")
            self.publish("running")

    def publish(self, status: str, running: str | None = None) -> None:
        progress = {"status": status, "done": len(self.results), "total": len(self.networks), "running": running,
                    "started_at": datetime.fromtimestamp(self.started).isoformat(timespec="seconds"),
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                    "elapsed_seconds": round(time.time() - self.started)}
        write_json(self.output / "progress.json", progress)
        write_json(self.output / "summary.json", {**progress, "epochs": self.epochs, "networks": self.results})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--networks", nargs="+", choices=list(NETWORKS), default=list(NETWORKS))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--build-only", action="store_true", help="build each network, print its size, train nothing")
    args = parser.parse_args()
    if args.build_only:
        for name in args.networks:
            log(f"{name}: {parameter_count(NETWORKS[name]()):,} parameters")
        return
    experiment = Experiment(args.output, args.networks, args.epochs)
    status = "failed"
    try:
        experiment.run()
        status = "complete"
    finally:
        experiment.publish(status)


if __name__ == "__main__":
    main()
