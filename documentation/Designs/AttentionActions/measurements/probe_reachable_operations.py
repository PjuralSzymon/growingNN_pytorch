"""Which operations can the growth actions ever put into a network, and which do real language
models use?

Three measurements, all through the public API, on the CPU, without training:

1. Closure. Start from a minimal network (an input layer and an output layer), apply random
   growth actions for many steps, and collect every kind of operation that ever appears in the
   graph. An operation that never appears cannot be reached by the search either, because the
   search chooses among the same candidates.
2. Context. After every action, change one input token at a time and see which earlier tokens
   the last output position depends on.
3. Census. Build tiny random-weight versions of real architectures from their Hugging Face
   configuration classes (nothing is downloaded), read them the same way, and list their
   operations. The difference with 1 is what no action can create.

The results and what they mean: documentation/notes/TODOs/analysis-action-types-attention.md.
An architecture that the installed ``transformers`` does not know is recorded with an error and
skipped. From the repository root:

    $env:PYTHONPATH = "."; python scripts/probe_reachable_operations.py --output documentation/notes/TODOs/analysis-action-types-attention-probe.json
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from collections import Counter, defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

import growingnn as gnn

VOCABULARY = 32
POSITIONS = 16
WIDTH = 8


# Start networks -----------------------------------------------------------------------------------

class TokensInOut(nn.Module):
    """A language model with an input layer and an output layer only."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCABULARY, WIDTH)
        self.lm_head = nn.Linear(WIDTH, VOCABULARY, bias=False)

    def forward(self, input_ids):
        return self.lm_head(self.embed(input_ids))


class TokensHiddenLinear(nn.Module):
    """The same with one hidden linear layer, so that residual actions have a layer to end in."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCABULARY, WIDTH)
        self.hidden = nn.Linear(WIDTH, WIDTH)
        self.lm_head = nn.Linear(WIDTH, VOCABULARY, bias=False)

    def forward(self, input_ids):
        return self.lm_head(self.hidden(self.embed(input_ids)))


class DenseInOut(nn.Module):
    """A classifier of vectors with an input layer and an output layer only."""

    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(12, WIDTH)
        self.last = nn.Linear(WIDTH, 5)

    def forward(self, x):
        return self.last(self.first(x))


class ImageInOut(nn.Module):
    """An image classifier with one convolution and an output layer."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, WIDTH, 3, padding=1)
        self.head = nn.Linear(WIDTH, 5)

    def forward(self, x):
        return self.head(F.adaptive_avg_pool2d(self.conv(x), 1).flatten(1))


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class ShortConvolutionStart(nn.Module):
    """The start of the TinyStories experiments (Experiment 021 `width4`): one gated causal
    convolution step and one gated feed-forward step on a residual stream. No attention."""

    def __init__(self, width: int = 4, kernel: int = 3) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCABULARY, width)
        self.norm_1, self.norm_2, self.final_norm = RMSNorm(width), RMSNorm(width), RMSNorm(width)
        self.b_proj = nn.Linear(width, width, bias=False)
        self.c_proj = nn.Linear(width, width, bias=False)
        self.h_proj = nn.Linear(width, width, bias=False)
        self.conv = nn.Conv1d(width, width, kernel, padding=kernel - 1, groups=width, bias=False)
        self.conv_out = nn.Linear(width, width, bias=False)
        self.gate_proj = nn.Linear(width, width, bias=False)
        self.up_proj = nn.Linear(width, width, bias=False)
        self.mlp_out = nn.Linear(width, width, bias=False)
        self.lm_head = nn.Linear(width, VOCABULARY, bias=False)

    def forward(self, input_ids):
        x = self.embed(input_ids)
        n = self.norm_1(x)
        h = (self.b_proj(n) * self.h_proj(n)).transpose(1, 2)
        h = self.conv(h)[..., :n.shape[1]].transpose(1, 2)
        x = x + self.conv_out(self.c_proj(n) * h)
        n = self.norm_2(x)
        x = x + self.mlp_out(F.silu(self.gate_proj(n)) * self.up_proj(n))
        return self.lm_head(self.final_norm(x))


IN_OUT_TOKENS = "tokens: embedding -> output layer"
STARTS = {
    IN_OUT_TOKENS: (TokensInOut, (1, POSITIONS), torch.long),
    "tokens: embedding -> linear -> output layer": (TokensHiddenLinear, (1, POSITIONS), torch.long),
    "vectors: linear -> output layer": (DenseInOut, (1, 12), torch.float32),
    "images: convolution -> output layer": (ImageInOut, (1, 3, 8, 8), torch.float32),
    "tokens: Experiment 021 start (short convolution + feed-forward)": (ShortConvolutionStart, (1, POSITIONS), torch.long),
}


# Reading a graph ----------------------------------------------------------------------------------

def operation_name(node) -> str:
    if node.op == "call_module":
        return "module"
    target = node.target
    if isinstance(target, str):
        return target
    name = getattr(target, "__name__", None) or str(target)
    return name.replace("aten.", "").split(".")[0]


def operations(graph_module) -> Counter:
    """Every operation of the graph by kind. A module is named by its class. An operation with
    two or more inputs that are computed from the model input (not parameters or constants) gets
    "of N activations" added: that is a merge of branches, not a scaling by a constant."""
    from_input: dict = {}
    found: Counter = Counter()
    for node in graph_module.graph.nodes:
        if node.op == "placeholder":
            from_input[node] = True
            continue
        activations = [arg for arg in node.all_input_nodes if from_input.get(arg, False)]
        # A size read from a tensor is a number, not an activation.
        from_input[node] = bool(activations) and operation_name(node) != "sym_size"
        if node.op not in ("call_function", "call_method", "call_module") or not activations:
            continue
        if node.op == "call_module":
            name = type(graph_module.get_submodule(str(node.target))).__name__
        else:
            name = operation_name(node)
        distinct = len({id(arg) for arg in activations})
        if distinct > 1 and name in ("add", "nary_add"):
            name = "sum of branches"
        elif distinct > 1:
            name += f" of {distinct} activations"
        found[name] += 1
    return found


ACTIVATION_FUNCTIONS = {"relu", "gelu", "silu", "tanh", "sigmoid", "softplus", "log_sigmoid", "ReLU", "GELU", "SiLU",
                        "Sigmoid", "Tanh", "SiLUActivation", "GELUTanh", "NewGELUActivation", "GELUActivation"}
LAYERS_WITH_WEIGHTS = {"Linear", "linear", "Conv1D", "Embedding", "embedding", "Conv1d", "Conv2d", "conv1d", "conv2d"}
KINDS = (
    "layer with weights", "sum of branches", "norm", "dropout", "activation function", "product of two branches",
    "convolution over positions", "attention", "loop over positions",
)


def kinds(found: dict) -> list[str]:
    """The kinds of operation among *found* (operation name -> count). Shape changes (view,
    transpose, slice, ...) and arithmetic with constants are not a kind of their own."""
    names = set(found)
    present = {
        "layer with weights": bool(names & LAYERS_WITH_WEIGHTS),
        "sum of branches": "sum of branches" in names,
        "norm": any(name.endswith("Norm") or name.startswith("BatchNorm") for name in names),
        "dropout": any(name.lower().startswith("dropout") for name in names),
        "activation function": bool(names & ACTIVATION_FUNCTIONS),
        "product of two branches": "mul of 2 activations" in names,
        "convolution over positions": bool(names & {"Conv1d", "conv1d"}),
        "attention": any(name.startswith("scaled_dot_product_attention") for name in names) or "softmax" in names,
        # A Python loop over the positions is recorded as one copy of its body per position.
        "loop over positions": found.get("select", 0) >= POSITIONS,
    }
    return [kind for kind in KINDS if present[kind]]


def context_of_last_position(graph_module, input_shape, seed: int = 0) -> int | None:
    """How many input tokens the last output position depends on (itself included), measured by
    changing one token at a time. None for inputs that are not token ids."""
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, VOCABULARY, (2, *input_shape[1:]), generator=generator)
    graph_module.eval()
    with torch.no_grad():
        reference = graph_module(tokens)
        seen = 0
        for position in range(tokens.shape[1]):
            changed = tokens.clone()
            changed[:, position] = (changed[:, position] + 1 + position) % VOCABULARY
            difference = (graph_module(changed)[:, -1] - reference[:, -1]).abs().max().item()
            seen += difference > 1e-7
    return seen


def with_random_weights(graph_module, seed: int = 0):
    """A copy with every parameter drawn at random. Growth actions start new weights at zero or
    as an identity, so what a structure can compute shows only after its weights moved."""
    copied = copy.deepcopy(graph_module)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in copied.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
    return copied


def distance_from_affine(graph_module, input_shape, seed: int = 0) -> float:
    """0 for a network that computes weights @ input + bias in evaluation mode: the largest
    value of f(a + b) - f(a) - f(b) + f(0), divided by the largest output."""
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn((2, *input_shape[1:]), generator=generator)
    b = torch.randn((2, *input_shape[1:]), generator=generator)
    graph_module.eval()
    with torch.no_grad():
        difference = graph_module(a + b) - graph_module(a) - graph_module(b) + graph_module(torch.zeros_like(a))
        return (difference.abs().max() / graph_module(a + b).abs().max().clamp_min(1e-12)).item()


def example_input(input_shape, dtype, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    if dtype == torch.long:
        return torch.randint(0, VOCABULARY, (2, *input_shape[1:]), generator=generator)
    return torch.randn((2, *input_shape[1:]), generator=generator)


def parameter_count(graph_module) -> int:
    return sum(parameter.numel() for parameter in graph_module.parameters())


# Measurement 1 and 2: random growth -------------------------------------------------------------

def action_kind(action) -> str:
    name = type(action).__name__
    if name in ("WidenConv", "ResidualBlockAction"):
        kind = action.params[1] if name == "WidenConv" else action.params[0]
        return f"{name}:{kind}"
    if name == "AddSeqConvLayer" and len(action.params) > 5 and action.params[5]:
        return f"{name}:with BatchNorm and ReLU"
    return name


def grow_at_random(start: str, walks: int, steps: int, seed: int) -> dict:
    create, input_shape, dtype = STARTS[start]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    first = gnn.capture_model(create().eval(), input_shape, dtype)
    is_tokens = dtype == torch.long
    result = {
        "start_operations": dict(operations(first.gm)),
        "start_kinds": kinds(operations(first.gm)),
        "start_parameters": parameter_count(first.gm),
        "start_context": context_of_last_position(first.gm, input_shape) if is_tokens else None,
    }
    ever: Counter = Counter()
    offered: Counter = Counter()
    applied: Counter = Counter()
    failed: Counter = Counter()
    contexts: list[int] = []
    structure_contexts: list[int] = []
    affine_distances: list[float] = []
    sizes: list[int] = []
    for _ in range(walks):
        captured = copy.deepcopy(first)
        for _ in range(steps):
            by_kind = defaultdict(list)
            for action in gnn.list_candidate_actions(captured, gnn.Actions(shrink=False, dropout=True)):
                by_kind[action_kind(action)].append(action)
            if not by_kind:
                break
            for kind, actions in by_kind.items():
                offered[kind] = max(offered[kind], len(actions))
            kind = rng.choice(sorted(by_kind))
            action = rng.choice(by_kind[kind])
            before = copy.deepcopy(captured)
            try:
                action.execute(captured)
                with torch.no_grad():
                    captured.gm.eval()(example_input(input_shape, dtype))
            except Exception as error:  # an action that fails is recorded and the walk goes on
                failed[f"{kind}: {type(error).__name__}: {str(error)[:160]}"] += 1
                captured = before
                continue
            applied[kind] += 1
            ever.update(operations(captured.gm).keys())
            if is_tokens:
                contexts.append(context_of_last_position(captured.gm, input_shape))
        sizes.append(parameter_count(captured.gm))
        randomized = with_random_weights(captured.gm)
        if is_tokens:
            structure_contexts.append(context_of_last_position(randomized, input_shape))
        else:
            affine_distances.append(distance_from_affine(randomized, input_shape))
    result.update({
        "operations_ever_seen": sorted(ever),
        "action_kinds_offered_most_at_once": dict(offered),
        "actions_applied": dict(applied),
        "actions_failed": dict(failed),
        "kinds_ever_seen": kinds(dict.fromkeys(ever, 1) | result["start_operations"]),
        "largest_context": max(contexts) if contexts else None,
        "largest_context_with_random_weights": max(structure_contexts) if structure_contexts else None,
        "distance_from_affine_with_random_weights": sorted(affine_distances),
        "parameters_at_the_end": sorted(sizes),
    })
    return result


# Measurement 3: real architectures --------------------------------------------------------------

_TINY = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
             num_key_value_heads=2, head_dim=8, vocab_size=VOCABULARY, max_position_embeddings=64,
             pad_token_id=0, bos_token_id=1, eos_token_id=2)
ARCHITECTURES = {
    "gpt2": dict(n_layer=2, n_embd=32, n_head=4, n_positions=64, vocab_size=VOCABULARY,
                 bos_token_id=1, eos_token_id=2),
    "llama": _TINY,
    "mistral": _TINY,
    "phi3": _TINY,
    "qwen2": _TINY,
    "qwen3": _TINY,
    "gemma2": dict(_TINY, sliding_window=8),
    "gemma3_text": dict(_TINY, sliding_window=8),
    "lfm2": dict(_TINY, layer_types=["conv", "full_attention"], block_dim=32, block_ff_dim=64),
    "lfm3": dict(_TINY, layer_types=["conv", "full_attention"]),
    "qwen3_5_text": dict(_TINY, layer_types=["linear_attention", "full_attention"],
                         linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
                         linear_value_head_dim=8, linear_conv_kernel_dim=4),
    "gemma4_text": dict(_TINY, sliding_window=8),
    # Recurrent families, for comparison: their loop over the positions is read as one copy of
    # the loop body per position.
    "mamba": dict(hidden_size=32, num_hidden_layers=2, vocab_size=VOCABULARY, state_size=4,
                  pad_token_id=0, bos_token_id=1, eos_token_id=2),
    "xlstm": dict(hidden_size=32, num_blocks=2, num_heads=4, vocab_size=VOCABULARY,
                  pad_token_id=0, bos_token_id=1, eos_token_id=2),
    "rwkv": dict(hidden_size=32, num_hidden_layers=2, vocab_size=VOCABULARY, attention_hidden_size=32,
                 intermediate_size=64, context_length=64),
}


class TokensToLogits(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids=input_ids, use_cache=False).logits


def census(kind: str) -> dict:
    import transformers
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    if kind not in CONFIG_MAPPING_NAMES:
        return {"error": f"transformers {transformers.__version__} does not know {kind}"}
    try:
        torch.manual_seed(0)
        config = transformers.AutoConfig.for_model(kind, **ARCHITECTURES[kind])
        model = TokensToLogits(transformers.AutoModelForCausalLM.from_config(config)).eval()
        captured = gnn.capture_model(model, (1, POSITIONS), torch.long)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {str(error)[:300]}"}
    candidates = Counter(action_kind(action) for action in
                         gnn.list_candidate_actions(captured, gnn.Actions(shrink=False, dropout=False)))
    return {
        "kinds": kinds(operations(captured.gm)),
        "operations": dict(operations(captured.gm)),
        "parameters": parameter_count(captured.gm),
        "context": context_of_last_position(captured.gm, (1, POSITIONS)),
        "growth_candidates": dict(candidates),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--walks", type=int, default=12)
    parser.add_argument("--steps", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="probe_results.json")
    parser.add_argument("--skip-census", action="store_true")
    arguments = parser.parse_args()

    results = {"closure": {}, "census": {}}
    for start in STARTS:
        print(f"growing at random: {start}", flush=True)
        results["closure"][start] = grow_at_random(start, arguments.walks, arguments.steps, arguments.seed)
    if not arguments.skip_census:
        reachable = set(results["closure"][IN_OUT_TOKENS]["operations_ever_seen"])
        reachable.update(results["closure"][IN_OUT_TOKENS]["start_operations"])
        reachable_kinds = results["closure"][IN_OUT_TOKENS]["kinds_ever_seen"]
        for kind in ARCHITECTURES:
            print(f"reading: {kind}", flush=True)
            read = census(kind)
            if "operations" in read:
                read["operations_no_action_creates"] = sorted(set(read["operations"]) - reachable)
                read["kinds_no_action_creates"] = [kind for kind in read["kinds"] if kind not in reachable_kinds]
            results["census"][kind] = read
    with open(arguments.output, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, sort_keys=True)
    print(f"written: {arguments.output}")


if __name__ == "__main__":
    main()
