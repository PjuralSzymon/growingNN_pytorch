import copy, random, sys
import torch, torch.nn as nn
import growingnn as gnn
sys.path.insert(0, "documentation/designs/AttentionActions/measurements")
import probe_reachable_operations as probe

LAYERS = (nn.Linear, nn.Conv1d, nn.Conv2d)
PASS = (nn.Dropout, nn.Dropout2d)
SHAPE = {"transpose", "reshape", "view", "permute", "flatten", "contiguous", "slice", "getitem", "unsqueeze", "squeeze"}

def module_of(gm, node):
    if node.op != "call_module":
        return None
    try:
        return gm.get_submodule(str(node.target))
    except AttributeError:
        return None

def is_layer(gm, node):
    m = module_of(gm, node)
    return isinstance(m, LAYERS) or type(m).__name__ == "Conv1D"

def readers_through_shapes(gm, node):
    found, stack, seen = [], list(node.users), set()
    while stack:
        user = stack.pop()
        if user in seen:
            continue
        seen.add(user)
        m = module_of(gm, user)
        if isinstance(m, PASS) or (user.op in ("call_function", "call_method") and probe.operation_name(user) in SHAPE and len(user.all_input_nodes) == 1):
            stack.extend(user.users)
        else:
            found.append(user)
    return found

def count(gm):
    layers = [n for n in gm.graph.nodes if is_layer(gm, n)]
    weighted = [n for n in gm.graph.nodes if n.op == "call_module" and (is_layer(gm, n) or isinstance(module_of(gm, n), nn.Embedding))]
    seams = 0
    for layer in layers:
        readers = readers_through_shapes(gm, layer)
        if readers and all(is_layer(gm, r) for r in readers):
            seams += 1
    return len(weighted), seams

def report(name, gm):
    layers, seams = count(gm)
    print(f"{name:55s} layers {layers:3d} | every place x 5 kinds {layers * 5:4d} | rule {seams:3d}")

torch.manual_seed(0); rng = random.Random(0)
for name, (create, shape, dtype) in probe.STARTS.items():
    first = gnn.capture_model(create().eval(), shape, dtype)
    report("START " + name[:48], first.gm)
    totals = []
    for walk in range(10):
        captured = copy.deepcopy(first)
        for step in range(12):
            by_kind = {}
            for action in gnn.list_candidate_actions(captured, gnn.Actions(shrink=False, dropout=False)):
                by_kind.setdefault(probe.action_kind(action), []).append(action)
            action = rng.choice(by_kind[rng.choice(sorted(by_kind))])
            action.execute(captured)
        layers, seams = count(captured.gm)
        pool = len(gnn.list_candidate_actions(captured, gnn.Actions(shrink=False, dropout=False)))
        totals.append((layers, layers * 5, seams, pool))
    totals.sort()
    print("   after 12 random actions (10 walks): layers", [t[0] for t in totals], "| every place", [t[1] for t in totals], "| rule", [t[2] for t in totals], "| today's pool", [t[3] for t in totals])
import transformers
for kind in ("gpt2", "llama", "qwen3", "gemma3_text", "lfm2"):
    config = transformers.AutoConfig.for_model(kind, **probe.ARCHITECTURES[kind])
    model = probe.TokensToLogits(transformers.AutoModelForCausalLM.from_config(config)).eval()
    captured = gnn.capture_model(model, (1, probe.POSITIONS), torch.long)
    report("HF " + kind, captured.gm)
