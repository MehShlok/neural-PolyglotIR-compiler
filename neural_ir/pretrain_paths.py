"""Frozen source-pretraining ablation on a restricted real Python CFG task."""
import ast
import copy
import hashlib
import io
import json
import re
import tokenize

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .composition_model import ROOT
from .masked_control import BUCKETS, LABELS, WINDOW, MaskedModel


def tokens(text, language):
    if language == "Python":
        return [(t.string, t.start[0]) for t in tokenize.generate_tokens(io.StringIO(text).readline)
                if t.type not in (tokenize.COMMENT, tokenize.STRING, tokenize.ENCODING,
                                   tokenize.ENDMARKER, tokenize.NL, tokenize.NEWLINE,
                                   tokenize.INDENT, tokenize.DEDENT)]
    # Preserve line positions while removing Java comments and literal contents.
    pattern = r'//[^\n]*|/\*[\s\S]*?\*/|"""[\s\S]*?"""|"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\x27\\])*\x27'
    text = re.sub(pattern, lambda m: "\n" * m.group().count("\n") + " ", text)
    return [(m.group(), text.count("\n", 0, m.start()) + 1)
            for m in re.finditer(r"[A-Za-z_]\w*|\d+|[^\s\w]", text)]


def context(ts, index):
    result = []
    for offset in range(-WINDOW, WINDOW + 1):
        if offset:
            j = index + offset
            token = ts[j][0] if 0 <= j < len(ts) else "<PAD>"
            result.append(1 + int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "little") % (BUCKETS - 1))
    return result


def functions(text, ts, include_nodes=False, remove_docstrings=False):
    """Static scoring subset: ordinary exits, if/else, while; no exceptions/calls semantics."""
    allowed = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Return, ast.If, ast.While, ast.Pass)
    for fn in ast.walk(ast.parse(text)):
        if not isinstance(fn, ast.FunctionDef):
            continue
        if (remove_docstrings and fn.body and isinstance(fn.body[0], ast.Expr)
                and isinstance(fn.body[0].value, ast.Constant)
                and isinstance(fn.body[0].value.value, str)):
            fn = copy.copy(fn)
            fn.body = fn.body[1:]
        statements = [n for n in ast.walk(fn) if isinstance(n, ast.stmt) and n is not fn]
        if not 4 <= len(statements) <= 35 or any(not isinstance(n, allowed) for n in statements):
            continue
        if not any(isinstance(n, (ast.If, ast.While)) for n in statements):
            continue
        if any(isinstance(n, ast.While) and n.orelse for n in statements):
            continue
        nodes = sorted(statements, key=lambda n: (n.lineno, n.col_offset))
        visible_lines = {line for _, line in ts}
        if any(n.lineno not in visible_lines for n in nodes):
            continue
        ids = {id(n): i for i, n in enumerate(nodes)}
        graph = {}
        def wire(suite, follow):
            for node in reversed(suite):
                pc = ids[id(node)]
                if isinstance(node, (ast.If, ast.While)):
                    graph[pc, 0] = wire(node.body, pc if isinstance(node, ast.While) else follow)
                    graph[pc, 1] = wire(node.orelse, follow)
                else:
                    graph[pc, 0] = len(nodes) if isinstance(node, ast.Return) else follow
                follow = pc
            return follow
        wire(fn.body, len(nodes))
        encoded = [context(ts, next(i for i, (_, line) in enumerate(ts) if line == n.lineno)) for n in nodes]
        encoded.append([1] * (WINDOW * 2))
        yield (encoded, graph, nodes) if include_nodes else (encoded, graph)


def main():
    torch.set_num_threads(4)
    records = json.loads((ROOT / "outputs/source-corpus-manifest.json").read_text())["records"]
    masked_x, masked_y = [], []
    graphs = {"train": [], "test": []}
    for record in records:
        text = (ROOT / "outputs/source-corpus" / record["project"] / record["path"]).read_text(encoding="utf-8")
        ts = tokens(text, record["language"])
        if record["split"] == "train":
            for i, (token, _) in enumerate(ts):
                if token in LABELS:
                    masked_x.append(context(ts, i))
                    masked_y.append(LABELS.index(token))
        if record["language"] == "Python":
            graphs[record["split"]].extend(functions(text, ts))
    x, y = torch.tensor(masked_x), torch.tensor(masked_y)
    report = {"pretrain_examples": len(y), "functions": {k: len(v) for k, v in graphs.items()},
              "scope": "Static Python normal-flow edges only; AST supplies scoring/training labels and candidate statements. No native execution scoring.",
              "results": {}}
    next_correct = sum(dst == src + 1 for _, graph in graphs["test"] for (src, _), dst in graph.items())
    total_edges = sum(len(graph) for _, graph in graphs["test"])
    report["results"]["next_statement"] = {"correct_edges": next_correct, "edges": total_edges,
                                           "accuracy": round(next_correct / total_edges, 4)}
    for seed in (7, 19, 31):
        torch.manual_seed(seed)
        model = MaskedModel()
        random_model = copy.deepcopy(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        for epoch in range(8):
            for batch in torch.randperm(len(y)).split(128):
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(model(x[batch]), y[batch])
                loss.backward()
                optimizer.step()
        for name, encoder in (("random", random_model), ("pretrained", model)):
            datasets = {}
            for split, examples in graphs.items():
                features, targets, spans = [], [], []
                for encoded, graph in examples:
                    with torch.no_grad():
                        hidden = encoder.network[:3](encoder.embedding(torch.tensor(encoded))).numpy()
                    for (src, arm), dst in graph.items():
                        start = len(features)
                        for candidate in range(len(encoded)):
                            features.append(np.concatenate((hidden[src], hidden[candidate],
                                                            abs(hidden[src] - hidden[candidate]),
                                                            hidden[src] * hidden[candidate],
                                                            [arm, candidate-src, candidate == len(encoded)-1])))
                            targets.append(candidate == dst)
                        spans.append((start, len(features), dst))
                datasets[split] = (np.array(features), np.array(targets), spans)
            train, test = datasets["train"], datasets["test"]
            scaler = StandardScaler().fit(train[0])
            probe = LogisticRegression(max_iter=400, class_weight="balanced").fit(scaler.transform(train[0]), train[1])
            scores = probe.predict_proba(scaler.transform(test[0]))[:, 1]
            correct = [int(scores[a:b].argmax() == dst) for a, b, dst in test[2]]
            result = {"correct_edges": sum(correct), "edges": len(correct),
                      "accuracy": round(float(np.mean(correct)), 4)}
            report["results"][f"{name}_{seed}"] = result
            print(seed, name, result, flush=True)
    (ROOT / "outputs/pretrain-paths.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
