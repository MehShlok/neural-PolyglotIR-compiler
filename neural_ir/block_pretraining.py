"""Causal line-continuation pretraining with a matched block-structure ablation."""
import copy
import argparse
import hashlib
import json

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from .diagnose_paths import evaluate
from .fresh_project_paths import features
from .pretrain_paths import BUCKETS, LABELS, ROOT, MaskedModel, functions, tokens


def causal_context(ts, index):
    line = ts[index][1]
    previous = [token for token, _ in ts[max(0, index-12):index]]
    current = [token for token, at in ts[index:index+12] if at == line]
    words = ["<PAD>"] * (12-len(previous)) + previous + current + ["<PAD>"] * (12-len(current))
    return [1 + int.from_bytes(hashlib.sha256(w.encode()).digest()[:4], "little") % (BUCKETS-1) for w in words]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="outputs/fresh-project-paths.json")
    parser.add_argument("--output", default="outputs/block-pretraining.json")
    parser.add_argument("--no-demo", action="store_true")
    parser.add_argument("--continuation", action="store_true", help="Predict first subsequent same-or-lower-indent line and its distance bucket")
    args = parser.parse_args()
    torch.set_num_threads(4)
    records = json.loads((ROOT / "outputs/source-corpus-manifest.json").read_text())["records"]
    fresh = json.loads((ROOT / args.manifest).read_text())
    train_records = [r for r in records if r["split"] == "train" and r["language"] == "Python"]
    graphs = {"train": [], "test": []}
    demo = []
    x, labels, indents = [], [], []
    for split, selected in (("train", train_records), ("test", fresh["files"])):
        for record in selected:
            data = (ROOT / "outputs/source-corpus" / record["project"] / record["path"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == record["sha256"]
            text = data.decode("utf-8")
            lines = text.splitlines()
            ts = tokens(text, "Python")
            starts = [i for i, (_, line) in enumerate(ts) if i == 0 or line != ts[i-1][1]]
            if split == "train":
                for i, j in zip(starts, starts[1:]):
                    distance = 1
                    if args.continuation:
                        current_col = len(lines[ts[i][1]-1])-len(lines[ts[i][1]-1].lstrip())
                        candidates = [k for k in starts if k > i and
                                      len(lines[ts[k][1]-1])-len(lines[ts[k][1]-1].lstrip()) <= current_col]
                        if not candidates:
                            continue
                        j = candidates[0]
                        distance = ts[j][1]-ts[i][1]
                    x.append(causal_context(ts, i))
                    word = ts[j][0]
                    labels.append(LABELS.index(word) if word in LABELS else len(LABELS))
                    cols = [len(lines[ts[k][1]-1]) - len(lines[ts[k][1]-1].lstrip()) for k in (i, j)]
                    indents.append((0 if distance == 1 else 1 if distance <= 5 else 2)
                                   if args.continuation else int(np.sign(cols[1]-cols[0])) + 1)
            for encoded, graph, nodes in functions(text, ts, include_nodes=True):
                contexts = [causal_context(ts, next(i for i, (_, line) in enumerate(ts) if line == n.lineno)) for n in nodes]
                contexts.append(encoded[-1])
                graphs[split].append((contexts, graph, nodes, lines))
                if split == "test":
                    demo.append({"path": record["path"], "commit": record["commit"],
                                 "line": nodes[0].lineno,
                                 "statements": [{"line": n.lineno, "text": lines[n.lineno-1].strip()}
                                                for n in nodes] + [{"line": None, "text": "Exit"}],
                                 "edges": [{"source": src, "arm": arm, "reference": dst}
                                           for (src, arm), dst in graph.items()], "predictions": {}})
    x, labels, indents = torch.tensor(x), torch.tensor(labels), torch.tensor(indents)
    report = {"training_lines": len(x), "functions": {k: len(v) for k, v in graphs.items()},
              "evaluation_manifest": args.manifest,
              "objective": ("Predict next same-or-lower-indent line keyword and distance bucket from local causal tokens. No CFG pretraining labels."
                            if args.continuation else "Predict next lexical line leading keyword and optionally indentation-change sign from previous/current-line tokens only. No CFG pretraining labels."),
              "evaluation": "Pinned project static CFG test. AST boundaries and supervised probe labels supplied. Native execution untested.",
              "results": {}, "losses": {}}
    for seed in (7, 19, 31):
        torch.manual_seed(seed)
        initial = MaskedModel()
        for name in ("structural", "random", "next_keyword", "joint_block", "shuffled_indent"):
            encoder = copy.deepcopy(initial)
            torch.manual_seed(seed + 100)
            keyword = torch.nn.Linear(64, len(LABELS)+1)
            indentation = torch.nn.Linear(64, 3)
            optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(keyword.parameters()) + list(indentation.parameters()), lr=0.002)
            order = torch.randperm(len(indents))
            target_indent = indents[order] if name == "shuffled_indent" else indents
            losses = []
            if name not in ("structural", "random"):
                for epoch in range(8):
                    total = 0.0
                    for batch in torch.randperm(len(labels)).split(128):
                        optimizer.zero_grad()
                        hidden = encoder.network[:3](encoder.embedding(x[batch]))
                        loss = torch.nn.functional.cross_entropy(keyword(hidden), labels[batch])
                        if name != "next_keyword":
                            loss = loss + torch.nn.functional.cross_entropy(indentation(hidden), target_indent[batch])
                        loss.backward()
                        optimizer.step()
                        total += float(loss.detach()) * len(batch)
                    losses.append(total / len(labels))
            train = features(graphs["train"], encoder, structural_only=name == "structural")
            test = features(graphs["test"], encoder, structural_only=name == "structural")
            probe = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7, l2_regularization=1, random_state=7)
            probe.fit(train[0], train[1])
            scores = probe.predict_proba(test[0])[:, 1]
            result = evaluate(scores, test)
            start = 0
            for item, end in zip(demo, test[3]):
                item["predictions"][f"{name}_{seed}"] = [int(scores[a:b].argmax())
                                                        for a, b, _, _, _ in test[2][start:end]]
                start = end
            report["results"][f"{name}_{seed}"] = result
            report["losses"][f"{name}_{seed}"] = losses
            print(seed, name, result, flush=True)
    (ROOT / args.output).write_text(json.dumps(report, indent=2) + "\n")
    if not args.no_demo:
        (ROOT / "docs/path-data.js").write_text("window.pathData = " + json.dumps(demo) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
