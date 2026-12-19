"""Matched positional-feature ablation for the real-source frozen path probe."""
import copy
import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .pretrain_paths import ROOT, LABELS, MaskedModel, context, functions, tokens


def dataset(examples, encoder, improved=False, position_only=False):
    features, labels, queries, ends = [], [], [], []
    for encoded, graph in examples:
        with torch.no_grad():
            hidden = encoder.network[:3](encoder.embedding(torch.tensor(encoded))).numpy()
        for (src, arm), dst in graph.items():
            start = len(features)
            for candidate in range(len(encoded)):
                delta = candidate - src
                position = [arm, delta, candidate == len(encoded) - 1]
                if improved:
                    position += [abs(delta), delta == 1, delta == 0, delta < 0]
                values = position if position_only else np.concatenate((
                    hidden[src], hidden[candidate], abs(hidden[src] - hidden[candidate]),
                    hidden[src] * hidden[candidate], position))
                features.append(values)
                labels.append(candidate == dst)
            queries.append((start, len(features), dst, src, arm))
        ends.append(len(queries))
    return np.asarray(features), np.asarray(labels), queries, ends


def evaluate(scores, data):
    correct, nonnext, branches = [], [], []
    for start, end, dst, src, arm in data[2]:
        ok = int(scores[start:end].argmax() == dst)
        correct.append(ok)
        if dst != src + 1:
            nonnext.append(ok)
        if arm == 1:
            branches.append(ok)
    start = 0
    exact = 0
    for end in data[3]:
        exact += int(all(correct[start:end]))
        start = end
    return {"correct_edges": sum(correct), "edges": len(correct),
            "nonnext_correct": sum(nonnext), "nonnext_edges": len(nonnext),
            "false_arm_correct": sum(branches), "false_arm_edges": len(branches),
            "exact_graphs": exact, "graphs": len(data[3])}


def main():
    torch.set_num_threads(4)
    records = json.loads((ROOT / "outputs/source-corpus-manifest.json").read_text())["records"]
    graphs = {"train": [], "test": []}
    masked_x, masked_y = [], []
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
    report = {"scope": "Reused restricted Python evaluation set for diagnosis; static AST edge supervision, no native trace scoring.",
              "functions": {k: len(v) for k, v in graphs.items()}, "results": {}}
    for seed in (7, 19, 31):
        torch.manual_seed(seed)
        pretrained = MaskedModel()
        random = copy.deepcopy(pretrained)
        optimizer = torch.optim.AdamW(pretrained.parameters(), lr=0.002)
        for epoch in range(8):
            for batch in torch.randperm(len(y)).split(128):
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(pretrained(x[batch]), y[batch])
                loss.backward()
                optimizer.step()
        arms = (("random_original", random, False, False),
                ("pretrained_original", pretrained, False, False),
                ("position_only", random, True, True),
                ("random_position", random, True, False),
                ("pretrained_position", pretrained, True, False))
        for name, encoder, improved, position_only in arms:
            train = dataset(graphs["train"], encoder, improved, position_only)
            test = dataset(graphs["test"], encoder, improved, position_only)
            scaler = StandardScaler().fit(train[0])
            probe = LogisticRegression(max_iter=400, class_weight="balanced").fit(scaler.transform(train[0]), train[1])
            scores = probe.predict_proba(scaler.transform(test[0]))[:, 1]
            result = evaluate(scores, test)
            report["results"][f"{name}_{seed}"] = result
            print(seed, name, result, flush=True)
    (ROOT / "outputs/path-diagnosis.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
