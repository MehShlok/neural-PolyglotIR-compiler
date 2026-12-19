"""Confirm structural path probes on a fresh pinned Python project."""
import copy
import hashlib
import json

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from .build_real_corpus import fetch
from .diagnose_paths import evaluate
from .pretrain_paths import BUCKETS, LABELS, ROOT, MaskedModel, context, functions, tokens


PROJECT = "urllib3/urllib3"
COMMIT = "2cb4be9effbdb919d95b20b7142d71826f5d103b"


def features(examples, encoder, structural_only=False):
    x, y, queries, ends = [], [], [], []
    for encoded, graph, nodes, lines in examples:
        columns = [len(lines[n.lineno-1]) - len(lines[n.lineno-1].lstrip()) for n in nodes] + [0]
        words = [lines[n.lineno-1].lstrip().split()[0] for n in nodes] + ["<exit>"]
        with torch.no_grad():
            hidden = encoder.network[:3](encoder.embedding(torch.tensor(encoded))).numpy()
            # Restore the visible leading token through a separate embedding input.
            ids = [1 + int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "little") % (BUCKETS-1)
                   for word in words]
            visible = encoder.embedding(torch.tensor(ids)).numpy()
            hidden = np.concatenate((hidden, visible), axis=1)
        for (src, arm), dst in graph.items():
            start = len(x)
            for candidate in range(len(encoded)):
                delta = candidate-src
                between = columns[min(src, candidate)+1:max(src, candidate)]
                structural = [arm, delta, abs(delta), delta == 1, candidate == len(nodes),
                              columns[candidate]-columns[src], min(between, default=999)-columns[src],
                              words[src] == "if", words[src] == "while", words[src] == "return",
                              words[candidate] == "while"]
                row = structural if structural_only else np.concatenate((
                    structural, hidden[src], hidden[candidate], abs(hidden[src]-hidden[candidate]),
                    hidden[src]*hidden[candidate]))
                x.append(row)
                y.append(candidate == dst)
            queries.append((start, len(x), dst, src, arm))
        ends.append(len(queries))
    return np.array(x), np.array(y), queries, ends


def main():
    torch.set_num_threads(4)
    records = json.loads((ROOT / "outputs/source-corpus-manifest.json").read_text())["records"]
    train_records = [r for r in records if r["split"] == "train"]
    texts, fresh_records = [], []
    for path, data in fetch(PROJECT, COMMIT, "Python", "src/urllib3/"):
        target = ROOT / "outputs/source-corpus" / PROJECT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        texts.append(data.decode("utf-8"))
        fresh_records.append({"project": PROJECT, "commit": COMMIT, "license": "MIT", "path": path,
                              "sha256": hashlib.sha256(data).hexdigest()})
    if not fresh_records:
        raise RuntimeError("Empty fresh project")
    training_texts = [(ROOT / "outputs/source-corpus" / r["project"] / r["path"]).read_text(encoding="utf-8")
                      for r in train_records]
    if {r["sha256"] for r in train_records} & {r["sha256"] for r in fresh_records}:
        raise RuntimeError("Exact source overlap")
    # Same diagnostic similarity audit as the original corpus; no tuning on scores.
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(5, 5), max_features=100_000)
    matrix = vectorizer.fit_transform(training_texts + texts)
    similarity = (matrix[len(training_texts):] @ matrix[:len(training_texts)].T).max()
    graphs = {"train": [], "test": []}
    masked_x, masked_y = [], []
    for text, record in zip(training_texts, train_records):
        ts = tokens(text, record["language"])
        for i, (token, _) in enumerate(ts):
            if token in LABELS:
                masked_x.append(context(ts, i))
                masked_y.append(LABELS.index(token))
        if record["language"] == "Python":
            graphs["train"].extend((*item, text.splitlines()) for item in functions(text, ts, include_nodes=True))
    for text in texts:
        graphs["test"].extend((*item, text.splitlines()) for item in functions(text, tokens(text, "Python"), include_nodes=True))
    x, y = torch.tensor(masked_x), torch.tensor(masked_y)
    report = {"fresh_project": PROJECT, "commit": COMMIT, "files": fresh_records,
              "functions": {k: len(v) for k, v in graphs.items()}, "pretrain_examples": len(y),
              "max_cross_split_similarity": float(similarity),
              "scope": "Restricted Python static normal-flow CFG, AST-supplied statement boundaries and supervised probe targets; native traces untested.",
              "results": {}}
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
        for name, encoder, structural_only in (("structural", random, True),
                                                ("random", random, False),
                                                ("pretrained", pretrained, False)):
            train = features(graphs["train"], encoder, structural_only)
            test = features(graphs["test"], encoder, structural_only)
            model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7,
                                                   l2_regularization=1, random_state=7)
            model.fit(train[0], train[1])
            result = evaluate(model.predict_proba(test[0])[:, 1], test)
            report["results"][f"{name}_{seed}"] = result
            print(seed, name, result, flush=True)
    (ROOT / "outputs/fresh-project-paths.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
