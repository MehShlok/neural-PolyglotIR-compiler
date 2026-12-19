"""Test supplied statement boundaries, visible keywords and indentation for jumps."""
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .diagnose_paths import evaluate
from .pretrain_paths import ROOT, functions, tokens


def main():
    records = json.loads((ROOT / "outputs/source-corpus-manifest.json").read_text())["records"]
    datasets = {}
    for split in ("train", "test"):
        features, labels, queries, ends = [], [], [], []
        for record in records:
            if record["language"] != "Python" or record["split"] != split:
                continue
            text = (ROOT / "outputs/source-corpus" / record["project"] / record["path"]).read_text(encoding="utf-8")
            ts = tokens(text, "Python")
            lines = text.splitlines()
            for encoded, graph, nodes in functions(text, ts, include_nodes=True):
                # AST supplies statement boundaries; features below read raw text.
                columns = [len(lines[n.lineno-1]) - len(lines[n.lineno-1].lstrip()) for n in nodes] + [0]
                words = [lines[n.lineno-1].lstrip().split()[0] for n in nodes] + ["<exit>"]
                for (src, arm), dst in graph.items():
                    start = len(features)
                    for candidate in range(len(encoded)):
                        delta = candidate-src
                        between = columns[min(src, candidate)+1:max(src, candidate)]
                        features.append([arm, delta, abs(delta), delta == 1,
                                         candidate == len(nodes), columns[candidate]-columns[src],
                                         min(between, default=999)-columns[src],
                                         words[src] == "if", words[src] == "while",
                                         words[src] == "return", words[candidate] == "while"])
                        labels.append(candidate == dst)
                    queries.append((start, len(features), dst, src, arm))
                ends.append(len(queries))
        datasets[split] = np.array(features), np.array(labels), queries, ends
    report = {}
    for name, selected in (("position", [0, 1, 2, 3, 4]),
                           ("keywords", [0, 1, 2, 3, 4, 7, 8, 9, 10]),
                           ("keywords_indentation", list(range(11)))):
        model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7,
                                               l2_regularization=1, random_state=7)
        train, test = datasets["train"], datasets["test"]
        model.fit(train[0][:, selected], train[1])
        result = evaluate(model.predict_proba(test[0][:, selected])[:, 1], test)
        report[name] = result
        print(name, result, flush=True)
    (ROOT / "outputs/structural-path-probe.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
