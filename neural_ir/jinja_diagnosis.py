"""Diagnose Jinja structural errors with fixed, matched lexical feature ablations."""
from collections import Counter
import json

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from .diagnose_paths import evaluate
from .fresh_project_paths import features
from .pretrain_paths import ROOT, MaskedModel, functions, tokens


def load(expanded_train=False):
    original = json.loads((ROOT / "outputs/source-corpus-manifest.json").read_text())["records"]
    fresh = json.loads((ROOT / "outputs/jinja-path-manifest.json").read_text())["files"]
    graphs = {}
    for split, records in (("train", [r for r in original if r["split"] == "train" and r["language"] == "Python"]), ("test", fresh)):
        examples = []
        for record in records:
            text = (ROOT / "outputs/source-corpus" / record["project"] / record["path"]).read_text(encoding="utf-8")
            examples.extend((*item, text.splitlines()) for item in functions(text, tokens(text, "Python"), include_nodes=True,
                                                                          remove_docstrings=expanded_train and split == "train"))
        graphs[split] = examples
    return graphs


def main():
    torch.set_num_threads(4)
    graphs = load()
    encoder = MaskedModel()
    base = {k: features(v, encoder, structural_only=True) for k, v in graphs.items()}
    report = {"keyword_counts": {}, "results": {}}
    for split, examples in graphs.items():
        report["keyword_counts"][split] = dict(Counter(lines[n.lineno-1].lstrip().split()[0] for _, _, nodes, lines in examples for n in nodes))
    for name in ("original", "normalize_elif", "geometry_raw_keywords", "block_geometry", "expanded_train"):
        if name == "expanded_train":
            graphs = load(expanded_train=True)
            base = {k: features(v, encoder, structural_only=True) for k, v in graphs.items()}
            report["expanded_training_functions"] = len(graphs["train"])
            report["expanded_training_whiles"] = sum(lines[n.lineno-1].lstrip().startswith("while ")
                                                      for _, _, nodes, lines in graphs["train"] for n in nodes)
        datasets, groups = {}, []
        for split, examples in graphs.items():
            rows, query_groups = [], []
            for encoded, graph, nodes, lines in examples:
                words = [lines[n.lineno-1].lstrip().split()[0] for n in nodes] + ["<exit>"]
                columns = [len(lines[n.lineno-1])-len(lines[n.lineno-1].lstrip()) for n in nodes] + [0]
                for (src, arm), dst in graph.items():
                    query_groups.append("loop_header" if words[src] == "while" else "loop_back" if words[dst] == "while" and dst <= src
                                        else "elif" if words[src] == "elif" else "false" if arm else "nonnext" if dst != src+1 else "next")
                    for candidate in range(len(encoded)):
                        extra = [words[src] in ("if", "elif")]
                        if name in ("geometry_raw_keywords", "block_geometry"):
                            between = columns[min(src,candidate)+1:max(src,candidate)]
                            minimum = min(between, default=999)
                            extra += [minimum < columns[src], minimum == columns[src],
                                      minimum < columns[candidate], minimum == columns[candidate],
                                      words[candidate] == "elif", words[src] == "elif"]
                        rows.append(extra)
            data = base[split]
            x = data[0].copy()
            if name in ("normalize_elif", "block_geometry"):
                x[:,7] = np.array(rows)[:,0]
            if name in ("geometry_raw_keywords", "block_geometry"):
                x = np.concatenate((x, np.array(rows)[:,1:]), axis=1)
            datasets[split] = (x, *data[1:])
            if split == "test":
                groups = query_groups
        train, test = datasets["train"], datasets["test"]
        model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7, l2_regularization=1, random_state=7)
        model.fit(train[0], train[1])
        scores = model.predict_proba(test[0])[:,1]
        result = evaluate(scores, test)
        failures = Counter()
        for group, (a,b,dst,_,_) in zip(groups, test[2]):
            if scores[a:b].argmax() != dst:
                failures[group] += 1
        result["errors_by_group"] = dict(failures)
        report["results"][name] = result
        print(name, result, flush=True)
    (ROOT / "outputs/jinja-diagnosis.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
