"""Learn masked control keywords from raw text with project-held-out evaluation."""
from collections import Counter
import hashlib
import json
import re

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression

from .composition_model import ROOT


LABELS = ("if", "else", "for", "while", "return", "break", "continue", "throw", "raise", "try", "catch", "except", "finally")
WINDOW = 12
BUCKETS = 4096


def examples(records):
    x, y, languages = [], [], []
    for record in records:
        path = ROOT / "outputs/source-corpus" / record["project"] / record["path"]
        text = path.read_text(encoding="utf-8")
        # Deliberately text-only: no parser, nesting depths, or CFG targets.
        # Comments and strings remain visible, so this measures textual usage.
        tokens = re.findall(r"[A-Za-z_]\w*|\d+|[^\s\w]", text)
        for i, token in enumerate(tokens):
            if token not in LABELS:
                continue
            context = []
            for offset in range(-WINDOW, WINDOW + 1):
                if offset == 0:
                    continue
                j = i + offset
                value = tokens[j] if 0 <= j < len(tokens) else "<PAD>"
                context.append(1 + int.from_bytes(hashlib.sha256(value.encode()).digest()[:4], "little") % (BUCKETS - 1))
            x.append(context)
            y.append(LABELS.index(token))
            languages.append(record["language"])
    return torch.tensor(x), torch.tensor(y), np.array(languages)


class MaskedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(BUCKETS, 16)
        self.network = nn.Sequential(nn.Flatten(), nn.Linear(WINDOW * 2 * 16, 64),
                                     nn.ReLU(), nn.Linear(64, len(LABELS)))

    def forward(self, x):
        return self.network(self.embedding(x))


def score(predicted, gold):
    return {"accuracy": round(float((predicted == gold).mean()), 4),
            "examples": len(gold),
            "per_keyword": {label: {"count": int((gold == i).sum()),
                                     "correct": int(((gold == i) & (predicted == i)).sum())}
                            for i, label in enumerate(LABELS)}}


def main():
    torch.set_num_threads(4)
    records = json.loads((ROOT / "outputs/source-corpus-manifest.json").read_text())["records"]
    train_x, train_y, _ = examples([r for r in records if r["split"] == "train"])
    test_x, test_y, languages = examples([r for r in records if r["split"] == "test"])
    counts = Counter(train_y.tolist())
    majority = np.full(len(test_y), counts.most_common(1)[0][0])
    # Local token baseline uses exactly the nearest visible token on each side.
    def local_features(x):
        result = np.zeros((len(x), BUCKETS * 2), dtype=np.float32)
        result[np.arange(len(x)), x[:, WINDOW - 1].numpy()] = 1
        result[np.arange(len(x)), BUCKETS + x[:, WINDOW].numpy()] = 1
        return result
    from scipy.sparse import csr_matrix
    baseline = LogisticRegression(max_iter=200).fit(csr_matrix(local_features(train_x)), train_y.numpy())
    predictions = {"majority": majority,
                   "neighbor_logistic": baseline.predict(csr_matrix(local_features(test_x)))}
    losses = {}
    for seed in (7, 19, 31):
        torch.manual_seed(seed)
        model = MaskedModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        history = []
        for epoch in range(8):
            total = 0.0
            for batch in torch.randperm(len(train_y)).split(128):
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(train_x[batch]), train_y[batch])
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(batch)
            history.append(round(total / len(train_y), 4))
        model.eval()
        with torch.no_grad():
            predictions[f"neural_{seed}"] = model(test_x).argmax(1).numpy()
            predictions[f"shuffled_context_{seed}"] = model(test_x[:, torch.randperm(WINDOW * 2)]).argmax(1).numpy()
        losses[str(seed)] = history
    gold = test_y.numpy()
    report = {"training_examples": len(train_y), "test_examples": len(test_y),
              "labels": LABELS, "epochs": 8, "window_each_side": WINDOW,
              "train_loss": losses, "results": {}}
    for name, prediction in predictions.items():
        report["results"][name] = {lang: score(prediction[languages == lang], gold[languages == lang])
                                    for lang in ("Python", "Java")}
        print(name, {lang: report["results"][name][lang]["accuracy"] for lang in ("Python", "Java")}, flush=True)
    (ROOT / "outputs/masked-control.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
