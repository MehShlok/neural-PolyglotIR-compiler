"""Pin and audit a further held-out project before block-pretraining evaluation."""
import hashlib
import json
import re

from sklearn.feature_extraction.text import TfidfVectorizer

from .build_real_corpus import fetch
from .composition_model import ROOT


def main():
    project = "pallets/jinja"
    commit = "5ef70112a1ff19c05324ff889dd30405b1002044"
    files, texts = [], []
    for path, data in fetch(project, commit, "Python", "src/jinja2/"):
        destination = ROOT / "outputs/source-corpus" / project / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        files.append({"project": project, "commit": commit, "path": path,
                      "license": "BSD-3-Clause", "sha256": hashlib.sha256(data).hexdigest()})
        texts.append(data.decode("utf-8"))
    if not files:
        raise RuntimeError("Empty project")
    original = json.loads((ROOT / "outputs/source-corpus-manifest.json").read_text())["records"]
    train = [r for r in original if r["split"] == "train"]
    training_texts = [(ROOT / "outputs/source-corpus" / r["project"] / r["path"]).read_text(encoding="utf-8") for r in train]
    if {f["sha256"] for f in files} & {r["sha256"] for r in train}:
        raise RuntimeError("Exact file overlap")
    def normalized(text):
        return " ".join(re.findall(r"[A-Za-z_]\w*|\d+|[^\s\w]", text))
    if {normalized(t) for t in texts} & {normalized(t) for t in training_texts}:
        raise RuntimeError("Token-normalized overlap")
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(5, 5), max_features=100_000)
    matrix = vectorizer.fit_transform(training_texts + texts)
    similarities = matrix[len(training_texts):] @ matrix[:len(training_texts)].T
    report = {"files": files, "max_cross_split_similarity": float(similarities.max()),
              "exact_overlap": 0, "token_normalized_overlap": 0}
    (ROOT / "outputs/jinja-path-manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(files), report["max_cross_split_similarity"])


if __name__ == "__main__":
    main()
