"""Check cross-project source similarity without publishing the source files."""
import json

from sklearn.feature_extraction.text import TfidfVectorizer

from .composition_model import ROOT


def main():
    records = json.loads((ROOT / "outputs/source-corpus-manifest.json").read_text())["records"]
    corpus = ROOT / "outputs/source-corpus"
    report = {}
    for language in ("Python", "Java"):
        group = [r for r in records if r["language"] == language]
        texts = [(corpus / r["project"] / r["path"]).read_text(encoding="utf-8") for r in group]
        features = TfidfVectorizer(analyzer="char", ngram_range=(5, 5),
                                   max_features=100_000).fit_transform(texts)
        train = [i for i, r in enumerate(group) if r["split"] == "train"]
        test = [i for i, r in enumerate(group) if r["split"] == "test"]
        similarities = features[test] @ features[train].T
        nearest = []
        for row, test_index in enumerate(test):
            values = similarities.getrow(row).toarray().ravel()
            nearest_index = values.argmax()
            nearest.append({"test_path": group[test_index]["project"] + "/" + group[test_index]["path"],
                            "train_path": group[train[nearest_index]]["project"] + "/" + group[train[nearest_index]]["path"],
                            "similarity": round(float(values[nearest_index]), 4)})
        nearest.sort(key=lambda r: r["similarity"], reverse=True)
        report[language] = {"train_files": len(train), "test_files": len(test),
                            "pairs_above_0_90": sum(r["similarity"] >= 0.9 for r in nearest),
                            "closest": nearest[:5]}
        print(language, report[language]["pairs_above_0_90"], nearest[0]["similarity"])
    (ROOT / "outputs/source-corpus-audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
