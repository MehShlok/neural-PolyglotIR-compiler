"""Download pinned real projects and audit a project-disjoint source corpus."""
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from urllib.request import urlopen

from .composition_model import ROOT


PROJECTS = (
    ("psf/requests", "76dfda3dbbe33933fa68700320ad889a3b97aa6a", "Python", "train", "src/requests/", "Apache-2.0"),
    ("pallets/click", "656c391b60c93f2cb052967f7e9c66a8d678900d", "Python", "train", "src/click/", "BSD-3-Clause"),
    ("Textualize/rich", "7d1483398facc2a90e7dd247cf5a355980fb2d97", "Python", "test", "rich/", "MIT"),
    ("apache/commons-lang", "fc5b3f6270ed6a9809cd014b41047c5763f2fff1", "Java", "train", "src/main/java/", "Apache-2.0"),
    ("apache/commons-io", "d0704310c1faed94ce691e1ffebb05787161854f", "Java", "train", "src/main/java/", "Apache-2.0"),
    ("google/gson", "e44a74aa314719656369f5f6773fe0d358f8a8cd", "Java", "test", "gson/src/main/java/", "Apache-2.0"),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(project, commit, language, prefix):
    url = f"https://codeload.github.com/{project}/tar.gz/{commit}"
    with urlopen(url, timeout=90) as response:
        archive = response.read()
    candidates = []
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar:
            path = member.name.split("/", 1)[-1]
            if not member.isfile() or not path.startswith(prefix):
                continue
            if not path.endswith(".py" if language == "Python" else ".java"):
                continue
            if member.size < 200 or member.size > 100_000:
                continue
            if any(part in {"test", "tests", "examples", "generated", "vendor"} for part in Path(path).parts):
                continue
            data = tar.extractfile(member).read()
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if text.count("\n") >= 12:
                candidates.append((path, data))
    candidates.sort(key=lambda pair: digest(pair[0].encode()))
    return candidates[:80]


def main():
    corpus = ROOT / "outputs/source-corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    records = []
    for project, commit, language, split, prefix, license_id in PROJECTS:
        selected = fetch(project, commit, language, prefix)
        if len(selected) < 10:
            raise RuntimeError(f"Too few source files in {project}: {len(selected)}")
        for path, data in selected:
            destination = corpus / project / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            tokens = re.findall(r"[A-Za-z_]\w*|\d+|[^\s\w]", data.decode("utf-8"))
            records.append({"project": project, "commit": commit, "language": language,
                            "split": split, "license": license_id, "path": path,
                            "sha256": digest(data),
                            "token_sha256": digest(" ".join(tokens).encode()),
                            "bytes": len(data), "lines": data.count(b"\n") + 1})
        print(project, split, len(selected), flush=True)
    for key in ("sha256", "token_sha256"):
        train = {r[key] for r in records if r["split"] == "train"}
        test = {r[key] for r in records if r["split"] == "test"}
        if train & test:
            raise RuntimeError(f"Cross-split duplicate by {key}")
    report = {
        "policy": "Whole projects held out. Production source only. Up to 80 UTF-8 files per pinned project, 200–100000 bytes, at least 12 newlines; paths selected by SHA-256 sort.",
        "content": "Raw source is downloaded locally and excluded from Git. This manifest contains hashes and provenance only.",
        "records": sorted(records, key=lambda r: (r["split"], r["language"], r["project"], r["path"])),
    }
    (ROOT / "outputs/source-corpus-manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print("total", len(records), "train", sum(r["split"] == "train" for r in records),
          "test", sum(r["split"] == "test" for r in records))


if __name__ == "__main__":
    main()
