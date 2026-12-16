"""Test source-derived path targets on manually written Python and Java programs."""
import argparse
from collections import Counter
import json
import random

from .check_source_paths import INPUTS, ROOT, make, oracle, payloads, render, run, shape
from .continuations import Continuations
from .source_paths import PathRanker, lex


# These fixtures were written separately from the training generator. They use
# the same limited integer operations so the existing executor can score them.
PROGRAMS = [
    ("""a = 1
b = 3
i = 0
while i < n:
  if a >= 0:
    a = a + b
  i = i + 1
if a != b:
  b = a + 1
print(a + b)""",
     """int a = 1;
int b = 3;
int i = 0;
while (i < n) {
  if (a >= 0) {
    a = a + b;
  }
  i = i + 1;
}
if (a != b) {
  b = a + 1;
}
System.out.println(a + b);"""),
    ("""a = 1
b = 3
i = 0
while i < n:
  if b == i:
    b = a + 1
  else:
    a = a - i
  if a != b:
    a = a + b
  i = i + 1
print(a + b)""",
     """int a = 1;
int b = 3;
int i = 0;
while (i < n) {
  if (b == i) {
    b = a + 1;
  }
  else {
    a = a - i;
  }
  if (a != b) {
    a = a + b;
  }
  i = i + 1;
}
System.out.println(a + b);"""),
    ("""a = 1
b = 3
i = 0
while i < n:
  if a >= 0:
    if b == i:
      a = a + b
    else:
      b = b - i
  else:
    a = a - i
  i = i + 1
print(a + b)""",
     """int a = 1;
int b = 3;
int i = 0;
while (i < n) {
  if (a >= 0) {
    if (b == i) {
      a = a + b;
    }
    else {
      b = b - i;
    }
  }
  else {
    a = a - i;
  }
  i = i + 1;
}
System.out.println(a + b);"""),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", default="java")
    args = parser.parse_args()
    rng = random.Random(7)
    training = []
    seen = set()
    rules = Continuations.from_syntax_rules()
    while len(training) < 80:
        tree = make(rng, 2)
        key = shape(tree)
        if key in seen:
            continue
        seen.add(key)
        source = render(tree, "Python")[0]
        training.append((source, rules.predict(lex(source, "Python"))))
    ranker = PathRanker().fit(training)
    lexical = PathRanker().fit(training, lexical_only=True)
    pairs = [{"Python": (p,), "Java": (j,)} for p, j in PROGRAMS]
    report = {}
    for language in ("Python", "Java"):
        native = oracle(pairs, language, args.java)
        for name, model in (("source_pseudo", ranker), ("next_line", lexical),
                            ("syntax_rules", rules)):
            counts = Counter()
            for index, pair in enumerate(pairs):
                rows = lex(pair[language][0], language)
                expected = rules.predict(rows)
                predicted = model.predict(rows)
                counts["graphs"] += 1
                counts["exact_graphs"] += int(predicted == expected)
                operations = payloads(rows, language)
                for offset, value in enumerate(INPUTS):
                    trace = run(rows, operations, predicted, value)
                    counts["runs"] += 1
                    counts["exact_traces"] += int(trace == native[index * len(INPUTS) + offset])
            report[f"{language}/{name}"] = counts
            print(language, name, counts["exact_graphs"], counts["exact_traces"])
    assert all(report[f"{lang}/syntax_rules"]["exact_traces"] == len(PROGRAMS) * len(INPUTS)
               for lang in ("Python", "Java"))
    (ROOT / "outputs/unlabeled-paths.json").write_text(json.dumps({
        "training_source_count": len(training),
        "manual_programs": len(PROGRAMS),
        "inputs": INPUTS,
        "source_derived_targets": "fixed syntax rules on unlabeled training source",
        "results": report,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
