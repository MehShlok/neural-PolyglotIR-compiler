"""Matched graph and native trace test on fresh shapes at three nesting depths."""
import argparse
from collections import Counter
import json
import random

from .check_source_paths import INPUTS, ROOT, lex, make, oracle, payloads, render, run, shape
from .continuations import Continuations
from .source_paths import PathRanker


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java",default="java")
    args=parser.parse_args()
    rng=random.Random(7)
    seen=set()
    training=[]
    while len(training)<80:
        tree=make(rng,2)
        key=shape(tree)
        if key not in seen:
            seen.add(key)
            src,edges,_=render(tree,"Python")
            training.append((src,edges))
    # Exclude the previously reported test shapes as well.
    for depth in (2,3):
        count=0
        while count<12:
            tree=make(rng,depth)
            key=shape(tree)
            if key in seen or (depth==3 and max(r.depth for r in lex(render(tree,"Python")[0],"Python"))<4):
                continue
            seen.add(key)
            count+=1
    flat=PathRanker().fit(training)
    stacked=Continuations().fit(training)
    lexical=Continuations().fit(training,lexical_only=True)
    syntax=Continuations.from_syntax_rules()
    rng=random.Random(121)
    tests=[]
    for depth in (2,3,4):
        count=0
        while count<12:
            tree=make(rng,depth)
            key=shape(tree)
            if key in seen or max(r.depth for r in lex(render(tree,"Python")[0],"Python"))<depth+1:
                continue
            seen.add(key)
            tests.append({lang:render(tree,lang,2) for lang in ("Python","Java")})
            count+=1
    report={}
    for lang in ("Python","Java"):
        native=oracle(tests,lang,args.java)
        for name in ("flat","stacked","next_line","broken_resume","syntax_rules","reference"):
            parts=[Counter() for _ in range(3)]
            for i,pair in enumerate(tests):
                src,gold,_=pair[lang]
                rows=lex(src,lang)
                if name=="reference":
                    pred=gold
                elif name=="flat":
                    pred=flat.predict(rows)
                elif name=="next_line":
                    pred=lexical.predict(rows)
                elif name=="syntax_rules":
                    pred=syntax.predict(rows)
                else:
                    pred=stacked.predict(rows,disable_stack=name=="broken_resume")
                counts=parts[i//12]
                counts["exact_graphs"]+=int(pred==gold)
                counts["graphs"]+=1
                counts["correct_edges"]+=sum(pred.get(k)==v for k,v in gold.items())
                counts["edges"]+=len(gold)
                operations=payloads(rows,lang)
                for j,n in enumerate(INPUTS):
                    trace=run(rows,operations,pred,n)
                    counts["exact_traces"]+=int(trace==native[i*len(INPUTS)+j])
                    counts["runs"]+=1
            report[f"{lang}/{name}"]=parts
            print(lang,name,[(r["exact_graphs"],r["exact_traces"]) for r in parts],flush=True)
        assert all(r["runs"]==r["exact_traces"] for r in report[f"{lang}/reference"])
    (ROOT/"outputs/continuations.json").write_text(json.dumps(dict(training_shapes=80,test_seed=121,
        conditional_depths=[2,3,4],test_shapes_per_depth=12,inputs=INPUTS,
        dispatch={str(k):v for k,v in stacked.dispatch.items()},exit_to_header=stacked.exits,
        results=report),indent=2)+"\n")


if __name__=="__main__":
    main()
