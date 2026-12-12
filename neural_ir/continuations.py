"""Induce shared dispatch and block-exit choices on a supplied lexical scope stack."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .source_paths import lex


@dataclass
class Item:
    pc: int
    kind: str
    body: list = field(default_factory=list)
    alternate: list = field(default_factory=list)


def scopes(rows):
    root = []
    suites = [root]
    for pc, row in enumerate(rows):
        del suites[row.depth+1:]
        if row.depth != len(suites)-1:
            raise ValueError("Unexpected indentation jump")
        suite = suites[-1]
        if row.kind == "else":
            if not suite or suite[-1].kind != "if":
                raise ValueError("Expected if before else")
            suites.append(suite[-1].alternate)
        else:
            item = Item(pc, row.kind)
            suite.append(item)
            if row.kind in ("if", "while"):
                suites.append(item.body)
    return root


class Continuations:
    @classmethod
    def from_syntax_rules(cls):
        """Source-only control with explicitly supplied keyword semantics."""
        model = cls()
        model.dispatch = {
            (kind, has_else, arm): role
            for kind in ("if", "while")
            for has_else in (False, True)
            for arm, role in (
                ("true", "body"),
                ("false", "alternate" if has_else else "resume"),
            )
        }
        model.exits = {"if": False, "while": True}
        return model

    def fit(self, examples, lexical_only=False):
        dispatch, exits = defaultdict(Counter), defaultdict(Counter)
        for source, graph in examples:
            rows = lex(source, "Python")
            def target(pc, arm):
                if lexical_only:
                    return next(j for j in range(pc+1,len(rows)) if rows[j].kind != "else")
                return graph[pc,arm]
            def observe(suite, owner=None):
                for item in suite:
                    if not item.body:
                        continue
                    for arm in ("true", "false"):
                        dest = target(item.pc,arm)
                        role = "resume"
                        if dest == item.body[0].pc:
                            role = "body"
                        elif item.alternate and dest == item.alternate[0].pc:
                            role = "alternate"
                        dispatch[item.kind, bool(item.alternate), arm][role] += 1
                    observe(item.body,item)
                    if item.alternate:
                        observe(item.alternate,item)
                # Terminal ordinary statements reveal whether a block returns to
                # its own header or resumes in the surrounding continuation.
                if owner and suite[-1].kind == "assign":
                    back = target(suite[-1].pc,"next") == owner.pc
                    exits[owner.kind][back] += 1
            observe(scopes(rows))
        self.dispatch = {k:c.most_common(1)[0][0] for k,c in dispatch.items()}
        self.exits = {k:c.most_common(1)[0][0] for k,c in exits.items()}
        return self

    def predict(self, rows, *, disable_stack=False):
        graph = {}
        def connect(suite, after):
            resume = after
            for item in reversed(suite):
                if item.body:
                    end = item.pc if self.exits[item.kind] else resume
                    if disable_stack:
                        end = next(j for j in range(item.pc+1,len(rows)) if rows[j].kind!="else")
                    connect(item.body,end)
                    if item.alternate:
                        connect(item.alternate,end)
                    options = {"body":item.body[0].pc,"resume":resume}
                    if item.alternate:
                        options["alternate"] = item.alternate[0].pc
                    for arm in ("true","false"):
                        role=self.dispatch[item.kind,bool(item.alternate),arm]
                        graph[item.pc,arm]=options[role]
                elif item.kind!="halt":
                    graph[item.pc,"next"]=resume
                resume=item.pc
        connect(scopes(rows),len(rows)-1)
        return graph
