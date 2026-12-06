"""Rank context candidates and fit them into a token budget (PLAN §5.2 step 1).

Inputs come from the request: identifiers and paths in the instruction, and the code blocks
Continue sends (the active file, the selection, @-mentioned files). Candidates are:

  file        a whole file named in the request, if small
  definition  the code of a symbol named in the request
  usages      where a named symbol is used (one cheap line per file)
  skeleton    signatures and docstrings of a file or class, when the code is too big
  signatures  names used in the selection that are defined elsewhere in the repo
  chunk       full-text search hits

Each candidate carries a token estimate and, where possible, a cheaper fallback (a skeleton).
The budget is filled greedily by score; what doesn't fit falls back or is dropped.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from orchestrator.context.index_fts import CodeIndex, SymbolRow
from orchestrator.context.skeleton import skeleton
from orchestrator.context.symbols_treesitter import language_of
from orchestrator.messages import estimate_tokens

_FENCE = re.compile(r"^(`{3,})([^\n`]*)\n(.*?)^\1[ \t]*$", re.MULTILINE | re.DOTALL)
_RANGE = re.compile(r"\(?\s*(?:lines?\s*)?(\d+)\s*[-–:]\s*(\d+)\s*\)?$")
_IDENT = re.compile(r"`([^`\n]{1,80})`|([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)")
_PATH = re.compile(r"(?<![\w/\\.-])((?:[A-Za-z]:)?[\w./\\-]*[\w-]\.[A-Za-z]{1,5})(?![\w/\\])")
_CODE_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_LOOKS_CODE = re.compile(r"_|[a-z][A-Z]|\d|^[A-Z][a-z]+[A-Z]")

STOPWORDS = frozenset("""
a an the and or but if then else when while for of to in on at by with from into onto as is are
was were be been being it its this that these those there here what which who whom whose why how
can could should would will shall may might must do does did done doing have has had having not
no nor so than too very just also only about above below up down out over under again further
once all any both each few more most other some such own same i me my we our you your he she
they them their please make add use using used new file files code function functions method
methods class classes change changes update fix bug test tests write create remove delete
rename refactor implement explain show tell need want get set like one two way thing things
let us does dont don't it's i'm should've return returns value values work works line lines
""".split())

TEST_HINT = re.compile(r"\btests?\b|\bpytest\b|\bspec\b", re.IGNORECASE)


# --------------------------------------------------------------------------- request

@dataclass
class CodeBlock:
    lang: str
    path: str | None      # as written in the fence info string
    start: int | None
    end: int | None
    code: str


@dataclass
class RequestInfo:
    instruction: str                      # the last user message without its code blocks
    blocks: list[CodeBlock] = field(default_factory=list)
    names: list[str] = field(default_factory=list)       # identifier-like words, in order
    words: list[str] = field(default_factory=list)       # other content words (for search)
    paths: list[str] = field(default_factory=list)       # path-like strings in the instruction
    wants_tests: bool = False


def parse_fence_info(info: str) -> tuple[str, str | None, int | None, int | None]:
    """'python src/a.py (10-20)' -> ('python', 'src/a.py', 10, 20)."""
    info = info.strip()
    start = end = None
    m = _RANGE.search(info)
    if m and ("(" in m.group(0) or "line" in m.group(0) or ":" in m.group(0) or " " in info):
        start, end = int(m.group(1)), int(m.group(2))
        info = info[: m.start()].rstrip()
    parts = info.split(None, 1)
    if not parts:
        return "", None, start, end
    first = parts[0]
    if len(parts) == 2:
        return first, parts[1].strip() or None, start, end
    if "." in first or "/" in first or "\\" in first:
        return language_of(first) or "", first, start, end
    return first, None, start, end


def parse_request(text: str) -> RequestInfo:
    blocks = []
    for m in _FENCE.finditer(text):
        lang, path, start, end = parse_fence_info(m.group(2))
        blocks.append(CodeBlock(lang, path, start, end, m.group(3)))
    instruction = _FENCE.sub(" ", text).strip()
    info = RequestInfo(instruction=instruction, blocks=blocks,
                       wants_tests=bool(TEST_HINT.search(instruction)))
    for m in _PATH.finditer(instruction):
        p = m.group(1)
        if p not in info.paths and not p[0].isdigit():
            info.paths.append(p)
    path_words = {w for p in info.paths for w in re.split(r"[/\\.]", p)}
    for m in _IDENT.finditer(instruction):
        quoted, word = m.group(1), m.group(2)
        if quoted is not None:
            q = quoted.strip().removesuffix("()")
            if _PATH.fullmatch(q):
                if q not in info.paths:
                    info.paths.append(q)
                continue
            for w in _CODE_IDENT.findall(q):
                if w not in info.names:
                    info.names.append(w)
            if re.fullmatch(r"[A-Za-z_][\w.]*", q) and "." in q and q not in info.names:
                info.names.append(q)            # Class.method
            continue
        if "." in word and (word[:1].isupper() or "_" in word) and word not in info.names:
            info.names.append(word)                 # Class.method or module_name.function
        for part in (word.split(".") if "." in word else [word]):
            if len(part) < 3 or part.lower() in STOPWORDS or part in path_words:
                continue
            target = info.names if _LOOKS_CODE.search(part) else info.words
            if part not in info.names and part not in info.words:
                target.append(part)
    return info


# --------------------------------------------------------------------------- candidates

@dataclass
class Item:
    key: str
    path: str
    start: int            # 0 when the item isn't a line range
    end: int
    kind: str             # file | definition | usages | skeleton | signatures | chunk
    label: str
    text: str
    score: float
    tokens: int = 0
    fallback: "Item | None" = None

    def __post_init__(self):
        if not self.tokens:
            self.tokens = estimate_tokens(self.text) + 12          # + header and fence


@dataclass
class ContextPack:
    items: list[Item]
    tokens: int
    budget: int
    candidates: int
    dropped: int
    ms: float
    workspace: str = ""

    def render(self) -> str:
        """Least relevant first, so the best context sits closest to the instruction."""
        parts = []
        for it in sorted(self.items, key=lambda i: i.score):
            parts.append(render_item(it))
        return "\n\n".join(parts)

    def summary(self) -> str:
        if not self.items:
            return f"context: nothing relevant found ({self.ms:.0f} ms)"
        kinds: dict[str, int] = {}
        for it in self.items:
            kinds[it.kind] = kinds.get(it.kind, 0) + 1
        what = ", ".join(f"{n} {k}" for k, n in kinds.items())
        return (f"context: {len(self.items)} items, ~{self.tokens} tok of {self.budget} "
                f"({what}) in {self.ms:.0f} ms")

    def paths(self) -> list[str]:
        return list(dict.fromkeys(i.path for i in self.items if i.path))


def render_item(it: Item) -> str:
    lang = language_of(it.path) if it.path else ""
    if it.kind == "usages" or it.kind == "signatures":
        return f"{it.label}:\n{it.text}"
    where = it.path
    if it.start:
        where += f" (lines {it.start}-{it.end})"
    note = {"skeleton": f" ({it.label if it.label.startswith('outline') else 'skeleton'}: "
                        "signatures only, bodies omitted)",
            "definition": f" ({it.label})" if it.label else "",
            "chunk": f" ({it.label})" if it.label else ""}.get(it.kind, "")
    return f"{where}{note}\n```{lang}\n{it.text.rstrip()}\n```"


class Ranker:
    def __init__(self, index: CodeIndex, budget: int, *, full_file_share: float = 0.5,
                 max_hits: int = 12):
        self.ix = index
        self.budget = budget
        self.full_file_max = int(budget * full_file_share)
        self.def_max = int(budget * 0.4)
        self.max_hits = max_hits
        self._lines: dict[str, list[str] | None] = {}

    # ------------------------------------------------------------ helpers

    def lines(self, path: str) -> list[str] | None:
        if path not in self._lines:
            text = self.ix.read(path)
            self._lines[path] = text.splitlines() if text is not None else None
        return self._lines[path]

    def snippet(self, path: str, start: int, end: int) -> str:
        lines = self.lines(path) or []
        return "\n".join(lines[start - 1:end])

    def is_test(self, path: str) -> bool:
        p = "/" + path.lower()
        return "/tests/" in p or "/test_" in p or p.endswith("_test.py") or "/testing/" in p

    def penalty(self, path: str, info: RequestInfo) -> float:
        return 0.6 if self.is_test(path) and not info.wants_tests else 1.0

    def skeleton_item(self, path: str, score: float, only: set[str] | None = None,
                      key: str | None = None, label: str = "") -> Item | None:
        lines = self.lines(path)
        if lines is None:
            return None
        sk = skeleton("\n".join(lines), language_of(path), only=only)
        if not sk:
            return None
        return Item(key or f"skel:{path}:{','.join(sorted(only or []))}", path, 0, 0,
                    "skeleton", label, sk, score)

    def outline_item(self, path: str, score: float, parent: str | None = None) -> Item | None:
        """One signature line per public definition (or per method of `parent`): the cheapest
        view of a big file or class, cut to fit the file share of the budget."""
        syms = [d for d in self.ix.symbols_in(path) if d.kind != "variable"
                and (d.parent == parent if parent is not None
                     else not (d.parent and d.name.startswith("_") and not d.name.startswith("__")))]
        if not syms:
            return None
        lines, used, cap = [], 0, self.full_file_max * 3.2
        for d in syms:
            line = ("    " if d.parent and parent is None else "") + f"{d.signature}  # line {d.line}"
            used += len(line) + 1
            if used > cap:
                lines.append("...")
                break
            lines.append(line)
        label = f"outline of {parent}" if parent else "outline"
        return Item(f"outline:{path}:{parent or ''}", path, 0, 0, "skeleton", label,
                    "\n".join(lines), score)

    def definition_item(self, d: SymbolRow, score: float) -> Item | None:
        code = self.snippet(d.path, d.line, d.end_line)
        if not code.strip():
            return None
        item = Item(f"def:{d.path}:{d.line}", d.path, d.line, d.end_line, "definition",
                    f"definition of {d.qualname}", code, score)
        if d.kind == "class":
            item.fallback = self.skeleton_item(d.path, score, only={d.name},
                                               key=f"def:{d.path}:{d.line}", label=d.qualname)
        elif d.kind in ("function", "method"):
            # The signature line(s) and docstring: the start of the definition.
            lines = code.splitlines()
            head = "\n".join(lines[: min(len(lines), 8)])
            item.fallback = Item(item.key, d.path, d.line, d.line + min(len(lines), 8) - 1,
                                 "definition", f"start of {d.qualname}", head + "\n    ...", score)
        return item

    # ------------------------------------------------------------ main

    def rank(self, info: RequestInfo, exclude_paths: set[str] = frozenset()) -> ContextPack:
        t0 = time.perf_counter()
        cands: list[Item] = []
        given = self.given_paths(info)          # code the user already sent us
        skip = given | set(exclude_paths)
        mentioned: set[str] = set()

        # 1. Paths named in the instruction: the file, else its skeleton, else an outline.
        for raw in info.paths:
            path = self.ix.resolve_path(raw)
            if path is None or path in skip:
                continue
            lines = self.lines(path)
            if lines is None:
                continue
            mentioned.add(path)
            text = "\n".join(lines)
            sk = self.skeleton_item(path, 88)
            if sk is None or sk.tokens > self.full_file_max:
                sk = self.outline_item(path, 88) or sk
            item = Item(f"file:{path}", path, 0, 0, "file", "", text, 90, fallback=sk)
            if item.tokens > self.full_file_max and sk is not None:
                item = sk
            cands.append(item)

        # 2. Symbols named in the instruction: definitions and usages.
        names = info.names + [w for w in info.words if w[:1].isupper()]
        known = self.ix.known_names([n.rsplit(".", 1)[-1] for n in names])
        for n in names:
            if n.rsplit(".", 1)[-1] not in known:
                continue
            defs = self.ix.definitions(n, limit=6)
            defs.sort(key=lambda d: (self.is_test(d.path), d.kind == "variable"))
            for i, d in enumerate(defs[:4]):
                if d.path in skip:
                    continue
                boost = 1.15 if d.path in mentioned else 1.0
                item = self.definition_item(d, 80 * boost * self.penalty(d.path, info) / (1 + 0.5 * i))
                if item is None:
                    continue
                if item.tokens > self.def_max and item.fallback is not None:
                    item = item.fallback
                cands.append(item)
            refs = [r for r in self.ix.references(n.rsplit(".", 1)[-1], limit=12)]
            def_lines = {(d.path, d.line) for d in defs}
            uses = [f"- {p}: lines {', '.join(map(str, ls[:6]))}" + (f" ({c} uses)" if c > len(ls) else "")
                    for p, c, ls in refs if not all((p, ln) in def_lines for ln in ls)]
            if uses:
                cands.append(Item(f"uses:{n}", "", 0, 0, "usages", f"`{n}` is used in",
                                  "\n".join(uses[:10]), 60))

        # 3. The code the user sent: the class around a selection, and the names it uses that
        #    are defined elsewhere. A name only seen after a '.' is an attribute; it counts only
        #    when the selection's own file defines it (other same-named methods are noise).
        if info.blocks:
            block_paths: set[str] = set()
            for b in info.blocks:
                p = self.ix.resolve_path(b.path) if b.path else None
                if not p:
                    continue
                block_paths.add(p)
                if b.start:
                    for d in self.ix.symbols_in(p):
                        if d.kind == "class" and d.line <= b.start and b.end <= d.end_line:
                            sk = self.skeleton_item(p, 70, only={d.name}, label=d.name)
                            if sk is None or sk.tokens > self.def_max:
                                sk = self.outline_item(p, 70, parent=d.name) or sk
                            if sk is not None:
                                cands.append(sk)
            counts: dict[str, int] = {}
            plain: set[str] = set()
            for b in info.blocks:
                for m in _CODE_IDENT.finditer(b.code):
                    u = m.group(0)
                    counts[u] = counts.get(u, 0) + 1
                    if m.start() == 0 or b.code[m.start() - 1] != ".":
                        plain.add(u)
            given_defs = {s.name for p in given for s in self.ix.symbols_in(p)}
            found = self.ix.known_names(counts)
            sigs = []
            for name in sorted(found - given_defs - set(names), key=lambda n: -counts[n]):
                ds = [d for d in self.ix.definitions(name, limit=8) if d.kind != "variable"]
                ds.sort(key=lambda d: d.path not in block_paths)
                if not ds:
                    continue
                d = ds[0]
                if d.path not in block_paths and (name not in plain or d.kind == "method"):
                    continue
                sigs.append(f"- {d.signature}  ({d.path}:{d.line})")
                if len(sigs) >= 12:
                    break
            if sigs:
                cands.append(Item("sigs", "", 0, 0, "signatures",
                                  "Definitions of names used in the code above", "\n".join(sigs), 55))

        # 4. Full-text search over everything.
        terms = [*info.names, *info.words]
        for i, h in enumerate(self.ix.search(terms, limit=self.max_hits)):
            if h.path in skip:
                continue
            text = self.snippet(h.path, h.start, h.end)
            if not text.strip():
                continue
            label = h.symbol or ""
            cands.append(Item(f"chunk:{h.path}:{h.start}", h.path, h.start, h.end, "chunk", label,
                              text, 40 * self.penalty(h.path, info) / (1 + 0.25 * i)))

        chosen, dropped = self.fit(dedupe(cands))
        ms = (time.perf_counter() - t0) * 1000
        return ContextPack(chosen, sum(i.tokens for i in chosen), self.budget, len(cands),
                           dropped, ms, str(self.ix.root))

    def given_paths(self, info: RequestInfo) -> set[str]:
        """Indexed files whose whole content is already in the request."""
        out = set()
        for b in info.blocks:
            if b.path and b.start is None:
                p = self.ix.resolve_path(b.path)
                if p:
                    out.add(p)
        return out

    def fit(self, cands: list[Item]) -> tuple[list[Item], int]:
        left, chosen, dropped = self.budget, [], 0
        for it in sorted(cands, key=lambda i: -i.score):
            for option in (it, it.fallback):
                if option is not None and option.tokens <= left:
                    chosen.append(option)
                    left -= option.tokens
                    break
            else:
                dropped += 1
        return chosen, dropped


def dedupe(items: list[Item]) -> list[Item]:
    """One item per key; nothing inside a whole file that is already included; of two
    overlapping line ranges in a file, the higher-scored one."""
    best: dict[str, Item] = {}
    for it in items:
        if it.key not in best or it.score > best[it.key].score:
            best[it.key] = it
    items = sorted(best.values(), key=lambda i: -i.score)
    whole = {i.path for i in items if i.kind in ("file", "skeleton") and not i.start}
    out: list[Item] = []
    for it in items:
        if it.kind not in ("file", "skeleton") and it.path in whole and it.start:
            if any(o.path == it.path and o.kind == "file" for o in out):
                continue
        if it.start and any(o.path == it.path and o.start and o.start <= it.end and it.start <= o.end
                            for o in out):
            continue
        out.append(it)
    return out
