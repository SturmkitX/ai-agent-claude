"""SEARCH/REPLACE edit blocks: parsing, matching, applying (PLAN §5.2 steps 3-4).

    path/to/file.py
    <<<<<<< SEARCH
    exact existing lines
    =======
    new lines
    >>>>>>> REPLACE

Matching tries, in order: an exact match of whole lines, a whitespace-tolerant match (each line
compared without its indentation; the replacement is re-indented to fit), then a fuzzy match
(difflib ratio >= 0.9 at a single location). An empty SEARCH creates the file, or appends to it.
When nothing matches, the error carries the closest actual lines, for the retry prompt.

Edits go to an Overlay, an in-memory layer over the project: propose mode never writes.
"""

from __future__ import annotations

import ast
import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path

SEARCH, DIVIDER, REPLACE = "<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE"
FUZZY_MIN = 0.9


@dataclass
class EditBlock:
    path: str
    search: str
    replace: str


@dataclass
class Applied:
    path: str
    how: str              # exact | whitespace | fuzzy | create | append
    start: int            # 1-based first line replaced in the old text (0 for create)
    ratio: float = 1.0


class EditError(Exception):
    def __init__(self, message: str, path: str = "", nearby: str = ""):
        super().__init__(message)
        self.path, self.nearby = path, nearby

    def for_model(self) -> str:
        """The error as the retry prompt shows it, with the closest actual lines."""
        text = str(self)
        if self.nearby:
            text += f"\nThe closest lines in {self.path} are:\n```\n{self.nearby}\n```"
        return text


# --------------------------------------------------------------------------- parsing

_FENCE_LINE = re.compile(r"^\s*```")


def parse_blocks(text: str) -> list[EditBlock]:
    """Edit blocks from model output. Tolerates code fences around blocks and blank lines
    between them. The path is the last non-empty line before each SEARCH marker."""
    lines = text.replace("\r\n", "\n").split("\n")
    blocks: list[EditBlock] = []
    i, last_path = 0, ""
    while i < len(lines):
        line = lines[i]
        if line.strip() == SEARCH:
            path = _path_before(lines, i) or last_path
            if not path:
                raise EditError(f"an edit block at line {i + 1} has no file path before it")
            j = i + 1
            search: list[str] = []
            while j < len(lines) and lines[j].strip() != DIVIDER:
                if lines[j].strip() in (SEARCH, REPLACE):
                    raise EditError(f"edit block for {path}: expected '{DIVIDER}' before line {j + 1}")
                search.append(lines[j])
                j += 1
            if j >= len(lines):
                raise EditError(f"edit block for {path} is missing '{DIVIDER}'")
            j += 1
            replace: list[str] = []
            while j < len(lines) and lines[j].strip() != REPLACE:
                if lines[j].strip() == SEARCH:
                    raise EditError(f"edit block for {path} is missing '{REPLACE}'")
                replace.append(lines[j])
                j += 1
            if j >= len(lines):
                raise EditError(f"edit block for {path} is missing '{REPLACE}' (output cut off?)")
            blocks.append(EditBlock(path, "\n".join(search), "\n".join(replace)))
            last_path = path
            i = j + 1
            continue
        i += 1
    return blocks


def _path_before(lines: list[str], i: int) -> str:
    for k in range(i - 1, max(-1, i - 4), -1):
        s = lines[k].strip()
        if not s or _FENCE_LINE.match(s):
            continue
        if s in (REPLACE, DIVIDER):
            return ""
        return s.strip("`*: ").removeprefix("File").strip(" :`")
    return ""


# --------------------------------------------------------------------------- matching

def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _first_text_line(lines: list[str]) -> str | None:
    return next((ln for ln in lines if ln.strip()), None)


def reindent(replace: list[str], search: list[str], found: list[str]) -> list[str]:
    """Shift the replacement's indentation by the difference between the found lines and
    the search lines (a model often drops or adds a level when quoting)."""
    s, f = _first_text_line(search), _first_text_line(found)
    if s is None or f is None:
        return replace
    s_ind, f_ind = _indent(s), _indent(f)
    if s_ind == f_ind:
        return replace
    out = []
    for line in replace:
        if not line.strip():
            out.append(line)
        elif len(f_ind) > len(s_ind):
            out.append(f_ind[: len(f_ind) - len(s_ind)] + line if line.startswith(s_ind) else f_ind + line.lstrip())
        else:
            cut = len(s_ind) - len(f_ind)
            out.append(line[cut:] if _indent(line)[:cut].strip() == "" and len(_indent(line)) >= cut
                       else line.lstrip())
    return out


def _trim_blank(lines: list[str]) -> list[str]:
    start, end = 0, len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return lines[start:end]


def _find(hay: list[str], needle: list[str], key) -> list[int]:
    n = len(needle)
    want = [key(x) for x in needle]
    keyed = [key(x) for x in hay]
    return [i for i in range(len(hay) - n + 1) if keyed[i:i + n] == want]


def _fuzzy(hay: list[str], needle: list[str]) -> tuple[int, float, list[tuple[int, float]]]:
    """(best start, best ratio, all (start, ratio) >= FUZZY_MIN)."""
    n = len(needle)
    target = "\n".join(x.strip() for x in needle)
    sm = difflib.SequenceMatcher(autojunk=False)
    sm.set_seq2(target)
    best, best_r, good = -1, 0.0, []
    stripped = [x.strip() for x in hay]
    # In a 1-2 line SEARCH a 90% match can still name a different variable or function, so
    # short searches may differ only in spacing, punctuation and comments.
    short = sum(1 for x in needle if x.strip()) < SHORT_SEARCH_LINES
    words = _code_words(needle) if short else []
    for i in range(0, max(0, len(hay) - n) + 1):
        sm.set_seq1("\n".join(stripped[i:i + n]))
        # quick_ratio() is an upper bound: skip windows that can neither beat the best one
        # nor count as a match.
        if sm.quick_ratio() < min(FUZZY_MIN, best_r):
            continue
        r = sm.ratio()
        if r >= FUZZY_MIN and short and _code_words(hay[i:i + n]) != words:
            r = min(r, FUZZY_MIN - 0.01)     # a different identifier is a different line
        if r >= FUZZY_MIN:
            good.append((i, r))
        if r > best_r:
            best, best_r = i, r
    return best, best_r, good


_WORD = re.compile(r"\w+")
SHORT_SEARCH_LINES = 3


def _code_words(lines: list[str]) -> list[str]:
    """Identifiers and literals, without comments: what must agree in a short fuzzy match."""
    return [w for line in lines for w in _WORD.findall(line.split("#", 1)[0])]


def _lines_around(lines: list[str], start: int, end: int) -> str:
    start, end = max(0, start), min(len(lines), end)
    return "\n".join(lines[start:end])


def apply_block(content: str | None, block: EditBlock) -> tuple[str, Applied]:
    """The new content of block.path, and how the block matched. Raises EditError."""
    search = _trim_blank(block.search.split("\n"))
    replace = block.replace.split("\n")
    while replace and not replace[-1].strip():
        replace.pop()
    if not search:
        if content is None or not content.strip():
            return "\n".join(replace) + "\n", Applied(block.path, "create", 0)
        rep = _trim_blank(replace)
        if rep and _find(content.split("\n"), rep, lambda x: x.strip()):
            return content, Applied(block.path, "already", 0)    # the same create/append again
        sep = "" if content.endswith("\n") else "\n"
        return content + sep + "\n".join(replace) + "\n", Applied(block.path, "append", 0)
    if content is None:
        raise EditError(f"{block.path} does not exist; to create it, leave SEARCH empty", block.path)

    newline_at_end = content.endswith("\n")
    hay = content.split("\n")
    if newline_at_end:
        hay = hay[:-1]
    n = len(search)
    if [x.rstrip() for x in search] == [x.rstrip() for x in _trim_blank(replace)]:
        return content, Applied(block.path, "noop", 0)

    def done(i: int, how: str, ratio: float = 1.0, fix_indent: bool = False):
        found = hay[i:i + n]
        rep = reindent(replace, search, found) if fix_indent else replace
        out = hay[:i] + rep + hay[i + n:]
        return "\n".join(out) + ("\n" if newline_at_end else ""), Applied(block.path, how, i + 1, ratio)

    hits = _find(hay, search, lambda x: x.rstrip())
    if len(hits) == 1:
        return done(hits[0], "exact")
    if len(hits) > 1:
        raise EditError(f"the SEARCH text matches {len(hits)} places in {block.path} "
                        f"(lines {', '.join(str(h + 1) for h in hits[:5])}); add lines to make it unique",
                        block.path)
    hits = _find(hay, search, lambda x: x.strip())
    if len(hits) == 1:
        return done(hits[0], "whitespace", fix_indent=True)
    if len(hits) > 1:
        raise EditError(f"the SEARCH text matches {len(hits)} places in {block.path} when "
                        "indentation is ignored; add lines to make it unique", block.path)
    # Small models often repeat a change they already made (a second, wider block over the
    # same lines). If the SEARCH is gone but the REPLACE is there, the change is done.
    rep = _trim_blank(replace)
    if rep and _find(hay, rep, lambda x: x.strip()):
        return content, Applied(block.path, "already", 0)
    best, ratio, good = _fuzzy(hay, search)
    if ratio >= FUZZY_MIN:
        others = [s for s, _ in good if abs(s - best) >= n]
        if not others:
            return done(best, "fuzzy", ratio, fix_indent=True)
        raise EditError(f"the SEARCH text roughly matches {len(others) + 1} places in "
                        f"{block.path}; add lines to make it unique", block.path)
    nearby = _lines_around(hay, best - 2, best + n + 2) if best >= 0 else ""
    raise EditError(f"the SEARCH text was not found in {block.path} (closest match "
                    f"{ratio:.0%} similar, at line {best + 1})", block.path, nearby)


# --------------------------------------------------------------------------- overlay

@dataclass
class Overlay:
    """Changed file contents on top of the project on disk."""
    root: Path
    files: dict[str, str] = field(default_factory=dict)
    originals: dict[str, str | None] = field(default_factory=dict)

    def read(self, path: str) -> str | None:
        if path in self.files:
            return self.files[path]
        try:
            return (Path(self.root) / path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None

    def exists(self, path: str) -> bool:
        return self.read(path) is not None

    def write(self, path: str, text: str) -> None:
        if path not in self.originals:
            self.originals[path] = self.read(path)
        self.files[path] = text

    def changed(self) -> dict[str, tuple[str | None, str]]:
        """{path: (original or None, new)} for files whose content differs."""
        return {p: (self.originals.get(p), t) for p, t in self.files.items()
                if self.originals.get(p) != t}

    def snapshot(self) -> dict[str, str]:
        return dict(self.files)

    def restore(self, snap: dict[str, str]) -> None:
        self.files = dict(snap)


def apply_blocks(overlay: Overlay, blocks: list[EditBlock], allowed: set[str] | None = None) -> list[Applied]:
    """Apply all blocks or none: on the first error the overlay is left unchanged."""
    snap = overlay.snapshot()
    applied = []
    try:
        for b in blocks:
            path = normalize_path(b.path)
            if allowed is not None and path not in allowed:
                raise EditError(f"{b.path} is not one of the files this task may change "
                                f"({', '.join(sorted(allowed))})", b.path)
            new, how = apply_block(overlay.read(path), EditBlock(path, b.search, b.replace))
            overlay.write(path, new)
            applied.append(how)
    except EditError:
        overlay.restore(snap)
        raise
    return applied


def _module_names(source: str) -> set[str] | None:
    """Top-level names a Python module defines or imports; None when that can't be known
    (syntax error, star import, module __getattr__)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    names: set[str] = set()
    for node in tree.body:
        for n in _bound_names(node):
            if n == "*" or n == "__getattr__":
                return None
            names.add(n)
    return names


def _bound_names(node: ast.stmt) -> list[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [(a.asname or a.name).split(".")[0] for a in node.names]
    if isinstance(node, ast.Assign):
        return [n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)]
    if isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
        return [node.target.id]
    if isinstance(node, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
        # Names bound conditionally (try/except ImportError, if TYPE_CHECKING) still count.
        inner = list(getattr(node, "body", [])) + list(getattr(node, "orelse", []))
        inner += [s for h in getattr(node, "handlers", []) for s in h.body]
        inner += list(getattr(node, "finalbody", []))
        return [n for s in inner for n in _bound_names(s)]
    return []


def _from_imports(source: str, path: str) -> set[tuple[str, str, int]]:
    """{(module path without extension, name, line)} for `from X import name` in a Python file."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    out = set()
    pkg = path.split("/")[:-1]
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            base = pkg[:len(pkg) - (node.level - 1)] if node.level - 1 <= len(pkg) else None
            if base is None:
                continue
            parts = base + (node.module.split(".") if node.module else [])
        else:
            parts = node.module.split(".") if node.module else []
        if not parts:
            continue
        for a in node.names:
            if a.name != "*":
                out.add(("/".join(parts), a.name, node.lineno))
    return out


@dataclass
class BadImport:
    path: str          # the file with the import
    module_file: str   # the project module it imports from
    name: str
    line: int

    def __str__(self) -> str:
        return f"{self.path} line {self.line} imports {self.name} from {self.module_file}, which does not define it"


def check_imports(overlay: Overlay, paths: list[str], repair: bool = True) -> tuple[str, list[BadImport]]:
    """Catch names that changed Python files newly import from project modules that don't define
    them, e.g. `from invoicer.totals import calc_discount` when totals.py has none (M4 bench).

    With repair, a bad name the file never uses is just a stray import: it is removed from the
    import line in the overlay. A full retry for that cost a good edit in the bench (the model
    restated its earlier blocks as if they had been applied). Returns (message for the model, or
    "" if nothing is left to fix; the imports that were removed)."""
    bad = bad_imports(overlay, paths)
    removed = drop_unused_imports(overlay, bad) if repair and bad else []
    left = [b for b in bad if b not in removed]
    if not left:
        return "", removed
    return ("; ".join(map(str, left)) + ". Use only names that exist, or define the name in one of "
            "the files you may change."), removed


def drop_unused_imports(overlay: Overlay, bad: list[BadImport]) -> list[BadImport]:
    """Remove each bad name from its `from ... import` line when nothing else in the file uses it.
    Returns the ones removed."""
    removed = []
    for path in sorted({b.path for b in bad}):
        source = overlay.read(path) or ""
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            continue
        lines = source.splitlines(keepends=True)
        names = {b.name: b for b in bad if b.path == path}
        edits = []                                     # (start, end, new lines), 1-based inclusive
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not any(a.name in names for a in node.names):
                continue
            rest = "".join(lines[:node.lineno - 1] + lines[node.end_lineno:])
            drop = {a.name for a in node.names if a.name in names
                    and not re.search(rf"\b{re.escape(a.asname or a.name)}\b", rest)}
            if not drop:
                continue
            kept = [a for a in node.names if a.name not in drop]
            first = lines[node.lineno - 1]
            indent = first[:len(first) - len(first.lstrip())]
            eol = "\r\n" if lines[node.end_lineno - 1].endswith("\r\n") else "\n"
            new = []
            if kept:
                listed = ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in kept)
                new = [f"{indent}from {'.' * node.level}{node.module or ''} import {listed}{eol}"]
            edits.append((node.lineno, node.end_lineno, new))
            removed += [names[n] for n in drop]
        for start, end, new in sorted(edits, reverse=True):
            lines[start - 1:end] = new
        if edits:
            overlay.write(path, "".join(lines))
    return removed


def bad_imports(overlay: Overlay, paths: list[str]) -> list[BadImport]:
    """Imports from project modules that don't define the name. Imports from modules outside the
    project, and names a file already imported before the change, are not judged."""
    problems = []
    for path in paths:
        if not path.endswith(".py"):
            continue
        new = overlay.read(path)
        if new is None:
            continue
        before = {(m, n) for m, n, _ in _from_imports(overlay.originals.get(path) or "", path)}
        for module, name, line in sorted(_from_imports(new, path)):
            if (module, name) in before:
                continue
            for cand in (module + ".py", module + "/__init__.py"):
                src = overlay.read(cand)
                if src is not None:
                    break
            else:
                continue                    # not a project module (stdlib, third party)
            if overlay.exists(module + "/" + name + ".py") or overlay.exists(module + "/" + name + "/__init__.py"):
                continue                    # a submodule
            names = _module_names(src)
            if names is not None and name not in names:
                problems.append(BadImport(path, cand, name, line))
    return problems


def normalize_path(path: str) -> str:
    return path.strip().replace("\\", "/").removeprefix("./")


def unified_diff(path: str, old: str | None, new: str, context: int = 3) -> str:
    a = (old or "").splitlines(keepends=True)
    b = new.splitlines(keepends=True)
    lines = difflib.unified_diff(a, b, fromfile="/dev/null" if old is None else f"a/{path}",
                                 tofile=f"b/{path}", n=context)
    out = []
    for line in lines:
        out.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(out)


def diff_stats(old: str | None, new: str) -> tuple[int, int]:
    added = removed = 0
    for line in difflib.unified_diff((old or "").splitlines(), new.splitlines(), lineterm="", n=0):
        if line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return added, removed
