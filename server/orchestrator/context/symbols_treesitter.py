"""Definitions, references and imports from source files, with tree-sitter.

Python is supported first (PLAN §10: the other languages are still an open question). Adding a
language means adding its grammar package and an extractor; files in other languages are still
indexed for full-text search, they just have no symbols.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field

LANG_BY_EXT = {
    ".py": "python", ".pyi": "python",
    ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".ts": "typescript",
    ".tsx": "typescript", ".go": "go", ".rs": "rust", ".java": "java", ".cs": "csharp",
    ".rb": "ruby", ".php": "php", ".kt": "kotlin", ".swift": "swift", ".sh": "shell",
    ".tf": "terraform", ".hcl": "terraform", ".sql": "sql", ".md": "markdown", ".rst": "rst",
    ".txt": "text", ".toml": "toml", ".yaml": "yaml", ".yml": "yaml", ".json": "json",
    ".ini": "ini", ".cfg": "ini", ".html": "html", ".css": "css",
}

# Identifiers too common to be worth storing as references.
SKIP_REFS = frozenset({"self", "cls", "_"})
MAX_REF_LINES = 8          # line numbers kept per identifier per file


def language_of(path: str) -> str:
    dot = path.rfind(".")
    return LANG_BY_EXT.get(path[dot:].lower(), "") if dot >= 0 else ""


@dataclass
class Symbol:
    name: str
    kind: str            # function | class | method | variable
    line: int            # 1-based, including decorators
    end_line: int
    parent: str = ""     # enclosing class, "" at module level
    signature: str = ""  # one line, e.g. "def fit_budget(history, budget_tokens) -> list[dict]"

    @property
    def qualname(self) -> str:
        return f"{self.parent}.{self.name}" if self.parent else self.name


@dataclass
class Import:
    module: str          # "orchestrator.llm", ".llm" for relative imports
    name: str = ""       # the imported name; "" for `import module`
    alias: str = ""
    line: int = 0


@dataclass
class FileSymbols:
    defs: list[Symbol] = field(default_factory=list)
    refs: dict[str, list[int]] = field(default_factory=dict)   # identifier -> lines (first few)
    ref_counts: dict[str, int] = field(default_factory=dict)
    imports: list[Import] = field(default_factory=list)


# --------------------------------------------------------------------------- parsers

_local = threading.local()
_lang_cache: dict[str, object] = {}


def _language(lang: str):
    if lang not in _lang_cache:
        import tree_sitter as ts
        if lang == "python":
            import tree_sitter_python as grammar
        else:
            raise KeyError(lang)
        _lang_cache[lang] = ts.Language(grammar.language())
    return _lang_cache[lang]


def supported(lang: str) -> bool:
    if lang != "python":
        return False
    try:
        _language(lang)
        return True
    except ImportError:
        return False


def parse(lang: str, source: bytes):
    """A tree-sitter tree. Parsers aren't thread-safe, so each thread keeps its own."""
    import tree_sitter as ts
    parsers = getattr(_local, "parsers", None)
    if parsers is None:
        parsers = _local.parsers = {}
    if lang not in parsers:
        parsers[lang] = ts.Parser(_language(lang))
    return parsers[lang].parse(source)


def _identifier_query():
    q = _lang_cache.get("python:ids")
    if q is None:
        import tree_sitter as ts
        q = _lang_cache["python:ids"] = ts.Query(_language("python"), "(identifier) @id")
    return q


# --------------------------------------------------------------------------- python

def _text(node) -> str:
    return node.text.decode("utf-8", "replace")


def _one_line(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


_BRACKET_SPACE = re.compile(r"([(\[])\s+|\s+([)\]])|,\s*([)\]])")


def _comments(node, end: int, out: list) -> None:
    for c in node.children:
        if c.start_byte >= end:
            break
        if c.type == "comment":
            out.append((c.start_byte, c.end_byte))
        elif c.child_count:
            _comments(c, end, out)


def def_header(node, source: bytes, limit: int | None = 160) -> str:
    """'def f(a, b) -> int' or 'class C(Base)': the definition up to the colon before its
    body, on one line, without comments."""
    end = node.end_byte
    for c in node.children:
        if c.type == ":":
            end = c.start_byte          # the last ':' child is the one before the body
        elif c.type == "block":
            break
    spans: list = []
    _comments(node, end, spans)
    parts, pos = [], node.start_byte
    for s, e in spans:
        parts.append(source[pos:s])
        pos = e
    parts.append(source[pos:end])
    head = " ".join(b"".join(parts).decode("utf-8", "replace").split())
    head = _BRACKET_SPACE.sub(lambda m: m.group(1) or m.group(2) or m.group(3), head)
    if limit and len(head) > limit:
        head = head[: limit - 1] + "…"
    return head


def unwrap(node):
    """(definition node, outer node): a decorated definition's outer node starts at its first
    decorator."""
    if node.type == "decorated_definition":
        inner = node.child_by_field_name("definition")
        if inner is not None:
            return inner, node
    return node, node


# Statements whose blocks can hold module-level definitions: `if TYPE_CHECKING:`, `try: import`.
_CONTAINERS = {"if_statement", "try_statement", "with_statement", "else_clause", "elif_clause",
               "except_clause", "finally_clause", "block"}


def _walk_defs(node, source: bytes, parent: str, out: FileSymbols, in_class: bool) -> None:
    for child in node.named_children:
        inner, outer = unwrap(child)
        t = inner.type
        if t == "function_definition":
            name = inner.child_by_field_name("name")
            if name is not None:
                out.defs.append(Symbol(_text(name), "method" if in_class else "function",
                                       outer.start_point[0] + 1, outer.end_point[0] + 1,
                                       parent, def_header(inner, source)))
        elif t == "class_definition":
            name = inner.child_by_field_name("name")
            if name is not None:
                cname = _text(name)
                out.defs.append(Symbol(cname, "class", outer.start_point[0] + 1,
                                       outer.end_point[0] + 1, parent, def_header(inner, source)))
                body = inner.child_by_field_name("body")
                if body is not None and not parent:      # methods of top-level classes
                    _walk_defs(body, source, cname, out, True)
        elif t == "expression_statement":
            for a in inner.named_children:
                if a.type == "assignment":
                    left = a.child_by_field_name("left")
                    if left is not None and left.type == "identifier":
                        out.defs.append(Symbol(_text(left), "variable", a.start_point[0] + 1,
                                               a.end_point[0] + 1, parent,
                                               _one_line(_text(a), 100)))
        elif t in ("import_statement", "import_from_statement") and not in_class:
            out.imports.extend(_imports(inner))
        elif t in _CONTAINERS and not in_class:
            _walk_defs(inner, source, parent, out, in_class)


def _imports(node) -> list[Import]:
    line = node.start_point[0] + 1
    out = []
    if node.type == "import_statement":
        for n in node.named_children:
            if n.type == "dotted_name":
                out.append(Import(_text(n), "", "", line))
            elif n.type == "aliased_import":
                name, alias = n.child_by_field_name("name"), n.child_by_field_name("alias")
                out.append(Import(_text(name), "", _text(alias) if alias else "", line))
        return out
    module_node = node.child_by_field_name("module_name")
    module = _text(module_node) if module_node is not None else ""
    for n in node.named_children:
        if n == module_node or (module_node is not None and n.start_byte == module_node.start_byte):
            continue
        if n.type == "dotted_name":
            out.append(Import(module, _text(n), "", line))
        elif n.type == "aliased_import":
            name, alias = n.child_by_field_name("name"), n.child_by_field_name("alias")
            out.append(Import(module, _text(name), _text(alias) if alias else "", line))
        elif n.type == "wildcard_import":
            out.append(Import(module, "*", "", line))
    return out


def extract_python(source: bytes, tree=None) -> FileSymbols:
    import tree_sitter as ts
    tree = tree or parse("python", source)
    out = FileSymbols()
    _walk_defs(tree.root_node, source, "", out, False)
    caps = ts.QueryCursor(_identifier_query()).captures(tree.root_node).get("id", [])
    refs, counts = out.refs, out.ref_counts
    for n in caps:
        name = n.text.decode("utf-8", "replace")
        if name in SKIP_REFS:
            continue
        counts[name] = counts.get(name, 0) + 1
        lines = refs.setdefault(name, [])
        if len(lines) < MAX_REF_LINES:
            ln = n.start_point[0] + 1
            if not lines or lines[-1] != ln:
                lines.append(ln)
    return out


def extract(lang: str, source: bytes) -> FileSymbols | None:
    """Symbols of one file, or None when the language isn't supported."""
    if lang == "python" and supported("python"):
        return extract_python(source)
    return None
