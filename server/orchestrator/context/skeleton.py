"""Skeleton views: signatures and docstrings only, no bodies (PLAN §5.2 step 1).

A skeleton tells the model what a file offers (names, parameters, return types, what each
thing is for) at a fraction of the tokens of the code. Example output:

    \"\"\"Chat message helpers.\"\"\"
    CHARS_PER_TOKEN = 3.2
    def estimate_tokens(text: str) -> int: ...
    class Settings:
        \"\"\"Orchestrator settings.\"\"\"
        host: str = "127.0.0.1"
        @classmethod
        def load(cls) -> "Settings": ...
"""

from __future__ import annotations

import inspect

from orchestrator.context.symbols_treesitter import _CONTAINERS, def_header, parse, supported, unwrap

INDENT = "    "
MAX_VALUE_CHARS = 80       # long assignment values are cut


def _is_private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _docstring(body) -> str | None:
    if body is None:
        return None
    for child in body.named_children:
        if child.type == "comment":
            continue
        if child.type == "expression_statement" and child.named_child_count == 1:
            s = child.named_children[0]
            if s.type == "string":
                return _string_value(s.text.decode("utf-8", "replace"))
        return None
    return None


def _string_value(text: str) -> str:
    i = 0
    while i < len(text) and text[i] not in "'\"":
        i += 1                                   # r, u, b, f prefixes
    text = text[i:]
    for q in ('"""', "'''", '"', "'"):
        if text.startswith(q) and text.endswith(q) and len(text) >= 2 * len(q):
            return inspect.cleandoc(text[len(q):-len(q)])
    return text


def _doc_lines(doc: str, max_lines: int) -> list[str]:
    """The docstring's first paragraph, at most max_lines lines."""
    lines = []
    for line in doc.strip().splitlines():
        if not line.strip():
            break
        lines.append(line.rstrip())
        if len(lines) >= max_lines:
            break
    return lines


def _emit_doc(doc: str | None, indent: str, max_lines: int, out: list[str]) -> bool:
    if not doc or max_lines <= 0:
        return False
    lines = _doc_lines(doc, max_lines)
    if not lines:
        return False
    text = "\n".join(lines).replace('"""', r'\"\"\"')
    body = text.replace("\n", "\n" + indent)
    out.append(f'{indent}"""{body}"""')
    return True


def _assignment_line(node) -> str | None:
    """'NAME = value' or 'name: type = value' for a single-target assignment, else None."""
    if node.type != "expression_statement" or node.named_child_count != 1:
        return None
    a = node.named_children[0]
    if a.type != "assignment":
        return None
    left = a.child_by_field_name("left")
    if left is None or left.type != "identifier":
        return None
    text = " ".join(a.text.decode("utf-8", "replace").split())
    if len(text) > MAX_VALUE_CHARS:
        text = text[: MAX_VALUE_CHARS - 1] + "…"
    return text


class _Writer:
    def __init__(self, source: bytes, private: bool, imports: bool, doc_lines: int,
                 variables: bool, only: set[str] | None):
        self.source, self.private, self.imports = source, private, imports
        self.doc_lines, self.variables, self.only = doc_lines, variables, only
        self.out: list[str] = []

    def block(self, node, depth: int, in_class: bool) -> None:
        indent = INDENT * depth
        seen: set[str] = set()
        for child in node.named_children:
            inner, outer = unwrap(child)
            t = inner.type
            if t in ("function_definition", "class_definition"):
                name_node = inner.child_by_field_name("name")
                name = name_node.text.decode("utf-8", "replace") if name_node else ""
                if depth == 0 and self.only is not None and name not in self.only:
                    continue
                if (_is_private(name) and not self.private) or name in seen:
                    continue
                seen.add(name)
                self.definition(inner, outer, depth, t == "class_definition")
            elif t == "expression_statement":
                if not self.variables or (depth == 0 and self.only is not None):
                    continue
                line = _assignment_line(inner)
                if line is None:
                    continue
                name = line.split("=")[0].split(":")[0].strip()
                if (_is_private(name) and not self.private) or name == "__all__":
                    continue
                self.out.append(indent + line)
            elif t in ("import_statement", "import_from_statement", "future_import_statement"):
                if self.imports and depth == 0 and self.only is None:
                    self.out.append(" ".join(inner.text.decode("utf-8", "replace").split()))
            elif t in _CONTAINERS and not in_class:
                if t == "if_statement" and b"__main__" in (inner.child_by_field_name("condition").text
                                                          if inner.child_by_field_name("condition") else b""):
                    continue
                self.block(inner, depth, in_class)

    def definition(self, inner, outer, depth: int, is_class: bool) -> None:
        indent = INDENT * depth
        if outer is not inner:
            for d in outer.named_children:
                if d.type == "decorator":
                    self.out.append(indent + " ".join(d.text.decode("utf-8", "replace").split()))
        header = def_header(inner, self.source, limit=None)
        body = inner.child_by_field_name("body")
        doc = _docstring(body)
        start = len(self.out)
        self.out.append(f"{indent}{header}:")
        has_doc = _emit_doc(doc, indent + INDENT, self.doc_lines, self.out)
        if is_class and body is not None:
            before = len(self.out)
            self.block(body, depth + 1, True)
            if len(self.out) > before:
                return
        if not has_doc:
            self.out[start] += " ..."      # `def f(a): ...` on one line


def python_skeleton(source: str | bytes, *, private: bool = False, imports: bool = False,
                    doc_lines: int = 3, variables: bool = True,
                    only: set[str] | None = None) -> str:
    """The skeleton of a Python module.

    private:   include _private names (dunders are always included)
    imports:   include import lines
    doc_lines: docstring lines kept per definition (0 drops docstrings)
    variables: include single-line module and class assignments
    only:      top-level names to include; None means the whole module (with its docstring)
    """
    src = source.encode("utf-8") if isinstance(source, str) else source
    tree = parse("python", src)
    w = _Writer(src, private, imports, doc_lines, variables, only)
    if only is None:
        _emit_doc(_docstring(tree.root_node), "", w.doc_lines, w.out)
    w.block(tree.root_node, 0, False)
    return "\n".join(w.out)


def skeleton(source: str | bytes, lang: str, **kw) -> str | None:
    """The skeleton of a file, or None if the language has no skeleton support."""
    if lang == "python" and supported("python"):
        return python_skeleton(source, **kw)
    return None
