"""M3 tests: skeletons, symbols, the FTS5 index, the ranker, and context in quick answers.

The timing test builds a 50K-line repo in a temp folder, so the M3 done-when (index < 60 s,
query < 200 ms) is checked on every run without downloading anything.
"""

import json
import os
import time
import textwrap
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient

from orchestrator.config import Settings
from orchestrator.context.engine import ContextEngine, Workspace
from orchestrator.context.index_fts import (CodeIndex, camel_words, fts_query, make_chunks,
                                            split_identifier)
from orchestrator.context.ranker import Ranker, parse_fence_info, parse_request
from orchestrator.context.skeleton import python_skeleton, skeleton
from orchestrator.context.symbols_treesitter import extract_python
from orchestrator.llm import LlamaSwap
from orchestrator.project import find_root, is_ignored, load_project
from orchestrator.server import create_app

SAMPLE = textwrap.dedent('''\
    """Billing helpers.

    Second paragraph is not shown.
    """
    from __future__ import annotations

    import math
    from .models import Invoice as Inv, Line

    TAX_RATE = 0.2
    _CACHE = {}
    LONG = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"


    def total(lines: list[Line], *, tax: float = TAX_RATE) -> float:
        """Sum the lines and add tax."""
        subtotal = sum(l.amount for l in lines)
        return round(subtotal * (1 + tax), 2)


    def _helper(x):
        return x


    async def fetch(
        url: str,  # the endpoint
        retries: int = 3,
    ) -> bytes:
        return b""


    @dataclass(frozen=True)
    class Money:
        """An amount in a currency.

        Immutable.
        """
        amount: float
        currency: str = "EUR"

        def __add__(self, other: "Money") -> "Money":
            return Money(self.amount + other.amount, self.currency)

        @property
        def cents(self) -> int:
            """The amount in cents."""
            return int(self.amount * 100)

        def _round(self):
            pass


    if __name__ == "__main__":
        print(total([]))
    ''')


# ------------------------------------------------------------------ skeleton (M3 done-when)

def test_skeleton_keeps_signatures_and_docstrings_only():
    sk = python_skeleton(SAMPLE)
    assert sk == textwrap.dedent('''\
        """Billing helpers."""
        TAX_RATE = 0.2
        LONG_LINE
        def total(lines: list[Line], *, tax: float = TAX_RATE) -> float:
            """Sum the lines and add tax."""
        async def fetch(url: str, retries: int = 3) -> bytes: ...
        @dataclass(frozen=True)
        class Money:
            """An amount in a currency."""
            amount: float
            currency: str = "EUR"
            def __add__(self, other: "Money") -> "Money": ...
            @property
            def cents(self) -> int:
                """The amount in cents."""''').replace("LONG_LINE", 'LONG = "' + "x" * 71 + "…")


def test_skeleton_has_no_bodies():
    sk = python_skeleton(SAMPLE)
    for body_text in ("round(subtotal", "return Money(", "int(self.amount", "print(total", "return b"):
        assert body_text not in sk
    assert len(sk) < len(SAMPLE) * 0.6


def test_skeleton_options():
    private = python_skeleton(SAMPLE, private=True)
    assert "def _helper(x): ..." in private and "def _round(self): ..." in private
    assert "_CACHE = {}" in private
    with_imports = python_skeleton(SAMPLE, imports=True)
    assert "from .models import Invoice as Inv, Line" in with_imports
    no_docs = python_skeleton(SAMPLE, doc_lines=0)
    assert '"""' not in no_docs and "def total(lines: list[Line], *, tax: float = TAX_RATE) -> float: ..." in no_docs
    only = python_skeleton(SAMPLE, only={"Money"})
    assert only.startswith("@dataclass(frozen=True)\nclass Money:") and "def total" not in only
    assert "TAX_RATE" not in only and "Billing helpers" not in only


def test_skeleton_multiline_docstring_and_comment_in_header():
    src = textwrap.dedent('''\
        class A(Base):  # a comment
            """First line
            second line
            third line
            fourth line"""
            def f(self): ...
        ''')
    sk = python_skeleton(src, doc_lines=2)
    assert sk == 'class A(Base):\n    """First line\n    second line"""\n    def f(self): ...'


def test_skeleton_empty_class_and_unsupported_language():
    assert python_skeleton("class E:\n    pass\n") == "class E: ..."
    assert skeleton("int main() { return 0; }", "c") is None


def test_skeleton_survives_syntax_errors():
    sk = python_skeleton("def ok(a):\n    return a\n\ndef broken(:\n    pass\n")
    assert "def ok(a): ..." in sk


# ------------------------------------------------------------------ symbols

def test_extract_definitions_imports_and_references():
    syms = extract_python(SAMPLE.encode())
    by_name = {s.qualname: s for s in syms.defs}
    assert by_name["total"].kind == "function" and by_name["total"].line == 15
    assert by_name["total"].signature == "def total(lines: list[Line], *, tax: float = TAX_RATE) -> float"
    assert by_name["fetch"].signature == "async def fetch(url: str, retries: int = 3) -> bytes"
    assert by_name["Money"].kind == "class" and by_name["Money"].line == 32   # the decorator line
    assert by_name["Money.cents"].kind == "method" and by_name["Money.cents"].parent == "Money"
    assert by_name["TAX_RATE"].kind == "variable"
    mods = {(i.module, i.name, i.alias) for i in syms.imports}
    assert ("math", "", "") in mods and (".models", "Invoice", "Inv") in mods and (".models", "Line", "") in mods
    assert syms.ref_counts["TAX_RATE"] >= 2 and "self" not in syms.refs


# ------------------------------------------------------------------ project config

def test_project_config_and_ignore(tmp_path):
    (tmp_path / ".smallagent.yaml").write_text(
        "languages: [python]\ncommands: {test: 'pytest -q'}\nignore: [generated, docs/build, '*.min.js']\nmode: apply\n")
    cfg = load_project(tmp_path)
    assert cfg.commands == {"test": "pytest -q"} and cfg.mode == "apply"
    assert cfg.ignored("generated/x.py") and cfg.ignored("a/generated/x.py")
    assert cfg.ignored("docs/build/index.html") and not cfg.ignored("docs/index.md")
    assert cfg.ignored("static/app.min.js") and cfg.ignored("node_modules/x/y.js")
    assert cfg.ignored(".venv/lib/site.py") and cfg.ignored("pkg.egg-info/PKG-INFO")
    assert not cfg.ignored("src/app.py")
    assert is_ignored("a/b/c", ["b"])
    (tmp_path / "src" / "deep").mkdir(parents=True)
    assert find_root(tmp_path / "src" / "deep") == tmp_path


# ------------------------------------------------------------------ index

def make_repo(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text), encoding="utf-8")


REPO = {
    "app/billing.py": SAMPLE,
    "app/report.py": '''\
        from app.billing import total, Money

        class ReportWriter:
            """Writes invoice reports."""
            def render(self, lines):
                return f"Total: {total(lines)}"

        def write_report(lines):
            return ReportWriter().render(lines)
        ''',
    "app/http_client.py": '''\
        class MockTransport:
            def handle_request(self, request):
                return None
        ''',
    "tests/test_billing.py": '''\
        from app.billing import total

        def test_total():
            assert total([]) == 0
        ''',
    "node_modules/lib/index.js": "function total() {}\n",
    "generated/big.py": "def total():\n    pass\n",
    "logo.png": "not really a png",
    "data.bin": "\0\0\0binary",
    "README.md": "# Billing\nComputes invoice totals with tax.\n",
}


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "proj"
    make_repo(root, REPO)
    (root / ".smallagent.yaml").write_text("ignore: [generated]\n")
    return root


def open_index(root: Path, tmp_path: Path) -> CodeIndex:
    return CodeIndex(root, tmp_path / "idx.sqlite", load_project(root).ignored)


def test_index_respects_ignores_and_skips_binaries(repo, tmp_path):
    ix = open_index(repo, tmp_path)
    stats = ix.update()
    files = ix.files()
    assert "app/billing.py" in files and "README.md" in files
    assert not any(f.startswith(("node_modules", "generated")) for f in files)
    assert "logo.png" not in files and "data.bin" not in files      # skipped by extension / content
    assert stats.indexed == stats.files - 0 and stats.chunks > 0


def test_index_is_incremental(repo, tmp_path):
    ix = open_index(repo, tmp_path)
    first = ix.update()
    assert first.indexed >= 5
    again = ix.update()
    assert again.indexed == 0 and again.removed == 0
    p = repo / "app" / "report.py"
    p.write_text(p.read_text() + "\ndef extra_summary():\n    return 1\n")
    os.utime(p, ns=(time.time_ns(), time.time_ns() + 10_000_000))
    (repo / "app" / "http_client.py").unlink()
    third = ix.update()
    assert third.indexed == 1 and third.removed == 1
    assert ix.definitions("extra_summary")[0].path == "app/report.py"
    assert not ix.definitions("MockTransport")
    assert not ix.search(["MockTransport"])
    ix.close()
    reopened = open_index(repo, tmp_path)               # state survives a restart
    assert reopened.update().indexed == 0


def test_index_symbols_references_and_paths(repo, tmp_path):
    ix = open_index(repo, tmp_path)
    ix.update()
    (d,) = ix.definitions("total")
    assert d.path == "app/billing.py" and d.kind == "function"
    assert ix.definitions("Money.cents")[0].kind == "method"
    users = {p for p, _, _ in ix.references("total")}
    assert {"app/report.py", "tests/test_billing.py", "app/billing.py"} <= users
    assert ("app.billing", "total", "") in ix.imports_of("app/report.py")
    assert ix.resolve_path("report.py") == "app/report.py"
    assert ix.resolve_path(str(repo / "app" / "report.py")) == "app/report.py"
    assert ix.resolve_path("./app/billing.py") == "app/billing.py"
    assert ix.resolve_path("nope.py") is None
    assert ix.known_names(["total", "Money", "nothing_here"]) == {"total", "Money"}


def test_search_finds_snake_and_camel_case(repo, tmp_path):
    ix = open_index(repo, tmp_path)
    ix.update()
    hits = ix.search(["write_report"])
    assert hits[0].path == "app/report.py" and hits[0].symbol == "write_report"
    assert ix.search(["transport"])[0].symbol == "MockTransport"        # camelCase part
    assert ix.search(["invoice", "tax"])                                  # plain words, porter stems
    assert ix.search([]) == [] and ix.search(['"; DROP TABLE']) == []


def test_identifier_helpers():
    assert split_identifier("fit_budget") == ["fit", "budget"]
    assert split_identifier("MockTransport") == ["mock", "transport"]
    assert split_identifier("HTTPServer2") == ["http", "server", "2"]
    assert camel_words("x = MockTransport(); y = plain_name") == "mock transport"
    assert fts_query(["fit_budget", "ranker", "fit_budget"]) == '"fit budget" OR "ranker"'
    assert fts_query(["", "__"]) is None


def test_chunks_follow_definitions():
    lines = SAMPLE.splitlines()
    syms = extract_python(SAMPLE.encode())
    chunks = make_chunks(len(lines), syms.defs, lines)
    names = [c[2] for c in chunks]
    assert "total" in names and "Money" in names and "fetch" in names
    covered = set()
    for s, e, _, _ in chunks:
        assert s <= e
        assert not covered & set(range(s, e + 1))       # no overlaps
        covered |= set(range(s, e + 1))


# ------------------------------------------------------------------ request parsing and ranking

def test_parse_fence_info():
    assert parse_fence_info("python src/a.py (10-20)") == ("python", "src/a.py", 10, 20)
    assert parse_fence_info("python") == ("python", None, None, None)
    assert parse_fence_info("src/a.py") == ("python", "src/a.py", None, None)
    assert parse_fence_info("py C:\\work\\a.py") == ("py", "C:\\work\\a.py", None, None)


def test_parse_request():
    info = parse_request("Add a `currency` argument to format_amount in app/report.py and update "
                         "ReportWriter.render\n```python app/billing.py (15-19)\ndef total(): pass\n```")
    assert "format_amount" in info.names and "ReportWriter.render" in info.names
    assert "currency" in info.names
    assert info.paths == ["app/report.py"]
    assert info.blocks[0].path == "app/billing.py" and info.blocks[0].start == 15
    assert "Add" not in info.words and "total" not in info.names     # code isn't the instruction


def test_ranker_prefers_definitions_and_fits_budget(repo, tmp_path):
    ix = open_index(repo, tmp_path)
    ix.update()
    pack = Ranker(ix, 400).rank(parse_request("What does write_report return?"))
    kinds = {(i.kind, i.path) for i in pack.items}
    assert ("definition", "app/report.py") in kinds
    assert pack.tokens <= 400
    best = max(pack.items, key=lambda i: i.score)
    assert best.kind == "definition" and "def write_report" in best.text
    text = pack.render()
    assert text.rstrip().endswith("```")
    assert text.index("write_report") > 0


def test_ranker_uses_fallbacks_when_tight(repo, tmp_path):
    ix = open_index(repo, tmp_path)
    ix.update()
    full = Ranker(ix, 3000).rank(parse_request("explain app/billing.py"))
    assert any(i.kind == "file" and i.path == "app/billing.py" for i in full.items)
    tight = Ranker(ix, 250).rank(parse_request("explain app/billing.py"))
    sk = [i for i in tight.items if i.path == "app/billing.py"]
    assert sk and sk[0].kind == "skeleton" and "round(subtotal" not in sk[0].text
    assert tight.tokens <= 250


def test_ranker_skips_files_the_user_already_sent(repo, tmp_path):
    ix = open_index(repo, tmp_path)
    ix.update()
    msg = ("Explain this\n```python app/report.py\n" + (repo / "app/report.py").read_text() + "```")
    pack = Ranker(ix, 1500).rank(parse_request(msg))
    assert not any(i.path == "app/report.py" for i in pack.items)
    sigs = [i for i in pack.items if i.kind == "signatures"]
    assert sigs and "def total(" in sigs[0].text      # what the sent code calls, from elsewhere


def test_ranker_penalizes_tests_unless_asked(repo, tmp_path):
    ix = open_index(repo, tmp_path)
    ix.update()
    pack = Ranker(ix, 3000).rank(parse_request("how is total computed"))
    by_path = {i.path: i.score for i in pack.items if i.path}
    assert by_path["app/billing.py"] > by_path.get("tests/test_billing.py", 0)


def test_engine_finds_root_from_absolute_paths(repo, tmp_path):
    eng = ContextEngine(tmp_path / "indexes")
    text = f"what is this?\n```python {repo / 'app' / 'report.py'} (3-5)\nclass ReportWriter:\n```"
    ws, info = eng.workspace_for(text)
    assert ws is not None and ws.root == repo.resolve()
    ws2, _ = eng.workspace_for("no paths here")
    assert ws2 is None
    eng.close()


# ------------------------------------------------------------------ quick answers get context

class FakeSwap:
    def __init__(self):
        self.requests = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/running":
            return httpx.Response(200, json={"running": [{"model": "agent", "state": "ready"}]})
        body = json.loads(request.content)
        self.requests.append(body)
        chunks = [{"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}]
        sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})


def test_quick_answer_includes_repository_context(repo, tmp_path):
    fake = FakeSwap()
    s = Settings(workspace=repo, index_dir=tmp_path / "indexes")
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(fake.handler))
    with TestClient(create_app(s, llm)) as c:
        with c.stream("POST", "/v1/chat/completions", json={
                "model": "quick", "stream": True,
                "messages": [{"role": "user", "content": "What does write_report return?"}]}) as r:
            text = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "")
                           for l in r.iter_lines() if l.startswith("data: {"))
    assert "context: " in text and "definition" in text
    (req,) = fake.requests
    user = req["messages"][-1]["content"]
    assert "def write_report(lines):" in user
    assert user.rstrip().endswith("What does write_report return?")     # instruction stays last


# ------------------------------------------------------------------ M3 done-when: 50K lines

def synthetic_repo(root: Path, n_files: int = 250, funcs: int = 25) -> int:
    """A Python repo of n_files modules with `funcs` documented functions each; returns lines."""
    total = 0
    for f in range(n_files):
        parts = [f'"""Module {f} of the synthetic benchmark."""', "import math", ""]
        for i in range(funcs):
            parts += [f"def compute_{f}_{i}(value: float, scale: float = {i}.0) -> float:",
                      f'    """Scale value {i} times and add a correction term."""',
                      f"    result = value * scale + math.sqrt(abs(value))",
                      f"    if result > {i * 10}:",
                      f"        result = result - helper_{f}(value)",
                      "    return result", "", ""]
        parts += [f"def helper_{f}(x: float) -> float:", "    return x / 2", ""]
        text = "\n".join(parts) + "\n"
        d = root / f"pkg{f // 50}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"mod_{f}.py").write_text(text, encoding="utf-8")
        total += text.count("\n")
    return total


def test_m3_done_when_50k_lines(tmp_path):
    root = tmp_path / "big"
    lines = synthetic_repo(root)
    assert lines >= 50_000
    ws = Workspace(root, tmp_path / "indexes")
    t0 = time.perf_counter()
    stats = ws.refresh(force=True)
    index_s = time.perf_counter() - t0
    assert stats.lines >= 50_000
    assert index_s < 60, f"indexing took {index_s:.1f} s"

    info = parse_request("Why does compute_120_7 subtract helper_120? Explain the correction term.")
    t0 = time.perf_counter()
    pack = ws.gather(info, 3000)
    query_ms = (time.perf_counter() - t0) * 1000
    assert query_ms < 200, f"query took {query_ms:.0f} ms"
    assert any(i.kind == "definition" and "compute_120_7" in i.text for i in pack.items)
    ws.close()
