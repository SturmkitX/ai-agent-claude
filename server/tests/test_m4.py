"""M4 tests: the edit applier, plan parsing and checks, the edit grammar, and the smart and plan
routes end to end against a fake llama-swap."""

import json
import shutil
import textwrap
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient

from orchestrator import pipeline
from orchestrator.config import Settings, load_schema
from orchestrator.context.engine import Workspace
from orchestrator.edits import (EditBlock, EditError, Overlay, apply_block, apply_blocks,
                                check_imports, diff_stats, parse_blocks, reindent, unified_diff)
from orchestrator.llm import LlamaSwap
from orchestrator.planner import Plan, PlanError, Subtask, parse_plan, topo_order, validate
from orchestrator.server import create_app
from orchestrator.worker import edit_grammar, target_view

FIXTURE = Path(__file__).resolve().parent.parent / "bench" / "tasks" / "repos" / "invoicer"

CODE = textwrap.dedent("""\
    def total(items):
        subtotal = sum(items)
        return subtotal


    class Cart:
        def add(self, item):
            self.items.append(item)
            return self

        def clear(self):
            self.items = []
            return self
    """)


def block(search: str, replace: str, path: str = "a.py") -> EditBlock:
    return EditBlock(path, textwrap.dedent(search).strip("\n"), textwrap.dedent(replace).strip("\n"))


# ------------------------------------------------------------------ applier: exact

def test_exact_match():
    new, how = apply_block(CODE, block("""\
        def total(items):
            subtotal = sum(items)""", """\
        def total(items, tax=0.0):
            subtotal = sum(items) * (1 + tax)"""))
    assert how.how == "exact" and how.start == 1
    assert new.startswith("def total(items, tax=0.0):\n    subtotal = sum(items) * (1 + tax)\n    return subtotal\n")
    assert new.endswith("return self\n")          # trailing newline kept


def test_exact_match_ignores_trailing_whitespace_and_blank_edges():
    content = CODE.replace("return subtotal", "return subtotal   ")
    new, how = apply_block(content, EditBlock("a.py", "\n\n    return subtotal\n\n", "    return subtotal * 2"))
    assert how.how == "exact" and "return subtotal * 2\n" in new


def test_ambiguous_exact_match_fails():
    with pytest.raises(EditError, match="matches 2 places"):
        apply_block(CODE, block("            return self", "            return None"))


def test_deletion():
    search = "    def clear(self):\n        self.items = []\n        return self"
    new, how = apply_block(CODE, EditBlock("a.py", search, ""))
    assert how.how == "exact" and "def clear" not in new


# ------------------------------------------------------------------ applier: whitespace-tolerant

def test_whitespace_tolerant_match_reindents_replacement():
    # The model dropped the class indentation when quoting the method.
    new, how = apply_block(CODE, block("""\
        def clear(self):
            self.items = []""", """\
        def clear(self):
            self.items.clear()"""))
    assert how.how == "whitespace"
    assert "    def clear(self):\n        self.items.clear()\n        return self\n" in new


def test_whitespace_tolerant_match_with_extra_indent():
    tabbed = "if x:\n  y = 1\n  z = 2\n"
    new, how = apply_block(tabbed, EditBlock("a.py", "      y = 1\n      z = 2", "      y = 10\n      z = 20"))
    assert how.how == "whitespace" and new == "if x:\n  y = 10\n  z = 20\n"


def test_reindent_helper():
    assert reindent(["a", "    b"], ["x"], ["    x"]) == ["    a", "        b"]
    assert reindent(["    a", "        b"], ["    x"], ["x"]) == ["a", "    b"]
    assert reindent(["a"], ["x"], ["x"]) == ["a"]


# ------------------------------------------------------------------ applier: fuzzy

def test_fuzzy_match_tolerates_small_differences():
    # A typo in the copied line, and a changed comment.
    content = CODE.replace("subtotal = sum(items)", "subtotal = sum(items)  # the sum of all items")
    new, how = apply_block(content, block("""\
        def total(items):
            subtotal = sum(items)  # the sum of al items
            return subtotal""", """\
        def total(items):
            return sum(items)"""))
    assert how.how == "fuzzy" and 0.9 <= how.ratio < 1
    assert new.startswith("def total(items):\n    return sum(items)\n\n")


def test_fuzzy_short_search_must_name_the_same_identifiers():
    content = "from app.totals import calc_subtotal, calc_total\nx = 1\n"
    with pytest.raises(EditError, match="not found"):
        apply_block(content, EditBlock("a.py", "from app.totals import calc_subtotal, calc_totals", "y"))
    new, how = apply_block(content, EditBlock("a.py", "from app.totals import calc_subtotal,calc_total  # x",
                                              "from app.totals import calc_subtotal"))
    assert how.how == "fuzzy" and new.startswith("from app.totals import calc_subtotal\n")


def test_fuzzy_match_must_be_unique():
    content = "a = compute(1, 2, 3)\nb = total(a)\nprint(a, b)\n" * 2
    with pytest.raises(EditError, match="roughly matches 2 places"):
        apply_block(content, EditBlock("a.py", "a = compute(1, 2, 4)\nb = total(a)\nprint(a, b)", "a = 1"))


# ------------------------------------------------------------------ applier: failures, create

def test_no_match_reports_nearby_lines():
    with pytest.raises(EditError) as e:
        apply_block(CODE, block("""\
            def remove(self, item):
                self.items.remove(item)""", "pass"))
    err = e.value
    assert "not found" in str(err) and err.nearby
    assert "The closest lines in a.py are:" in err.for_model()


def test_missing_file_needs_empty_search():
    with pytest.raises(EditError, match="does not exist"):
        apply_block(None, block("x = 1", "x = 2"))


def test_create_and_append():
    new, how = apply_block(None, EditBlock("new.py", "", "print('hi')"))
    assert new == "print('hi')\n" and how.how == "create"
    new, how = apply_block("a = 1", EditBlock("a.py", "", "b = 2"))
    assert new == "a = 1\nb = 2\n" and how.how == "append"


def test_apply_blocks_is_all_or_nothing(tmp_path):
    (tmp_path / "a.py").write_text(CODE)
    ov = Overlay(tmp_path)
    good = block("    return subtotal", "    return subtotal + 1")
    bad = block("not in the file at all", "x")
    with pytest.raises(EditError):
        apply_blocks(ov, [good, bad])
    assert ov.changed() == {}
    apply_blocks(ov, [good])
    assert "subtotal + 1" in ov.read("a.py") and "subtotal + 1" not in (tmp_path / "a.py").read_text()


def test_apply_blocks_rejects_other_files(tmp_path):
    ov = Overlay(tmp_path)
    with pytest.raises(EditError, match="not one of the files"):
        apply_blocks(ov, [EditBlock("other.py", "", "x = 1")], allowed={"a.py"})


# ------------------------------------------------------------------ parsing blocks

def test_parse_blocks_tolerates_fences_and_paths():
    text = textwrap.dedent("""\
        ```python
        app/a.py
        <<<<<<< SEARCH
        x = 1
        =======
        x = 2
        >>>>>>> REPLACE
        ```

        **app/b.py**
        <<<<<<< SEARCH
        =======
        y = 3
        >>>>>>> REPLACE
        <<<<<<< SEARCH
        z = 1
        =======
        z = 2
        >>>>>>> REPLACE
        """)
    blocks = parse_blocks(text)
    assert [(b.path, b.search, b.replace) for b in blocks] == [
        ("app/a.py", "x = 1", "x = 2"), ("app/b.py", "", "y = 3"), ("app/b.py", "z = 1", "z = 2")]


def test_parse_blocks_errors():
    with pytest.raises(EditError, match="no file path"):
        parse_blocks("<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE\n")
    with pytest.raises(EditError, match="cut off"):
        parse_blocks("a.py\n<<<<<<< SEARCH\na\n=======\nb\n")
    assert parse_blocks("no blocks here") == []


def test_diff_helpers():
    d = unified_diff("a.py", "a\nb\n", "a\nc\n")
    assert d.startswith("--- a/a.py\n+++ b/a.py\n") and "-b\n+c\n" in d
    assert unified_diff("n.py", None, "x\n").startswith("--- /dev/null\n+++ b/n.py")
    assert diff_stats("a\nb\n", "a\nc\nd\n") == (2, 1)


# ------------------------------------------------------------------ grammar and schema

def test_edit_grammar_only_allows_given_paths():
    g = edit_grammar(["invoicer/money.py", 'we"ird.py'])
    assert 'path    ::= "invoicer/money.py" | "we\\"ird.py"' in g
    assert "{paths}" not in g and not any(l.startswith("#") for l in g.splitlines())
    assert g.startswith("root    ::= block+")
    # content lines can't start with 7 marker characters, so markers are always structure
    assert '"<"{1,6}' in g and '"="{1,6}' in g and '">"{1,6}' in g


def test_plan_schema_enforces_limits():
    s = load_schema("plan")
    sub = s["properties"]["subtasks"]
    assert sub["maxItems"] == 6 and sub["minItems"] == 1
    item = sub["items"]["properties"]
    assert item["files"]["maxItems"] == 2
    assert set(item["kind"]["enum"]) == {"edit", "create", "test", "explain"}
    assert item["goal"]["maxLength"] == 200 and s["properties"]["summary"]["maxLength"] == 300
    assert sub["items"]["additionalProperties"] is False


# ------------------------------------------------------------------ plans

def plan_json(*subtasks, summary="do it") -> str:
    return json.dumps({"summary": summary, "subtasks": [
        {"id": s[0], "kind": s[1], "goal": s[2], "files": s[3], "symbols": s[4] if len(s) > 4 else [],
         "depends_on": s[5] if len(s) > 5 else [], "check": ""} for s in subtasks]})


@pytest.fixture
def fixture_ws(tmp_path):
    repo = tmp_path / "invoicer"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    ws = Workspace(repo, tmp_path / "index")
    ws.refresh(force=True)
    yield ws
    ws.close()


def test_parse_plan_and_topo_order():
    plan = parse_plan(plan_json(("t2", "edit", "callers", ["b.py"], [], ["t1"]),
                                ("t1", "edit", "def", ["./a.py"], ["calc_total()"])))
    assert plan.subtasks[1].files == ["a.py"] and plan.subtasks[1].symbols == ["calc_total"]
    assert [s.id for s in topo_order(plan)] == ["t1", "t2"]


def test_parse_plan_errors():
    with pytest.raises(PlanError, match="not valid JSON"):
        parse_plan('{"summary": "x", "subtasks": [')
    with pytest.raises(PlanError, match="no subtasks"):
        parse_plan('{"summary": "x"}')


def test_topo_order_detects_cycles():
    plan = parse_plan(plan_json(("t1", "edit", "a", ["a.py"], [], ["t2"]),
                                ("t2", "edit", "b", ["b.py"], [], ["t1"])))
    with pytest.raises(PlanError, match="cycle"):
        topo_order(plan)


def test_validate_fixes_and_rejects(fixture_ws):
    plan = parse_plan(plan_json(
        ("t1", "edit", "rename", ["totals.py"], ["calc_total", "compute_total"]),   # short path
        ("t2", "edit", "callers", ["invoicer/nope.py"], [], ["t1", "t9", "t2"]),       # bad path, deps
        ("t3", "create", "new module", ["invoicer/config.py"]),
        ("t4", "test", "new test", ["tests/test_models.py"])))
    problems = validate(plan, fixture_ws)
    assert plan.subtasks[0].files == ["invoicer/totals.py"]
    assert plan.subtasks[1].depends_on == ["t1"]
    assert len(problems) == 1 and "invoicer/nope.py does not exist" in problems[0]
    assert any("compute_total" in n for n in plan.notes)          # new symbol noted, not rejected


def test_validate_limits(fixture_ws):
    plan = Plan("x", [Subtask(f"t{i}", "edit", "g", ["invoicer/a.py", "invoicer/b.py", "invoicer/c.py"])
                      for i in range(1, 8)])
    problems = validate(plan, fixture_ws)
    assert any("limit is 6" in p for p in problems)
    assert any("touches 3 files" in p for p in problems)


def test_target_view_whole_file_or_regions(fixture_ws):
    st = Subtask("t1", "edit", "change calc_tax to use a TAX_RATE constant", ["invoicer/totals.py"], ["calc_tax"])
    content = (fixture_ws.root / "invoicer/totals.py").read_text()
    whole, _ = target_view("invoicer/totals.py", content, st, 3000)
    assert "def calc_total" in whole and "only the relevant parts" not in whole
    part, tokens = target_view("invoicer/totals.py", content, st, 90)
    assert "def calc_tax" in part and "only the relevant parts" in part and tokens <= 90
    new, _ = target_view("invoicer/config.py", None, st, 100)
    assert "new file" in new


# ------------------------------------------------------------------ smart / plan end to end

class FakeModel:
    """Answers planning calls with a fixed plan and edit calls with per-task blocks."""

    def __init__(self, plan: str, edits: dict[str, list[str]]):
        self.plan, self.edits = plan, {k: list(v) for k, v in edits.items()}
        self.requests: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/running":
            return httpx.Response(200, json={"running": [{"model": "agent", "state": "ready"}]})
        body = json.loads(request.content)
        self.requests.append(body)
        if "response_format" in body and "subtasks" in json.dumps(body["response_format"]):
            content = self.plan
        elif "response_format" in body:
            content = json.dumps({"route": "smart"})
        else:
            task = next(t for t in self.edits if f"Task {t} " in body["messages"][1]["content"])
            content = self.edits[task].pop(0) if len(self.edits[task]) > 1 else self.edits[task][0]
        if body.get("stream"):
            # Stream in small pieces, so markers arrive split across chunks.
            pieces = [content[i:i + 7] for i in range(0, len(content), 7)]
            chunks = [{"choices": [{"delta": {"content": p}, "finish_reason": None}]} for p in pieces]
            chunks.append({"choices": [{"delta": {}, "finish_reason": "stop"}],
                           "timings": {"prompt_n": 100, "predicted_n": 20}})
            sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        msg = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
               "timings": {"prompt_n": 100, "predicted_n": 20}}
        return httpx.Response(200, json=msg)


RENAME_PLAN = plan_json(
    ("t1", "edit", "Rename calc_total to compute_total in totals.py", ["invoicer/totals.py"], ["calc_total"]),
    ("t2", "edit", "Use compute_total in report.py and the tests", ["invoicer/report.py", "tests/test_totals.py"],
     ["calc_total"], ["t1"]),
    summary="Rename calc_total to compute_total")

RENAME_EDITS = {
    "t1": ["invoicer/totals.py\n<<<<<<< SEARCH\ndef calc_total(invoice: Invoice) -> float:\n=======\n"
           "def compute_total(invoice: Invoice) -> float:\n>>>>>>> REPLACE\n"],
    "t2": [
        # first try: SEARCH that doesn't exist -> retried with the error
        "invoicer/report.py\n<<<<<<< SEARCH\nfrom invoicer.totals import calc_subtotal, calc_totals\n=======\nx\n>>>>>>> REPLACE\n",
        "invoicer/report.py\n<<<<<<< SEARCH\nfrom invoicer.totals import calc_subtotal, calc_total\n=======\n"
        "from invoicer.totals import calc_subtotal, compute_total\n>>>>>>> REPLACE\n\n"
        "invoicer/report.py\n<<<<<<< SEARCH\n    rows.append(render_line(\"Total\", calc_total(invoice)))\n=======\n"
        "    rows.append(render_line(\"Total\", compute_total(invoice)))\n>>>>>>> REPLACE\n\n"
        "tests/test_totals.py\n<<<<<<< SEARCH\nfrom invoicer.totals import calc_subtotal, calc_tax, calc_total\n=======\n"
        "from invoicer.totals import calc_subtotal, calc_tax, compute_total\n>>>>>>> REPLACE\n\n"
        "tests/test_totals.py\n<<<<<<< SEARCH\n    assert calc_total(inv) == 36.0\n=======\n"
        "    assert compute_total(inv) == 36.0\n>>>>>>> REPLACE\n"],
}


async def collect(gen):
    return [ev async for ev in gen]


def test_smart_plans_edits_and_proposes_diffs(fixture_ws):
    import asyncio
    fake = FakeModel(RENAME_PLAN, RENAME_EDITS)
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(fake.handler))
    request = "Rename calc_total to compute_total everywhere"
    from orchestrator.context.ranker import parse_request
    events = asyncio.run(collect(pipeline.smart({}, request, fixture_ws, parse_request(request), llm,
                                                Settings(plan_cache_s=0, verify=False))))
    result = next(e for e in events if isinstance(e, pipeline.Result))
    assert sorted(result.files) == ["invoicer/report.py", "invoicer/totals.py", "tests/test_totals.py"]
    for path, (_, new) in result.files.items():
        assert "calc_total" not in new
    # nothing written: propose mode
    assert "def calc_total" in (fixture_ws.root / "invoicer/totals.py").read_text()
    text = "".join(e.text for e in events if isinstance(e, pipeline.Text))
    assert text.count("```diff\n--- a/") == 3 and "**2/2 subtasks done**" in text
    progress = [e.text for e in events if isinstance(e, pipeline.Progress)]
    assert any(p.startswith("✓ t2") and "after a retry" in p for p in progress)

    plan_call = next(r for r in fake.requests if "response_format" in r)
    assert plan_call["chat_template_kwargs"] == {"enable_thinking": True}
    assert plan_call["thinking_budget_tokens"] == Settings().plan_thinking_budget
    edit_calls = [r for r in fake.requests if "grammar" in r]
    assert all(r["chat_template_kwargs"] == {"enable_thinking": False} for r in edit_calls)
    t2_calls = [r for r in edit_calls if "Task t2 " in r["messages"][1]["content"]]
    assert '"invoicer/report.py" | "tests/test_totals.py"' in t2_calls[0]["grammar"]
    # t2 sees t1's change as a summary diff, not t1's transcript
    assert "t1 (edit, done)" in t2_calls[0]["messages"][1]["content"]
    assert "+def compute_total" in t2_calls[0]["messages"][1]["content"]
    assert len(t2_calls[0]["messages"]) == 2
    # the retry carries the error and the actual lines
    retry = t2_calls[1]["messages"]
    assert retry[-1]["role"] == "user" and "could not be applied" in retry[-1]["content"]


def test_repeated_blocks_stop_generation_and_keep_the_good_ones(fixture_ws):
    """Seen live: the 4B wrote the two right blocks, then restated the change in wider blocks
    until max_tokens. The redundant block must end generation, not sink the edit."""
    import asyncio
    from orchestrator.context.ranker import parse_request
    good = RENAME_EDITS["t2"][1].split("\n\ntests/test_totals.py")[0]     # the two report.py blocks
    rambling = (good + "\n\ninvoicer/report.py\n<<<<<<< SEARCH\n"
                "    rows.append(render_line(\"Total\", calc_total(invoice)))\n=======\n"
                "    rows.append(render_line(\"Total\", compute_total(invoice)))\n>>>>>>> REPLACE\n"
                "\ninvoicer/report.py\n<<<<<<< SEARCH\ndef render_invoice(invoice: Invoice) -> str:\n")
    plan = plan_json(("t1", "edit", "Use compute_total in report.py", ["invoicer/report.py"], ["calc_total"]))
    totals = fixture_ws.root / "invoicer/totals.py"          # so the new import names something real
    totals.write_text(totals.read_text() + "\ncompute_total = calc_total\n")
    fake = FakeModel(plan, {"t1": [rambling]})
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(fake.handler))
    events = asyncio.run(collect(pipeline.smart({}, "x", fixture_ws, parse_request("x"), llm,
                                                Settings(plan_cache_s=0, verify=False))))
    result = next(e for e in events if isinstance(e, pipeline.Result))
    new = result.files["invoicer/report.py"][1]
    assert "calc_total" not in new and new.count("compute_total") == 2
    assert result.results[0].ok and result.results[0].attempts == 1


def test_check_imports_catches_names_the_module_lacks(fixture_ws):
    ov = Overlay(fixture_ws.root)
    report = ov.read("invoicer/report.py")
    ov.write("invoicer/report.py", report.replace(
        "from invoicer.totals import calc_subtotal, calc_total",
        "from invoicer.totals import calc_subtotal, calc_total, calc_discount\n"
        "from .money import round_cents\nfrom . import models\nimport os\nfrom pathlib import Path"))
    before_repair = ov.read("invoicer/report.py")
    msg, removed = check_imports(ov, ["invoicer/report.py"], repair=False)
    assert "imports calc_discount from invoicer/totals.py" in msg and not removed
    assert "round_cents" not in msg and "models" not in msg and "Path" not in msg
    assert ov.read("invoicer/report.py") == before_repair
    # defining the name in the module makes it fine
    ov_def = Overlay(fixture_ws.root, files=dict(ov.files), originals=dict(ov.originals))
    ov_def.write("invoicer/totals.py", ov_def.read("invoicer/totals.py") + "\n\ndef calc_discount(i):\n    return 0\n")
    assert check_imports(ov_def, ["invoicer/report.py"]) == ("", [])
    # a broken import that was there before the change is not the model's doing
    ov2 = Overlay(fixture_ws.root)
    ov2.originals["x.py"] = "from invoicer.totals import nope\n"
    ov2.files["x.py"] = "from invoicer.totals import nope\nA = 1\n"
    assert check_imports(ov2, ["x.py"]) == ("", [])


def test_check_imports_removes_a_stray_name_but_not_a_used_one(fixture_ws):
    ov = Overlay(fixture_ws.root)
    report = ov.read("invoicer/report.py")
    old = "from invoicer.totals import calc_subtotal, calc_total\n"
    ov.write("invoicer/report.py", report.replace(old, old.replace("calc_total", "calc_total, calc_discount")))
    msg, removed = check_imports(ov, ["invoicer/report.py"])
    assert msg == "" and [b.name for b in removed] == ["calc_discount"]
    assert ov.read("invoicer/report.py") == report            # back to the original import line
    # a lone bad name takes the whole statement with it
    ov.write("invoicer/report.py", report.replace(old, old + "from invoicer.money import nothing_here\n"))
    assert check_imports(ov, ["invoicer/report.py"])[0] == "" and ov.read("invoicer/report.py") == report
    # used in the code: that is a real error, for the model
    ov.write("invoicer/report.py", report.replace(old, old.replace("calc_total", "calc_total, calc_discount"))
             + "\nX = calc_discount\n")
    msg, removed = check_imports(ov, ["invoicer/report.py"])
    assert "calc_discount" in msg and not removed and "calc_discount" in ov.read("invoicer/report.py")


def _import_case(fixture_ws, use_it: bool):
    import asyncio
    from orchestrator.context.ranker import parse_request
    old_import = "from invoicer.totals import calc_subtotal, calc_total\n"
    line = '    rows.append(render_line("Total", calc_total(invoice)))\n'
    new_line = line.replace("Total", "Grand total", 1)
    if use_it:
        new_line = new_line.replace("calc_total(invoice)", "calc_discount(invoice)")
    body = "=======\n" + new_line + ">>>>>>> REPLACE\n"
    bad = ("invoicer/report.py\n<<<<<<< SEARCH\n" + old_import + "=======\n"
           + old_import.replace("calc_total", "calc_total, calc_discount") + ">>>>>>> REPLACE\n\n"
           "invoicer/report.py\n<<<<<<< SEARCH\n" + line + body)
    good = ("invoicer/report.py\n<<<<<<< SEARCH\n" + line + "=======\n"
            + line.replace("Total", "Grand total", 1) + ">>>>>>> REPLACE\n")
    plan = plan_json(("t1", "edit", "Rename the Total line", ["invoicer/report.py"], ["render_invoice"]))
    fake = FakeModel(plan, {"t1": [bad, good]})
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(fake.handler))
    events = asyncio.run(collect(pipeline.smart({}, "x", fixture_ws, parse_request("x"), llm,
                                                Settings(plan_cache_s=0, verify=False))))
    result = next(e for e in events if isinstance(e, pipeline.Result))
    return fake, events, result


def test_a_stray_import_of_a_missing_name_is_removed(fixture_ws):
    """Seen in M4 bench run 2: the discount line was right, but report.py also imported a
    calc_discount that totals.py doesn't have. A full retry then lost the good edit."""
    fake, events, result = _import_case(fixture_ws, use_it=False)
    new = result.files["invoicer/report.py"][1]
    assert "calc_discount" not in new and "Grand total" in new
    assert result.results[0].attempts == 1 and result.results[0].notes
    text = "".join(e.text for e in events if isinstance(e, pipeline.Text))
    assert "removed an import of calc_discount" in text


def test_a_used_missing_name_is_retried(fixture_ws):
    fake, events, result = _import_case(fixture_ws, use_it=True)
    new = result.files["invoicer/report.py"][1]
    assert "calc_discount" not in new and "Grand total" in new
    assert result.results[0].attempts == 2 and not result.results[0].notes
    retry = [r for r in fake.requests if "grammar" in r][1]["messages"][-1]["content"]
    assert "does not define it" in retry


def test_already_applied_and_noop_blocks():
    new, how = apply_block("a = 2\n", EditBlock("a.py", "a = 1", "a = 2"))
    assert how.how == "already" and new == "a = 2\n"
    new, how = apply_block("a = 1\n", EditBlock("a.py", "a = 1", "a = 1"))
    assert how.how == "noop" and new == "a = 1\n"


def test_repeated_create_is_already_applied():
    new, how = apply_block("TAX_RATE = 0.2\n", EditBlock("c.py", "", "TAX_RATE = 0.2"))
    assert how.how == "already" and new == "TAX_RATE = 0.2\n"


def test_rambling_after_a_good_create_keeps_it(fixture_ws):
    """Seen live: a correct create, the same create again, prose, then a broken block."""
    import asyncio
    from orchestrator.context.ranker import parse_request
    out = ("invoicer/config.py\n<<<<<<< SEARCH\n=======\nTAX_RATE = 0.2\n>>>>>>> REPLACE\n"
           "No, that's not right. Let me create the file properly:\n\n"
           "invoicer/config.py\n<<<<<<< SEARCH\n\n>>>>>>> REPLACE\n")
    plan = plan_json(("t1", "create", "Create invoicer/config.py with TAX_RATE = 0.2", ["invoicer/config.py"]))
    fake = FakeModel(plan, {"t1": [out]})
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(fake.handler))
    events = asyncio.run(collect(pipeline.smart({}, "x", fixture_ws, parse_request("x"), llm,
                                                Settings(plan_cache_s=0, verify=False))))
    result = next(e for e in events if isinstance(e, pipeline.Result))
    assert result.files["invoicer/config.py"] == (None, "TAX_RATE = 0.2\n")
    assert result.results[0].ok


def test_a_failing_later_block_is_left_out_with_a_warning(fixture_ws):
    """Seen live: the right rename in totals.py, then a block for report.py's import line
    written under totals.py (another subtask's work)."""
    import asyncio
    from orchestrator.context.ranker import parse_request
    out = (RENAME_EDITS["t1"][0]
           + "invoicer/totals.py\n<<<<<<< SEARCH\nfrom invoicer.totals import calc_subtotal, calc_total\n"
             "=======\nfrom invoicer.totals import calc_subtotal, compute_total\n>>>>>>> REPLACE\n")
    plan = plan_json(("t1", "edit", "Rename calc_total to compute_total in totals.py", ["invoicer/totals.py"]))
    fake = FakeModel(plan, {"t1": [out]})
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(fake.handler))
    events = asyncio.run(collect(pipeline.smart({}, "x", fixture_ws, parse_request("x"), llm,
                                                Settings(plan_cache_s=0, verify=False))))
    result = next(e for e in events if isinstance(e, pipeline.Result))
    assert "def compute_total(" in result.files["invoicer/totals.py"][1]
    r = result.results[0]
    assert r.ok and r.attempts == 1 and "not found" in r.dropped
    text = "".join(e.text for e in events if isinstance(e, (pipeline.Text, pipeline.Progress)))
    assert "left out a later" in text and "check that the change is complete" in text


def test_workers_see_the_users_request_verbatim(fixture_ws):
    import asyncio
    from orchestrator.context.ranker import parse_request
    request = 'Add a `currency` parameter to format_amount, like "12.50 USD".'
    plan = plan_json(("t1", "edit", "Add a currency_code parameter", ["invoicer/money.py"], ["format_amount"]))
    edit = ("invoicer/money.py\n<<<<<<< SEARCH\ndef format_amount(amount: float, symbol: str = \"€\") -> str:\n"
            "=======\ndef format_amount(amount: float, symbol: str = \"€\", currency: str = \"\") -> str:\n"
            ">>>>>>> REPLACE\n")
    fake = FakeModel(plan, {"t1": [edit]})
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(fake.handler))
    asyncio.run(collect(pipeline.smart({}, request, fixture_ws, parse_request(request), llm,
                                       Settings(plan_cache_s=0, verify=False))))
    (call,) = [r for r in fake.requests if "grammar" in r]
    user = call["messages"][1]["content"]
    assert "for reference only" in user and request in user and "Do only this task." in user
    assert user.index(request) < user.index("Task t1 (edit)")          # the task stays last


def test_edit_token_cap_scales_with_target(fixture_ws):
    from orchestrator.worker import edit_token_cap
    small = Subtask("t1", "edit", "g", ["invoicer/money.py"])
    assert 256 <= edit_token_cap(small, Overlay(fixture_ws.root), Settings()) < 700
    assert edit_token_cap(Subtask("t1", "create", "g", ["new.py"]), Overlay(fixture_ws.root), Settings()) == 256


def test_failed_subtask_skips_dependents(fixture_ws):
    import asyncio
    from orchestrator.context.ranker import parse_request
    bad = {"t1": ["invoicer/totals.py\n<<<<<<< SEARCH\nnothing like this\n=======\nx\n>>>>>>> REPLACE\n"],
           "t2": RENAME_EDITS["t2"]}
    fake = FakeModel(RENAME_PLAN, bad)
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(fake.handler))
    events = asyncio.run(collect(pipeline.smart({}, "rename", fixture_ws, parse_request("rename"), llm,
                                                Settings(plan_cache_s=0, verify=False))))
    progress = [e.text for e in events if isinstance(e, pipeline.Progress)]
    assert any(p.startswith("✗ t1") for p in progress)
    assert any(p.startswith("✗ t2 skipped") for p in progress)
    text = "".join(e.text for e in events if isinstance(e, pipeline.Text))
    assert "**0/2 subtasks done**" in text and "t1 failed" in text


def test_replan_once_then_fail_clearly(fixture_ws):
    import asyncio
    from orchestrator.context.ranker import parse_request
    bad_plan = plan_json(("t1", "edit", "x", ["invoicer/does_not_exist.py"]))
    fake = FakeModel(bad_plan, {})
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(fake.handler))
    events = asyncio.run(collect(pipeline.smart({}, "do x", fixture_ws, parse_request("do x"), llm,
                                                Settings(plan_cache_s=0, verify=False))))
    plan_calls = [r for r in fake.requests if "response_format" in r]
    assert len(plan_calls) == 2
    assert "rejected" in plan_calls[1]["messages"][1]["content"]
    text = "".join(e.text for e in events if isinstance(e, pipeline.Text))
    assert "couldn't make a usable plan" in text and "does_not_exist.py" in text


def test_plan_mode_then_smart_reuses_the_plan(fixture_ws, tmp_path):
    fake = FakeModel(RENAME_PLAN, RENAME_EDITS)
    s = Settings(workspace=fixture_ws.root, index_dir=tmp_path / "idx2", verify=False)
    llm = LlamaSwap("http://swap", transport=httpx.MockTransport(fake.handler))
    pipeline._plan_cache = None
    msg = [{"role": "user", "content": "Rename calc_total to compute_total everywhere"}]
    with TestClient(create_app(s, llm)) as c:
        r = c.post("/v1/chat/completions", json={"model": "plan", "messages": msg})
        text = r.json()["choices"][0]["message"]["content"]
        assert "**Plan:** Rename calc_total to compute_total" in text
        assert "t2. **edit** `invoicer/report.py`, `tests/test_totals.py` (after t1)" in text
        assert not [x for x in fake.requests if "grammar" in x]            # nothing executed
        r = c.post("/v1/chat/completions", json={"model": "smart", "messages": msg})
        text = r.json()["choices"][0]["message"]["content"]
    assert "using the plan from the earlier `plan` request" in text
    assert len([x for x in fake.requests if "response_format" in x and "subtasks" in json.dumps(x)]) == 1
    assert "```diff" in text
