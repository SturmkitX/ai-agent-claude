"""Check: calc_total is gone everywhere, compute_total is defined and used."""
import pathlib
import sys

sys.path.insert(0, ".")
src = {p.as_posix(): p.read_text(encoding="utf-8") for p in pathlib.Path(".").rglob("*.py")}
left = [p for p, t in src.items() if "calc_total" in t]
assert not left, f"calc_total still in {left}"
assert "def compute_total(" in src["invoicer/totals.py"]
assert "compute_total" in src["invoicer/report.py"]
assert "compute_total" in src["tests/test_totals.py"]

from invoicer.totals import compute_total  # noqa: E402,F401
