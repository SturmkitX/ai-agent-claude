"""Check: a Discount line between Subtotal and Total, only for a non-zero discount."""
import pathlib
import sys

sys.path.insert(0, ".")
from invoicer.models import Invoice  # noqa: E402
from invoicer.report import render_invoice  # noqa: E402

inv = Invoice("1", "ACME", discount=5.0)
inv.add("thing", 2, 10.0)
lines = render_invoice(inv).splitlines()
labels = [line.split()[0] if line.strip() else "" for line in lines]
assert "Discount" in labels, lines
assert labels.index("Subtotal") < labels.index("Discount") < labels.index("Total"), lines
assert "5.00" in lines[labels.index("Discount")], lines

plain = Invoice("2", "ACME")
plain.add("thing", 1, 1.0)
assert "Discount" not in render_invoice(plain)

tests = pathlib.Path("tests/test_report.py").read_text(encoding="utf-8")
assert "Discount" in tests and tests.count("def test_") >= 3
