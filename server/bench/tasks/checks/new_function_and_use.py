"""Check: count_items sums quantities; render_invoice shows 'Items: N' after the header."""
import sys

sys.path.insert(0, ".")
from invoicer.models import Invoice  # noqa: E402
from invoicer.report import render_invoice  # noqa: E402
from invoicer.totals import count_items  # noqa: E402

inv = Invoice("1", "ACME")
inv.add("a", 3, 1.0)
inv.add("b", 4, 2.0)
assert count_items(inv) == 7
assert count_items(Invoice("2", "x")) == 0
lines = render_invoice(inv).splitlines()
items = [i for i, line in enumerate(lines) if "Items: 7" in line]
assert items, lines
assert items[0] <= 2, lines            # right after the header (a blank line may come first)
