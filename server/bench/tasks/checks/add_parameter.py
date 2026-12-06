"""Check: format_amount takes a currency code; invoices in USD render in USD."""
import sys

sys.path.insert(0, ".")
from invoicer.models import Invoice  # noqa: E402
from invoicer.money import format_amount  # noqa: E402
from invoicer.report import render_invoice  # noqa: E402

assert format_amount(12.5) == "€12.50", format_amount(12.5)       # old behaviour kept
out = format_amount(12.5, currency="USD")
assert "12.50" in out and "USD" in out and "€" not in out, out

inv = Invoice("1", "ACME", currency="USD")
inv.add("thing", 2, 3.0)
text = render_invoice(inv)
assert "USD" in text and "€" not in text, text
