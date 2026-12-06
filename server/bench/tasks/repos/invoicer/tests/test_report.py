from invoicer.models import Invoice
from invoicer.money import format_amount
from invoicer.report import render_invoice


def test_format_amount():
    assert format_amount(12.5) == "€12.50"
    assert format_amount(-3) == "-€3.00"


def test_render_invoice():
    inv = Invoice("2026-002", "Globex")
    inv.add("consulting", 2, 50.0)
    text = render_invoice(inv)
    assert text.splitlines()[0] == "Invoice 2026-002 for Globex"
    assert "2 x consulting" in text
    assert "€120.00" in text
