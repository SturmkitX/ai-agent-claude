from invoicer.models import Invoice, LineItem
from invoicer.totals import calc_subtotal, calc_tax, calc_total


def make_invoice() -> Invoice:
    inv = Invoice("2026-001", "ACME")
    inv.add("widget", 3, 10.0)
    inv.add("gadget", 1, 5.5)
    return inv


def test_subtotal():
    assert calc_subtotal(make_invoice().items) == 35.5


def test_tax():
    assert calc_tax(100.0) == 20.0


def test_total_with_discount():
    inv = make_invoice()
    inv.discount = 5.5
    assert calc_total(inv) == 36.0


def test_line_amount():
    assert LineItem("x", 2, 1.25).amount == 2.5
