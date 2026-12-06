"""Invoice arithmetic."""

from __future__ import annotations

from invoicer.models import Invoice, LineItem
from invoicer.money import round_cents


def calc_subtotal(items: list[LineItem]) -> float:
    """The sum of all line amounts, before discount and tax."""
    return round_cents(sum(item.amount for item in items))


def calc_tax(amount: float) -> float:
    """The tax due on an amount."""
    return round_cents(amount * 0.2)


def calc_total(invoice: Invoice) -> float:
    """What the customer pays: subtotal minus discount, plus tax."""
    net = calc_subtotal(invoice.items) - invoice.discount
    return round_cents(net + calc_tax(net))
