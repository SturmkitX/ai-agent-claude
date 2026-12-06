"""Plain-text invoice reports."""

from __future__ import annotations

from invoicer.models import Invoice
from invoicer.money import format_amount
from invoicer.totals import calc_subtotal, calc_total


def render_line(description: str, amount: float) -> str:
    return f"{description:<30}{format_amount(amount):>12}"


def render_invoice(invoice: Invoice) -> str:
    """The invoice as text: a header, one row per item, the subtotal and the total."""
    rows = [f"Invoice {invoice.number} for {invoice.customer}", ""]
    for item in invoice.items:
        rows.append(render_line(f"{item.quantity} x {item.description}", item.amount))
    rows.append("")
    rows.append(render_line("Subtotal", calc_subtotal(invoice.items)))
    rows.append(render_line("Total", calc_total(invoice)))
    return "\n".join(rows)
