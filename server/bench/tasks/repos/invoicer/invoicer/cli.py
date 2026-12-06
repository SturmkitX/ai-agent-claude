"""Command line: python -m invoicer.cli NUMBER CUSTOMER DESCRIPTION:QTY:PRICE ..."""

from __future__ import annotations

import argparse

from invoicer.models import Invoice
from invoicer.report import render_invoice


def parse_item(text: str) -> tuple[str, int, float]:
    description, quantity, price = text.rsplit(":", 2)
    return description, int(quantity), float(price)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Print an invoice.")
    ap.add_argument("number")
    ap.add_argument("customer")
    ap.add_argument("items", nargs="+", help="DESCRIPTION:QTY:PRICE")
    args = ap.parse_args(argv)
    invoice = Invoice(args.number, args.customer)
    for text in args.items:
        invoice.add(*parse_item(text))
    print(render_invoice(invoice))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
