"""Invoice data."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LineItem:
    """One line of an invoice: a description, a quantity and a price per unit."""
    description: str
    quantity: int
    unit_price: float

    @property
    def amount(self) -> float:
        return self.quantity * self.unit_price


@dataclass
class Invoice:
    """An invoice for one customer."""
    number: str
    customer: str
    items: list[LineItem] = field(default_factory=list)
    discount: float = 0.0
    currency: str = "EUR"

    def add(self, description: str, quantity: int, unit_price: float) -> LineItem:
        item = LineItem(description, quantity, unit_price)
        self.items.append(item)
        return item
