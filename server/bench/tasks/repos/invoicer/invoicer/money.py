"""Formatting and rounding of money amounts."""


def round_cents(amount: float) -> float:
    """Round an amount to whole cents."""
    return round(amount + 1e-9, 2)


def format_amount(amount: float, symbol: str = "€") -> str:
    """Format an amount with two decimals and a currency symbol, e.g. '€12.50'."""
    sign = "-" if amount < 0 else ""
    return f"{sign}{symbol}{abs(round_cents(amount)):.2f}"
