"""Check: TAX_RATE lives in invoicer/config.py and totals.py uses it instead of 0.2."""
import pathlib
import sys

sys.path.insert(0, ".")
from invoicer import config  # noqa: E402
from invoicer.totals import calc_tax  # noqa: E402

assert config.TAX_RATE == 0.2
totals = pathlib.Path("invoicer/totals.py").read_text(encoding="utf-8")
assert "0.2" not in totals, "totals.py still has the literal 0.2"
assert "TAX_RATE" in totals
config.TAX_RATE = 0.2
assert calc_tax(100.0) == 20.0
