"""Check: a negative quantity raises ValueError; tests/test_models.py tests it."""
import pathlib
import sys

sys.path.insert(0, ".")
from invoicer.models import Invoice, LineItem  # noqa: E402

try:
    LineItem("x", -1, 1.0)
except ValueError:
    pass
else:
    raise AssertionError("LineItem accepted a negative quantity")
assert LineItem("x", 0, 1.0).amount == 0          # zero is fine
Invoice("1", "c").add("y", 2, 1.0)                # positive is fine

test = pathlib.Path("tests/test_models.py")
assert test.is_file(), "tests/test_models.py was not created"
text = test.read_text(encoding="utf-8")
assert "ValueError" in text and "def test_" in text
