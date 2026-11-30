"""Deterministic scoring for answers that are a single number.

No model is involved, so this score cannot be biased or hallucinated. It is also free.
"""

import re

from fbqa import config

_SCALES = {"thousand": 1e3, "k": 1e3, "million": 1e6, "mm": 1e6, "m": 1e6,
           "billion": 1e9, "bn": 1e9, "b": 1e9}

# A reference answer that is ONLY a number: "$1577.00", "-0.02", "24.26%", "(370)", "1.73x".
_PURE_NUMBER = re.compile(
    r"^\s*(?P<neg>[-−(])?\s*\$?\s*(?P<num>\d[\d,]*\.?\d*|\.\d+)\s*\)?\s*"
    r"(?P<unit>%|x|times|thousand|million|billion|bn|k|m|b)?\s*\.?\s*$",
    re.IGNORECASE,
)

# A number anywhere inside free text.
_NUMBER_IN_TEXT = re.compile(
    r"(?P<neg>[-−(])?\s*\$?\s*(?P<num>\d[\d,]*\.?\d*|\.\d+)\s*\)?\s*"
    r"(?P<unit>%|x\b|times\b|thousand\b|million\b|billion\b|bn\b|mm\b|k\b|m\b|b\b)?",
    re.IGNORECASE,
)


def _to_float(num: str) -> float:
    return float(num.replace(",", ""))


def parse_reference_number(ref: str) -> tuple[float, str] | None:
    """Return (value, unit) when the reference answer is a single number, else None."""
    m = _PURE_NUMBER.match(ref)
    if not m:
        return None
    v = _to_float(m["num"])
    if m["neg"]:
        v = -v
    return v, (m["unit"] or "").lower()


def extract_numbers(text: str) -> list[tuple[float, str]]:
    """Every (value, unit) in a piece of text. Bare years such as 2018 are skipped,
    because 'FY2018' is a label, not an answer."""
    out = []
    for m in _NUMBER_IN_TEXT.finditer(text):
        raw = m["num"]
        v = _to_float(raw)
        unit = (m["unit"] or "").lower()
        is_year = re.fullmatch(r"(19|20)\d\d", raw) and not unit and "$" not in m.group(0)
        if is_year:
            continue
        if m["neg"] in ("-", "−", "("):
            v = -v
        out.append((v, unit))
    return out


def _close(a: float, b: float, tol: float, half_unit: float = 0.0) -> bool:
    """a matches reference b if it is within tol (relative) of b, or if it rounds to b at
    the precision b was written with (half_unit = half of b's last decimal place)."""
    if half_unit and abs(a - b) < half_unit:
        return True
    if b == 0:
        return abs(a) < 1e-9
    return abs(a - b) <= tol * abs(b)


def _half_unit(reference: str) -> float:
    """'-0.02' -> 0.005, '24.26' -> 0.005, '1.9%' -> 0.05. Whole numbers -> 0 (use ±tol only)."""
    m = _PURE_NUMBER.match(reference)
    if not m or "." not in m["num"]:
        return 0.0
    decimals = len(m["num"].split(".")[1])
    return 0.5 * 10 ** -decimals if decimals else 0.0


def _variants(value: float, unit: str, ref_unit: str) -> list[float]:
    """Ways the same quantity can be written. '1.577 billion' equals '1577' when the
    question asks for millions. '65.4%' equals '0.654'."""
    vs = [value]
    if unit in _SCALES:
        for target in (1e3, 1e6, 1e9):
            vs.append(value * _SCALES[unit] / target)
    if (unit == "%") != (ref_unit == "%"):
        vs += [value * 100, value / 100]
    return vs


def numeric_match(reference: str, candidate: str, tol: float = config.NUMERIC_TOLERANCE) -> bool | None:
    """True/False when the reference is a single number; None when it is not (use the judge).

    A rounded reference is matched at its own precision: "-0.02" accepts -0.0153 (it rounds
    to -0.02), even though that is 23% away. "$0.40" does not accept 0.389 (it rounds to 0.39).

    Known leniency, by design: the sign is ignored ('a decline of 3.7' matches '-3.7'),
    because answers state direction in words. The judge still checks direction."""
    ref = parse_reference_number(reference)
    if ref is None:
        return None
    r, ref_unit = ref
    half = _half_unit(reference)
    for value, unit in extract_numbers(candidate):
        for v in _variants(value, unit, ref_unit):
            if _close(abs(v), abs(r), tol, half):
                return True
    return False
