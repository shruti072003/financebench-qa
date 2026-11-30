import pytest

from fbqa.evals.numeric import extract_numbers, numeric_match, parse_reference_number


@pytest.mark.parametrize("ref,expected", [
    ("$1577.00", (1577.0, "")),
    ("24.26", (24.26, "")),
    ("1.9%", (1.9, "%")),
    ("-0.02", (-0.02, "")),
    ("(370)", (-370.0, "")),
    ("$11,588.00", (11588.0, "")),
    ("1.73x", (1.73, "x")),
])
def test_parse_reference_number(ref, expected):
    assert parse_reference_number(ref) == expected


@pytest.mark.parametrize("ref", ["Yes", "Data Center", "$400,000,000 increase.", "There are none"])
def test_non_numeric_reference_goes_to_judge(ref):
    assert parse_reference_number(ref) is None
    assert numeric_match(ref, "anything") is None


@pytest.mark.parametrize("ref,cand", [
    ("$1577.00", "$1,577 million"),
    ("$1577.00", "about $1.577 billion"),          # scale word converted
    ("24.26", "24.3"),                             # rounding within 1%
    ("1.9%", "Margin fell 1.9% in FY2022"),        # year label ignored
    ("65.4%", "0.654"),                            # percent vs fraction
    ("-3.7", "a decline of 3.7 points"),           # sign leniency (documented)
    ("0", "0"),
    ("-0.02", "-1.53%"),                           # rounds to the reference's 2 decimals
    ("0.01", "ROA was 1.42%"),
])
def test_numeric_match_true(ref, cand):
    assert numeric_match(ref, cand) is True


@pytest.mark.parametrize("ref,cand", [
    ("$1577.00", "$1,600 million"),                # 1.5% off
    ("1.73", "1.7"),                               # 1.7% off: strict ±1%
    ("0", "0.5"),
    ("$1577.00", "The filing does not say"),
    ("2018", "FY2017"),
    ("$0.40", "$0.389 billion"),                   # 0.389 rounds to 0.39, not 0.40
    ("0", "0.4"),                                  # whole-number reference: no rounding rule
])
def test_numeric_match_false(ref, cand):
    assert numeric_match(ref, cand) is False


def test_years_are_not_numbers_but_dollar_years_are():
    assert extract_numbers("In FY2018 revenue was $2,019 million") == [(2019.0, "million")]
