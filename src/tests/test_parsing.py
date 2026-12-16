import numpy as np
import pytest

from figextract.data_gen import make_data
from figextract.parsing import (
    extract_csv_text,
    normalize_label,
    parse_completion,
    to_number,
)
from figextract.scoring import value_errors
from figextract.specs import TASKS, get_spec

SIMPLE_ERR = get_spec("barplot_vertical_error")
COMPLEX = get_spec("barplot_horizontal_error_point_complex")
BOX = get_spec("boxplot_vertical_error_point")


@pytest.mark.parametrize("name", sorted(TASKS))
def test_truth_roundtrip_scores_zero(name):
    """A model that echoes the truth CSV parses fully and scores exactly zero on every task."""
    spec = get_spec(name)
    _, truth = make_data(spec, 1)
    r = parse_completion(truth.to_csv(index=False), spec)
    assert r.ok and len(r.df) == len(truth) and not r.notes
    e = value_errors(r.df, truth, spec)
    assert len(e) == len(truth) * len(spec.stats)
    assert e["Annotated"].notna().all()
    assert np.allclose(e["Error"], 0) and np.allclose(e["Percent Screen Error"], 0)


@pytest.mark.parametrize("cell, expected", [
    ("42", 42.0), ("-3.5", -3.5), ("−3.5", -3.5), (".5", 0.5), ("5.", 5.0), ("1e2", 100.0), ("1.5E-2", 0.015),
    ("~45%", 45.0), ("±10", 10.0), ("45 ± 5", 45.0), ("1,234.5", 1234.5), ("<0.01", 0.01),
    ("1.5 × 10^-2", 0.015), ("1.5x10^-2", 0.015), ("2*10**3", 2000.0), ("3·10⁻²", 0.03), ("4 × 10²", 400.0),
])
def test_to_number(cell, expected):
    assert to_number(cell) == pytest.approx(expected)


@pytest.mark.parametrize("cell", ["N/A", "", "nan?", "-"])
def test_to_number_missing(cell):
    assert np.isnan(to_number(cell))


def test_normalize_label():
    assert [normalize_label(x) for x in ["a", " 'B' ", "Group C", "hue x", "Category d"]] == ["A", "B", "C", "X", "D"]


def test_headerless_csv_keeps_first_row():
    """Seen in the benchmark: CSV without a header row; the first data row must not become the header."""
    r = parse_completion("A,39.4,21.5\nB,50.8,11.6\nC,23.0,12.0\n", SIMPLE_ERR)
    assert r.ok and r.df["Group"].tolist() == ["A", "B", "C"] and r.df.loc[0, "SD"] == 21.5
    r = parse_completion("A,X,1.7,1.45,2.05\nA,Y,2.7,2.15,3.4\n", get_spec("boxplot_vertical_error_complex"))
    assert r.ok and len(r.df) == 2 and r.df.loc[0, "Q3"] == 2.05
    r = parse_completion("A,X,68.2,3\nB,Y,50.1,4\n", COMPLEX)
    assert r.ok and r.df[["Group X", "Group Hue"]].values.tolist() == [["A", "X"], ["B", "Y"]]


def test_positional_fallback_keeps_recognized_names():
    r = parse_completion("Group,Std,Average value\nA,10,50\n", SIMPLE_ERR)
    assert r.ok and (r.df.loc[0, "Mean"], r.df.loc[0, "SD"]) == (50.0, 10.0)


def test_single_endpoint_never_taken_as_sd():
    r = parse_completion("Group,Mean,Lower\nA,50,40\n", SIMPLE_ERR)
    assert r.ok and r.df.loc[0, "Mean"] == 50 and np.isnan(r.df.loc[0, "SD"])
    r = parse_completion("Group,Mean,Upper,Lower\nA,50,62,38\n", SIMPLE_ERR)  # any order of explicit endpoints
    assert r.df.loc[0, "SD"] == 12


def test_named_sd_wins_over_endpoints():
    r = parse_completion("Group,Mean,SD,Lower,Upper\nA,50,5,40,60\n", SIMPLE_ERR)
    assert r.df.loc[0, "SD"] == 5


def test_column_order_and_extra_columns():
    r = parse_completion("Q3,Median,Group,Q1,N\n60,50,A,40,20\n", BOX)
    assert r.ok and r.df.iloc[0].tolist() == ["A", 50.0, 40.0, 60.0]


def test_complex_requires_both_group_columns():
    r = parse_completion("Group,Mean,SD\nA,50,5\n", COMPLEX)
    assert not r.ok


def test_duplicate_groups_keep_first():
    r = parse_completion("Group,Mean\nA,10\nA,20\nB,30\n", get_spec("barplot_vertical"))
    assert r.df["Mean"].tolist() == [10, 30]


def test_last_matching_header_block_is_used():
    text = ("Draft:\nGroup,Mean\nA,1\nB,2\n\nOn reflection, corrected values:\nGroup,Mean\nA,11\nB,12\n")
    r = parse_completion(text, get_spec("barplot_vertical"))
    assert r.df["Mean"].tolist() == [11, 12]


def test_fence_without_language_and_longest_fence():
    text = "```\nGroup,Mean\nA,1\n```\nand\n```csv\nGroup,Mean\nA,1\nB,2\n```"
    assert extract_csv_text(text).count("\n") == 2


def test_unparseable_inputs():
    for text in ["", None, "no table here", "Group\nA\n"]:
        assert not parse_completion(text, SIMPLE_ERR).ok


def test_na_like_labels_kept_verbatim():
    """Group labels such as "None" or "NA" (real figures) are labels, not missing values."""
    spec = get_spec("barplot_vertical_complex")
    df = parse_completion("Group X,Group Hue,Mean\nNone,Stress,36\nAdvice,NA,1", spec).df
    assert df["Group X"].tolist() == ["NONE", "ADVICE"]
    assert df["Group Hue"].tolist() == ["STRESS", "NA"]
