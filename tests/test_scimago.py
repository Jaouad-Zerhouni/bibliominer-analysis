"""SCImago matching: ISSN, title, and what is never guessed."""

import pandas as pd
import pytest

from bibliominer_analysis import Corpus
from bibliominer_analysis.metrics import scimago as sc

# The real table, the analysis server's copy (see conftest.py): absent, nothing to check here.
pytestmark = pytest.mark.skipif(sc.default_path() is None, reason="no SCImago table installed")


def _doc(i, source, issn="", cited="0", year=2020):
    return {
        "Title": "Document %d with a reasonably long title" % i,
        "Year": str(year), "Cited by": str(cited), "EID": "eid-%d" % i,
        "Source title": source, "Document Type": "Article", "Authors": "1:A.",
        "Author Keywords": "alpha", "ISSN": issn,
        "Affiliations": "parent 1: U, city: X, country: Morocco",
    }


def test_reference_source_loaded():
    t = sc.load_scimago()
    assert not t.empty, "the SCImago CSV must travel with the package"
    assert set(t["quartile"].dropna().unique()) <= set(sc.QUARTILES)
    assert t["sjr"].max() > 1, "decimal commas must be read"


def test_issn_normalisation():
    assert sc.normalize_issn("1542-4863") == "15424863"
    assert sc.normalize_issn("0921030X") == "0921030X"
    assert sc.normalize_issn("too short") == ""
    assert sc.normalize_issn(None) == ""


def test_matching_by_issn():
    """CA-A Cancer Journal for Clinicians, Q1, first row of the reference table."""
    c = Corpus.from_dataframe(pd.DataFrame([
        _doc(1, "Whatever the export calls it", issn="1542-4863"),
    ]))
    row = c.scimago_sources().iloc[0]
    assert row["matched_by"] == "issn"
    assert row["quartile"] == "Q1"
    assert row["sjr"] > 100


def test_matching_by_title_when_issn_missing():
    c = Corpus.from_dataframe(pd.DataFrame([
        _doc(1, "Ca-A Cancer Journal for Clinicians"),
    ]))
    row = c.scimago_sources().iloc[0]
    assert row["matched_by"] == "title"
    assert row["quartile"] == "Q1"


def test_unknown_journal_stays_empty():
    """A quartile is never invented: that would be worse than saying nothing."""
    c = Corpus.from_dataframe(pd.DataFrame([
        _doc(1, "Journal Of Things That Do Not Exist At All"),
    ]))
    row = c.scimago_sources().iloc[0]
    assert row["matched_by"] == ""
    assert row["quartile"] is None
    assert pd.isna(row["sjr"])


def test_distribution_always_five_rows():
    c = Corpus.from_dataframe(pd.DataFrame([
        _doc(1, "Ca-A Cancer Journal for Clinicians", issn="1542-4863"),
        _doc(2, "Journal Of Things That Do Not Exist"),
    ]))
    d = c.quartile_distribution()
    assert list(d["quartile"]) == ["Q1", "Q2", "Q3", "Q4", "Not indexed"]
    assert d["share"].sum() == pytest.approx(100.0, abs=0.2)
    counts = dict(zip(d["quartile"], d["documents"]))
    assert counts["Q1"] == 1
    assert counts["Not indexed"] == 1


def test_coverage_says_what_is_missing():
    c = Corpus.from_dataframe(pd.DataFrame([
        _doc(1, "Ca-A Cancer Journal for Clinicians", issn="1542-4863"),
        _doc(2, "Journal Of Things That Do Not Exist"),
    ]))
    cov = c.scimago_coverage()
    assert cov["available"] is True
    assert cov["sources"] == 2
    assert cov["matched_sources"] == 1
    assert cov["matched_by_issn"] == 1
    assert cov["document_share"] == pytest.approx(50.0)


def test_quartiles_over_time():
    c = Corpus.from_dataframe(pd.DataFrame([
        _doc(1, "Ca-A Cancer Journal for Clinicians", issn="1542-4863", year=2019),
        _doc(2, "Journal Of Things That Do Not Exist", year=2019),
    ]))
    t = c.quartile_over_time()
    y = t[t["year"] == 2019].set_index("quartile")
    assert y.loc["Q1", "documents"] == 1
    assert y.loc["Not indexed", "documents"] == 1
    assert y.loc["Q1", "share"] == pytest.approx(50.0)
    # The five categories are present, even at zero.
    assert len(y) == 5


def test_too_short_title_refused_as_key():
    '''"Nature" or "Cell" cannot serve as a matching key.'''
    c = Corpus.from_dataframe(pd.DataFrame([_doc(1, "Cell")]))
    assert c.scimago_sources().iloc[0]["matched_by"] == ""


def test_missing_reference_source_does_not_break(tmp_path):
    """Without the file, the analysis degrades, it does not stop."""
    missing = tmp_path / "absent.csv"
    c = Corpus.from_dataframe(pd.DataFrame([_doc(1, "Some Journal Name Here")]))
    out = c.scimago_sources(path=missing)
    assert len(out) == 1
    assert out.iloc[0]["matched_by"] == ""
    assert len(c.quartile_distribution(path=missing)) == 5


def test_an_empty_cell_stays_empty(tmp_path):
    """An empty publisher or country is None, not the text "nan"."""
    path = tmp_path / "scimago.csv"
    path.write_text(
        'Rank;Sourceid;Title;Type;Issn;Publisher;SJR;SJR Best Quartile;Country;Region\n'
        '1;10;"Journal A";journal;"12345678";;"0,5";Q2;;Asiatic Region\n',
        encoding="utf-8")
    table = sc.load_scimago(path)
    assert table.loc[0, "publisher"] is None
    assert table.loc[0, "publisher_country"] is None
    assert table.loc[0, "scimago_title"] == "Journal A"
