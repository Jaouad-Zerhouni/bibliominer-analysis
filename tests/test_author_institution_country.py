"""The institution and the country of each author in the author rankings.

A well-cited author's ranking said nothing of where they work. Each ranking now gives the
institution they sign the most documents with, its country, and all their institutions with
their documents: authors move, or hold two posts, and one name would hide the others.
"""
import pandas as pd
import pytest

from bibliominer_analysis import Corpus

TANTA = "parent 1: Tanta University, city: Tanta, country: Egypt"
DELTA = "parent 1: Delta University for Science and Technology, city: Gamasa, country: Egypt"
MADINAH = ("parent 1: Islamic University of Madinah, city: Medina, "
           "country: Saudi Arabia")
ULSTER = "parent 1: Ulster University, city: Belfast, country: United Kingdom"
SILCHAR = "parent 1: National Institute of Technology Silchar, city: Silchar, country: India"


def _doc(i, authors, full_names, ids, awa, year=2020, cited="0", affs=None):
    if affs is None:
        affs = "; ".join(dict.fromkeys(part.split(", ", 1)[1] for part in awa.split("; ")))
    return {"Title": "Document %d" % i, "Year": str(year), "EID": "eid-%d" % i,
            "Cited by": cited, "Source title": "J", "Document Type": "Article",
            "Authors": authors, "Author full names": full_names, "Author(s) ID": ids,
            "Affiliations": affs, "Authors with affiliations": awa}


@pytest.fixture
def corpus():
    return Corpus.from_dataframe(pd.DataFrame([
        _doc(1, "Kabeel A.", "Kabeel, Abd (1)", "1", f"Kabeel A., {TANTA}", 2019, "30"),
        _doc(2, "Kabeel A.", "Kabeel, Abd (1)", "1", f"Kabeel A., {TANTA}", 2020, "20"),
        # a double affiliation, written after the name as Scopus does: counts for each
        _doc(3, "Kabeel A.", "Kabeel, Abd (1)", "1", f"Kabeel A., {TANTA}, {DELTA}", 2021, "10",
             affs=f"{TANTA}; {DELTA}"),
        _doc(4, "Kabeel A.; Das B.", "Kabeel, Abd (1); Das, Bi (2)", "1; 2",
             f"Kabeel A., {MADINAH}; Das B., {SILCHAR}", 2022, "5"),
        # Das: one document in Silchar, one in Ulster, the latest in Ulster
        _doc(5, "Das B.", "Das, Bi (2)", "2", f"Das B., {ULSTER}", 2023, "1"),
    ]))


def test_the_institution_signed_most_often_and_its_country(corpus):
    row = corpus.authors_impact(None).set_index("author").loc["Kabeel A."]
    assert row["institution"] == "Tanta University"
    assert row["country"] == "Egypt"


def test_every_institution_is_listed_with_its_documents(corpus):
    """The most frequent first; on a tie, the one of the latest document (Madinah, 2022,
    before Delta, 2021)."""
    row = corpus.authors_impact(None).set_index("author").loc["Kabeel A."]
    assert row["affiliations"] == ("Tanta University (3); Islamic University of Madinah (1); "
                                   "Delta University for Science and Technology (1)")


def test_a_tie_goes_to_the_institution_of_the_latest_document(corpus):
    row = corpus.authors_impact(None).set_index("author").loc["Das B."]
    assert row["institution"] == "Ulster University"
    assert row["country"] == "United Kingdom"


def test_the_columns_stand_beside_the_name(corpus):
    columns = list(corpus.authors_impact(5).columns)
    assert columns[:4] == ["author", "scopus_id", "institution", "country"]
    assert columns[-1] == "affiliations"


def test_the_three_author_rankings_carry_them(corpus):
    top = corpus.top_authors(5).set_index("author")
    assert top.loc["Kabeel A.", "institution"] == "Tanta University"
    assert top.loc["Das B.", "country"] == "United Kingdom"
    assert {"institution", "country", "affiliations"} <= set(
        corpus.most_local_cited_authors(5).columns)


def test_an_author_whose_affiliation_names_no_institution_keeps_the_country():
    c = Corpus.from_dataframe(pd.DataFrame([
        _doc(1, "Solo A.", "Solo, Ann (7)", "7", "Solo A., city: Rabat, country: Morocco"),
    ]))
    row = c.authors_impact(None).iloc[0]
    assert row["institution"] is None
    assert row["country"] == "Morocco"
    assert row["affiliations"] is None


def test_an_empty_ranking_keeps_its_columns():
    c = Corpus.from_dataframe(pd.DataFrame([
        _doc(1, "Solo A.", "Solo, Ann (7)", "7", f"Solo A., {TANTA}"),
    ]))
    assert "institution" in c.authors_impact(None, min_documents=5).columns
    assert "institution" in c.most_local_cited_authors(5).columns
