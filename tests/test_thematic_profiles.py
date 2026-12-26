"""Who works on what: the themes and keywords of each source, author, institution or country.

The corpus has two themes that never meet at the map's threshold: "svm; classifier; accuracy"
(J Software) and "bug; testing; logging" (J Testing). J Mixed holds one document on both and
one with a keyword outside the map.
"""

import pandas as pd
import pytest

from bibliominer_analysis import Corpus

LEARNING, TESTING = "svm; classifier; accuracy", "bug; testing; logging"


def _doc(i, source, kws, authors, country="Morocco"):
    return {"Title": "Doc %d" % i, "Year": "2022", "Cited by": "1", "EID": "eid-%d" % i,
            "Source title": source, "Document Type": "Article", "Authors": authors,
            "Author Keywords": kws, "References": "",
            "Affiliations": "parent 1: U%d, city: X, country: %s" % (i % 2, country)}


@pytest.fixture
def corpus() -> Corpus:
    docs = ([_doc(i, "J Software", LEARNING, "1:Sun A.") for i in range(1, 5)]
            + [_doc(i, "J Testing", TESTING, "1:Volt B.", "Spain") for i in range(5, 9)]
            + [_doc(9, "J Mixed", "svm; classifier; bug; testing", "1:Sun A.; 2:Volt B."),
               _doc(10, "J Mixed", "unrelated", "1:Other C.")])
    return Corpus.from_dataframe(pd.DataFrame(docs))


def _shares(profile, column, value):
    rows = profile[profile[column] == value]
    return {(None if pd.isna(t) else t): s for t, s in zip(rows["theme"], rows["share"])}


def test_the_themes_are_those_of_the_map(corpus):
    labels = set(corpus.thematic_map()["clusters"]["label"])
    # Each named after its most frequent keyword, alphabetically on a tie.
    assert labels == {"classifier", "bug"}
    themes = corpus.document_themes()
    assert set(themes["theme"]) == labels
    nine = themes[themes["eid"] == "eid-9"]
    assert dict(zip(nine["theme"], nine["keywords"])) == {"classifier": 2, "bug": 2}
    assert "eid-10" not in set(themes["eid"])


def test_each_source_counts_each_document_once(corpus):
    p = corpus.thematic_profile("sources", n=None)
    assert _shares(p, "source", "J Software") == {"classifier": 100.0}
    assert _shares(p, "source", "J Testing") == {"bug": 100.0}
    # One document split between its two themes, one without a keyword of the map.
    assert _shares(p, "source", "J Mixed") == {"classifier": 25.0, "bug": 25.0, None: 50.0}
    for _, rows in p.groupby("source"):
        assert rows["share"].sum() == pytest.approx(100.0)


def test_the_most_productive_first_and_no_theme_last(corpus):
    p = corpus.thematic_profile("sources", n=2)
    assert list(dict.fromkeys(p["source"])) == ["J Software", "J Testing"]
    mixed = corpus.thematic_profile("sources", n=None)
    mixed = mixed[mixed["source"] == "J Mixed"]
    assert mixed["theme"].isna().tolist() == [False, False, True]
    assert mixed["documents"].tolist() == [2, 2, 2]
    assert mixed["theme_documents"].tolist() == [1, 1, 1]


def test_an_author_on_two_themes(corpus):
    p = corpus.thematic_profile("authors", n=None)
    # Sun A.: four svm documents and half of the mixed one.
    assert _shares(p, "author", "Sun A.") == {"classifier": 90.0, "bug": 10.0}


def test_who_works_on_each_theme(corpus):
    leaders = corpus.theme_leaders("sources", per_theme=None)
    svm = leaders[leaders["theme"] == "classifier"]
    assert svm["source"].tolist() == ["J Software", "J Mixed"]
    assert svm["documents"].tolist() == [4, 1]
    assert svm["share"].tolist() == [80.0, 20.0]
    countries = corpus.theme_leaders("countries", per_theme=1)
    assert dict(zip(countries["theme"], countries["country"])) == {"classifier": "Morocco",
                                                                   "bug": "Spain"}


def test_the_keywords_of_each_source(corpus):
    k = corpus.keyword_profile("sources", n=None, per_unit=2)
    svm = k[k["source"] == "J Software"]
    # Equal counts: alphabetical order.
    assert svm["keyword"].tolist() == ["accuracy", "classifier"]
    assert svm["keyword_documents"].tolist() == [4, 4]
    mixed = k[k["source"] == "J Mixed"]
    assert mixed["keyword"].tolist() == ["bug", "classifier"]


def test_an_unknown_unit_is_refused(corpus):
    with pytest.raises(ValueError, match="unknown unit"):
        corpus.thematic_profile("keywords")


def test_a_corpus_without_keywords(corpus):
    bare = Corpus.from_dataframe(pd.DataFrame([_doc(1, "J", "", "1:A.")]))
    p = bare.thematic_profile("sources")
    assert p["theme"].isna().all() and p["share"].tolist() == [100.0]
    assert bare.theme_leaders("sources").empty
    assert bare.keyword_profile("sources").empty
    assert bare.document_themes().empty
