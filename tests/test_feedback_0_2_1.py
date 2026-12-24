"""The points left open by the 0.2.1 feedback."""

import xml.dom.minidom

import pytest

from bibliominer_analysis.example import example_corpus
from bibliominer_analysis.io.parsers import parse_affiliation, parse_references
from bibliominer_analysis.networks.build import (_distinct_years, _first_cited_author,
                                                 _pairs_from_groups)
from bibliominer_analysis.networks.export import network_bytes


@pytest.fixture(scope="module")
def corpus():
    return example_corpus()


@pytest.mark.parametrize("raw, country", [
    ("Dept X, Seoul National University, Seoul, Korea, Republic of", "Korea, Republic of"),
    ("Univ Tehran, Tehran, Iran, Islamic Republic of", "Iran, Islamic Republic of"),
])
def test_country_written_in_two_parts(raw, country):
    rec = parse_affiliation(raw)
    assert rec["country"] == country
    assert rec["parent1"] not in ("Republic of", "Islamic Republic of")


def test_cited_author_with_or_without_comma():
    assert _first_cited_author("Park, T.") == _first_cited_author("Park T.") == "park t."
    assert _first_cited_author("Park T. J., Lee K.") == _first_cited_author("Park, T.J.; Lee K.")
    assert _first_cited_author("Lane, Moss") == "lane"


def test_semicolon_in_a_reconciled_title_is_no_new_reference():
    refs = parse_references("ref1 | 10.1/x | 2019 | Lane, Moss | Trees; a guided tour; "
                            "ref2 | | 2020 | Park | Other")
    assert [r["ref_title"] for r in refs] == ["Trees; a guided tour", "Other"]


def test_semicolon_in_a_raw_title_stays_in_the_title():
    refs = parse_references("Smith J., Trees; a guided tour, Journal, 3, (2019); "
                            "Park T., Other, J, (2020)")
    assert refs[0]["ref_authors"] == "Smith J."
    assert refs[0]["ref_title"] == "Trees; a guided tour"
    assert len(refs) == 2


@pytest.mark.parametrize("fmt", ["graphml", "gexf"])
def test_control_character_in_a_label(fmt):
    graph = {"nodes": [{"id": "a\x01b", "label": "x\x0by", "occurrences": 2},
                       {"id": "c", "occurrences": 1}],
             "edges": [{"source": "a\x01b", "target": "c", "weight": 1}]}
    xml.dom.minidom.parseString(network_bytes(graph, fmt))


def test_association_weights_keep_significant_digits(corpus):
    g = corpus.network("keywords", 50, 1, normalization="association")
    assert all(e["weight"] > 0 for e in g["edges"])


def test_fractional_counting():
    groups = {"d1": ["a", "b", "c"], "d2": ["a", "b"]}
    full, none = _pairs_from_groups(groups)
    frac, docs = _pairs_from_groups(groups, counting="fractional")
    assert none is None and full[("a", "b")] == 2
    assert frac[("a", "b")] == pytest.approx(1.5) and docs[("a", "b")] == 2
    with pytest.raises(ValueError):
        _pairs_from_groups(groups, counting="half")


def test_fractional_network(corpus):
    g = corpus.network("authors", 30, 2, counting="fractional")
    assert g["edges"] and all(e["documents"] >= 2 for e in g["edges"])
    with pytest.raises(ValueError):
        corpus.network("coupling", counting="fractional")


def test_concentration_counts_documents(corpus):
    r = corpus.concentration("authors")
    assert r["documents"] == len(corpus.documents)
    assert r["assignments"] > r["documents"]


def test_two_references_of_one_author_and_year():
    labels = _distinct_years({"k1": "Batarseh (2023) · Zeta", "k2": "Batarseh (2023) · Alpha",
                              "k3": "Lee (2020) · One"})
    assert labels["k2"].startswith("Batarseh (2023a)")
    assert labels["k1"].startswith("Batarseh (2023b)")
    assert labels["k3"] == "Lee (2020) · One"


def test_topic_model_leaves_academic_words_out(corpus):
    from bibliominer_analysis.metrics.nmf_topics import TOPIC_STOPWORDS
    terms = set(corpus.topic_model(4)["terms"]["term"])
    assert not terms & TOPIC_STOPWORDS


def test_specialization_minimum(corpus):
    t = corpus.specialization("countries", "keywords", 10, 10, min_documents=5)
    counts = corpus.affiliations.drop_duplicates(["eid", "country"])["country"].value_counts()
    assert all(counts[c] >= 5 for c in t["row"].unique())


def test_growth_curves_never_negative(corpus):
    from bibliominer_analysis.figures.catalog import _not_negative
    import pandas as pd
    t = _not_negative(pd.DataFrame({"year": [1, 2], "linear": [-3.0, 4.0]}), ["linear"])
    assert t["linear"].isna().iloc[0] and t["linear"].iloc[1] == 4.0


def test_specialization_figure_refuses_a_single_country():
    import pandas as pd
    from bibliominer_analysis.figures.catalog import _several_rows as _compared
    one = pd.DataFrame({"row": ["United States"] * 2, "column": ["a", "b"], "rsi": [0.0, 0.0]})
    with pytest.raises(ValueError, match="only one"):
        _compared(one, "countries")
    two = pd.DataFrame({"row": ["A", "B"], "column": ["a", "a"], "rsi": [0.2, -0.2]})
    assert _compared(two, "countries") is two


def test_reconciled_title_without_a_letter_is_empty():
    from bibliominer_analysis.io.parsers import parse_references
    refs = parse_references("ref14 |  | 1989 | Biggerstaff | ,")
    assert refs[0]["ref_title"] is None and refs[0]["ref_authors"] == "Biggerstaff"
