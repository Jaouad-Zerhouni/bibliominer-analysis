"""The defects an outside review found on a real corpus (December 2026), one
test per point: network files, citation and coupling networks, document
identifiers, filters, references, cities, keywords, authors, file encoding."""

from __future__ import annotations

import pandas as pd
import pytest

from bibliominer_analysis import Corpus, example_corpus
from bibliominer_analysis._stable import ordered_graph
from bibliominer_analysis.io.parsers import parse_authors, parse_references
from bibliominer_analysis.io.thesaurus import loose_key
from bibliominer_analysis.networks import analysis as A
from bibliominer_analysis.networks.export import network_bytes


def _doc(i, year=2020, refs="", affs=None, title=None, eid=None, cites=0,
         authors="1:A.", source="J1"):
    return {
        "Title": title or "Document number %d" % i, "Year": str(year),
        "Cited by": str(cites), "EID": "eid-%d" % i if eid is None else eid,
        "Source title": source, "Document Type": "Article", "Authors": authors,
        "Author(s) ID": "", "Author Keywords": "", "References": refs,
        "Abstract": "", "Publication Stage": "Final",
        "Affiliations": affs or "parent 1: U, city: X, country: Morocco",
    }


def _corpus(rows) -> Corpus:
    return Corpus.from_dataframe(pd.DataFrame(rows))


def test_gexf_accepts_nodes_without_clustering():
    # A star: the leaves have one neighbour, so networkx gives them the
    # integer 0 and the centre a real number; GEXF refuses the mix.
    graph = {"nodes": [{"id": k, "label": k, "occurrences": 1} for k in "abcd"],
             "edges": [{"source": "a", "target": b, "weight": 1} for b in "bcd"]}
    annotated = A.annotate(graph)
    assert all(isinstance(n["clustering"], float) for n in annotated["nodes"])
    assert network_bytes(annotated, "gexf").startswith(b"<?xml")


def test_reciprocal_citations_add_up():
    G = ordered_graph([{"id": "a"}, {"id": "b"}],
                      [{"source": "a", "target": "b", "weight": 2},
                       {"source": "b", "target": "a", "weight": 3}])
    assert G["a"]["b"]["weight"] == 5


def test_citation_networks_are_directed():
    c = example_corpus()
    assert c.citation_network("documents")["directed"] is True
    assert c.historiograph()["directed"] is True


def test_coupling_similarities_stay_within_one():
    shared = "ref1 | 10.1/x | 2000 | Lane | Shared one; ref2 | 10.1/y | 2001 | Moss | Shared two"
    rows = [_doc(1, refs=shared, cites=500), _doc(2, refs=shared, cites=300),
            _doc(3, refs=shared + "; ref3 | 10.1/z | 2002 | Kim | Own", cites=1)]
    graph = _corpus(rows).bibliographic_coupling(min_weight=1)
    assert graph["normalize_by"] == "references"
    for method in ("salton", "inclusion", "jaccard", "equivalence"):
        weights = [e["weight"] for e in A.normalize(graph, method)["edges"]]
        assert weights and max(weights) <= 1, method


def test_citation_figure_between_documents_is_drawn():
    assert example_corpus().figure("citation-network-documents", fmt="png")[:4] == b"\x89PNG"


def test_documents_sharing_a_title_stay_apart():
    rows = [_doc(1, title="Preface", eid=""), _doc(2, title="Preface", eid="",
                                                   source="J2")]
    c = _corpus(rows)
    assert c.documents["eid"].is_unique and len(c.documents) == 2


def test_year_filter_list_tuple_and_open_end():
    c = _corpus([_doc(i, year=y) for i, y in enumerate([2015, 2017, 2020, 2022])])
    assert sorted(c.filter(years=[2015, 2020]).documents["year"]) == [2015, 2020]
    assert sorted(c.filter(years=(2015, 2020)).documents["year"]) == [2015, 2017, 2020]
    assert sorted(c.filter(years=(2020, None)).documents["year"]) == [2020, 2022]
    assert sorted(c.filter(years=(None, 2015)).documents["year"]) == [2015]


def test_single_value_filters_given_as_text():
    rows = [_doc(1, affs="parent 1: U, city: Bonn, country: Germany"), _doc(2)]
    c = _corpus(rows)
    assert len(c.filter(countries="Germany").documents) == 1
    assert len(c.filter(cities="Bonn").documents) == 1
    assert len(c.filter(sources="J1").documents) == 2


def test_institution_found_without_its_country():
    rows = [_doc(1, affs="parent 1: Deloitte, city: Boston, country: United States"),
            _doc(2, affs="parent 1: Deloitte, city: London, country: United Kingdom")]
    c = _corpus(rows)
    assert len(c.filter(institutions="Deloitte").documents) == 2
    assert len(c.filter(institutions="Deloitte (United Kingdom)").documents) == 1


def test_text_filter_on_an_empty_corpus():
    c = _corpus([_doc(1)])
    assert len(c.filter(years=[1900]).filter(text="data").documents) == 0


def test_reference_without_year_does_not_swallow_the_next():
    cell = ("Gonzalez A.J.; Barr V., Validation and verification, Journal, (2000); "
            "Santos Jr. E.; Dinh H., Consistency of test case, Proceedings of ICTAI 2004; "
            "Knauf R.; Tsuruta S., Towards reducing human involvement, Journal, (2007)")
    refs = parse_references(cell)
    assert [r["ref_authors"] for r in refs] == [
        "Gonzalez A.J., Barr V.", "Santos Jr. E., Dinh H.", "Knauf R., Tsuruta S."]
    assert [r["ref_year"] for r in refs] == [2000, None, 2007]


def test_title_with_a_semicolon_stays_one_reference():
    cell = "Smith J.; Jones K., Part one; part two, Journal, (2001)"
    assert len(parse_references(cell)) == 1


def test_homonymous_cities_stay_apart():
    rows = [_doc(1, affs="parent 1: U, city: Cambridge, country: United States"),
            _doc(2, affs="parent 1: V, city: Cambridge, country: United Kingdom")]
    cities = set(_corpus(rows).top_cities(n=None)["city"])
    assert cities == {"Cambridge (United States)", "Cambridge (United Kingdom)"}


def test_cpp_is_not_c():
    assert loose_key("C++") != loose_key("C") != loose_key("C#")
    assert loose_key("Phase-change") == loose_key("phase change")


def test_scopus_placeholder_is_not_an_author():
    assert parse_authors("[No author name available]") == []


def test_file_saved_by_excel_is_read(tmp_path):
    from bibliominer_analysis.io.reader import read_csv
    path = tmp_path / "excel.csv"
    path.write_bytes("Title;EID\nCafé;1\n".encode("cp1252"))
    with pytest.warns(UserWarning, match="Windows-1252"):
        df = read_csv(path)
    assert df.to_dict("records") == [{"Title": "Café", "EID": "1"}]


def test_a_file_in_no_known_encoding_gives_a_clear_message(tmp_path):
    from bibliominer_analysis.io.reader import read_csv
    path = tmp_path / "broken.csv"
    path.write_bytes(b"Title,EID\nCaf\x81\xe9,1\n")
    with pytest.raises(ValueError, match="neither UTF-8 nor Windows-1252"):
        read_csv(path)
