"""What the citation counts of a corpus are made of: an empty count is not a
document never cited, and two databases do not count the same citations."""

import pandas as pd

from bibliominer_analysis import Corpus


def _corpus(rows):
    return Corpus.from_dataframe(pd.DataFrame(rows))


def test_an_unknown_count_is_not_zero():
    # Three documents: 10 and 0 citations known, one left empty by the export.
    c = _corpus([{"Title": "a", "Cited by": "10"}, {"Title": "b", "Cited by": "0"},
                 {"Title": "c", "Cited by": ""}])
    impact = c.impact()
    assert impact["citations"] == 10
    # The mean over the two known counts, not the three documents.
    assert impact["citations_per_doc"] == 5.0
    # Only the document known to be uncited.
    assert impact["uncited"] == 1
    assert impact["citations_unknown"] == 1
    main = c.main_information()
    assert main["citations_per_document"] == 5.0
    assert main["citations_unknown"] == 1


def test_two_databases_are_said():
    c = _corpus([
        {"Title": "a", "Cited by": "10", "Source": "Scopus"},
        {"Title": "b", "Cited by": "4", "Source": "Web of Science"},
        # A combined corpus names the database of each count itself.
        {"Title": "c", "Cited by": "7", "Source": "Scopus",
         "Cited by source": "Web of Science"},
    ])
    assert c.impact()["citation_sources"] == {"Web of Science": 2, "Scopus": 1}


def test_one_database_alone():
    c = _corpus([{"Title": "a", "Cited by": "3", "Source": "Scopus"}])
    assert c.impact()["citation_sources"] == {"Scopus": 1}


def test_the_coverage_of_each_database():
    c = _corpus([
        {"Title": "a", "Source": "Scopus", "Databases": "Scopus; Web of Science"},
        {"Title": "b", "Source": "Scopus", "Databases": "Scopus"},
        {"Title": "c", "Source": "Web of Science", "Databases": "Web of Science"},
        {"Title": "d", "Source": "Scopus", "Databases": "Scopus"},
    ])
    assert c.main_information()["database_coverage"] == {
        "Scopus": 2, "Scopus; Web of Science": 1, "Web of Science": 1}


def test_documents_and_authors_in_each_database_in_both_in_one_only():
    c = _corpus([
        {"Title": "a", "Databases": "Scopus; Web of Science",
         "Authors": "Ali A.; Bey B.", "Author(s) ID": "1; 2"},
        {"Title": "b", "Databases": "Scopus", "Authors": "Ali A.", "Author(s) ID": "1"},
        {"Title": "c", "Databases": "Web of Science", "Authors": "Cruz C.", "Author(s) ID": "3"},
        {"Title": "d", "Databases": "Scopus", "Authors": "Dia D.", "Author(s) ID": "4"},
        {"Title": "e", "Databases": "Web of Science", "Authors": "Dia D.", "Author(s) ID": "4"},
    ])
    cov = c.source_coverage()
    assert cov["databases"] == ["Scopus", "Web of Science"]
    assert cov["documents"] == {"Scopus": 3, "Web of Science": 3, "Scopus and Web of Science": 1,
                                "Scopus only": 2, "Web of Science only": 2}
    # Ali and Bey sign the document of both; Dia signs one of each database: in both too.
    assert cov["authors"] == {"Scopus": 3, "Web of Science": 4, "Scopus and Web of Science": 3,
                              "Scopus only": 0, "Web of Science only": 1}
    assert c.main_information()["source_coverage"] == cov


def test_one_database_has_no_coverage():
    c = _corpus([{"Title": "a", "Databases": "Scopus", "Authors": "Ali A."}])
    assert c.source_coverage() == {}
    assert c.main_information()["source_coverage"] == {}


def test_a_document_without_its_database_is_counted_apart():
    c = _corpus([
        {"Title": "a", "Databases": "Scopus", "Authors": "Ali A.", "Author(s) ID": "1"},
        {"Title": "b", "Databases": "Web of Science", "Authors": "Bey B.", "Author(s) ID": "2"},
        {"Title": "c", "Databases": "", "Authors": "Cruz C.", "Author(s) ID": "3"},
    ])
    cov = c.source_coverage()
    assert cov["documents"]["Database not stated"] == 1
    assert cov["authors"]["Database not stated"] == 1
    assert cov["authors"]["Scopus only"] == 1
