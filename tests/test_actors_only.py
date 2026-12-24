"""`filter(actors_only=True)`: the actors of the countries, cities or institutions chosen,
not every co-author of their documents."""
from pathlib import Path

import pytest

from bibliominer_analysis import Corpus

DATA = Path(__file__).parent / "data" / "synthetic_cleaned.csv"


@pytest.fixture(scope="module")
def corpus():
    return Corpus.from_csv(DATA)


def test_same_documents_fewer_actors(corpus):
    docs = corpus.filter(countries="Spain")
    actors = corpus.filter(countries="Spain", actors_only=True)
    assert set(actors.documents["eid"]) == set(docs.documents["eid"])
    assert set(actors.affiliations["country"].dropna()) == {"Spain"}
    assert len(actors.authors) < len(docs.authors)
    assert set(docs.affiliations["country"].dropna()) > {"Spain"}


def test_every_author_kept_signs_from_the_country(corpus):
    actors = corpus.filter(countries="Spain", actors_only=True)
    links = actors.author_affiliations.merge(actors.affiliations, on=["eid", "aff_pos"])
    signers = set(zip(links["eid"], links["position"]))
    assert set(zip(actors.authors["eid"], actors.authors["position"])) <= signers
    assert set(actors.top_authors(50)["country"].dropna()) <= {"Spain"}


def test_institution_and_country_together(corpus):
    name = corpus.affiliations.loc[corpus.affiliations["country"] == "Spain", "parent1"].dropna().iloc[0]
    actors = corpus.filter(countries="Spain", institutions=name, actors_only=True)
    assert set(actors.affiliations["parent1"]) == {name}


def test_nothing_changes_without_a_place(corpus):
    plain = corpus.filter(years=(2018, None))
    flagged = corpus.filter(years=(2018, None), actors_only=True)
    assert len(flagged.authors) == len(plain.authors)
    assert len(flagged.affiliations) == len(plain.affiliations)
