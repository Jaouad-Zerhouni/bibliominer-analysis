"""The interface charts that are neither bars, nor lines, nor scatter plots
(world maps, treemap, word cloud, Sankey, dendrogram, density map) each
have their rendering in the package.

Also: one spelling per author and per keyword, and the thematic map measured
on all co-occurrences.
"""

from __future__ import annotations

import pandas as pd
import pytest

from bibliominer_analysis.figures import (atlas_name, render_dendrogram,
                                          render_density_map, render_thematic_evolution,
                                          render_three_fields, render_treemap,
                                          render_word_cloud, render_world_map)
from bibliominer_analysis.figures.world import _atlas
from bibliominer_analysis.io.reader import unify_spellings

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("corpus_name, atlas", [
    ("United States", "United States of America"),
    ("Russian Federation", "Russia"),
    ("Viet Nam", "Vietnam"),
    ("Czech Republic", "Czechia"),
    ("Korea, Republic of", "South Korea"),
    ("Côte d’Ivoire", "Côte d'Ivoire"),
    ("Morocco", "Morocco"),
    ("morocco", "Morocco"),
])
def test_country_names_to_the_base_map(corpus_name, atlas):
    assert atlas_name(corpus_name) == atlas


def test_country_missing_from_the_base_map():
    assert atlas_name("Hong Kong") is None


def test_no_ring_crosses_the_map():
    """A ring that crosses the 180° line must not jump from one edge to the
    other (otherwise a horizontal band strikes across the map)."""
    shapes, _ = _atlas()
    for name, rings in shapes.items():
        for ring in rings:
            jumps = [abs(b[0] - a[0]) for a, b in zip(ring, ring[1:])]
            assert max(jumps, default=0) <= 180, name


def test_world_maps_png():
    values = {"Morocco": 85, "Spain": 69, "United States": 3, "Hong Kong": 1}
    assert render_world_map(values, dpi=60).startswith(PNG)
    links = [("Morocco", "Spain", 40), ("Spain", "United States", 2)]
    assert render_world_map(values, links=links, dpi=60).startswith(PNG)


def test_charts_without_axes_png():
    kw = pd.DataFrame({"keyword": ["Machine learning", "Classification", "Usability"],
                       "documents": [24, 18, 7]})
    assert render_treemap(kw, dpi=60).startswith(PNG)
    assert render_word_cloud(kw, dpi=60).startswith(PNG)
    links = pd.DataFrame({"source": ["A", "A", "k1", "k2"], "target": ["k1", "k2", "S", "S"],
                          "value": [3, 1, 2, 1], "depth": [0, 0, 1, 1]})
    assert render_three_fields(links, dpi=60).startswith(PNG)
    evolution = {
        "periods": [{"label": "P1"}, {"label": "P2"}],
        "nodes": [{"name": "P1: ML", "period": "P1", "occurrences": 5},
                  {"name": "P1: Alone", "period": "P1", "occurrences": 2},
                  {"name": "P2: ML", "period": "P2", "occurrences": 7}],
        "flows": [{"source": "P1: ML", "target": "P2: ML", "value": 4}],
    }
    assert render_thematic_evolution(evolution, dpi=60).startswith(PNG)
    tree = {"height": 1.0, "children": [{"name": "a", "height": 0.0},
                                         {"height": 0.5, "children": [{"name": "b"}, {"name": "c"}]}]}
    assert render_dendrogram({"tree": tree}, dpi=60).startswith(PNG)
    density = {"x": [0, 1], "y": [0, 1], "cells": [[0, 0, 1.0], [1, 1, 0.5]], "max": 1}
    graph = {"nodes": [{"label": "a", "x": 0.2, "y": 0.3, "occurrences": 3}]}
    assert render_density_map(density, graph, dpi=60).startswith(PNG)


def _tables(authors, keywords):
    return {"authors": pd.DataFrame(authors), "keywords": pd.DataFrame(keywords)}


def test_one_spelling_per_author_by_identifier():
    t = unify_spellings(_tables(
        {"eid": ["d1", "d2", "d3", "d4"],
         "name": ["Martínez-Olmo J.L.", "Martínez-Olmo J.L.",
                  "Martinez-Olmo J.L.", "Noid A."],
         "scopus_id": ["1", "1", "1", None]},
        {"eid": [], "keyword": [], "kind": []}))
    names = list(t["authors"]["name"])
    assert names[:3] == ["Martínez-Olmo J.L."] * 3
    assert names[3] == "Noid A."


def test_one_spelling_per_keyword_ignoring_case():
    t = unify_spellings(_tables(
        {"eid": [], "name": [], "scopus_id": []},
        {"eid": ["d1", "d2", "d3", "d4"],
         "keyword": ["Machine learning", "Machine learning", "Machine Learning", "ML"],
         "kind": ["author"] * 4}))
    assert list(t["keywords"]["keyword"]) == ["Machine learning"] * 3 + ["ML"]


def test_keywords_of_different_types_stay_separate():
    t = unify_spellings(_tables(
        {"eid": [], "name": [], "scopus_id": []},
        {"eid": ["d1", "d2", "d3"], "keyword": ["Ecology", "ecology", "ecology"],
         "kind": ["author", "index", "index"]}))
    assert list(t["keywords"]["keyword"]) == ["Ecology", "ecology", "ecology"]


def test_organisations_same_name_up_to_punctuation():
    tables = _tables({"eid": [], "name": [], "scopus_id": []},
                     {"eid": [], "keyword": [], "kind": []})
    tables["affiliations"] = pd.DataFrame({
        "eid": ["d1", "d2", "d3", "d4"],
        "subparent": ["Faculty of Sciences - FOS", "Faculty of Sciences - FOS",
                      "Faculty of Sciences-FOS", "Facultad de Informática"],
        "parent1": ["Northern University of Rabat"] * 3 + ["Universidad de Murcia"]})
    out = unify_spellings(tables)["affiliations"]
    assert list(out["subparent"][:3]) == ["Faculty of Sciences - FOS"] * 3
    # A translation is not merged here: that is the cleaning's job.
    assert out["subparent"][3] == "Facultad de Informática"


def test_non_text_columns_untouched():
    """A boolean indicator (labelled) keeps its type: only a column of names is
    normalised."""
    tables = _tables({"eid": [], "name": [], "scopus_id": []},
                     {"eid": [], "keyword": [], "kind": []})
    tables["affiliations"] = pd.DataFrame({
        "eid": ["d1", "d2"], "labelled": [True, False],
        "subparent": ["Lab A", "lab a"], "parent1": ["U", "U"]})
    out = unify_spellings(tables)["affiliations"]
    assert out["labelled"].dtype == bool
    assert list(out["labelled"]) == [True, False]


@pytest.mark.parametrize("name, expected", [
    ("Morocco", True), ("United States", True), ("Russian Federation", True),
    ("Singapore", True), ("Hong Kong", True), ("Viet Nam", True), ("Kosovo", True),
    ("Polytechnic University of Meknes", False), ("Meknes", False), ("", False),
])
def test_country_recognition(name, expected):
    from bibliominer_analysis.io.countries import is_country
    assert is_country(name) is expected


def test_small_countries_placed_at_their_capital():
    from bibliominer_analysis.io.countries import atlas_name, position
    assert atlas_name("Singapore") is None          # absent from the 1:110 m base map
    lon, lat = position("Singapore")
    assert 103 < lon < 105 and 0 < lat < 2
    assert render_world_map({"Singapore": 3, "Morocco": 5}, dpi=60).startswith(PNG)
    assert render_world_map({"Singapore": 3, "Morocco": 5},
                            links=[("Singapore", "Morocco", 2)], dpi=60).startswith(PNG)


def test_raw_affiliation_without_recognised_country():
    """The last segment is a country only if it is one: otherwise the geography
    stays empty, and that segment is the organisation."""
    from bibliominer_analysis.io import parsers as P
    r = P.parse_affiliation("Software Engineering Laboratory, Polytechnic University of Meknes")
    assert r["country"] is None and r["city"] is None
    assert r["parent1"] == "Polytechnic University of Meknes"
    r = P.parse_affiliation("School of Computing, Royal University of Rabat, Rabat, Morocco")
    assert r["country"] == "Morocco" and r["city"] == "Rabat"


def test_three_fields_same_name_in_two_columns():
    """A keyword and a journal with the same name stay two distinct nodes."""
    links = pd.DataFrame({"source": ["A", "Energies"], "target": ["Energies", "Energies"],
                          "value": [2, 2], "depth": [0, 1]})
    assert render_three_fields(links, dpi=60).startswith(PNG)


def test_without_correspondence_the_corresponding_author_is_the_first():
    """No "Correspondence Address": the corresponding author's table falls back
    on the first author, and says so for every document."""
    from bibliominer_analysis import Corpus
    rows = pd.DataFrame([{
        "Title": "Paper", "Year": "2024", "EID": "e1",
        "Authors": "A B.; C D.", "Author full names": "A, Bob (1); C, Dan (2)",
        "Author(s) ID": "1; 2",
        "Affiliations": "Lab, Univ X, Rabat, Morocco; Lab, Univ Y, Madrid, Spain",
        "Authors with affiliations": "A B., Lab, Univ X, Rabat, Morocco; C D., Lab, Univ Y, Madrid, Spain",
    }])
    c = Corpus.from_dataframe(rows)
    first = c.first_author_countries()
    corresponding = c.corresponding_author_countries()
    assert first.equals(corresponding.drop(columns="first_author_fallback"))
    assert int(corresponding["first_author_fallback"].iloc[0]) == 1
    assert list(first["country"]) == ["Morocco"] and int(first["mcp"].iloc[0]) == 1
