"""The points of the 0.2.3 feedback: raw references with commas, the modularity of
the chosen algorithm, one type per exported attribute, acronyms of two letters,
cited authors under two spellings, the bootstrap of Lotka's law, and the small
points (PCA, width, kind, growth message, speed)."""

import io
import warnings
from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from bibliominer_analysis import Corpus
from bibliominer_analysis.example import example_corpus
from bibliominer_analysis.figures.palette import width_inches
from bibliominer_analysis.io.parsers import parse_references
from bibliominer_analysis.metrics import growth as gr
from bibliominer_analysis.metrics import laws as lw
from bibliominer_analysis.metrics import nmf_topics
from bibliominer_analysis.networks import analysis as netan
from bibliominer_analysis.networks.build import _initial_forms_to_full_names
from bibliominer_analysis.networks.export import network_bytes


def _doc(i, year=2020, kws="", abstract="", refs="", stage="Final", authors="1:A."):
    return {
        "Title": "Document number %d" % i, "Year": str(year), "Cited by": "0",
        "EID": "eid-%d" % i, "Source title": "J1", "Document Type": "Article",
        "Authors": authors, "Author(s) ID": "", "Author Keywords": kws, "References": refs,
        "Abstract": abstract, "Affiliations": "parent 1: U, city: X, country: Morocco",
        "Publication Stage": stage, "Correspondence Address": "",
        "Authors with affiliations": "",
    }


def _corpus(rows) -> Corpus:
    return Corpus.from_dataframe(pd.DataFrame(rows))


# B.1 raw references in the newer Scopus format

def test_authors_separated_by_commas_are_all_authors():
    r = parse_references("Raza M.A., Karim A., Aman M., Global progress towards coal, "
                         "Gondwana Research, 139, (2025)")[0]
    assert r["ref_authors"] == "Raza M.A., Karim A., Aman M."
    assert r["ref_title"] == "Global progress towards coal"
    assert r["ref_year"] == 2025
    r = parse_references("Lin M., Lin L., A bibliometric analysis, Frontiers in Medicine, "
                         "12, (2025)")[0]
    assert (r["ref_authors"], r["ref_title"]) == ("Lin M., Lin L.", "A bibliometric analysis")


def test_a_reference_without_author_keeps_its_title():
    r = parse_references("Adoption of the Paris Agreement: Draft decision (COP21), "
                         "UNFCCC, (2015)")[0]
    assert r["ref_authors"] is None
    assert r["ref_title"] == "Adoption of the Paris Agreement: Draft decision (COP21)"


def test_the_older_format_with_semicolons_is_unchanged():
    r = parse_references("Ali A.; Brandt C., A systematic literature review, Journal, 31, "
                         "(2019)")[0]
    assert (r["ref_authors"], r["ref_title"]) == ("Ali A., Brandt C.",
                                                  "A systematic literature review")
    r = parse_references("Smith J., Trees; a guided tour, Journal, (2019)")[0]
    assert r["ref_authors"] == "Smith J."
    assert r["ref_title"].startswith("Trees; a guided tour")


# B.2 the modularity is that of the algorithm chosen

def _two_groups():
    nodes = [{"id": str(i), "label": "n%d" % i, "occurrences": 1} for i in range(8)]
    edges = [{"source": str(a), "target": str(b), "weight": 1}
             for a in range(4) for b in range(a + 1, 4)]
    edges += [{"source": str(a), "target": str(b), "weight": 1}
              for a in range(4, 8) for b in range(a + 1, 8)]
    edges.append({"source": "0", "target": "4", "weight": 1})
    return {"nodes": nodes, "edges": edges}


def test_the_summary_follows_the_partition_of_annotate():
    graph = _two_groups()
    graph["summary"] = {"modularity": 0.999}
    out = netan.annotate(graph, algorithm="walktrap")
    assert out["summary"]["modularity"] == netan.graph_summary(out)["modularity"]
    assert out["summary"]["modularity"] != 0.999


def test_a_single_community_is_announced():
    nodes = [{"id": str(i), "label": "n%d" % i} for i in range(4)]
    edges = [{"source": str(a), "target": str(b), "weight": 1}
             for a in range(4) for b in range(a + 1, 4)]
    with pytest.warns(RuntimeWarning, match="single community"):
        example_corpus().network_metrics({"nodes": nodes, "edges": edges})


# B.6 one type per exported attribute

def test_fractional_weights_export_with_one_type_per_attribute():
    graph = _two_groups()
    for i, node in enumerate(graph["nodes"]):
        node["degree"] = 2 if i % 2 else 2.5
    for fmt, read in (("gexf", nx.read_gexf), ("graphml", nx.read_graphml)):
        data = network_bytes(graph, fmt)
        G = read(io.BytesIO(data))
        assert G.number_of_nodes() == 8
        assert {type(d["degree"]) for _, d in G.nodes(data=True)} == {float}
    graphml = network_bytes(graph, "graphml").decode("utf-8")
    assert graphml.count('attr.name="degree"') == 1


# B.3 acronyms of two letters, and the warning on unmerged variants

def test_a_two_letter_acronym_merges_on_strong_evidence():
    rows = [_doc(i, kws="AI; Robots" if i % 2 else "Artificial intelligence",
                 abstract="We study artificial intelligence (AI) in firms.")
            for i in range(1, 13)]
    v = _corpus(rows).keyword_variants().set_index("keyword")
    assert v.loc["AI", "replace_by"].lower() == "artificial intelligence"
    # Nine definitions are not enough.
    v = _corpus(rows[:9]).keyword_variants()
    assert "AI" not in set(v["keyword"])


def test_unmerged_variants_in_the_top_terms_are_announced_once():
    rows = [_doc(i, kws="Bibliometrics" if i % 2 else "bibliometric; Bibliometrics")
            for i in range(1, 7)]
    c = _corpus(rows)
    with pytest.warns(UserWarning, match="apply_thesaurus"):
        c.top_keywords(10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c.top_keywords(10)                                 # once per corpus
        c.apply_thesaurus().top_keywords(10)               # merged: no warning


# B.4 cited authors under a full name and under initials

def test_initial_forms_join_their_full_name():
    counts = Counter({"massimo aria": 600, "aria m.": 40, "chaomei chen": 380,
                      "chen c.": 50, "cheng chen": 20, "nees jan van eck": 900,
                      "van eck n.j.": 15, "manuel j. cobo": 280, "cobo m.j.": 16,
                      "cobo a.": 3, "popescu g.": 200})
    m = _initial_forms_to_full_names(counts)
    assert m["aria m."] == "massimo aria"
    assert m["chen c."] == "chaomei chen"             # 380 of 400 candidates
    assert m["van eck n.j."] == "nees jan van eck"
    assert m["cobo m.j."] == "manuel j. cobo"
    assert "cobo a." not in m and "popescu g." not in m


def test_two_full_names_without_a_majority_keep_the_initials_apart():
    m = _initial_forms_to_full_names(Counter({"chen c.": 50, "chaomei chen": 100,
                                              "cheng chen": 90}))
    assert m == {}


# B.5 Lotka's law by parametric bootstrap

def test_the_draws_are_those_of_the_minimal_standard_generator():
    u = lw._uniforms(3, 1) * lw._LCG_M
    assert list(np.round(u).astype(int)) == [16807, 282475249, 1622650073]
    assert np.allclose(lw._uniforms(2000, 7)[1500:1503] * lw._LCG_M,
                       np.round(lw._uniforms(2000, 7)[1500:1503] * lw._LCG_M))


def test_lotka_reads_the_bootstrap():
    rng = np.random.default_rng(3)
    grid = np.arange(1, 2001.0)
    p = grid ** -2.5 / np.sum(grid ** -2.5)
    sample = rng.choice(grid, size=2000, p=p)
    e = lw._lotka_mle(sample)
    p_boot = lw.lotka_bootstrap(sample, e, n_boot=100, seed=1)
    assert 0.0 <= p_boot <= 1.0 and p_boot > 0.05          # drawn from the law itself
    assert lw.lotka_bootstrap(sample, e, n_boot=0) is None
    ks = example_corpus().lotka(n_boot=50)["ks_test"]
    assert ks["n_boot"] == 50 and ks["follows_lotka"] == (ks["p_value_bootstrap"] >= 0.05)
    ks0 = example_corpus().lotka(n_boot=0)["ks_test"]
    assert ks0["p_value_bootstrap"] is None and ks0["n_boot"] == 0


# C. small points

def test_an_unknown_factorial_method_is_refused():
    with pytest.raises(ValueError, match="'CA', 'MCA' or 'MDS'"):
        example_corpus().conceptual_structure(method="PCA")


def test_a_width_in_inches_read_as_millimetres_is_refused():
    with pytest.raises(ValueError, match="millimetres"):
        width_inches(3.5)
    assert width_inches("single") == pytest.approx(90 / 25.4)


def test_the_kind_error_lists_every_value():
    with pytest.raises(ValueError, match="'all'"):
        example_corpus().top_keywords(5, kind="authors")


def test_growth_models_say_what_they_leave_out():
    rows = [_doc(i, year=2015 + i % 7) for i in range(1, 71)]
    rows += [_doc(100 + i, year=2022, stage="Article in press") for i in range(3)]
    fit = gr.growth_models(_corpus(rows))
    assert fit["message"].startswith("Left out: 3 article(s) in press")
    assert gr.growth_models(_corpus(rows), in_press=True)["message"] is None or \
        "in press" not in gr.growth_models(_corpus(rows), in_press=True)["message"]


# D. speed, with the same results

def test_most_cited_references_keeps_its_order():
    c = example_corpus()
    full = c.most_cited_references(None)
    assert list(c.most_cited_references(5)["reference"]) == list(full.head(5)["reference"])
    counts = list(full["local_citations"])
    assert counts == sorted(counts, reverse=True)


def test_the_sparse_products_give_the_dense_topics(monkeypatch):
    c = example_corpus()
    dense = c.topic_model(k=3)

    class _Clock:
        ticks = iter([0.0, 10.0, 10.5])

        @staticmethod
        def perf_counter():
            return next(_Clock.ticks, 11.0)

    monkeypatch.setattr(nmf_topics, "time", _Clock)
    sparse = c.topic_model(k=3)
    pd.testing.assert_frame_equal(dense["topics"], sparse["topics"])
    pd.testing.assert_frame_equal(dense["terms"], sparse["terms"])
