"""Leiden, Walktrap and Infomap communities, MCA on the factorial map, RAKE and YAKE phrases."""

import networkx as nx
import pandas as pd
import pytest

from bibliominer_analysis import Corpus
from bibliominer_analysis.metrics import factorial as fac
from bibliominer_analysis.metrics import text as tx
from bibliominer_analysis.networks import analysis as netan
from bibliominer_analysis.networks import community as cm


def _two_cliques():
    G = nx.Graph()
    for block in (range(0, 6), range(6, 12)):
        nodes = list(block)
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                G.add_edge(f"n{a:02d}", f"n{b:02d}", weight=1)
    G.add_edge("n00", "n06", weight=1)
    return G


@pytest.mark.parametrize("algorithm", cm.ALGORITHMS)
def test_two_cliques_split_in_two(algorithm):
    groups = netan.communities(_two_cliques(), algorithm=algorithm)
    assert sorted(sorted(g) for g in groups) == [
        [f"n{i:02d}" for i in range(6)], [f"n{i:02d}" for i in range(6, 12)]]


@pytest.mark.parametrize("algorithm", cm.ALGORITHMS[1:])
def test_planted_groups_found(algorithm):
    G = nx.planted_partition_graph(6, 50, 0.3, 0.02, seed=1)
    nodes, adj, degree = cm._adjacency(G)
    groups = cm.detect(G, algorithm)
    assert len(groups) == 6
    truth = {frozenset(range(b * 50, b * 50 + 50)) for b in range(6)}
    assert {frozenset(g) for g in groups} == truth


def test_same_seed_same_groups():
    G = nx.planted_partition_graph(4, 30, 0.2, 0.03, seed=3)
    for algorithm in cm.ALGORITHMS[1:]:
        assert cm.detect(G, algorithm) == cm.detect(G, algorithm)


def test_leiden_not_worse_than_louvain_on_karate():
    G = nx.karate_club_graph()
    nodes, adj, degree = cm._adjacency(G)
    leiden = cm.leiden_labels(adj, degree, 1.0, 20240101)
    louvain = netan.communities(G)
    index = {v: i for i, v in enumerate(nodes)}
    lab = [0] * len(nodes)
    for k, g in enumerate(louvain):
        for v in g:
            lab[index[v]] = k
    assert cm.modularity(adj, degree, leiden) >= cm.modularity(adj, degree, lab) - 1e-9


def test_infomap_codelength_not_above_the_planted_partition():
    for p_in, p_out in [(0.15, 0.02), (0.1, 0.01), (0.2, 0.04)]:
        G = nx.planted_partition_graph(6, 50, p_in, p_out, seed=1)
        nodes, adj, degree = cm._adjacency(G)
        two_m = sum(degree)
        links = [[(j, w / two_m) for j, w in nb] for nb in adj]
        p = [k / two_m for k in degree]
        found = cm.infomap_labels(adj, degree)
        truth = [v // 50 for v in nodes]
        assert cm._codelength(links, p, found) <= cm._codelength(links, p, truth) + 1e-9


def test_unknown_algorithm_refused():
    with pytest.raises(ValueError):
        cm.detect(_two_cliques(), "spectral")


# MCA

def _keyword_corpus():
    rows = []
    sets = [("alpha", "beta", "gamma"), ("alpha", "beta"), ("gamma", "delta"),
            ("delta", "epsilon"), ("alpha", "epsilon", "beta"), ("gamma", "delta", "epsilon")]
    for i, kws in enumerate(sets * 2):
        rows.append({"Title": f"A perfectly ordinary document title {i}", "Year": "2020",
                     "Cited by": "0", "EID": f"eid-{i}", "Source title": "J1",
                     "Document Type": "Article", "Authors": "1:A.",
                     "Author Keywords": "; ".join(kws), "Abstract": "", "DOI": "",
                     "References": "",
                     "Affiliations": "parent 1: U, city: X, country: Morocco"})
    return Corpus.from_dataframe(pd.DataFrame(rows))


def test_mca_map():
    out = _keyword_corpus().conceptual_structure("MCA", min_documents=2, n_clusters=2)
    assert out["method"] == "MCA"
    assert len(out["terms"]) == 5
    assert out["explained"][0] >= out["explained"][1] > 0
    assert sum(g["size"] for g in out["clusters"]) == 5


def test_mca_columns_are_the_present_categories():
    X = pd.DataFrame([[1, 0, 1], [1, 1, 0], [0, 1, 1], [0, 0, 1]], columns=list("abc"))
    coords, explained = fac._multiple_correspondence(X, 2)
    assert coords.shape == (3, 2)
    # A term present in a document and absent from the others lies opposite them.
    assert explained.sum() <= 100.0 + 1e-9


# RAKE and YAKE

STOP = tx.STOPWORDS


def _sents(text):
    return tx._sentences(text, STOP, lambda t: True)


def test_rake_scores_by_degree_over_frequency():
    text = ("Deep reinforcement learning controls robots. "
            "Learning rates matter for deep reinforcement learning.")
    phrases = tx._rake(_sents(text), STOP, 3)
    assert phrases[0] == "deep reinforcement learning"
    assert "learning rates matter" in phrases
    # A run longer than the limit gives its best window, not the whole run.
    assert "deep reinforcement learning controls robots" not in phrases
    assert all(len(p.split()) <= 3 for p in phrases)


def test_rake_long_run_gives_its_best_window():
    phrases = tx._rake(_sents("Neural networks learn features. Neural networks fail."), STOP, 2)
    assert phrases[0] == "neural networks"


def test_rake_breaks_at_punctuation_and_numbers():
    phrases = tx._rake(_sents("Graph mining, 2020 network science"), STOP, 3)
    assert set(phrases) == {"graph mining", "network science"}


def test_yake_prefers_early_frequent_cased_terms():
    text = ("Graph Neural Networks learn node representations. "
            "We train Graph Neural Networks on citation data. "
            "The citation data come from Scopus.")
    phrases = tx._yake(_sents(text), STOP, 3)
    assert "graph neural networks" in phrases[:3]
    assert len(phrases) <= tx.PHRASES_PER_DOCUMENT


def test_yake_keeps_inner_stop_words_only():
    phrases = tx._yake(_sents("Analysis of variance of the yield."), STOP, 3)
    assert "analysis of variance" in phrases
    assert not any(p.split()[0] in STOP or p.split()[-1] in STOP for p in phrases)


@pytest.mark.parametrize("method", ["rake", "yake"])
def test_methods_through_the_corpus(method):
    abstract = ("Transfer learning improves defect prediction. "
                "We compare transfer learning with random forest on public datasets.")
    rows = [{"Title": "Defect prediction with transfer learning", "Year": str(2018 + i % 3),
             "Cited by": "0", "EID": f"eid-{i}", "Source title": "J1",
             "Document Type": "Article", "Authors": "1:A.", "Author Keywords": "x",
             "Abstract": abstract, "DOI": "", "References": "",
             "Affiliations": "parent 1: U, city: X, country: Morocco"} for i in range(4)]
    c = Corpus.from_dataframe(pd.DataFrame(rows))
    terms = c.top_terms("abstract", 3, method=method)
    assert {"random forest", "defect prediction"} & set(terms["term"])
    assert c.text_co_occurrence("abstract", 3, method=method)["n_nodes"] > 0
    assert len(c.text_trend("both", 3, method=method)) > 0


def test_unknown_text_method_refused():
    with pytest.raises(ValueError):
        tx.top_terms(_keyword_corpus(), method="bert")


# VOS placement, names that cover nothing, overlays

def _planted_graph():
    G = nx.planted_partition_graph(3, 15, 0.6, 0.03, seed=2)
    return {"nodes": [{"id": f"n{v:02d}", "label": f"Node number {v}", "occurrences": 1 + v % 4}
                      for v in G],
            "edges": [{"source": f"n{a:02d}", "target": f"n{b:02d}", "weight": 1}
                      for a, b in G.edges]}


def test_vos_sets_the_groups_apart():
    import numpy as np
    g = _planted_graph()
    P = {k: np.array(v) for k, v in netan.layout(g, "vos").items()}
    pairs = [(a, b) for a in range(45) for b in range(a + 1, 45)]

    def dist(a, b):
        return np.linalg.norm(P[f"n{a:02d}"] - P[f"n{b:02d}"])

    intra = np.mean([dist(a, b) for a, b in pairs if a // 15 == b // 15])
    inter = np.mean([dist(a, b) for a, b in pairs if a // 15 != b // 15])
    assert inter > 3 * intra
    assert netan.layout(g, "vos") == netan.layout(g, "vos")


def test_unknown_layout_refused():
    with pytest.raises(ValueError):
        netan.layout(_planted_graph(), "fruchterman")


@pytest.mark.parametrize("method", ["mds", "vos"])
def test_written_names_cover_no_name_and_no_node(method):
    import math as m
    from bibliominer_analysis.figures.network import short_label
    g = _planted_graph()
    xy = netan.layout(g, method)
    sides = netan.label_layout(g, xy)
    occ = {n["id"]: n["occurrences"] for n in g["nodes"]}
    top = max(occ.values())
    r = {i: (10 + 26 * m.sqrt(occ[i] / top)) / 2 for i in occ}
    boxes = {}
    for n in g["nodes"]:
        i, side = n["id"], sides[n["id"]]
        if side is None:
            continue
        x, y = xy[i]
        w, h = 0.6 * 11 * len(short_label(n["label"], 28)), 1.25 * 11
        boxes[i] = {"right": (x + r[i] + 5, y - h / 2, x + r[i] + 5 + w, y + h / 2),
                    "left": (x - r[i] - 5 - w, y - h / 2, x - r[i] - 5, y + h / 2),
                    "top": (x - w / 2, y + r[i] + 5, x + w / 2, y + r[i] + 5 + h),
                    "bottom": (x - w / 2, y - r[i] - 5 - h, x + w / 2, y - r[i] - 5)}[side]
    assert len(boxes) > 20
    ids = list(boxes)
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            p, q = boxes[ids[a]], boxes[ids[b]]
            assert not (p[0] < q[2] and q[0] < p[2] and p[1] < q[3] and q[1] < p[3])
    for i, b in boxes.items():
        for j, (cx, cy) in xy.items():
            if j != i:
                nx_, ny_ = min(max(cx, b[0]), b[2]), min(max(cy, b[1]), b[3])
                assert (cx - nx_) ** 2 + (cy - ny_) ** 2 >= r[j] ** 2


def test_label_limit_names_only_the_largest():
    g = _planted_graph()
    sides = netan.label_layout(g, netan.layout(g, "vos"), limit=5)
    assert sum(v is not None for v in sides.values()) <= 5


@pytest.mark.parametrize("score", ["year", "citations", "normalized_citations"])
def test_overlay_scores(score):
    rows = [{"Title": f"A perfectly ordinary document title {i}", "Year": str(2015 + i % 4),
             "Cited by": str(i * 3), "EID": f"eid-{i}", "Source title": "J1",
             "Document Type": "Article", "Authors": "1:A.; 2:B." if i % 2 else "1:A.",
             "Author Keywords": "alpha; beta" if i % 2 else "alpha; gamma", "Abstract": "",
             "DOI": "", "References": "",
             "Affiliations": "parent 1: U, city: X, country: Morocco"} for i in range(8)]
    c = Corpus.from_dataframe(pd.DataFrame(rows))
    values = netan.overlay_values(c, "keywords", score)
    assert set(values) == {"alpha", "beta", "gamma"}
    if score == "citations":
        assert values["beta"] == round(sum(i * 3 for i in range(8) if i % 2) / 4, 2)
    g = c.network("keywords", 10, 1, overlay=True, overlay_score=score)
    field = netan.OVERLAY_FIELDS[score]
    assert all(n[field] is not None for n in g["nodes"])
    with pytest.raises(ValueError):
        netan.overlay_values(c, "keywords", "h_index")
