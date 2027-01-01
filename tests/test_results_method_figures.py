"""Results, method, figures and code, one test (at least) per point.

Wrong results first (topics over time, people grouped by name, coupling,
stop words, articles in press, the two collaboration indices), then method
(thesaurus, excluded terms, one cluster detection, corresponding author,
fractional counting, Zipf, network summary, affiliations with a comma,
SCImago editions), then figures and API (figure options, thematic map,
world map scales, network labels and files, filters, RPYS), then code.
"""

from __future__ import annotations


import numpy as np
import pandas as pd
import pytest

from bibliominer_analysis import Corpus

PNG = b"\x89PNG\r\n\x1a\n"


def _doc(i, year=2020, authors="1:A.", ids="", kws="", refs="", affs=None,
         title=None, abstract="", doc_type="Article", cites=0, stage="Final",
         corr="", source="J1", awa=""):
    return {
        "Title": title or "Document number %d" % i, "Year": str(year),
        "Cited by": str(cites), "EID": "eid-%d" % i, "Source title": source,
        "Document Type": doc_type, "Authors": authors, "Author(s) ID": ids,
        "Author Keywords": kws, "References": refs, "Abstract": abstract,
        "Affiliations": affs or "parent 1: U, city: X, country: Morocco",
        "Publication Stage": stage, "Correspondence Address": corr,
        "Authors with affiliations": awa,
    }


def _corpus(rows) -> Corpus:
    return Corpus.from_dataframe(pd.DataFrame(rows))


# Wrong results

def test_topics_over_time_shows_every_period():
    """Old terms are many and frequent; the recent ones must still be shown."""
    rows, i = [], 0
    for year in range(2010, 2016):                 # 6 old years, 4 terms each
        for t in range(4):
            for _ in range(3):
                i += 1
                rows.append(_doc(i, year, kws="old %d %d" % (year, t)))
    for _ in range(2):
        i += 1
        rows.append(_doc(i, 2024, kws="machine learning"))
    t = _corpus(rows).trend_topics(n=8)
    assert "machine learning" in set(t["keyword"])
    assert t["year_median"].is_monotonic_increasing
    assert set(t["year_median"]) == set(range(2010, 2016)) | {2024}
    per_year = _corpus(rows).trend_topics(per_year=1)
    assert len(per_year) == 7 and per_year["year_median"].is_unique


def test_topics_over_time_figure_spans_the_years():
    rows = [_doc(i, 2015 + i % 6, kws="alpha; beta") for i in range(12)]
    c = _corpus(rows)
    assert c.figure("topics-over-time", dpi=40, min_documents=1).startswith(PNG)
    assert c.figure("topics-over-time", dpi=40, per_year=1, min_documents=1).startswith(PNG)


def test_namesakes_are_two_people_everywhere():
    """Two "Zhang X." with two identifiers: never added up."""
    rows = [
        _doc(1, 2020, "1:Zhang X.; 2:B.", ids="1:111; 2:222", cites=5,
             refs="r | 10.1/a | 2010 | Q. | Title of a cited work here"),
        _doc(2, 2021, "1:Zhang X.", ids="1:333",
             refs="r | 10.1/eid1 | 2020 | Zhang X. | Document number 1"),
    ]
    c = _corpus(rows)
    over_time = c.authors_over_time()
    zhang = [a for a in over_time["author"].unique() if a.startswith("Zhang X.")]
    assert len(zhang) == 2 and all("(" in a for a in zhang)
    flows = c.three_fields("authors", "keywords", "sources")
    assert flows.empty or not (flows["source"] == "Zhang X.").any()
    from bibliominer_analysis.metrics.people import authors_per_document
    assert authors_per_document(c).to_dict() == {"eid-1": 2, "eid-2": 1}


def test_coupling_does_not_pick_the_reviews():
    """A review cites 30 references, few shared; the articles share theirs."""
    shared = ";".join("s%d | 10.9/%d | 2000 | X. | Shared reference number %d" % (k, k, k)
                      for k in range(4))
    rows = [_doc(i, 2020, refs=shared, cites=10) for i in range(1, 7)]
    for j in range(7, 10):
        own = ";".join("o%d | 10.8/%d-%d | 2000 | Y. | Own reference %d of %d"
                       % (k, j, k, k, j) for k in range(30))
        rows.append(_doc(j, 2020, refs=own + ";" + shared.split(";")[0],
                         doc_type="Review", cites=1))
    c = _corpus(rows)
    def pick(sel):
        return {n["id"] for n in c.bibliographic_coupling(5, 1, select=sel)["nodes"]}
    assert pick("link_strength") == {"eid-%d" % i for i in range(1, 6)}
    assert pick("references") & {"eid-7", "eid-8", "eid-9"}
    with pytest.raises(ValueError):
        c.bibliographic_coupling(select="size")
    # The most cited by default; the reviews out on request.
    assert {n["id"] for n in c.bibliographic_coupling(5, 1)["nodes"]} == pick("citations")
    kept = {n["id"] for n in c.bibliographic_coupling(9, 1, select="references",
                                                      exclude_reviews=True)["nodes"]}
    assert kept and not kept & {"eid-7", "eid-8", "eid-9"}


def test_domain_words_are_not_stop_words():
    rows = [_doc(i, 2020, abstract="The predictive performance of the regression model "
                 "and its empirical validation.") for i in range(3)]
    c = _corpus(rows)
    terms = set(c.top_terms("abstract", 2, n=None, min_documents=1)["term"])
    assert {"predictive performance", "regression model", "empirical validation"} <= terms
    from bibliominer_analysis.metrics.text import STOPWORDS
    fewer = set(c.top_terms("abstract", 2, n=None, min_documents=1,
                            stopwords=STOPWORDS | {"predictive"})["term"])
    assert "predictive performance" not in fewer
    assert "predictive performance" not in set(c.top_terms(
        "abstract", 2, n=None, min_documents=1, extra_stopwords=["performance"])["term"])


def test_articles_in_press_and_unfinished_years_leave_the_growth():
    """2 documents in 2006, x1.23 a year to 2026, then 7 dated 2027."""
    rows, i = [], 0
    for year in range(2006, 2027):
        for _ in range(int(round(2 * 1.23 ** (year - 2006)))):
            i += 1
            rows.append(_doc(i, year))
    for k in range(7):
        i += 1
        rows.append(_doc(i, 2027, stage="Article in press" if k < 3 else "Final"))
    c = _corpus(rows)
    assert c.cagr() == pytest.approx(23, abs=0.6)
    assert c.main_information()["annual_growth_rate"] == c.cagr()
    s = c.growth_summary()
    assert s["partial_years"] == [2027] and s["in_press_excluded"] == 3
    assert s["last_complete_year"] == 2026
    a = c.anomalies().set_index("check")["documents"]
    assert a["Article in press"] == 3 and a["Year after the last complete year"] == 7
    assert c.trend_forecast()["fit"]["last_year_partial"] is True


def test_the_last_complete_year_can_be_chosen():
    rows, i = [], 0
    for year, n in zip(range(2010, 2016), (2, 4, 8, 16, 32, 10)):
        for _ in range(n):
            i += 1
            rows.append(_doc(i, year))
    c = _corpus(rows)
    detected = c.growth_summary()
    assert detected["partial_years"] == [] and detected["partial_rule"] is None
    chosen = c.growth_summary(last_year=2014)
    assert chosen["partial_years"] == [2015] and chosen["partial_rule"] == "chosen"
    assert chosen["partial_years_documents"] == {"2015": 10} and chosen["year_before"] == 32
    assert c.cagr(last_year=2014) == pytest.approx(100.0)
    assert c.trend_forecast(last_year=2014)["fit"]["last_year"] == 2014


def test_median_growth_is_not_pulled_by_small_years():
    rows, i = [], 0
    for year, n in zip(range(2010, 2016), (1, 6, 7, 8, 9, 10)):
        for _ in range(n):
            i += 1
            rows.append(_doc(i, year))
    s = _corpus(rows).growth_summary()
    assert s["agr_mean"] > 100 > s["agr_median"]


def test_the_two_collaboration_indices_have_two_names():
    rows = [_doc(1, authors="1:A."), _doc(2, authors="1:A.; 2:B.; 3:C.")]
    c = _corpus(rows)
    assert c.collaboration_indicators()["collaborative_index"] == 2.0   # Lawani, all
    assert c.main_information()["collaboration_index"] == 3.0           # co-authored only
    assert "collaboration_index" not in c.collaboration_indicators()


# Method

SVM_ROWS = [
    _doc(1, kws="Support vector machines; Software effort estimation",
         abstract="We use support vector machines (SVMs) on past projects."),
    _doc(2, kws="SVM; Industry", abstract="A support vector machine (SVM) is tested "
         "for its absolute error (AE)."),
    _doc(3, kws="support-vector machine; Support vector machine (SVM)"),
    _doc(4, kws="Support vector machine; Absolute error (AE); Effort estimation (COCOMO)",
         abstract="Absolute error (AE) falls; absolute error (AE) again."),
    _doc(5, kws="AE; Dataset; Datasets", abstract="The absolute error (AE) of estimates."),
]


def test_variants_read_from_the_corpus():
    v = _corpus(SVM_ROWS).keyword_variants().set_index("keyword")
    for form in ("Support vector machines", "SVM", "support-vector machine"):
        assert v.loc[form, "replace_by"] == "Support vector machine", form
    # A keyword defining its acronym is read without it, before any variant.
    assert "Support vector machine (SVM)" not in v.index
    assert v.loc["SVM", "rule"] == "acronym" and "defined" in v.loc["SVM", "evidence"]
    assert v.loc["Datasets", "replace_by"] == "Dataset"
    # A keyword defining its acronym keeps its meaning; one that does not, stays.
    kws = set(_corpus(SVM_ROWS).keywords["keyword"])
    assert "Absolute error" in kws and "Absolute error (AE)" not in kws
    assert "Effort estimation (COCOMO)" in kws and "Effort estimation (COCOMO)" not in v.index
    # Two letters: merged only on strong evidence (ten definitions); five are not enough.
    assert "AE" not in v.index


def test_a_connective_left_by_a_keyword_list_does_not_name_the_merge():
    rows = [_doc(1, kws="Cross-project defect prediction"),
            _doc(3, kws="Cross-project defect prediction"),
            _doc(2, kws="Cross project defect prediction; "
                 "And Cross project defect prediction (CPDP)")]
    c = _corpus(rows)
    assert "Cross project defect prediction" in set(c.keywords["keyword"])
    v = c.keyword_variants().set_index("keyword")
    assert v.loc["Cross project defect prediction", "replace_by"] \
        == "Cross-project defect prediction"


def test_an_acronym_defined_once_is_not_merged():
    rows = [_doc(1, kws="SVM; LSTM", abstract="A long short-term memory (LSTM) network."),
            _doc(2, kws="LSTM"),
            _doc(3, kws="SVM", abstract="Support vector machines (SVMs) here, "
                 "support vector machine (SVM) there.")]
    v = _corpus(rows).keyword_variants().set_index("keyword")
    assert "LSTM" not in v.index                          # defined once
    assert v.loc["SVM", "replace_by"].lower() == "support vector machines"


def test_apply_thesaurus_merges_then_every_analysis_reads_it(tmp_path):
    c = _corpus(SVM_ROWS)
    merged = c.apply_thesaurus()
    top = merged.top_keywords(1).iloc[0]
    assert (top["keyword"], top["documents"]) == ("Support vector machine", 4)
    # The user's file, tab-separated with a header, and an empty replacement removes.
    path = tmp_path / "thesaurus.txt"
    path.write_text("label\treplace by\nIndustry\tSoftware industry\nDataset\t\n", encoding="utf-8")
    mine = c.apply_thesaurus(path, rules=())
    words = set(mine.keywords["keyword"])
    assert "Software industry" in words and "Dataset" not in words and "SVM" in words
    with pytest.raises(ValueError):
        c.apply_thesaurus(rules=("stemming",))


def test_query_terms_excluded_everywhere():
    rows = [_doc(i, 2018 + i % 4, kws="SVM; topic %d; shared %d" % (i % 3, i % 2))
            for i in range(12)]
    c = _corpus(rows)
    graph = c.co_word(50, 1, exclude=["svm"])
    assert "svm" not in {n["id"] for n in graph["nodes"]}
    assert not (c.without_keywords(["SVMs"]).keywords["keyword"] == "SVM").any()
    assert "SVM" not in c.thematic_map(min_weight=1, exclude=["SVM"])["clusters"]["terms"].str.cat()
    assert all("SVM" not in str(n["terms"])
               for n in c.thematic_evolution(cuts=(2019,), min_weight=1, exclude=["SVM"])["nodes"])
    assert "SVM" not in set(c.trend_topics(min_documents=1, exclude=["SVM"])["keyword"])
    assert not c.without_keywords(["top*"]).keywords["keyword"].str.startswith("topic").any()


def test_one_cluster_detection_for_network_and_thematic_map():
    rows = []
    for i in range(10):
        rows.append(_doc(i, 2020, kws="a1; a2; a3" if i % 2 else "b1; b2; b3"))
    rows.append(_doc(10, 2020, kws="a1; b1"))
    c = _corpus(rows)
    net = c.network("keywords", 50, 1, "association")
    communities = {}
    for n in net["nodes"]:
        communities.setdefault(n["community"], set()).add(n["label"])
    themes = [set(t.split(", ")) for t in c.thematic_map(50, 1)["clusters"]["terms"]]
    assert sorted(map(sorted, themes)) == sorted(map(sorted, communities.values()))
    assert all(n["community_label"] for n in net["nodes"])


def test_overlay_reads_the_networks_keywords():
    c = _corpus([_doc(1, 2010, kws="alpha; beta"), _doc(2, 2020, kws="alpha; beta")])
    from bibliominer_analysis.networks.analysis import overlay_years
    assert overlay_years(c, "keywords", kind="author")["alpha"] == 2015
    with pytest.raises(ValueError):
        overlay_years(c, "keywords", kind="index")


def test_corresponding_author_from_the_address():
    affs = ("parent 1: Univ A, city: Rabat, country: Morocco; "
            "parent 1: Univ B, city: Madrid, country: Spain")
    awa = ("Alami B., parent 1: Univ A, city: Rabat, country: Morocco; "
           "Garcia J., parent 1: Univ B, city: Madrid, country: Spain")
    rows = [_doc(1, authors="1:Alami B.; 2:Garcia J.", affs=affs, awa=awa,
                 corr="J. Garcia; Univ B, Madrid, Spain; email: j@b.es"),
            _doc(2, authors="1:Alami B.; 2:Garcia J.", affs=affs, awa=awa,
                 corr="Someone Z.; Faculty, Somewhere, Spain"),
            _doc(3, authors="1:Alami B.; 2:Garcia J.", affs=affs, awa=awa)]
    c = _corpus(rows)
    first = c.first_author_countries().set_index("country")["documents"].to_dict()
    corr = c.corresponding_author_countries().set_index("country")
    assert first == {"Morocco": 3}
    assert corr["documents"].to_dict() == {"Spain": 2, "Morocco": 1}
    assert corr["first_author_fallback"].to_dict() == {"Spain": 0, "Morocco": 1}


def test_fractional_counting():
    affs = ("parent 1: U, city: X, country: Morocco; "
            "parent 1: V, city: Y, country: Spain")
    rows = [_doc(1, affs=affs), _doc(2), _doc(3, affs="parent 1: V, city: Y, country: Spain")]
    t = _corpus(rows).production_by_country(counting="fractional").set_index("country")
    assert t.loc["Morocco", "documents"] == 2 and t.loc["Morocco", "documents_fractional"] == 1.5
    assert t["documents_fractional"].sum() == 3
    i = _corpus(rows).top_institutions(counting="fractional").set_index("institution")
    assert i.loc["V", "documents_fractional"] == 1.5
    a = _corpus([_doc(1, authors="1:A.; 2:B."), _doc(2, authors="1:A.")]).top_authors(
        counting="fractional").set_index("author")
    assert a.loc["A.", "documents_fractional"] == 1.5
    with pytest.raises(ValueError):
        _corpus(rows).production_by_country(counting="half")


def test_zipf_by_maximum_likelihood():
    from bibliominer_analysis.metrics.laws import fit_zipf
    rng = np.random.default_rng(7)
    ranks = np.arange(1, 501)
    p = ranks ** -1.1 / np.sum(ranks ** -1.1)
    freqs = np.bincount(rng.choice(500, size=20000, p=p), minlength=500)
    fit = fit_zipf(freqs)
    assert fit["method"] == "maximum likelihood"
    assert fit["exponent"] == pytest.approx(1.1, abs=0.03)
    assert 0 <= fit["ks_statistic"] < 0.05


def test_network_summary_counts_links():
    from bibliominer_analysis.networks.analysis import graph_summary, normalize
    graph = {"nodes": [{"id": k, "occurrences": 10} for k in "abcd"],
             "edges": [{"source": "a", "target": "b", "weight": 1},
                       {"source": "b", "target": "c", "weight": 1},
                       {"source": "c", "target": "d", "weight": 1}]}
    small = normalize(graph, "association")               # weights of 0.01
    for g in (graph, small):
        s = graph_summary(g)
        assert s["diameter"] == 3 and s["mean_path_length"] == pytest.approx(5 / 3, abs=1e-3)


def test_normalize_never_keeps_a_raw_weight():
    from bibliominer_analysis.networks.analysis import normalize
    graph = {"nodes": [{"id": "a", "occurrences": 4}, {"id": "b"}],
             "edges": [{"source": "a", "target": "b", "weight": 2}]}
    assert normalize(graph, "association")["edges"][0]["weight"] == pytest.approx(2 / 8)
    with pytest.raises(ValueError):
        normalize(graph, "cosine")


def test_affiliation_values_keep_their_commas():
    from bibliominer_analysis.io.parsers import parse_affiliation
    rec = parse_affiliation("parent 1: Shanghai Electric Co., Ltd., city: Shanghai, "
                            "country: Korea, Republic of")
    assert rec["parent1"] == "Shanghai Electric Co., Ltd."
    assert rec["country"] == "Korea, Republic of" and rec["city"] == "Shanghai"


def test_quartile_of_the_year_of_publication(tmp_path):
    head = "Rank;Sourceid;Title;Type;Issn;SJR;SJR Best Quartile\n"
    for year, q in ((2008, "Q3"), (2025, "Q1")):
        (tmp_path / ("scimagojr %d.csv" % year)).write_text(
            head + "1;1;Journal of Tests;journal;\"12345678\";1,5;%s\n" % q, encoding="utf-8")
    rows = [dict(_doc(1, 2009, source="Journal of Tests"), ISSN="1234-5678"),
            dict(_doc(2, 2025, source="Journal of Tests"), ISSN="1234-5678"),
            dict(_doc(3, 2005, source="Journal of Tests"), ISSN="1234-5678")]
    c = _corpus(rows)
    q = c.document_quartiles(tmp_path).set_index("eid")
    assert q.loc["eid-1", ["edition", "quartile"]].tolist() == [2008, "Q3"]
    assert q.loc["eid-2", "quartile"] == "Q1"
    assert q.loc["eid-3", "edition"] == 2008            # no earlier edition
    dist = c.quartile_distribution(editions=tmp_path).set_index("quartile")["documents"]
    assert dist["Q3"] == 2 and dist["Q1"] == 1
    over = c.quartile_over_time(editions=tmp_path)
    assert over.query("year == 2009 and quartile == 'Q3'")["documents"].iat[0] == 1


# Figures and API

@pytest.fixture(scope="module")
def themed():
    rows = []
    for i in range(30):
        group = ["svm; kernel; svr", "testing; fault; bug", "cloud; container; docker"][i % 3]
        rows.append(_doc(i, 2006 + i % 21, kws=group + "; query term",
                         affs=["parent 1: U, city: X, country: China",
                               "parent 1: V, city: Y, country: Spain",
                               "parent 1: W, city: Z, country: Morocco"][i % 3],
                         refs="Elif Tornel Morwenlan | 10.1/%d | 2013 | Elif Tornel "
                              "Morwenlan | A long title on support vector machines" % (i % 4)
                              + ";other | 10.1/z | 2010 | Smith J. | Another long title"))
    return _corpus(rows)


def test_figure_options_match_the_methods(themed):
    assert themed.figure("thematic-map", dpi=40, min_weight=1, exclude=["query term"],
                         labels=2).startswith(PNG)
    assert themed.figure("thematic-evolution", dpi=40, cuts=(2012, 2019),
                         min_weight=1).startswith(PNG)
    assert themed.figure("co-word-network", dpi=40, normalization="association",
                         exclude=["query term"], label_top=5, label_chars=0).startswith(PNG)
    for scale in ("log", "classes"):
        assert themed.figure("country-map", dpi=40, scale=scale).startswith(PNG)
    with pytest.raises(ValueError):
        themed.figure("country-map", dpi=40, scale="sqrt")
    evolution = themed.thematic_evolution(cuts=(2012, 2019), min_weight=1)
    assert [p["label"] for p in evolution["periods"]] == ["2006-2012", "2013-2019", "2020-2026"]


def test_world_map_classes():
    from bibliominer_analysis.figures.world import class_breaks
    assert class_breaks([1, 1, 1, 1, 2, 3, 10, 400], 4) == [1.0, 3.0, 400.0] or \
        class_breaks([1, 1, 1, 1, 2, 3, 10, 400], 4)[-1] == 400.0


def test_network_labels_keep_the_year():
    from bibliominer_analysis.figures.network import short_label
    label = short_label("Ana Lucia Quinlanmorvel (2013) · A long title")
    assert label.endswith("… (2013)") and len(label) <= 28
    assert short_label("Ana Lucia Quinlanmorvel (2013)", 0) == "Ana Lucia Quinlanmorvel (2013)"


def test_network_files(themed, tmp_path):
    import networkx as nx
    graph = themed.network("keywords", 30, 1, "association")
    themed.write_network(graph, tmp_path / "net.graphml")
    G = nx.read_graphml(tmp_path / "net.graphml")
    assert G.number_of_nodes() == graph["n_nodes"]
    node = next(iter(G.nodes(data=True)))[1]
    assert {"label", "occurrences", "community", "x", "y"} <= set(node)
    themed.export_network(tmp_path / "net.gexf", "keywords", exclude=["query term"])
    assert b"viz:position" in (tmp_path / "net.gexf").read_bytes()
    with pytest.raises(ValueError, match="unknown network format"):
        themed.export_network(tmp_path / "net.json", "keywords")
    assert themed.figure("co-word-network", fmt="gexf", min_weight=1).startswith(b"<?xml")


def test_filter_by_subject_author_and_institution(themed):
    assert len(themed.filter(keywords=["fault*"])) == 10
    assert len(themed.filter(text=["testing", "svm"])) == 20
    assert len(themed.filter(institutions=["v"])) == 10
    assert len(_corpus([_doc(1, authors="1:A.; 2:B.", ids="1:9; 2:8"), _doc(2)])
               .filter(authors=["9"])) == 1
    topics = themed.production_by_topic({"Testing": ["testing"], "SVM": ["svr", "svm"]},
                                        by_year=False).set_index("topic")["documents"]
    assert topics.to_dict() == {"Testing": 10, "SVM": 10}
    yearly = themed.production_by_topic(["testing"])
    assert set(yearly.columns) == {"topic", "year", "documents", "share"}
    assert themed.figure("topics-per-year", dpi=40, topics=["testing", "svr"]).startswith(PNG)
    with pytest.raises(ValueError, match="no data without topics"):
        themed.figure("documents-by-topic", dpi=40)


def test_rpys_edges_have_no_median():
    refs = ";".join("Smith J., A reference title number %d, Journal of Things, 1, (%d)" % (k, y)
                    for k, y in enumerate(range(2000, 2010)))
    t = _corpus([_doc(1, 2020, refs=refs)]).reference_spectroscopy().set_index("year")
    assert t.loc[[2000, 2001, 2008, 2009], "median_5"].isna().all()
    assert t.loc[2005, "median_5"] == 1.0
    assert not t.loc[[2000, 2009], "is_peak"].any()


# Bursts and the PRISMA flow

def test_kleinberg_finds_the_burst_years():
    from bibliominer_analysis.metrics.bursts import burst_states
    d = np.full(10, 100.0)
    r = np.array([2, 2, 3, 2, 30, 35, 28, 2, 3, 2], dtype=float)
    states, weight = burst_states(r, d)
    assert states == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    assert weight[4:7].sum() > 0
    flat, _ = burst_states(np.full(10, 5.0), d)            # a steady rate never bursts
    assert flat == [0] * 10


def test_bursts_of_keywords_references_and_terms():
    rows, i = [], 0
    for year in range(2010, 2022):
        for k in range(10):
            i += 1
            hot = 2015 <= year <= 2017 and k < 7
            rows.append(_doc(i, year, kws="steady topic; " + ("hot topic" if hot else "other %d" % k),
                             abstract="The heat pump " + ("radiative cooling" if hot else "design"),
                             refs="Smith J., A founding work on heat pumps, J Heat, 1, (2000)"
                             if hot else ""))
    c = _corpus(rows)
    k = c.bursts("keywords", min_documents=2)
    hot = k[k["term"] == "hot topic"].iloc[0]
    assert (hot["start"], hot["end"]) == (2015, 2017) and hot["documents_in_burst"] == 21
    assert "steady topic" not in set(k["term"])
    assert "radiative cooling" in set(c.bursts("terms")["term"])
    assert set(c.bursts("keywords", exclude=["hot topic"])["term"]).isdisjoint({"hot topic"})
    assert c.figure("keyword-bursts", dpi=40, min_documents=2).startswith(PNG)
    with pytest.raises(ValueError):
        c.bursts("journals")


def test_prisma_flow_is_computed_from_the_corpus():
    rows = [dict(_doc(1, 2020), Databases="Scopus; Web of Science"),
            dict(_doc(2, 2021), Databases="Scopus"),
            dict(_doc(3, 2027, doc_type="Conference Paper"), Databases="Web of Science"),
            dict(_doc(4, 2022), Databases="Scopus", **{"Language of Original Document": "French"}),
            dict(_doc(5, 2023), Databases="Scopus")]
    c = _corpus(rows)
    flow = c.prisma([("Published after 2026", {"years": (2000, 2026)}),
                     ("Not an article", {"doc_types": ["Article"]}),
                     ("Not in English", {"languages": ["English"]}),
                     ("Off-topic after reading", ["eid-5"], "eligibility")])
    assert flow["identified"] == {"Scopus": 4, "Web of Science": 2}
    assert flow["duplicates"] == 1 and flow["screened"] == 5
    assert [s["excluded"] for s in flow["steps"]] == [1, 0, 1, 1]
    assert flow["included"] == 2 and len(flow["corpus"]) == 2
    from bibliominer_analysis.metrics.prisma import prisma_table
    assert prisma_table(flow)["n"].iloc[-1] == 2
    assert c.figure("prisma", dpi=40, steps=[("Not in English", {"languages": ["English"]})],
                    records={"Scopus": 900}, duplicates=10).startswith(PNG)
    with pytest.raises(ValueError):
        c.prisma([("Read", ["eid-1"], "eligibility"), ("Years", {"years": (2000, 2026)})])


# Code

def test_authors_impact_has_the_same_columns_when_empty():
    from bibliominer_analysis.metrics.impact import AUTHOR_IMPACT_COLUMNS
    full = _corpus([_doc(1)]).authors_impact()
    empty = _corpus([_doc(1, authors="")]).authors_impact()
    assert list(full.columns) == list(empty.columns) == AUTHOR_IMPACT_COLUMNS


def test_a_filter_keeps_the_corpus_spellings():
    """The spellings are unified once, at loading; a filter keeps them."""
    rows = [_doc(1, 2020, kws="Machine learning"), _doc(2, 2021, kws="Machine learning"),
            _doc(3, 2022, kws="machine learning")]
    c = _corpus(rows)
    assert set(c.filter(years=[2022]).keywords["keyword"]) == {"Machine learning"}


def test_documents_of_the_citation_network_are_their_eid():
    rows = [_doc(1, 2018, title="A" * 80 + " one"),
            _doc(2, 2019, title="A" * 80 + " two",
                 refs="x | 10.1/eid1 | 2018 | A. | " + "A" * 80 + " one"),
            _doc(3, 2020, refs="x | 10.1/eid2 | 2019 | A. | " + "A" * 80 + " two")]
    from bibliominer_analysis.metrics.local import _unit_members
    members = _unit_members(_corpus(rows), "documents")
    assert members["eid-1"] != members["eid-2"]
