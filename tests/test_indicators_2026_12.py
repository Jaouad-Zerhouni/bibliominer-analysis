"""Indicators added after the outside review of December 2026: trend test,
laws of growth, and the indicators that follow. Each against a value worked
out by hand or a series built to have a known answer."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from bibliominer_analysis import Corpus


def _doc(i, year=2020, **extra):
    row = {
        "Title": "Document number %d" % i, "Year": str(year), "Cited by": "0",
        "EID": "eid-%d" % i, "Source title": "J1", "Document Type": "Article",
        "Authors": "1:A.", "Author(s) ID": "", "Author Keywords": "",
        "References": "", "Abstract": "", "Publication Stage": "Final",
        "Affiliations": "parent 1: U, city: X, country: Morocco",
    }
    row.update(extra)
    return row


def _per_year(counts, first=2000) -> Corpus:
    rows, i = [], 0
    for k, n in enumerate(counts):
        for _ in range(n):
            rows.append(_doc(i, first + k))
            i += 1
    return Corpus.from_dataframe(pd.DataFrame(rows))


def test_mann_kendall_by_hand():
    # 1..6 documents: every pair rises, S = 15, Var = 6·5·17/18.
    r = _per_year([1, 2, 3, 4, 5, 6]).trend_test()["result"]
    assert r["s"] == 15 and r["tau"] == 1.0
    z = 14 / math.sqrt(6 * 5 * 17 / 18)
    assert r["z"] == pytest.approx(z, abs=1e-4)
    assert r["p_value"] == pytest.approx(math.erfc(z / math.sqrt(2)), abs=1e-6)
    assert r["trend"] == "increasing" and r["sen_slope"] == 1.0


def test_mann_kendall_ties_and_no_trend():
    # Flat with ties: S = 0, no trend, the variance lowered by the ties.
    r = _per_year([3, 5, 3, 5, 3, 5, 4]).trend_test()["result"]
    assert r["trend"] == "no trend"
    assert r["variance"] < 7 * 6 * 19 / 18


def test_sen_slope_ignores_an_outlying_year():
    r = _per_year([2, 4, 6, 40, 10, 12, 14]).trend_test()["result"]
    assert r["sen_slope"] == 2.0


def test_trend_test_needs_five_years():
    out = _per_year([1, 2, 3, 4]).trend_test()
    assert out["result"] is None and "five" in out["message"]


def test_logistic_series_retained_with_its_ceiling():
    # Cumulative logistic: K = 200, r = 0.6, inflection 8 years in.
    k, r, t0 = 200.0, 0.6, 8.0
    cum = [round(k / (1 + math.exp(-r * (t - t0)))) for t in range(17)]
    counts = [cum[0]] + [b - a for a, b in zip(cum, cum[1:])]
    out = _per_year(counts).growth_models()
    models = out["models"].set_index("model")
    assert out["best"] == "logistic"
    assert models.loc["logistic", "ceiling"] == pytest.approx(k, rel=0.03)
    assert models.loc["logistic", "inflection_year"] == pytest.approx(2008, abs=0.3)
    assert bool(models.loc["logistic", "inflection_observed"])
    assert models.loc["logistic", "delta_aic"] == 0
    assert list(out["table"].columns) == ["year", "documents", "cumulative", "linear",
                                          "exponential", "logistic", "gompertz"]


def test_exponential_series_retained():
    counts = [round(3 * 1.25 ** t) for t in range(14)]
    out = _per_year(counts).growth_models()
    assert out["best"] in ("exponential", "logistic", "gompertz")
    models = out["models"].set_index("model")
    # Still growing: a saturating law, if retained, puts its inflection
    # beyond the data.
    if out["best"] != "exponential":
        assert not bool(models.loc[out["best"], "inflection_observed"])
    assert models.loc["exponential", "r2"] > models.loc["linear", "r2"]


def test_hhi_and_pareto_by_hand():
    # Four sources sharing 10 documents: 6, 2, 1, 1.
    rows, i = [], 0
    for source, n in (("S1", 6), ("S2", 2), ("S3", 1), ("S4", 1)):
        for _ in range(n):
            rows.append(_doc(i, 2020, **{"Source title": source}))
            i += 1
    c = Corpus.from_dataframe(pd.DataFrame(rows)).concentration("sources")
    hhi = 0.6 ** 2 + 0.2 ** 2 + 0.1 ** 2 + 0.1 ** 2
    assert c["hhi"] == pytest.approx(hhi, abs=1e-4)
    assert c["hhi_equivalent"] == pytest.approx(1 / hhi, abs=0.01)
    # 6 + 2 = 80 %: two sources out of four.
    assert c["entities_for_80pct"] == 50.0
    # The top 20 % of four sources is one source: 60 %.
    assert c["top_share_20pct"] == 60.0


def test_h_variants_by_hand():
    from bibliominer_analysis.metrics.impact import h_variants
    # Cited 10, 8, 5, 4, 3 times; h = 4. Ages to 2021: 2, 4, 1, 3, 7.
    v = h_variants([10, 8, 5, 4, 3], [2020, 2018, 2021, 2019, 2015], [2, 1, 4, 1, 3], 2021)
    assert v["a_index"] == 6.75                                 # 27 / 4
    assert v["r_index"] == round(math.sqrt(27), 2)
    assert v["ar_index"] == round(math.sqrt(10 / 2 + 8 / 4 + 5 / 1 + 4 / 3), 2)
    assert v["hc_index"] == 4                                   # 20, 20, 8, 5.3, 1.7
    assert v["hi_index"] == 2.0                                 # 16 / (2 + 1 + 4 + 1)
    assert v["hm_index"] == 2.75                                # 0.5 + 1 + 0.25 + 1


def test_h_variants_in_the_author_table():
    from bibliominer_analysis import example_corpus
    t = example_corpus().authors_impact(5)
    for col in ("hi_index", "hm_index", "hc_index", "a_index", "r_index", "ar_index"):
        assert col in t.columns
    assert (t["a_index"] >= t["h_index"]).all()


def test_top_cited_weights_share_ties():
    # One group of 10 documents: one place in the top 10 %, three documents
    # tied for it at 7 citations: a third each.
    cites = [7, 7, 7, 3, 2, 1, 0, 0, 0, 0]
    rows = [_doc(i, 2020, **{"Cited by": str(n)}) for i, n in enumerate(cites)]
    w = Corpus.from_dataframe(pd.DataFrame(rows)).top_cited_share
    from bibliominer_analysis.metrics.impact import top_cited_weights
    weights = top_cited_weights(Corpus.from_dataframe(pd.DataFrame(rows)))
    assert weights["top"].sum() == pytest.approx(1.0)
    assert weights["top"].tolist()[:3] == pytest.approx([1 / 3] * 3)
    t = w("sources", min_documents=1)
    assert t.loc[0, "pp_top"] == 10.0 and t.loc[0, "relative"] == 1.0


def test_top_cited_groups_by_year_and_type():
    # A 2010 review cited 50 times and a 2020 article cited 5: each is the
    # most cited of its group, both in the top.
    rows = ([_doc(i, 2010, **{"Cited by": str(50 if i == 0 else 0)}) for i in range(10)]
            + [_doc(10 + i, 2020, **{"Cited by": str(5 if i == 0 else 0)}) for i in range(10)])
    from bibliominer_analysis.metrics.impact import top_cited_weights
    w = top_cited_weights(Corpus.from_dataframe(pd.DataFrame(rows))).set_index("eid")
    assert w.loc["eid-0", "top"] == 1.0 and w.loc["eid-10", "top"] == 1.0


def test_specialization_by_hand():
    # Four documents with a country and a keyword. Morocco: 2 of 3 on "solar";
    # the corpus: 2 of 4. AI = (2/3) / (2/4) = 4/3, RSI = (1/3) / (7/3) = 1/7.
    rows = [
        _doc(0, **{"Author Keywords": "solar"}),
        _doc(1, **{"Author Keywords": "solar"}),
        _doc(2, **{"Author Keywords": "wind"}),
        _doc(3, **{"Author Keywords": "wind",
                   "Affiliations": "parent 1: V, city: Y, country: Spain"}),
    ]
    t = Corpus.from_dataframe(pd.DataFrame(rows)).specialization("countries", "keywords")
    cell = t[(t["row"] == "Morocco") & (t["column"] == "solar")].iloc[0]
    assert cell["activity_index"] == round(4 / 3, 2)
    assert cell["rsi"] == round(1 / 7, 3)
    spain = t[(t["row"] == "Spain") & (t["column"] == "solar")].iloc[0]
    assert spain["documents"] == 0 and spain["rsi"] == -1.0


def test_rao_stirling_by_hand(tmp_path):
    from bibliominer_analysis.metrics.scimago import rao_stirling
    # Three journals: J1 in A and B, J2 in A only, J3 in C. cos(A, B) = 1/√2,
    # cos(A, C) = cos(B, C) = 0.
    table = tmp_path / "scimago.csv"
    table.write_text(
        "Rank;Sourceid;Title;Type;Issn;SJR;SJR Best Quartile;Categories;Areas\n"
        '1;1;Journal One;journal;"11111111";1,0;Q1;"Alpha (Q1); Beta (Q2)";X\n'
        '2;2;Journal Two;journal;"22222222";1,0;Q1;Alpha (Q1);X\n'
        '3;3;Journal Three;journal;"33333333";1,0;Q1;Gamma (Q1);Y\n', encoding="utf-8")
    rows = [_doc(0, **{"Source title": "Journal One", "ISSN": "11111111"}),
            _doc(1, **{"Source title": "Journal One", "ISSN": "11111111"}),
            _doc(2, **{"Source title": "Journal Three", "ISSN": "33333333"})]
    r = rao_stirling(Corpus.from_dataframe(pd.DataFrame(rows)), table)
    # Journal One's two documents split between Alpha and Beta: p = 1/3 each, Gamma 1/3.
    d_ab = 1 - 1 / math.sqrt(2)
    delta = 2 * (1 / 9) * (d_ab + 1 + 1)
    assert r["categories"] == 3
    assert r["rao_stirling"] == round(delta, 4)
    assert r["disparity"] == round((d_ab + 2) / 3, 4)


def test_collaboration_over_time_by_hand():
    rows = [
        _doc(0, 2020, Authors="1:A.; 2:B."),
        _doc(1, 2020, Authors="1:C.", Affiliations=(
            "parent 1: U, city: X, country: Morocco; parent 1: V, city: Y, country: Spain")),
        _doc(2, 2022, Authors="1:A.; 2:B.; 3:D."),
    ]
    t = Corpus.from_dataframe(pd.DataFrame(rows)).collaboration_over_time().set_index("year")
    assert list(t.index) == [2020, 2021, 2022]
    assert t.loc[2020, "authors_per_document"] == 1.5
    assert t.loc[2020, "degree_of_collaboration"] == 0.5
    assert t.loc[2020, "international_share"] == 50.0
    assert t.loc[2021, "documents"] == 0 and pd.isna(t.loc[2021, "authors_per_document"])
    assert t.loc[2022, "collaborative_coefficient"] == round(1 - 1 / 3, 4)


def test_theme_timeline_adds_up():
    from bibliominer_analysis import example_corpus
    t = example_corpus().theme_timeline()
    assert not t.empty
    years = t.groupby("year")
    # Each document divided between its themes: the shares of a year add up to 100.
    assert all(abs(s - 100) < 0.5 for s in years["share"].sum() if s > 0)
    assert list(t.columns) == ["cluster", "theme", "year", "documents", "share", "mean_year"]
    assert t["year"].diff().dropna().isin([1, -(t["year"].max() - t["year"].min())]).all()


def _cites(i, year, *targets):
    """Document i, which cites the documents numbered in targets by their DOI."""
    refs = ";".join("r | 10.1000/w%d | | X | Cited work %d" % (t, t) for t in targets)
    return _doc(i, year, DOI="10.1000/w%d" % i, References=refs)


def test_sleeping_beauty_by_hand():
    # Asleep for four years, then five citations in 2005: the line from (0, 0) to
    # (5, 5) is l_t = t, so B = 0 + 1 + 2 + 3 + 4 + 0 = 10, awakening in 2004.
    rows = [_cites(0, 2000)] + [_cites(i, 2005, 0) for i in range(1, 6)]
    t = Corpus.from_dataframe(pd.DataFrame(rows)).sleeping_beauties(min_citations=5)
    r = t.iloc[0]
    assert len(t) == 1 and r["year"] == 2000 and r["local_citations"] == 5
    assert r["peak_year"] == 2005 and r["peak_citations"] == 5
    assert r["beauty"] == 10 and r["awakening_year"] == 2004


def test_disruption_by_hand():
    # Focal 1 cites 0. Later: 2 and 3 cite 1 alone, 4 cites both, 5 cites 0 alone.
    # CD = (2 - 1) / 4.
    rows = [_cites(0, 2010), _cites(1, 2015, 0), _cites(2, 2016, 1), _cites(3, 2016, 1),
            _cites(4, 2017, 0, 1), _cites(5, 2017, 0)]
    t = Corpus.from_dataframe(pd.DataFrame(rows)).disruption(min_citations=1)
    r = t.set_index("year").loc[2015]
    assert (r["citing_alone"], r["citing_both"], r["citing_references"]) == (2, 1, 1)
    assert r["disruption"] == 0.25


def test_main_path_follows_the_search_path_count():
    # 0 <- 1, 2 ; 3 cites 1 and 2 ; 4 and 6 cite 3 ; 5 cites 1. Five paths from the
    # source 0 to the sinks; 0->1 carries three of them, 0->2 two: the path is 0-1-3-4
    # (3->4 and 3->6 tie, the smaller id wins).
    rows = [_cites(0, 2010), _cites(1, 2012, 0), _cites(2, 2013, 0), _cites(3, 2015, 1, 2),
            _cites(4, 2016, 3), _cites(5, 2016, 1), _cites(6, 2017, 3)]
    res = Corpus.from_dataframe(pd.DataFrame(rows)).main_path()
    assert list(res["table"]["year"]) == [2010, 2012, 2015, 2016]
    spc = {(e["target"], e["source"]): e["spc"] for e in res["edges"]}
    assert sorted(spc.values()) == [2, 2, 3]
    assert res["n_nodes"] == 4 and res["n_edges"] == 3


def test_parse_funders_drops_grants_and_keeps_acronyms():
    from bibliominer_analysis.metrics.funding import parse_funders
    cell = ("National Natural Science Foundation of China, NSFC (61772001); "
            "University of California, Berkeley; Ministry X: 2020-11; "
            "national natural science foundation of china; 12345")
    assert parse_funders(cell) == [
        ("National Natural Science Foundation of China", "NSFC"),
        ("University of California, Berkeley", None), ("Ministry X", None)]


def test_funders_and_summary_by_hand():
    rows = [_doc(0, 2020, **{"Funding Details": "Agency A, AA; Agency B", "Cited by": "10"}),
            _doc(1, 2021, **{"Funding Details": "agency a", "Cited by": "2"}),
            _doc(2, 2021, **{"Funding Texts": "Supported by a grant.", "Cited by": "6"}),
            _doc(3, 2022, **{"Cited by": "1"})]
    c = Corpus.from_dataframe(pd.DataFrame(rows))
    f = c.funders().set_index("funder")
    assert list(f.index) == ["Agency A", "Agency B"]
    assert f.loc["Agency A", "acronym"] == "AA" and f.loc["Agency A", "documents"] == 2
    assert f.loc["Agency A", "share"] == 50.0 and f.loc["Agency A", "citations_per_document"] == 6
    s = c.funding_summary()
    assert s["known"] and s["funded_documents"] == 3 and s["funded_share"] == 75.0
    assert s["funders"] == 2 and s["citations_per_funded"] == 6 and s["citations_per_unfunded"] == 1
    assert list(s["table"]["funded_share"]) == [100.0, 100.0, 0.0]


def test_funding_unknown_without_columns():
    s = _per_year([1, 1]).funding_summary()
    assert s["known"] is False and s["funded_share"] is None and s["message"]


def test_bare_acronym_joins_its_funder():
    rows = [_doc(0, 2020, **{"Funding Details": "Agri Research Initiative, AFRI"}),
            _doc(1, 2021, **{"Funding Details": "AFRI; Other Fund"}),
            _doc(2, 2021, **{"Funding Details": "AFRI; Agri Research Initiative, AFRI"})]
    f = Corpus.from_dataframe(pd.DataFrame(rows)).funders().set_index("funder")
    assert list(f.index) == ["Agri Research Initiative", "Other Fund"]
    assert f.loc["Agri Research Initiative", "documents"] == 3


def test_topic_model_separates_two_vocabularies():
    a = "solar panels photovoltaic efficiency inverter"
    b = "protein folding enzyme kinetics membrane"
    rows = [_doc(i, 2020 + i % 3, Abstract=(a if i < 6 else b) + " sample%d" % (i % 2))
            for i in range(12)]
    c = Corpus.from_dataframe(pd.DataFrame(rows))
    r = c.topic_model(k=2, min_documents=2)
    assert list(r["topics"]["documents"]) == [6, 6]
    heads = sorted(frozenset(t.split("; ")[:5]) for t in r["topics"]["terms"])
    assert sorted([frozenset(a.split()), frozenset(b.split())]) == heads
    # Same corpus, same topics: no random start.
    assert c.topic_model(k=2, min_documents=2)["topics"].equals(r["topics"])
    assert r["by_year"]["documents"].sum() == 12


def test_topic_model_too_small():
    r = _per_year([1, 1]).topic_model(k=3)
    assert r["topics"].empty and r["message"]


def test_mean_doubling_time_is_ln2_over_the_mean_rgr():
    # 2001 adds no document: its RGR is 0 and its doubling time undefined, yet it
    # lowers the mean growth rate, so it lengthens the mean doubling time.
    c = _per_year([2, 0, 2, 4, 4, 4], first=2000)
    r = c.rgr_doubling_time()
    s = c.growth_summary(last_year=2005)
    rgr = r[r["year"] <= 2005]["rgr"].dropna()
    assert s["doubling_time_mean"] == round(math.log(2) / rgr.mean(), 2)


def test_bradford_lists_a_zone_filled_by_the_journal_before_it():
    rows = [_doc(i, source="J1") for i in range(1, 9)]
    rows += [_doc(9, **{"Source title": "J2"}), _doc(10, **{"Source title": "J3"})]
    b = Corpus.from_dataframe(pd.DataFrame(rows)).bradford()
    assert b["zones"]["zone"].tolist() == [1, 2, 3]
    assert b["zones"]["sources"].tolist() == [1, 0, 2]
    assert math.isnan(b["multiplier"])


def test_a_document_listed_twice_is_counted_once():
    rows = [
        _doc(1, 2017, DOI="10.1000/same", Title="A chapter of a book listed twice by the database"),
        _doc(2, 2018, DOI="10.1000/SAME", Title="A chapter of a book listed twice by the database",
             **{"Cited by": "3"}),
        _doc(3, 2018, DOI="10.1000/other", Title="Another chapter of the same book, listed once"),
    ]
    c = Corpus.from_dataframe(pd.DataFrame(rows))
    assert sorted(c.documents["eid"]) == ["eid-2", "eid-3"]
    assert c.documents.set_index("eid").at["eid-2", "duplicates_removed"] == "eid-1 (2017)"
    assert set(c.authors["eid"]) == {"eid-2", "eid-3"}
    d = c.duplicates()
    assert d["status"].tolist() == ["Counted once: eid-2 (2018) kept, eid-1 (2017) left out"]
    assert c.main_information()["duplicates_removed"] == 1


def test_without_doi_title_year_and_authors_make_a_duplicate():
    t = "Making the case for artificial intelligence at government"
    rows = [_doc(1, Title=t), _doc(2, Title=t), _doc(3, Title=t, Authors="1:B."),
            _doc(4, 2021, Title=t)]
    c = Corpus.from_dataframe(pd.DataFrame(rows))
    # eid-3 has other authors and eid-4 another year: both stay, flagged.
    assert sorted(c.documents["eid"]) == ["eid-1", "eid-3", "eid-4"]
    d = c.duplicates()
    assert d["documents"].tolist() == [3, 2]
    assert d["status"].tolist()[0].startswith("Counted separately")


def _filter_corpus():
    two = "parent 1: U, city: X, country: Morocco; parent 1: V, city: Y, country: Spain"
    rows = [_doc(0, **{"Authors": "1:A1.", "Funding Details": "Agency A"}),
            _doc(1, **{"Authors": "1:A1.; 2:A2.", "Funding Texts": "Thanks to a grant."}),
            _doc(2, **{"Authors": "1:A1.; 2:A2.", "Affiliations": two}),
            _doc(3, **{"Authors": "1:A1.", "Affiliations": two})]
    return Corpus.from_dataframe(pd.DataFrame(rows))


def test_filter_funded():
    c = _filter_corpus()
    assert sorted(c.filter(funded=True).documents["eid"]) == ["eid-0", "eid-1"]
    assert sorted(c.filter(funded=False).documents["eid"]) == ["eid-2", "eid-3"]
    # Without the funding columns, nothing is known: no document either way.
    assert len(_per_year([2]).filter(funded=True).documents) == 0
    assert len(_per_year([2]).filter(funded=False).documents) == 0


def test_filter_collaboration():
    c = _filter_corpus()
    assert list(c.filter(collaboration="single").documents["eid"]) == ["eid-0"]
    assert list(c.filter(collaboration="national").documents["eid"]) == ["eid-1"]
    # Two countries make a document international, even signed by one author.
    assert sorted(c.filter(collaboration="international").documents["eid"]) == ["eid-2", "eid-3"]
    assert len(c.filter(collaboration=["single", "national"]).documents) == 2
    with pytest.raises(ValueError):
        c.filter(collaboration="regional")


def test_an_acronym_with_digits_is_read_as_an_acronym():
    from bibliominer_analysis.metrics.funding import parse_funders
    assert parse_funders("Horizon 2020 Framework Programme, H2020 (810115)") == \
        [("Horizon 2020 Framework Programme", "H2020")]
