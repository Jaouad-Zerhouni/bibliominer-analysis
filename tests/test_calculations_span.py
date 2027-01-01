"""The calculations checked on a real corpus: every growth figure over the same
years (isolated first years and the unfinished last one left out), the trend,
the normalised citations of an unfinished year, sleeping beauties that slept,
web addresses in abstracts, keywords defining their acronym, cited authors
written with bare initials or a surname alone, the age of the documents and
the year of the references."""

from collections import Counter

import numpy as np
import pandas as pd

from bibliominer_analysis import Corpus
from bibliominer_analysis.metrics import growth as gr
from bibliominer_analysis.metrics.text import strip_urls
from bibliominer_analysis.networks.build import _first_cited_author, _surname_only_keys

# One document of 2016, four empty years, steady growth, a few documents of 2027.
PER_YEAR = {2016: 1, 2021: 1, 2022: 5, 2023: 15, 2024: 35, 2025: 107, 2026: 170, 2027: 12}


def _doc(i, year, cited=0, abstract="", refs=""):
    return {"Title": "Document %d" % i, "Year": str(year), "Cited by": str(cited),
            "EID": "eid-%d" % i, "Source title": "J1", "Document Type": "Article",
            "Authors": "1:A.", "Author Keywords": "", "References": refs,
            "Abstract": abstract, "DOI": "",
            "Affiliations": "parent 1: U, city: X, country: Morocco"}


def _growth_corpus():
    rows, i = [], 0
    for year, n in PER_YEAR.items():
        for _ in range(n):
            rows.append(_doc(i, year, cited=3 if year == 2027 else 1))
            i += 1
    return Corpus.from_dataframe(pd.DataFrame(rows))


def test_isolated_first_years_and_partial_last_year_left_out_everywhere():
    c = _growth_corpus()
    per_year = gr._docs_per_year(c)
    assert gr.isolated_years(per_year) == [2016, 2017, 2018, 2019, 2020]
    assert gr.partial_years(per_year) == [2027]
    assert list(gr.complete_years(c).index) == list(range(2021, 2027))
    # CAGR from 2021, not from the lone document of 2016.
    assert gr.cagr(c) == round(((170 / 1) ** (1 / 5) - 1) * 100, 2)
    a = gr.agr(c).set_index("year")
    assert np.isnan(a.loc[2027, "agr"]) and a.loc[2026, "agr"] == round(63 / 107 * 100, 2)
    r = gr.rgr_doubling_time(c).set_index("year")
    assert np.isnan(r.loc[2027, "doubling_time"]) and np.isnan(r.loc[2027, "rgr"])
    s = gr.growth_summary(c)
    assert s["isolated_years"] == [2016, 2017, 2018, 2019, 2020] and s["partial_years"] == [2027]
    msg = gr.left_out_message(c)
    assert "isolated year(s) 2016, followed by 4 empty year(s)" in msg and "2027" in msg


def test_a_small_early_block_with_most_documents_is_kept():
    # Before the gap, 40 % of the documents: not isolated.
    rows = [_doc(i, 2010) for i in range(4)] + [_doc(10 + i, 2013 + i % 3) for i in range(6)]
    c = Corpus.from_dataframe(pd.DataFrame(rows))
    assert gr.isolated_years(gr._docs_per_year(c)) == []


def test_forecast_fits_the_complete_years_and_never_goes_below_zero():
    f = gr.trend_forecast(_growth_corpus())
    t = f["table"]
    observed = t[t["kind"] == "observed"]
    assert list(observed["year"]) == list(range(2021, 2027))
    assert (t["fitted"] >= 0).all()
    assert f["fit"]["last_year"] == 2026 and f["fit"]["r2"] > 0.8
    assert t[t["kind"] == "forecast"]["year"].iloc[0] == 2027
    assert "2027" in f["message"]


def test_documents_of_an_unfinished_year_get_no_normalised_citations():
    c = _growth_corpus()
    n = c.normalized_citations().merge(c.documents[["eid", "year"]], on="eid")
    assert n[n["year"] == 2027]["normalized_citations"].isna().all()
    assert (n[n["year"] == 2026]["normalized_citations"] == 1.0).all()
    top = c.most_normalized_documents(3)
    assert (top["year"] != 2027).all()


def test_average_age_counted_from_the_last_complete_year():
    c = _growth_corpus()
    years = c.documents["year"].astype(int)
    expected = round(float((2026 - years).clip(lower=0).mean()), 2)
    from bibliominer_analysis.metrics.overview import main_information
    assert main_information(c)["document_average_age"] == expected


def test_web_addresses_are_no_terms():
    text = "Code is available at https://github.com/x/y and www.site.org, or github.com/z."
    out = strip_urls(text)
    assert "github" not in out and "site" not in out and "available" in out
    rows = [_doc(i, 2020 + i % 3, abstract="Unlearning models. Code: https://github.com/a/b%d" % i)
            for i in range(6)]
    terms = Corpus.from_dataframe(pd.DataFrame(rows)).top_terms("abstract", 1)
    assert not {"github", "com", "https"} & set(terms.iloc[:, 0])


def test_keywords_lose_the_acronym_they_define():
    rows = [dict(_doc(1, 2020), **{"Author Keywords": "machine unlearning (MU); Effort estimation (COCOMO)"}),
            dict(_doc(2, 2021), **{"Author Keywords": "Machine unlearning; Federated learning (FL)"})]
    kws = Counter(Corpus.from_dataframe(pd.DataFrame(rows)).keywords["keyword"].str.lower())
    assert kws["machine unlearning"] == 2 and kws["federated learning"] == 1
    assert kws["effort estimation (cocomo)"] == 1


def test_cited_authors_with_bare_initials_or_a_surname_alone():
    assert _first_cited_author("Krizhevsky A") == _first_cited_author("Krizhevsky A.")
    assert _first_cited_author("Wang, C") == "wang c."
    assert _first_cited_author("Li XY, Zhang K.") == "li x.y."
    counts = Counter({"krizhevsky": 38, "krizhevsky a.": 60, "wang": 9, "wang c.": 5,
                      "weiqi wang": 6, "openai": 10})
    lone = _surname_only_keys(counts)
    assert lone["krizhevsky"] == "krizhevsky a."
    assert lone["wang"] is None            # two Wangs: one node would mix them
    assert "openai" not in lone


def test_most_cited_references_give_the_year_as_an_integer():
    refs = "Smith J., A cited work, Journal X, 12, pp. 1-10, (2021)"
    rows = [_doc(i, 2022, refs=refs) for i in range(3)]
    top = Corpus.from_dataframe(pd.DataFrame(rows)).most_cited_references(1)
    assert str(top["ref_year"].iloc[0]) == "2021"
