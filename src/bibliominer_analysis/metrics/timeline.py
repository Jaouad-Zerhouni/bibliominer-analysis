"""Timelines: authors, terms and mean citations year by year."""

from __future__ import annotations


import numpy as np
import pandas as pd
from ..io.language import keyword_table


def authors_over_time(corpus, n: int = 12) -> pd.DataFrame:
    """Yearly production of the top `n` authors.

    Columns: ``author``, ``year``, ``documents``, ``citations``,
    ``citations_per_year`` (citations over the document's age), ``cumulative``.
    Only the years the author published are returned.
    """
    cols = ["author", "year", "documents", "citations", "citations_per_year",
            "cumulative"]
    # One line per person (Scopus identifier), not per name: see `people`.
    from .people import person_labels, person_rows
    a = person_rows(corpus)
    if a.empty:
        return pd.DataFrame(columns=cols)
    a = a.assign(name=a["key"].map(person_labels(a)))[["eid", "name"]]

    d = corpus.documents[["eid", "year"]].copy()
    d["citations"] = pd.to_numeric(corpus.documents["cited_by"],
                                   errors="coerce").fillna(0).astype(int)
    d["year"] = pd.to_numeric(d["year"], errors="coerce")
    a = a.merge(d, on="eid", how="left").dropna(subset=["year"])
    if a.empty:
        return pd.DataFrame(columns=cols)

    top = (a.groupby("name")["eid"].nunique()
             .sort_values(ascending=False, kind="stable").head(n).index)
    a = a[a["name"].isin(top)]

    last_year = d["year"].max()
    out = (a.groupby(["name", "year"])
             .agg(documents=("eid", "nunique"), citations=("citations", "sum"))
             .reset_index().rename(columns={"name": "author"}))
    age = (last_year - out["year"] + 1).clip(lower=1)
    out["citations_per_year"] = (out["citations"] / age).round(2)
    out = out.sort_values(["author", "year"], kind="stable")
    out["cumulative"] = out.groupby("author")["documents"].cumsum()
    out["year"] = out["year"].astype(int)

    order = {name: i for i, name in enumerate(top)}
    out = out.sort_values(["author", "year"],
                          key=lambda s: s.map(order) if s.name == "author" else s, kind="stable")
    return out[cols].reset_index(drop=True)


def word_dynamics(corpus, n: int = 10, kind: str = "author",
                  cumulative: bool = True) -> pd.DataFrame:
    """Occurrences of the top `n` terms, year by year, every year of the range
    present.

    Columns: ``year``, ``keyword``, ``occurrences``, ``cumulative``.
    """
    cols = ["year", "keyword", "occurrences", "cumulative"]
    k = keyword_table(corpus.keywords, kind)
    k = k[k["keyword"].notna() & (k["keyword"].map(str).str.strip() != "")]
    if k.empty:
        return pd.DataFrame(columns=cols)

    years = corpus.documents[["eid", "year"]].copy()
    years["year"] = pd.to_numeric(years["year"], errors="coerce")
    k = k.merge(years, on="eid", how="left").dropna(subset=["year"])
    k = k.drop_duplicates(["eid", "keyword"])
    if k.empty:
        return pd.DataFrame(columns=cols)

    top = (k.groupby("keyword")["eid"].nunique()
             .sort_values(ascending=False, kind="stable").head(n).index)
    k = k[k["keyword"].isin(top)]

    counts = (k.groupby(["keyword", "year"])["eid"].nunique()
                .rename("occurrences").reset_index())
    grid_years = np.arange(int(k["year"].min()), int(k["year"].max()) + 1)
    grid = pd.MultiIndex.from_product([top, grid_years], names=["keyword", "year"])
    counts = (counts.set_index(["keyword", "year"]).reindex(grid, fill_value=0)
                    .reset_index())
    counts["cumulative"] = counts.groupby("keyword")["occurrences"].cumsum()
    counts["year"] = counts["year"].astype(int)

    order = {w: i for i, w in enumerate(top)}
    counts = counts.sort_values(
        ["keyword", "year"],
        key=lambda s: s.map(order) if s.name == "keyword" else s, kind="stable")
    return counts[cols].reset_index(drop=True)


def average_citations_per_year(corpus) -> pd.DataFrame:
    """Mean citations per article, by publication year.

    Columns: ``year``, ``documents``, ``mean_citations``,
    ``mean_citations_per_year`` (divided by the age, comparable across years),
    ``citable_years``.
    """
    d = corpus.documents[["eid", "year"]].copy()
    d["citations"] = pd.to_numeric(corpus.documents["cited_by"],
                                   errors="coerce").fillna(0).astype(int)
    d["year"] = pd.to_numeric(d["year"], errors="coerce")
    d = d.dropna(subset=["year"])
    if d.empty:
        return pd.DataFrame(columns=["year", "documents", "mean_citations",
                                     "mean_citations_per_year", "citable_years"])

    last_year = int(d["year"].max())
    out = (d.groupby("year")
             .agg(documents=("eid", "nunique"), mean_citations=("citations", "mean"))
             .reset_index())
    out["year"] = out["year"].astype(int)
    out["citable_years"] = (last_year - out["year"] + 1).clip(lower=1)
    out["mean_citations_per_year"] = (out["mean_citations"]
                                      / out["citable_years"]).round(2)
    out["mean_citations"] = out["mean_citations"].round(2)
    return out.sort_values("year", kind="stable").reset_index(drop=True)
