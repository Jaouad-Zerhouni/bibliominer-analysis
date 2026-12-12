"""Reference Publication Year Spectroscopy, RPYS (Marx et al., 2014).

The publication years of the cited works are counted, and each year compared
with the rolling median:

    deviation(t) = citations(t) - median(citations over t-2 ... t+2)

A positive peak is a year the corpus cites far more than the trend, usually
a founding work published that year. The first and last two years have no
median: their window is incomplete. A range asked with
``year_min``/``year_max`` keeps the years around it in the window.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

#: Half-width of the rolling window (5 years in total: t-2 ... t+2).
HALF_WINDOW = 2


def reference_spectroscopy(corpus, year_min: Optional[int] = None,
                           year_max: Optional[int] = None) -> pd.DataFrame:
    """Reference years and their deviation from the rolling median.

    Columns: ``year``, ``references``, ``median_5``, ``deviation``,
    ``is_peak``, ``top_reference``. ``is_peak``: a deviation above the median of
    the positive deviations, a reading aid, not a test.
    """
    cols = ["year", "references", "median_5", "deviation", "is_peak", "top_reference"]
    refs = corpus.references
    if refs.empty or "ref_year" not in refs.columns:
        return pd.DataFrame(columns=cols)

    r = refs.copy()
    r["ref_year"] = pd.to_numeric(r["ref_year"], errors="coerce")
    r = r.dropna(subset=["ref_year"])
    r["ref_year"] = r["ref_year"].astype(int)
    # Exports hold absurd years (0, 2098): they are cut to a plausible range.
    last = int(pd.to_numeric(corpus.documents["year"],
                             errors="coerce").max() or r["ref_year"].max())
    r = r[(r["ref_year"] >= 1800) & (r["ref_year"] <= last)]
    if r.empty:
        return pd.DataFrame(columns=cols)

    counts = r.groupby("ref_year").size().rename("references")
    years = np.arange(int(counts.index.min()), int(counts.index.max()) + 1)
    counts = counts.reindex(years, fill_value=0)

    values = counts.to_numpy(dtype=float)
    medians = np.full_like(values, np.nan)
    # Only complete windows.
    for i in range(HALF_WINDOW, values.size - HALF_WINDOW):
        medians[i] = np.median(values[i - HALF_WINDOW:i + HALF_WINDOW + 1])

    out = pd.DataFrame({
        "year": years.astype(int),
        "references": counts.to_numpy().astype(int),
        "median_5": np.round(medians, 1),
        "deviation": np.round(values - medians, 1),
    })
    if year_min is not None:
        out = out[out["year"] >= int(year_min)]
        r = r[r["ref_year"] >= int(year_min)]
    if year_max is not None:
        out = out[out["year"] <= int(year_max)]
        r = r[r["ref_year"] <= int(year_max)]
    if out.empty:
        return pd.DataFrame(columns=cols)

    # Non-strict: with a single peak the median of the positive deviations is that peak.
    positive = out.loc[out["deviation"] > 0, "deviation"]
    threshold = float(positive.median()) if not positive.empty else 0.0
    out["is_peak"] = (out["deviation"] > 0) & (out["deviation"] >= threshold)

    # The most cited reference of each peak year.
    top = _top_reference_per_year(r)
    out["top_reference"] = out["year"].map(top)
    out.loc[~out["is_peak"], "top_reference"] = None
    return out.reset_index(drop=True)


def _top_reference_per_year(refs: pd.DataFrame) -> dict:
    """Most frequently cited reference, year by year."""
    r = refs.copy()
    key = r["ref_doi"].map(str).str.strip().str.lower()
    fallback = r["ref_title"].map(str).str.strip().str.lower()
    r["key"] = np.where(key.isin(["", "nan", "none"]), fallback, key)
    r = r[r["key"].notna() & (r["key"] != "") & (r["key"] != "nan")]
    if r.empty:
        return {}

    # `first()` skips missing values, so empty strings are made missing first.
    for column in ("ref_title", "ref_authors"):
        text = r[column].astype("string").str.strip()
        r[column] = text.mask(text == "")
    grouped = r.groupby(["ref_year", "key"])
    counts = pd.DataFrame({
        "n": grouped["eid"].nunique(),
        "label": grouped["ref_title"].first(),
        "authors": grouped["ref_authors"].first(),
    }).reset_index()
    counts["label"] = counts["label"].astype(object).where(counts["label"].notna(), None)
    counts["authors"] = counts["authors"].astype(object).where(counts["authors"].notna(), None)
    counts = counts.sort_values(["ref_year", "n"], ascending=[True, False], kind="stable")
    best = counts.drop_duplicates("ref_year")

    out = {}
    for row in best.itertuples():
        label = row.label or "?"
        if row.authors:
            label = f"{row.authors}: {label}"
        out[int(row.ref_year)] = f"{label[:110]} ({row.n}×)"
    return out
