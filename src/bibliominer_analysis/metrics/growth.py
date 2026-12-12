"""Growth indicators and sample size.

- CAGR, compound annual growth: ``((N_end / N_start)^(1/n) - 1) × 100``
  (n = number of intervals).
- AGR, annual growth: ``(N_t - N_{t-1}) / N_{t-1} × 100``.
- RGR, relative growth rate (Mahapatra, 1985):
  ``R = (ln W₂ - ln W₁) / (T₂ - T₁)``, W the cumulative number of
  publications.
- Doubling time: ``Dt = ln(2) / RGR``.
- Cochran sample size: ``n₀ = Z²·p·q / e²``, then
  ``n = n₀ / (1 + (n₀ - 1)/N)``.

Articles in press ("Publication Stage" = "Article in press") are left out
of every growth figure: Scopus dates them to the next year.
``in_press=True`` counts them.

The CAGR ends on the last complete year: a last year holding less than a
quarter of the year before (`PARTIAL_SHARE`) is taken as unfinished. The
rule reads the file, never the calendar.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def is_in_press(documents: pd.DataFrame) -> pd.Series:
    """True for an article in press ("Publication Stage"), False otherwise,
    and everywhere when the file does not say it."""
    stage = documents.get("stage")
    if stage is None:
        return pd.Series(False, index=documents.index)
    return stage.fillna("").map(str).str.lower().str.contains("press")


def in_press_count(corpus) -> int:
    """How many articles in press the corpus holds."""
    return int(is_in_press(corpus.documents).sum())


def _docs_per_year(corpus, include_in_press: bool = False) -> pd.Series:
    """Documents per year, with no gap in the series; the articles in press
    are left out unless ``include_in_press``."""
    docs = corpus.documents
    if not include_in_press:
        docs = docs[~is_in_press(docs)]
    years = pd.to_numeric(docs["year"], errors="coerce").dropna()
    if years.empty:
        return pd.Series(dtype=int)
    counts = years.astype(int).value_counts().sort_index()
    full = range(int(counts.index.min()), int(counts.index.max()) + 1)
    return counts.reindex(full, fill_value=0)


#: A last year holding less than this share of the year before is taken as
#: unfinished.
PARTIAL_SHARE = 0.25


def partial_years(per_year: pd.Series, last_year: Optional[int] = None) -> list:
    """The unfinished last years: from the end, each year holding less than
    `PARTIAL_SHARE` of the year before (7 documents after 120).

    ``last_year``: the last complete year, chosen by the user; the years after
    it are left out and the rule is not applied."""
    if last_year is not None:
        return [int(y) for y in per_year.index if int(y) > int(last_year)]
    out = []
    counts = per_year.copy()
    while len(counts) >= 3 and counts.iloc[-1] < PARTIAL_SHARE * counts.iloc[-2]:
        out.insert(0, int(counts.index[-1]))
        counts = counts.iloc[:-1]
    return out


def complete_years(corpus, in_press: bool = False,
                   last_year: Optional[int] = None) -> pd.Series:
    """Documents per year up to the last complete year (`partial_years` left
    out), articles in press left out unless ``in_press``."""
    per_year = _docs_per_year(corpus, in_press)
    cut = partial_years(per_year, last_year)
    return per_year.drop(cut) if cut else per_year


def cagr(corpus, in_press: bool = False, last_year: Optional[int] = None) -> Optional[float]:
    """Compound annual growth, as a percentage, from the first year to the
    last complete one (`partial_years`, or ``last_year``), articles in press
    left out. ``None`` when the corpus covers less than two years or its first
    year is empty.
    """
    per_year = complete_years(corpus, in_press, last_year)
    if len(per_year) < 2:
        return None
    first, last = int(per_year.iloc[0]), int(per_year.iloc[-1])
    n = len(per_year) - 1
    if first <= 0 or n <= 0:
        return None
    return round(((last / first) ** (1 / n) - 1) * 100, 2)


def agr(corpus, in_press: bool = False) -> pd.DataFrame:
    """Annual growth, year by year. The first year, and a year after an empty
    one, have no rate.
    """
    per_year = _docs_per_year(corpus, in_press)
    empty = pd.DataFrame(columns=["year", "documents", "agr", "cumulative"])
    if per_year.empty:
        return empty

    df = pd.DataFrame({"year": per_year.index.astype(int),
                       "documents": per_year.to_numpy(dtype=int)})
    prev = df["documents"].shift(1)
    df["agr"] = np.where(prev > 0,
                         ((df["documents"] - prev) / prev * 100).round(2),
                         np.nan)
    df["cumulative"] = df["documents"].cumsum()
    return df


def rgr_doubling_time(corpus, in_press: bool = False) -> pd.DataFrame:
    """RGR and doubling time, year by year, from the cumulative counts of the
    previous and current years (the first year has none).

    Columns: ``year``, ``documents``, ``cumulative``, ``ln_cumulative``,
    ``rgr``, ``doubling_time``.
    """
    per_year = _docs_per_year(corpus, in_press)
    empty = pd.DataFrame(columns=["year", "documents", "cumulative",
                                  "ln_cumulative", "rgr", "doubling_time"])
    if per_year.empty:
        return empty

    df = pd.DataFrame({"year": per_year.index.astype(int),
                       "documents": per_year.to_numpy(dtype=int)})
    df["cumulative"] = df["documents"].cumsum()
    # ln(0) does not exist: an empty first year stays without a value.
    df["ln_cumulative"] = np.where(df["cumulative"] > 0,
                                   np.log(df["cumulative"].replace(0, np.nan)),
                                   np.nan)
    prev_ln = df["ln_cumulative"].shift(1)
    # Doubling time from the exact RGR, not the rounded one.
    rgr = df["ln_cumulative"] - prev_ln
    df["rgr"] = rgr
    df["doubling_time"] = np.where(rgr > 0, math.log(2) / rgr, np.nan)
    df["ln_cumulative"] = df["ln_cumulative"].round(4)
    df["rgr"] = df["rgr"].round(4)
    df["doubling_time"] = df["doubling_time"].round(2)
    return df


def cochran_sample_size(corpus, confidence: float = 0.95,
                        margin: float = 0.05,
                        proportion: float = 0.5) -> Dict[str, Any]:
    """Representative sample size of the corpus (Cochran, 1977): how many
    documents to read for conclusions that hold for the whole corpus.
    ``proportion = 0.5`` maximises the variance, the cautious choice. Unusual
    confidence levels use an approximation of the normal quantile.
    """
    n_pop = int(len(corpus.documents))
    z = _z_score(confidence)
    p = float(proportion)
    q = 1.0 - p

    n0 = (z ** 2) * p * q / (margin ** 2)
    # Finite population correction: the size never exceeds the corpus.
    n = n0 / (1 + (n0 - 1) / n_pop) if n_pop > 0 else n0

    required = int(math.ceil(min(n, n_pop))) if n_pop else 0
    return {
        "population": n_pop,
        "confidence": confidence,
        "margin_of_error": margin,
        "proportion": p,
        "z_score": round(z, 4),
        "sample_size_infinite": int(math.ceil(n0)),
        "sample_size": required,
        "sampling_fraction": round(100 * required / n_pop, 1) if n_pop else 0.0,
    }


#: Usual quantiles of the standard normal distribution (two-sided).
_Z = {0.80: 1.2816, 0.85: 1.4395, 0.90: 1.6449, 0.95: 1.9600,
      0.98: 2.3263, 0.99: 2.5758}


def _z_score(confidence: float) -> float:
    confidence = float(confidence)
    # The table only for an exact match: 0.975 must not round to 0.97.
    for key, z in _Z.items():
        if abs(confidence - key) < 1e-9:
            return z
    # Rational approximation, Abramowitz & Stegun (26.2.23), error < 4.5·10⁻⁴.
    p = 1 - (1 - confidence) / 2
    t = math.sqrt(-2.0 * math.log(1 - p)) if p > 0.5 else math.sqrt(-2.0 * math.log(p))
    num = 2.515517 + 0.802853 * t + 0.010328 * t * t
    den = 1 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t ** 3
    z = t - num / den
    return abs(z)


def trend_forecast(corpus, horizon: int = 5,
                   model: str = "linear", in_press: bool = False,
                   last_year: Optional[int] = None) -> Dict[str, Any]:
    """Least-squares trend, and projection.

    - linear: ``N = a + b·t``; ``b`` is "additional publications per year".
    - exponential: ``ln N = a + b·t``, fitted on the logarithms, empty years
      excluded.

    R² is computed on the counts in both cases, so the two models compare.
    `last_year_partial` flags a last year with articles in press dated that
    year or later (still being indexed); it is not removed. ``last_year``: the
    last complete year, chosen by the user, where the fit stops.

    Returns ``{"table": DataFrame, "fit": {...}}``, the table holding the
    observed and projected years (``kind``: "observed" or "forecast").
    """
    per_year = _docs_per_year(corpus, in_press)
    if last_year is not None:
        per_year = per_year[per_year.index <= int(last_year)]
    empty = pd.DataFrame(columns=["year", "documents", "fitted", "kind"])
    if len(per_year) < 3:
        # A trend needs three observations: two points always give R² = 1.
        return {"table": empty, "fit": None,
                "message": "At least three years are needed."}

    years = per_year.index.to_numpy(dtype=float)
    counts = per_year.to_numpy(dtype=float)
    t = years - years[0]

    if model == "exponential":
        mask = counts > 0
        if mask.sum() < 3:
            return {"table": empty, "fit": None,
                    "message": "Too many empty years for an exponential fit."}
        b, a = np.polyfit(t[mask], np.log(counts[mask]), 1)
        predict = lambda x: np.exp(a) * np.exp(b * x)  # noqa: E731
        slope_label = "annual growth factor"
        slope_value = round(float(np.exp(b)), 4)
    else:
        b, a = np.polyfit(t, counts, 1)
        predict = lambda x: a + b * x                   # noqa: E731
        slope_label = "additional documents per year"
        slope_value = round(float(b), 3)

    fitted = predict(t)
    ss_res = float(np.sum((counts - fitted) ** 2))
    ss_tot = float(np.sum((counts - counts.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    # Standard error of the estimate: 2 parameters consumed (slope, intercept).
    dof = max(len(counts) - 2, 1)
    rmse = float(np.sqrt(ss_res / dof))

    rows = [{"year": int(y), "documents": int(n), "fitted": round(float(f), 2),
             "kind": "observed"}
            for y, n, f in zip(years, counts, fitted)]

    last = int(years[-1])
    pressed = corpus.documents[is_in_press(corpus.documents)]
    pressed_years = pd.to_numeric(pressed["year"], errors="coerce").dropna()
    for k in range(1, horizon + 1):
        x = float(last + k - years[0])
        # A predicted count is floored at zero.
        rows.append({"year": last + k, "documents": None,
                     "fitted": round(max(float(predict(x)), 0.0), 2),
                     "kind": "forecast"})

    return {
        "table": pd.DataFrame(rows),
        "fit": {
            "model": model,
            "slope": slope_value,
            "slope_label": slope_label,
            "intercept": round(float(a), 3),
            "r2": round(float(r2), 4),
            "rmse": round(rmse, 2),
            "years_used": int(len(counts)),
            "last_year": last,
            "last_year_partial": bool((pressed_years >= last).any()
                                      or last in partial_years(per_year)),
            "in_press_documents": int(len(pressed_years)),
        },
    }


def growth_summary(corpus, in_press: bool = False,
                   last_year: Optional[int] = None) -> Dict[str, Any]:
    """Summary of the growth indicators, for the interface tiles.

    ``agr_median``: the median yearly rate; the mean (``agr_mean``) is pulled up
    by the small early years (1 to 6 documents is +500 %).
    ``in_press_excluded``: the articles in press left out. ``partial_years``:
    the unfinished last years left out; ``partial_rule``: "detected" (by
    `PARTIAL_SHARE`) or "chosen" (``last_year``); ``partial_years_documents``:
    their documents; ``year_before``: the documents of the year before them."""
    a = agr(corpus, in_press)
    r = rgr_doubling_time(corpus, in_press)
    # Means over the complete years only, as the CAGR.
    per_year = _docs_per_year(corpus, in_press)
    left_out = partial_years(per_year, last_year)
    if left_out:
        a = a[~a["year"].isin(left_out)]
        r = r[~r["year"].isin(left_out)]
    rates = a["agr"].dropna() if not a.empty else pd.Series(dtype=float)
    mean_agr = float(rates.mean()) if not rates.empty else float("nan")
    median_agr = float(rates.median()) if not rates.empty else float("nan")
    mean_rgr = float(r["rgr"].dropna().mean()) if not r.empty else float("nan")
    mean_dt = float(r["doubling_time"].dropna().mean()) if not r.empty else float("nan")
    return {
        "cagr": cagr(corpus, in_press, last_year),
        "agr_median": round(median_agr, 2) if not math.isnan(median_agr) else None,
        "agr_mean": round(mean_agr, 2) if not math.isnan(mean_agr) else None,
        "in_press_excluded": 0 if in_press else int(in_press_count(corpus)),
        # The unfinished last years, left out of every figure above.
        "partial_years": left_out,
        "partial_rule": ("chosen" if last_year is not None else "detected") if left_out else None,
        "partial_years_documents": {str(y): int(per_year.get(y, 0)) for y in left_out},
        "year_before": (int(per_year.get(left_out[0] - 1, 0)) if left_out else None),
        "partial_share": PARTIAL_SHARE,
        "last_complete_year": (int(a["year"].max()) if not a.empty else None),
        "rgr_mean": round(mean_rgr, 4) if not math.isnan(mean_rgr) else None,
        "doubling_time_mean": round(mean_dt, 2) if not math.isnan(mean_dt) else None,
    }
