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

Every growth figure runs over the same years (`growth_years`): from the
first year of continuous production to the last complete one. A last year
holding less than a quarter of the year before (`PARTIAL_SHARE`) is taken as
unfinished; leading years cut from the rest by two empty years or more and
holding less than 5 % of the documents (`ISOLATED_GAP`, `ISOLATED_SHARE`)
are taken as isolated (one document of 2016, then nothing until 2021). The
rules read the file, never the calendar.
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


#: Leading years are isolated when this many empty years or more follow them...
ISOLATED_GAP = 2
#: ... and they hold less than this share of the documents.
ISOLATED_SHARE = 0.05


def isolated_years(per_year: pd.Series) -> list:
    """The isolated first years: from the start, the years before a run of
    `ISOLATED_GAP` empty years or more, when they hold less than
    `ISOLATED_SHARE` of the documents, and that run itself."""
    counts = [int(v) for v in per_year.to_numpy()]
    years = [int(y) for y in per_year.index]
    total = sum(counts)
    start, i, out = 0, 0, []
    while i < len(counts):
        if counts[i] == 0:
            j = i
            while j < len(counts) and counts[j] == 0:
                j += 1
            if j < len(counts) and j - i >= ISOLATED_GAP:
                if sum(counts[start:i]) < ISOLATED_SHARE * total:
                    out.extend(years[start:j])
                    start = j
                else:
                    break
            i = j
        else:
            i += 1
    return out


def growth_years(per_year: pd.Series, last_year: Optional[int] = None) -> list:
    """The years every growth figure leaves out: the isolated first years
    (`isolated_years`) and the unfinished last ones (`partial_years`)."""
    return isolated_years(per_year) + partial_years(per_year, last_year)


def complete_years(corpus, in_press: bool = False,
                   last_year: Optional[int] = None) -> pd.Series:
    """Documents per year from the first year of continuous production to the
    last complete year (`growth_years` left out), articles in press left out
    unless ``in_press``."""
    per_year = _docs_per_year(corpus, in_press)
    cut = growth_years(per_year, last_year)
    return per_year.drop(cut) if cut else per_year


def left_out_message(corpus, in_press: bool = False,
                     last_year: Optional[int] = None) -> Optional[str]:
    """What `complete_years` leaves out, in words: the articles in press, the
    documents of the isolated first years and of the partial last years. None
    when nothing is left out."""
    per_year = _docs_per_year(corpus, in_press)
    parts = []
    if not in_press:
        n_press = int(_docs_per_year(corpus, True).sum() - per_year.sum())
        if n_press:
            parts.append(f"{n_press} article(s) in press (in_press keeps them)")
    lone = isolated_years(per_year)
    n_lone = int(per_year.loc[lone].sum()) if lone else 0
    if n_lone:
        kept = [y for y in lone if per_year.loc[y] > 0]
        parts.append(f"{n_lone} document(s) of the isolated year(s) "
                     f"{', '.join(str(y) for y in kept)}, followed by "
                     f"{len(lone) - len(kept)} empty year(s)")
    cut = partial_years(per_year, last_year)
    n_cut = int(per_year.loc[cut].sum()) if cut else 0
    if n_cut:
        parts.append(f"{n_cut} document(s) of the partial year(s) "
                     f"{', '.join(str(y) for y in cut)} (last_year sets the last complete year)")
    return ("Left out: " + "; ".join(parts) + ".") if parts else None


def cagr(corpus, in_press: bool = False, last_year: Optional[int] = None) -> Optional[float]:
    """Compound annual growth, as a percentage, from the first year of
    continuous production to the last complete one (`growth_years`, or
    ``last_year``), articles in press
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


def agr(corpus, in_press: bool = False, last_year: Optional[int] = None) -> pd.DataFrame:
    """Annual growth, year by year. The first year, a year after an empty
    one, and the years left out of the growth figures (`growth_years`: the
    isolated first years, the unfinished last ones) have no rate.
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
    df.loc[df["year"].isin(growth_years(per_year, last_year)), "agr"] = np.nan
    df["cumulative"] = df["documents"].cumsum()
    return df


def rgr_doubling_time(corpus, in_press: bool = False,
                      last_year: Optional[int] = None) -> pd.DataFrame:
    """RGR and doubling time, year by year, from the cumulative counts of the
    previous and current years (the first year has none, nor have the years
    left out of the growth figures, `growth_years`).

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
    left_out = df["year"].isin(growth_years(per_year, last_year))
    df.loc[left_out, ["rgr", "doubling_time"]] = np.nan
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
    The fit runs over the years of the other growth figures (`complete_years`:
    isolated first years and unfinished last years left out; ``last_year``,
    chosen by the user, sets the last complete year). `last_year_partial`
    flags a last year with articles in press dated that year or later (still
    being indexed); it is not removed. A fitted or projected count is floored
    at zero.

    Returns ``{"table": DataFrame, "fit": {...}}``, the table holding the
    observed and projected years (``kind``: "observed" or "forecast").
    """
    per_year = complete_years(corpus, in_press, last_year)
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

    rows = [{"year": int(y), "documents": int(n), "fitted": round(max(float(f), 0.0), 2),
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
            "last_year_partial": bool((pressed_years >= last).any()),
            "in_press_documents": int(len(pressed_years)),
        },
        "message": left_out_message(corpus, in_press, last_year),
    }


def growth_summary(corpus, in_press: bool = False,
                   last_year: Optional[int] = None) -> Dict[str, Any]:
    """Summary of the growth indicators, for the interface tiles.

    ``agr_median``: the median yearly rate; the mean (``agr_mean``) is pulled up
    by the small early years (1 to 6 documents is +500 %).
    ``in_press_excluded``: the articles in press left out. ``partial_years``:
    the unfinished last years left out; ``isolated_years``: the isolated first
    years left out; ``partial_rule``: "detected" (by
    `PARTIAL_SHARE`) or "chosen" (``last_year``); ``partial_years_documents``:
    their documents; ``year_before``: the documents of the year before them."""
    a = agr(corpus, in_press, last_year)
    r = rgr_doubling_time(corpus, in_press, last_year)
    # Means over the years of the CAGR only.
    per_year = _docs_per_year(corpus, in_press)
    left_out = partial_years(per_year, last_year)
    lone = isolated_years(per_year)
    if left_out or lone:
        a = a[~a["year"].isin(left_out + lone)]
        r = r[~r["year"].isin(left_out + lone)]
    rates = a["agr"].dropna() if not a.empty else pd.Series(dtype=float)
    mean_agr = float(rates.mean()) if not rates.empty else float("nan")
    median_agr = float(rates.median()) if not rates.empty else float("nan")
    mean_rgr = float(r["rgr"].dropna().mean()) if not r.empty else float("nan")
    # ln 2 over the mean RGR: a mean of the yearly doubling times would leave out
    # the years without growth, whose doubling time is undefined.
    mean_dt = math.log(2) / mean_rgr if mean_rgr > 0 else float("nan")
    return {
        "cagr": cagr(corpus, in_press, last_year),
        "agr_median": round(median_agr, 2) if not math.isnan(median_agr) else None,
        "agr_mean": round(mean_agr, 2) if not math.isnan(mean_agr) else None,
        "in_press_excluded": 0 if in_press else int(in_press_count(corpus)),
        # The unfinished last years, left out of every figure above.
        "partial_years": left_out,
        "isolated_years": lone,
        "partial_rule": ("chosen" if last_year is not None else "detected") if left_out else None,
        "partial_years_documents": {str(y): int(per_year.get(y, 0)) for y in left_out},
        "year_before": (int(per_year.get(left_out[0] - 1, 0)) if left_out else None),
        "partial_share": PARTIAL_SHARE,
        "last_complete_year": (int(a["year"].max()) if not a.empty else None),
        "rgr_mean": round(mean_rgr, 4) if not math.isnan(mean_rgr) else None,
        "doubling_time_mean": round(mean_dt, 2) if not math.isnan(mean_dt) else None,
    }


# Trend test

#: Significance level of the Mann-Kendall test.
TREND_ALPHA = 0.05


def trend_test(corpus, in_press: bool = False,
               last_year: Optional[int] = None) -> Dict[str, Any]:
    """Mann-Kendall test of a monotonic trend in the yearly production, and
    Sen's slope, over the complete years (`complete_years`).

    - ``S = Σ_{i<j} sign(N_j - N_i)``; its variance is corrected for ties;
      ``Z = (S - sign(S)) / √Var(S)``; two-sided p-value from the normal law.
    - ``tau``: Kendall's tau, ``S / (n(n-1)/2)``.
    - Sen's slope: the median of the slopes between every pair of years,
      in documents per year; it ignores outlying years, the least-squares
      slope does not. ``sen_intercept``: the median of ``N - slope·t``, t
      counted from the first year.

    The test assumes independent years; a yearly production is usually
    autocorrelated, which makes the p-value optimistic.
    Under five years the test can never reach 0.05: no result is given.
    """
    per_year = complete_years(corpus, in_press, last_year)
    n = len(per_year)
    if n < 5:
        return {"result": None, "message": "At least five complete years are needed."}
    x = per_year.to_numpy(dtype=float)
    t = per_year.index.to_numpy(dtype=float) - float(per_year.index[0])
    s = 0
    slopes = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            s += int(np.sign(x[j] - x[i]))
            slopes.append((x[j] - x[i]) / (t[j] - t[i]))
    ties = pd.Series(x).value_counts()
    ties = ties[ties > 1].to_numpy(dtype=float)
    var = (n * (n - 1) * (2 * n + 5) - float(np.sum(ties * (ties - 1) * (2 * ties + 5)))) / 18.0
    z = (s - np.sign(s)) / math.sqrt(var) if var > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2.0))
    slope = float(np.median(slopes))
    intercept = float(np.median(x - slope * t))
    trend = "no trend"
    if p < TREND_ALPHA:
        trend = "increasing" if s > 0 else "decreasing"
    return {"result": {
        "first_year": int(per_year.index[0]),
        "last_year": int(per_year.index[-1]),
        "years": int(n),
        "s": int(s),
        "variance": round(var, 4),
        "z": round(float(z), 4),
        "p_value": round(p, 6),
        "tau": round(s / (n * (n - 1) / 2.0), 4),
        "trend": trend,
        "alpha": TREND_ALPHA,
        "sen_slope": round(slope, 4),
        "sen_intercept": round(intercept, 4),
    }, "message": None}


# Growth models

def _logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def _gompertz(x):
    return np.exp(-np.exp(-x))


def _profile(t, c, g, r, t0):
    """Least-squares ceiling K of ``K·g(r(t - t0))`` for given r and t0, and
    the residual sum of squares."""
    with np.errstate(over="ignore", invalid="ignore"):
        v = g(r * (t - t0))
    den = float(np.sum(v * v))
    if not np.isfinite(den) or den <= 0:
        return math.inf, 0.0
    k = float(np.sum(v * c)) / den
    res = c - k * v
    sse = float(np.sum(res * res))
    return (sse if np.isfinite(sse) else math.inf), k


def _fit_curve(t, c, g, free_t0: bool = True):
    """Fits ``K·g(r(t - t0))`` by least squares: K in closed form, r and t0
    by a grid, then a pattern search that halves its steps. Deterministic, so
    the R package finds the same values."""
    span = float(t[-1]) if float(t[-1]) > 0 else 1.0
    log_rs = np.linspace(math.log(0.005), math.log(5.0), 41)
    t0s = np.linspace(-span, 3.0 * span, 41) if free_t0 else np.array([0.0])
    best = (math.inf, 0.0, 0.0)
    for lr in log_rs:
        for t0 in t0s:
            sse, _ = _profile(t, c, g, math.exp(lr), t0)
            if sse < best[0]:
                best = (sse, float(lr), float(t0))
    step_lr = float(log_rs[1] - log_rs[0])
    step_t0 = float(t0s[1] - t0s[0]) if free_t0 else 0.0
    shifts = (-2, -1, 0, 1, 2)
    for _ in range(400):
        moved = False
        current = best
        for i in shifts:
            for j in (shifts if free_t0 else (0,)):
                if i == 0 and j == 0:
                    continue
                lr = current[1] + i * step_lr
                t0 = current[2] + j * step_t0
                sse, _ = _profile(t, c, g, math.exp(lr), t0)
                if sse < best[0]:
                    best = (sse, lr, t0)
                    moved = True
        if not moved:
            step_lr /= 2.0
            step_t0 /= 2.0
            if step_lr < 1e-10 and step_t0 < 1e-8 * span:
                break
    sse, k = _profile(t, c, g, math.exp(best[1]), best[2])
    return {"k": k, "r": math.exp(best[1]), "t0": best[2], "sse": sse}


#: The models compared by `growth_models`, with their number of parameters.
GROWTH_MODELS = (("linear", 2), ("exponential", 2), ("logistic", 3), ("gompertz", 3))


def growth_models(corpus, in_press: bool = False,
                  last_year: Optional[int] = None) -> Dict[str, Any]:
    """Four laws of growth fitted to the cumulative number of documents, over
    the complete years, and compared.

    - linear: ``C = a + b·t``;
    - exponential: ``C = a·e^{rt}`` (Price);
    - logistic: ``C = K / (1 + e^{-r(t - t₀)})``, the field saturating;
    - Gompertz: ``C = K·exp(-e^{-r(t - t₀)})``, saturating with an earlier,
      slower tail.

    Each is fitted by least squares on the counts themselves. R² says how
    much of the variance is followed (always high on a cumulative series);
    AIC, ``n·ln(SSE/n) + 2k`` with k parameters, charges the two saturating
    laws their third parameter: the lowest AIC is the law to retain.

    ``models``: one row per law: ``r2``, ``aic``, ``delta_aic`` (to the best),
    ``rate`` (b for linear, documents per year; r otherwise), ``ceiling`` (K),
    ``inflection_year`` (t₀, the year of fastest growth), ``inflection_observed``
    (inside the years fitted: when it is not, the ceiling is an extrapolation),
    ``peak_rate`` (documents per year at the inflection: Kr/4, Kr/e).
    ``table``: per year, the documents, the cumulative count and each law's
    fitted value. ``message`` says which documents the fit leaves out (articles
    in press, partial years), None when none.
    """
    per_year = complete_years(corpus, in_press, last_year)
    cols = ["model", "parameters", "r2", "aic", "delta_aic", "rate", "ceiling",
            "inflection_year", "inflection_observed", "peak_rate", "best"]
    if len(per_year) < 5:
        return {"models": pd.DataFrame(columns=cols), "table": pd.DataFrame(),
                "best": None, "message": "At least five complete years are needed."}
    years = per_year.index.to_numpy(dtype=float)
    c = per_year.cumsum().to_numpy(dtype=float)
    t = years - years[0]
    n = len(c)
    span = float(t[-1])
    ss_tot = float(np.sum((c - c.mean()) ** 2))
    fitted = {}
    rows = []
    for name, k_params in GROWTH_MODELS:
        rate = ceiling = inflection = peak = None
        observed = None
        if name == "linear":
            b, a = np.polyfit(t, c, 1)
            f = a + b * t
            rate = float(b)
        elif name == "exponential":
            fit = _fit_curve(t, c, np.exp, free_t0=False)
            f = fit["k"] * np.exp(fit["r"] * t)
            rate = fit["r"]
        else:
            g = _logistic if name == "logistic" else _gompertz
            fit = _fit_curve(t, c, g)
            with np.errstate(over="ignore"):
                f = fit["k"] * g(fit["r"] * (t - fit["t0"]))
            rate, ceiling = fit["r"], fit["k"]
            inflection = float(years[0] + fit["t0"])
            observed = bool(0.0 <= fit["t0"] <= span)
            peak = fit["k"] * fit["r"] / (4.0 if name == "logistic" else math.e)
        sse = float(np.sum((c - f) ** 2))
        fitted[name] = f
        rows.append({
            "model": name, "parameters": k_params,
            "r2": round(1.0 - sse / ss_tot, 6) if ss_tot > 0 else None,
            "aic": n * math.log(max(sse, 1e-12) / n) + 2 * k_params,
            "rate": round(rate, 6),
            "ceiling": round(ceiling, 2) if ceiling is not None else None,
            "inflection_year": round(inflection, 2) if inflection is not None else None,
            "inflection_observed": observed,
            "peak_rate": round(peak, 2) if peak is not None else None,
        })
    best_aic = min(r["aic"] for r in rows)
    best = next(r["model"] for r in rows if r["aic"] == best_aic)
    for r in rows:
        r["delta_aic"] = round(r["aic"] - best_aic, 4)
        r["aic"] = round(r["aic"], 4)
        r["best"] = r["model"] == best
    table = pd.DataFrame({"year": years.astype(int),
                          "documents": per_year.to_numpy(dtype=int),
                          "cumulative": c.astype(int)})
    for name, _ in GROWTH_MODELS:
        table[name] = np.round(fitted[name], 2)
    return {"models": pd.DataFrame(rows, columns=cols), "table": table,
            "best": best, "message": left_out_message(corpus, in_press, last_year)}
