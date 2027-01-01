"""Bibliometric laws: Lotka, Bradford, Zipf.

- Lotka (1926), author productivity: the number of authors with *x*
  articles decreases as 1/x^n.
- Bradford (1934), scattering of sources: journals ranked by productivity
  and cut into three zones of a third of the articles each; the number of
  journals grows geometrically from zone to zone. The first zone is the
  core of the field.
- Zipf (1949), word frequency: a term's frequency is inversely proportional
  to its rank raised to a power *s*.

Each function returns the observed data and the theoretical fit, to judge
whether the law holds.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from ..io.language import keyword_table


def _fit_power_law(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Fits y = C · x^(-b) by least squares on the logarithms: exponent,
    constant and R².
    """
    mask = (x > 0) & (y > 0)
    if mask.sum() < 2:
        return {"exponent": float("nan"), "constant": float("nan"), "r2": float("nan")}

    lx, ly = np.log10(x[mask]), np.log10(y[mask])
    slope, intercept = np.polyfit(lx, ly, 1)

    predicted = slope * lx + intercept
    ss_res = float(np.sum((ly - predicted) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {"exponent": float(-slope), "constant": float(10 ** intercept),
            "r2": float(r2)}


def fit_zipf(frequencies: np.ndarray) -> Dict[str, float]:
    """Zipf's exponent by maximum likelihood (Clauset, Shalizi & Newman, 2009).

    The ``F`` occurrences are draws from a finite Zipf distribution over the
    ranks 1..N: ``p(r) = r^(-s) / H(N, s)``, ``H`` the generalised harmonic
    number. The exponent maximises

        L(s) = -s · Σ f_r · ln r  -  F · ln H(N, s)

    (concave: found by bisection on L').

    Returns ``exponent``, ``constant`` (F / H, the predicted frequency of rank
    1), ``r2`` (of the fitted curve, on the logarithms), ``ks_statistic``
    (largest gap between the observed and fitted cumulative shares),
    ``log_likelihood`` and ``method``.
    """
    f = np.asarray(frequencies, dtype=float)
    f = f[f > 0]
    nan = {"exponent": float("nan"), "constant": float("nan"), "r2": float("nan"),
           "ks_statistic": float("nan"), "log_likelihood": float("nan"),
           "method": "maximum likelihood"}
    if len(f) < 2:
        return nan
    f = np.sort(f)[::-1]
    ranks = np.arange(1, len(f) + 1, dtype=float)
    logs = np.log(ranks)
    total = float(f.sum())
    weighted = float((f * logs).sum())

    def slope(e: float) -> float:
        w = ranks ** (-e)
        return -weighted + total * float((w * logs).sum() / w.sum())

    lo, hi = 1e-6, 10.0
    if slope(lo) <= 0:
        return nan
    for _ in range(200):
        mid = (lo + hi) / 2
        if slope(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10:
            break
    e = (lo + hi) / 2
    harmonic = float((ranks ** (-e)).sum())
    fitted = total * ranks ** (-e) / harmonic
    ly, lf = np.log10(f), np.log10(fitted)
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - float(np.sum((ly - lf) ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    ks = float(np.max(np.abs(np.cumsum(f) / total - np.cumsum(fitted) / total)))
    return {"exponent": float(e), "constant": float(total / harmonic), "r2": float(r2),
            "ks_statistic": round(ks, 4),
            "log_likelihood": float(-e * weighted - total * np.log(harmonic)),
            "method": "maximum likelihood"}


def _zeta(a: float, terms: int = 2000) -> float:
    """ζ(a) = Σ 1/n^a, the constant that makes C/n^a a distribution whose
    shares sum to 1. The sum is truncated, then completed by the Euler-Maclaurin
    term: near a = 1 the tail decreases slowly.
    """
    if not np.isfinite(a) or a <= 1.0:
        return float("nan")
    n = np.arange(1, terms + 1, dtype=float)
    head = float(np.sum(n ** (-a)))
    tail = terms ** (1.0 - a) / (a - 1.0) - 0.5 * terms ** (-a)
    return head + tail


#: Terms of the series for the likelihood equation: near a = 1 the tail of
#: Σ ln n · n^-a decreases slowly.
_MLE_TERMS = 200_000
_MLE_GRID = np.arange(1, _MLE_TERMS + 1, dtype=float)
_MLE_LOG_GRID = np.log(_MLE_GRID)


def _zeta_log_ratio(a: float) -> float:
    """Σ(ln n · n^-a) / ζ(a), the expectation of ln(x) under the power law,
    set equal to the observed mean of ln(x) in the likelihood equation.
    """
    weights = _MLE_GRID ** (-a)
    return float(np.sum(_MLE_LOG_GRID * weights) / np.sum(weights))


def _lotka_mle(values: np.ndarray, lo: float = 1.01, hi: float = 6.0,
               iterations: int = 60) -> float:
    """Lotka exponent by maximum likelihood (discrete zeta distribution).

    Least squares on log-log gives each productivity level the same weight, so
    the many one-author levels of the tail flatten the slope (Clauset, Shalizi &
    Newman, 2009). The likelihood weights by author: the equation E[ln x] =
    observed mean of ln x is solved by bisection (decreasing in `a`).
    """
    v = np.asarray([x for x in values if x is not None and x >= 1], dtype=float)
    if v.size == 0:
        return float("nan")
    target = float(np.mean(np.log(v)))
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if _zeta_log_ratio(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# Parametric bootstrap of the fitted law (Clauset, Shalizi & Newman, 2009)

#: Park-Miller "minimal standard" generator: the same draws in Python and R.
_LCG_A = 16807
_LCG_M = 2147483647
_LCG_BLOCK = 1024
#: Support of the simulated laws, and bisection steps of their exponent.
_BOOT_TERMS = 20_000
_BOOT_ITERATIONS = 40


def _uniforms(n: int, seed: int) -> np.ndarray:
    """``n`` draws in (0, 1): x_k = seed * A^k mod M, k = 1..n, by blocks."""
    powers = np.empty(_LCG_BLOCK, dtype=np.int64)
    p = 1
    for i in range(_LCG_BLOCK):
        p = p * _LCG_A % _LCG_M
        powers[i] = p
    x = int(seed) % _LCG_M or 1
    out = []
    for _ in range(-(-n // _LCG_BLOCK)):
        out.append(x * powers % _LCG_M)
        x = x * int(powers[-1]) % _LCG_M
    return np.concatenate(out)[:n] / _LCG_M


def _ks_gap(values: np.ndarray, exponent: float) -> float:
    """Largest gap between the cumulative shares of ``values`` (documents per
    author) and those of the law C/x^a, over the levels 1..max."""
    zeta_a = _zeta(exponent)
    if not np.isfinite(zeta_a) or zeta_a <= 0:
        return float("nan")
    top = int(values.max())
    observed = np.bincount(values.astype(np.int64), minlength=top + 1)[1:] / values.size
    grid = np.arange(1, top + 1, dtype=float)
    fitted = grid ** (-exponent) / zeta_a
    return float(np.max(np.abs(np.cumsum(observed) - np.cumsum(fitted))))


def _boot_mle(values: np.ndarray, grid: np.ndarray, log_grid: np.ndarray) -> float:
    """The exponent of a simulated sample, by bisection as `_lotka_mle` on the
    support of the simulated law."""
    target = float(np.mean(np.log(values)))
    lo, hi = 1.01, 6.0
    for _ in range(_BOOT_ITERATIONS):
        mid = 0.5 * (lo + hi)
        w = grid ** (-mid)
        if float(np.sum(log_grid * w) / np.sum(w)) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def lotka_bootstrap(per_author: np.ndarray, exponent: float, n_boot: int = 500,
                    seed: int = 1) -> Optional[float]:
    """p-value of the fitted law by parametric bootstrap: ``n_boot`` samples of
    the fitted law, each refitted, and the share whose Kolmogorov-Smirnov gap
    is at least the observed one. The plain Kolmogorov p-value is too lenient
    when the exponent comes from the same data. None without a law to test."""
    values = np.asarray(per_author, dtype=float)
    if n_boot <= 0 or values.size == 0 or not np.isfinite(exponent):
        return None
    d_obs = _ks_gap(values, exponent)
    if not np.isfinite(d_obs):
        return None
    # The support stops where the law's tail falls below 1e-9 (sum of x^-a beyond
    # k ~ k^(1-a)/(a-1)): a steep law needs a few thousand levels, not 20,000.
    terms = _BOOT_TERMS
    if exponent > 1.0:
        tail = (1e-9 * (exponent - 1.0)) ** (1.0 / (1.0 - exponent))
        terms = int(min(_BOOT_TERMS, max(1000.0, np.ceil(tail))))
    grid = np.arange(1, terms + 1, dtype=float)
    log_grid = np.log(grid)
    w = grid ** (-exponent)
    cdf = np.cumsum(w / np.sum(w))
    n = values.size
    u = _uniforms(n * int(n_boot), seed)
    hits = 0
    for b in range(int(n_boot)):
        draws = np.searchsorted(cdf, u[b * n:(b + 1) * n], side="right") + 1
        sample = np.minimum(draws, terms).astype(float)
        d_b = _ks_gap(sample, _boot_mle(sample, grid, log_grid))
        hits += bool(d_b >= d_obs)
    return hits / int(n_boot)


# Lotka, author productivity

def lotka(corpus, n_boot: int = 500, seed: int = 1) -> Dict[str, object]:
    """Number of authors by number of publications.

    Returns ``{"table": DataFrame, "fit": {...}}``. A row reads "``n_authors``
    authors published ``documents_written`` documents each". For each number
    of documents *x*:

    - ``share_observed``: the real share of authors;
    - ``share_fitted``: the fitted law ``y = C/x^a``, exponent by maximum
      likelihood, ``C = 1/ζ(a)``;
    - ``share_lotka``: strict Lotka, exponent 2, ``(1/x²)/ζ(2)``.

    The fitted law asks whether production follows a power law; strict Lotka,
    whether it follows Lotka's. The test of the fitted law adds
    ``p_value_bootstrap`` (`lotka_bootstrap`, ``n_boot`` samples drawn from
    ``seed``) and its ``follows_lotka`` reads it (p >= 0.05); ``n_boot=0`` keeps
    the critical value alone.
    """
    a = corpus.authors
    a = a[a["name"].notna() & (a["name"].map(str).str.strip() != "")]
    empty = pd.DataFrame(columns=["documents_written", "n_authors",
                                  "share_observed", "share_lotka"])
    if a.empty:
        return {"table": empty, "fit": _fit_power_law(np.array([]), np.array([]))}

    key = a["scopus_id"].fillna("name:" + a["name"].map(str))
    per_author = a.assign(key=key).drop_duplicates(
        subset=["key", "eid"]).groupby("key").size()

    dist = per_author.value_counts().sort_index()
    total_authors = int(dist.sum())

    x = dist.index.to_numpy(dtype=float)
    y = dist.to_numpy(dtype=float)

    observed = y / total_authors

    # Strict Lotka: the exponent is 2 by hypothesis.
    zeta2 = np.pi ** 2 / 6.0
    share_lotka = (1.0 / x ** 2) / zeta2

    # Generalised Lotka, y_n = C / n^a, a estimated and C = 1/ζ(a).
    ols = _fit_power_law(x, y)
    exponent = _lotka_mle(per_author.to_numpy(dtype=float))
    zeta_a = _zeta(exponent)
    if np.isfinite(zeta_a) and zeta_a > 0:
        constant = 1.0 / zeta_a
        share_fitted = constant * x ** (-exponent)
    else:
        # An exponent ≤ 1 makes the series diverge: no constant normalises the law.
        constant = float("nan")
        share_fitted = np.full_like(x, np.nan, dtype=float)

    table = pd.DataFrame({
        "documents_written": dist.index.astype(int),
        "n_authors": dist.to_numpy(dtype=int),
        "share_observed": observed.round(4),
        "share_fitted": np.round(share_fitted, 4),
        "share_lotka": share_lotka.round(4),
    }).reset_index(drop=True)

    fit = {
        "exponent": float(exponent),
        "constant": float(constant),
        # R² of the log-log regression, with its least-squares exponent, to compare methods.
        "r2": float(ols["r2"]),
        "exponent_ols": float(ols["exponent"]),
    }

    # Every level 1..x_max is tested: a level without authors still has a theoretical
    # share.
    grid = np.arange(1, int(x.max()) + 1, dtype=float)
    observed_grid = pd.Series(observed, index=x).reindex(grid, fill_value=0.0).to_numpy()
    fitted_grid = (constant * grid ** (-exponent)) if np.isfinite(constant) \
        else np.full_like(grid, np.nan)
    lotka_grid = (1.0 / grid ** 2) / zeta2

    ks = kolmogorov_smirnov(observed_grid, fitted_grid, sample_size=total_authors)
    p_boot = lotka_bootstrap(per_author.to_numpy(dtype=float), exponent, n_boot, seed)
    ks["p_value_bootstrap"] = None if p_boot is None else round(p_boot, 4)
    ks["n_boot"] = int(n_boot) if p_boot is not None else 0
    if p_boot is not None:
        ks["follows_lotka"] = bool(p_boot >= 0.05)
    return {"table": table, "fit": fit,
            "total_authors": total_authors,
            # Two tests: the fitted law, and strict Lotka.
            "ks_test": ks,
            "ks_test_strict": kolmogorov_smirnov(observed_grid, lotka_grid,
                                                 sample_size=total_authors)}


def kolmogorov_smirnov(observed: np.ndarray, theoretical: np.ndarray,
                       sample_size: Optional[int] = None) -> Dict[str, object]:
    """Kolmogorov-Smirnov test between the observed distribution and Lotka.

    ``D`` is the largest gap between the cumulative distributions; the critical
    value at 5 % is ``1.36/√N`` (Pao, 1985), N the number of authors, not of
    productivity levels. `observed` and `theoretical` are shares per level;
    `sample_size` gives N (otherwise the number of values passed).

    With the exponent estimated on the same data the test is conservative; the
    strict version (exponent 2) is not. The p-value comes from the Kolmogorov
    series.
    """
    obs = np.asarray(observed, dtype=float)
    theo = np.asarray(theoretical, dtype=float)
    if obs.size == 0 or not np.isfinite(theo).all():
        return {"d": None, "p_value": None, "critical_5pct": None, "follows_lotka": None}
    n = int(sample_size) if sample_size else obs.size

    cdf_obs = np.cumsum(obs)
    cdf_theo = np.cumsum(theo)
    d = float(np.max(np.abs(cdf_obs - cdf_theo)))
    critical = 1.36 / np.sqrt(n)

    # Kolmogorov series: Q(t) = 2 Σ (-1)^{k-1} exp(-2k²t²).
    t = np.sqrt(n) * d
    if t <= 0:
        p = 1.0
    else:
        terms = [((-1) ** (k - 1)) * np.exp(-2.0 * (k ** 2) * (t ** 2))
                 for k in range(1, 101)]
        p = float(min(1.0, max(0.0, 2.0 * sum(terms))))

    return {
        "d": round(d, 4),
        "p_value": round(p, 4),
        "critical_5pct": round(float(critical), 4),
        # "Follows Lotka": the gap is not significant, which is not a proof.
        "follows_lotka": bool(d <= critical),
    }


# Bradford, scattering of sources

def bradford(corpus, zones: int = 3) -> Dict[str, object]:
    """Sources ranked by productivity, split into Bradford zones.

    Returns ``{"table": DataFrame, "zones": DataFrame, "multiplier": float}``.
    Each zone holds about the same number of articles; ``multiplier`` is the
    mean ratio between the sources of successive zones, constant if the law
    holds.
    """
    d = corpus.documents
    d = d[d["source"].notna() & (d["source"].map(str).str.strip() != "")]
    empty = pd.DataFrame(columns=["rank", "source", "documents",
                                  "cumulative", "zone"])
    if d.empty:
        return {"table": empty,
                "zones": pd.DataFrame(columns=["zone", "sources", "documents"]),
                "multiplier": float("nan")}

    counts = (d.groupby("source")["eid"].nunique()
                .sort_values(ascending=False, kind="stable").reset_index(name="documents"))
    counts["rank"] = np.arange(1, len(counts) + 1)
    counts["cumulative"] = counts["documents"].cumsum()

    total = int(counts["documents"].sum())

    # A source belongs to the zone it is filling, not the one it overflows into: a
    # journal exceeding the first third alone stays in the core.
    target = total / zones
    zone, acc, assigned = 1, 0, []
    for docs in counts["documents"].tolist():
        assigned.append(zone)
        acc += docs
        # `while`: a journal can fill two zones at once.
        while zone < zones and acc >= target * zone:
            zone += 1
    counts["zone"] = assigned

    summary = (counts.groupby("zone")
                     .agg(sources=("source", "count"),
                          documents=("documents", "sum"))
                     .reindex(range(1, zones + 1), fill_value=0)
                     .rename_axis("zone")
                     .reset_index())
    # A zone filled by the journal before it is listed with no source, not left out.

    # Multiplier: mean ratio of the number of sources between successive zones.
    ratios = []
    s = summary["sources"].tolist()
    for i in range(1, len(s)):
        if s[i - 1] > 0 and s[i] > 0:
            ratios.append(s[i] / s[i - 1])
    multiplier = float(np.mean(ratios)) if ratios else float("nan")

    table = counts[["rank", "source", "documents", "cumulative", "zone"]]
    return {"table": table, "zones": summary, "multiplier": round(multiplier, 2),
            "total_documents": total, "total_sources": int(len(counts))}


# Zipf, word frequency

def zipf(corpus, n: Optional[int] = 100, kind: str = "author") -> Dict[str, object]:
    """Frequency of keywords by rank.

    Returns ``{"table": DataFrame, "fit": {...}}``: rank, term, observed
    frequency and the frequency predicted by the maximum-likelihood fit
    (`fit_zipf`).
    """
    k = keyword_table(corpus.keywords, kind)
    k = k[k["keyword"].notna()]
    empty = pd.DataFrame(columns=["rank", "keyword", "frequency", "predicted"])
    if k.empty:
        return {"table": empty, "fit": fit_zipf(np.array([]))}

    k = k.copy()
    k["norm"] = k["keyword"].map(str).str.strip().str.lower()
    counts = (k.groupby("norm")
                .agg(keyword=("keyword", lambda s: s.mode().iat[0]),
                     frequency=("eid", "nunique"))
                .reset_index(drop=True)
                .sort_values("frequency", ascending=False, kind="stable")
                .reset_index(drop=True))
    counts["rank"] = np.arange(1, len(counts) + 1)

    # The fit covers the whole distribution; `n` only cuts the table.
    fit = fit_zipf(counts["frequency"].to_numpy(dtype=float))

    out = counts.head(n) if n else counts
    out = out.copy()
    if not np.isnan(fit["exponent"]):
        out["predicted"] = (fit["constant"]
                            * out["rank"] ** (-fit["exponent"])).round(2)
    else:
        out["predicted"] = np.nan

    return {"table": out[["rank", "keyword", "frequency", "predicted"]],
            "fit": fit, "total_keywords": int(len(counts))}
