"""Concentration of production: Gini, Lorenz curve, ratios.

- Gini: 0 when every entity produces the same, 1 when one produces
  everything.
- Lorenz curve: where the inequality lies; the Gini summarises it.
- CR4 / CR10: share of the top 4 and top 10.
- HHI (Herfindahl-Hirschman): ``Σ sᵢ²``, sᵢ the share of entity i, from
  1/n (all equal) to 1 (a single entity); ``1/HHI`` is the number of
  equally productive entities that would give the same concentration.
- Pareto: the share of the most productive 20 %, and the share of entities
  needed to reach 80 % of the output (20 % under the "80/20 rule").

Lotka (`laws.py`) tests a power law; here the distribution is measured.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

#: Dimensions on which concentration makes sense.
UNITS = ("authors", "institutions", "countries", "sources", "cities")


def gini(values) -> Optional[float]:
    """Gini coefficient of a series of positive values, from the sorted series.
    Zero values count."""
    x = np.sort(np.asarray([v for v in values if v is not None and v >= 0],
                           dtype=float))
    n = x.size
    if n == 0:
        return None
    total = x.sum()
    if total <= 0:
        return 0.0
    index = np.arange(1, n + 1)
    return round(float((2.0 * (index * x).sum()) / (n * total) - (n + 1.0) / n), 4)


def lorenz(values, points: int = 40) -> pd.DataFrame:
    """Lorenz curve: cumulative share of the population against cumulative
    share of the total.

    Columns: ``population_share``, ``value_share``.
    """
    x = np.sort(np.asarray([v for v in values if v is not None and v >= 0],
                           dtype=float))
    if x.size == 0 or x.sum() <= 0:
        return pd.DataFrame({"population_share": [0.0, 100.0],
                             "value_share": [0.0, 100.0]})

    cum = np.concatenate([[0.0], np.cumsum(x) / x.sum()])
    pop = np.linspace(0.0, 1.0, x.size + 1)
    # A sampled curve: a few dozen points are enough.
    if pop.size > points:
        keep = np.unique(np.linspace(0, pop.size - 1, points).astype(int))
        pop, cum = pop[keep], cum[keep]
    return pd.DataFrame({
        "population_share": np.round(100.0 * pop, 2),
        "value_share": np.round(100.0 * cum, 2),
    })


def _pairs(corpus, unit: str) -> pd.DataFrame:
    """(entity, document) pairs, each once, for the requested unit."""
    empty = pd.DataFrame(columns=["key", "eid"])
    if unit == "authors":
        a = corpus.authors
        a = a[a["name"].notna() & (a["name"].map(str).str.strip() != "")]
        if a.empty:
            return empty
        key = a["scopus_id"].fillna("name:" + a["name"].map(str))
        return a.assign(key=key)[["key", "eid"]].drop_duplicates()

    frame, column = None, None
    if unit == "sources":
        frame, column = corpus.documents, "source"
    elif unit == "institutions":
        from .production import _org_frame
        frame, column = _org_frame(corpus, "parent"), "org"
    elif unit == "countries":
        frame, column = corpus.affiliations, "country"
    elif unit == "cities":
        frame, column = corpus.affiliations, "city"
    if frame is None or column not in getattr(frame, "columns", []):
        return empty

    f = frame[["eid", column]].dropna()
    f = f[f[column].map(str).str.strip() != ""]
    return f.rename(columns={column: "key"})[["key", "eid"]].drop_duplicates()


def _series(corpus, unit: str) -> pd.Series:
    """Documents per entity, for the requested unit."""
    pairs = _pairs(corpus, unit)
    if pairs.empty:
        return pd.Series(dtype=float)
    return pairs.groupby("key").size()


def concentration(corpus, unit: str = "authors") -> Dict[str, Any]:
    """Concentration measures for one dimension.

    Returns: ``unit``, ``entities``, ``documents`` (distinct documents),
    ``assignments`` (entity-document pairs, the total the shares divide),
    ``gini``, ``cr4``,
    ``cr10``, ``top_share_10pct`` (the share of the 10 % most active),
    ``top_share_20pct`` (of the 20 % most active), ``entities_for_80pct``
    (the % of entities producing 80 % of the output), ``hhi``,
    ``hhi_equivalent`` (1/HHI), ``lorenz`` (list of points).
    """
    pairs = _pairs(corpus, unit)
    s = pairs.groupby("key").size() if not pairs.empty else pd.Series(dtype=float)
    empty = {"unit": unit, "entities": 0, "documents": 0, "assignments": 0,
             "gini": None,
             "cr4": None, "cr10": None, "top_share_10pct": None,
             "top_share_20pct": None, "entities_for_80pct": None,
             "hhi": None, "hhi_equivalent": None,
             "lorenz": lorenz([]).to_dict("records")}
    if s.empty:
        return empty

    values = np.sort(s.to_numpy(dtype=float))[::-1]
    total = values.sum()
    if total <= 0:
        return empty

    n = values.size
    top10pct = max(1, int(round(0.1 * n)))
    top20pct = max(1, int(round(0.2 * n)))
    shares = values / total
    hhi = float(np.sum(shares * shares))
    reach = int(np.argmax(np.cumsum(values) >= 0.8 * total)) + 1
    return {
        "unit": unit,
        "entities": int(n),
        # Distinct documents; "assignments" counts each entity of a document
        # (an article with three authors is three).
        "documents": int(pairs["eid"].nunique()),
        "assignments": int(total),
        "gini": gini(values),
        "cr4": round(100.0 * values[:4].sum() / total, 1),
        "cr10": round(100.0 * values[:10].sum() / total, 1),
        "top_share_10pct": round(100.0 * values[:top10pct].sum() / total, 1),
        "top_share_20pct": round(100.0 * values[:top20pct].sum() / total, 1),
        "entities_for_80pct": round(100.0 * reach / n, 1),
        "hhi": round(hhi, 4),
        "hhi_equivalent": round(1.0 / hhi, 2),
        "lorenz": lorenz(values).to_dict("records"),
    }


def concentration_summary(corpus) -> pd.DataFrame:
    """The concentration measures, one row per dimension.

    Columns: ``unit``, ``entities``, ``documents``, ``assignments``, ``gini``, ``cr4``,
    ``cr10``, ``top_share_10pct``, ``top_share_20pct``,
    ``entities_for_80pct``, ``hhi``, ``hhi_equivalent``.
    """
    cols = ["unit", "entities", "documents", "assignments", "gini", "cr4", "cr10",
            "top_share_10pct", "top_share_20pct", "entities_for_80pct", "hhi",
            "hhi_equivalent"]
    rows = []
    for unit in UNITS:
        r = concentration(corpus, unit)
        rows.append({k: r[k] for k in cols})
    return pd.DataFrame(rows, columns=cols)
