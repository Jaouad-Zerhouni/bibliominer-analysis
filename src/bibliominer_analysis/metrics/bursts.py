"""Bursts: the years when a keyword, a term or a cited reference is used far
more than its usual rate (Kleinberg, 2003, "Bursty and hierarchical
structure in streams", Data Mining and Knowledge Discovery 7, 373-397).

- year t has ``d_t`` documents, ``r_t`` of them use the term;
- two states: the usual rate ``p0 = R / D`` and a burst rate ``p1 = s · p0``;
- the cost of a state in a year is the binomial log-likelihood of ``r_t``
  under its rate; entering a burst costs ``γ · ln(n)`` (n years), leaving it
  costs nothing;
- the cheapest sequence of states (Viterbi) gives the burst years.

A burst's strength is the cost it saves over its years. ``s`` (2 by default)
and ``γ`` (1): raising either keeps only sharper bursts. The documents of a
year are those that can use the term (with author keywords, references, or
a title or abstract).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

#: What bursts can be detected in.
FIELDS = ("keywords", "references", "terms")

COLUMNS = ["term", "documents", "start", "end", "strength", "documents_in_burst"]


def burst_states(r: np.ndarray, d: np.ndarray, s: float = 2.0,
                 gamma: float = 1.0) -> Tuple[List[int], np.ndarray]:
    """Kleinberg's two-state automaton over yearly counts.

    ``r``: documents using the term each year; ``d``: documents each year.
    Returns the state of each year (0 usual, 1 burst) and the cost saved by
    the burst state each year (its weight).
    """
    r = np.asarray(r, dtype=float)
    d = np.asarray(d, dtype=float)
    n = len(r)
    total_r, total_d = float(r.sum()), float(d.sum())
    if n < 2 or total_d <= 0 or total_r <= 0 or total_r >= total_d:
        return [0] * n, np.zeros(n)
    p0 = total_r / total_d
    p1 = min(s * p0, 0.9999)
    if p1 <= p0:
        return [0] * n, np.zeros(n)

    def cost(p: float) -> np.ndarray:
        # The binomial coefficient is the same in both states: it cancels.
        return -(r * math.log(p) + (d - r) * math.log(1.0 - p))

    c0, c1 = cost(p0), cost(p1)
    up = gamma * math.log(n)
    best = [c0[0], c1[0] + up]                 # the stream starts in the usual state
    back: List[Tuple[int, int]] = []
    for t in range(1, n):
        to0 = (0, best[0]) if best[0] <= best[1] else (1, best[1])
        to1 = (0, best[0] + up) if best[0] + up < best[1] else (1, best[1])
        back.append((to0[0], to1[0]))
        best = [to0[1] + c0[t], to1[1] + c1[t]]
    state = 0 if best[0] <= best[1] else 1
    states = [state]
    for t in range(n - 1, 0, -1):
        state = back[t - 1][state]
        states.append(state)
    return states[::-1], c0 - c1


def _runs(states: List[int]) -> List[Tuple[int, int]]:
    """(first, last) index of every run of burst years."""
    runs, start = [], None
    for i, s in enumerate(states + [0]):
        if s == 1 and start is None:
            start = i
        elif s == 0 and start is not None:
            runs.append((start, i - 1))
            start = None
    return runs


def _years(corpus) -> pd.Series:
    return pd.to_numeric(corpus.documents.set_index("eid")["year"], errors="coerce")


def _keyword_items(corpus, exclude) -> Tuple[Dict[str, Set[str]], Dict[str, str]]:
    from ..io.language import keyword_table
    if exclude:
        corpus = corpus.without_keywords(exclude)
    k = keyword_table(corpus.keywords, "author")
    k = k[k["keyword"].notna()].copy()
    k["norm"] = k["keyword"].map(str).str.strip().str.lower()
    from ..io.reader import most_used_by
    labels = most_used_by(k["norm"], k["keyword"].map(str)).to_dict()
    per_doc = k.drop_duplicates(["eid", "norm"]).groupby("eid")["norm"].apply(set).to_dict()
    return per_doc, labels


def _reference_items(corpus) -> Tuple[Dict[str, Set[str]], Dict[str, str]]:
    from ..networks.build import ref_keys
    refs = corpus.references
    if refs.empty:
        return {}, {}
    r = refs.copy()
    r["key"] = ref_keys(r)
    r = r[r["key"].notna()].drop_duplicates(["eid", "key"])
    first = r["ref_authors"].fillna("").map(lambda a: str(a).split(",")[0].strip())
    year = pd.to_numeric(r["ref_year"], errors="coerce")
    title = r["ref_title"].fillna("").map(str)
    text = (first + " (" + year.map(lambda y: "%d" % y if pd.notna(y) else "?") + ") · "
            + title.map(lambda s: s if len(s) <= 90 else s[:89].rstrip() + "…"))
    from ..io.reader import most_used_by
    labels = most_used_by(r["key"], text).to_dict()
    per_doc = r.groupby("eid")["key"].apply(set).to_dict()
    return per_doc, labels


def _term_items(corpus, ngram: int) -> Tuple[Dict[str, Set[str]], Dict[str, str]]:
    from .text import _per_document
    per_doc = _per_document(corpus, "both", ngram)
    terms = {t for ts in per_doc.values() for t in ts}
    return per_doc, {t: t for t in terms}


def bursts(corpus, field: str = "keywords", n: Optional[int] = 25,
           min_documents: int = 3, s: float = 2.0, gamma: float = 1.0,
           exclude: Optional[Iterable[str]] = None, ngram: int = 2) -> pd.DataFrame:
    """The strongest bursts of the corpus.

    ``field``: "keywords" (author keywords), "references" (cited references:
    the years a work was suddenly cited), "terms" (n-grams of titles and
    abstracts, ``ngram`` words). A term used by fewer than ``min_documents``
    documents is not judged. ``exclude``: keywords left out (the query's).

    One row per burst, the strongest first: ``term``, ``documents`` (using
    it, in all), ``start``, ``end`` (the burst years, inclusive),
    ``strength``, ``documents_in_burst``. A term can burst twice.
    """
    if field not in FIELDS:
        raise ValueError(f"field must be one of {', '.join(FIELDS)}")
    if field == "keywords":
        per_doc, labels = _keyword_items(corpus, exclude)
    elif field == "references":
        per_doc, labels = _reference_items(corpus)
    else:
        per_doc, labels = _term_items(corpus, ngram)

    years = _years(corpus)
    docs = pd.DataFrame([(eid, item) for eid, items in per_doc.items() for item in items],
                        columns=["eid", "item"])
    docs["year"] = docs["eid"].map(years)
    docs = docs.dropna(subset=["year"])
    if docs.empty:
        return pd.DataFrame(columns=COLUMNS)
    docs["year"] = docs["year"].astype(int)

    # The documents of each year that can use an item of this field.
    able = pd.Series({eid: years.get(eid) for eid in per_doc}).dropna().astype(int)
    span = np.arange(int(able.min()), int(able.max()) + 1)
    d = able.value_counts().reindex(span, fill_value=0).to_numpy(dtype=float)

    totals = docs.groupby("item")["eid"].nunique()
    judged = totals[totals >= min_documents].index
    counts = (docs[docs["item"].isin(judged)].groupby(["item", "year"])["eid"].nunique()
                .unstack(fill_value=0).reindex(columns=span, fill_value=0))

    rows = []
    for item, r in zip(counts.index, counts.to_numpy(dtype=float)):
        states, weight = burst_states(r, d, s, gamma)
        for a, b in _runs(states):
            rows.append({"term": labels.get(item, item), "documents": int(totals[item]),
                         "start": int(span[a]), "end": int(span[b]),
                         "strength": round(float(weight[a:b + 1].sum()), 2),
                         "documents_in_burst": int(r[a:b + 1].sum())})
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    out = (pd.DataFrame(rows, columns=COLUMNS)
             .sort_values(["strength", "start", "term"], ascending=[False, True, True],
                          kind="stable")
             .reset_index(drop=True))
    return out.head(n) if n else out
