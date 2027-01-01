"""Topics found in the text by non-negative matrix factorisation (NMF).

The documents x terms matrix (a term counts once per document, weighted by
log(N / documents with the term), each row scaled to length 1) is factorised
into documents x topics and topics x terms. A topic is read from its heaviest
terms; a document belongs to the topic that takes the largest part of it.

Everything is deterministic, with no random start: the first seed is the
document with the largest weight, each next one the document furthest from the
seeds already taken; then a fixed number of multiplicative updates (Lee and
Seung, 2001). The same corpus gives the same topics, in Python and in R.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .local import _doc_frame, _labels
from .text import FIELDS, _per_document

TOPIC_COLUMNS = ["topic", "label", "terms", "documents", "share", "weight", "mean_year"]
TERM_COLUMNS = ["topic", "term", "weight"]
DOCUMENT_COLUMNS = ["topic", "label", "title", "year", "share"]
YEAR_COLUMNS = ["topic", "year", "documents"]

#: Words of academic writing a topic should not be named by ("chapter",
#: "discuss", "often"): added to the text stop list for the topic model only.
#: ``extra_stopwords`` adds more.
TOPIC_STOPWORDS = frozenset("""
chapter chapters book books section sections volume edition review reviews
discuss discusses discussed discussing discussion discussions describe
describes described describing explore explores explored exploring examine
examines examined examining investigate investigates investigated
investigating address addresses addressed addressing highlight highlights
highlighted focus focuses focused focusing outline outlines outlined
intend intends intended intention aim aimed purpose purposes goal goals
often usually typically generally frequently increasingly widely commonly
particularly especially mainly mostly largely constantly continuously always
never still even rather quite really simply recently currently first second
third new novel recent current existing important key main major able
become becomes became make makes made making allow allows allowed allowing
enable enables enabled help helps helped including include includes included
need needs needed way ways part parts aspect aspects issue issues kind kinds
number numbers set sets type types like also yet thus however
""".split())

_EPS = 1e-10
_START = 0.01


def _r10(x: float) -> float:
    """Comparisons on 10 decimals: the last bits of a matrix product differ
    from one linear algebra library to another."""
    return round(float(x), 10)


def _argmax(values) -> int:
    best, at = None, 0
    for i, v in enumerate(values):
        r = _r10(v)
        if best is None or r > best:
            best, at = r, i
    return at


def _order(values) -> List[int]:
    """Indices by value, largest first, ties in index order."""
    return sorted(range(len(values)), key=lambda i: -_r10(values[i]))


def _empty(message: str) -> Dict[str, Any]:
    return {"topics": pd.DataFrame(columns=TOPIC_COLUMNS),
            "terms": pd.DataFrame(columns=TERM_COLUMNS),
            "documents": pd.DataFrame(columns=DOCUMENT_COLUMNS),
            "by_year": pd.DataFrame(columns=YEAR_COLUMNS),
            "n_documents": 0, "n_terms": 0, "message": message}


def topic_model(corpus, k: int = 6, field: str = "both", n_terms: int = 10,
                min_documents: int = 3, max_share: float = 50.0,
                max_terms: int = 2000, iterations: int = 300,
                extra_stopwords: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Topics by NMF over titles and abstracts.

    ``k`` topics; a term is kept when at least ``min_documents`` documents and
    at most ``max_share`` % of them use it, the ``max_terms`` most used at most.
    Returns ``topics`` (label, heaviest terms, documents where it dominates,
    their share, its weight over the corpus, mean year), ``terms`` (the
    ``n_terms`` heaviest of each topic), ``documents`` (the five documents
    each topic takes the most of), ``by_year`` (documents per topic and year).
    The words of academic writing in ``TOPIC_STOPWORDS`` are left out, beside
    the text stop list; ``extra_stopwords`` adds others.
    """
    if field not in FIELDS:
        raise ValueError("unknown field %r: use %s" % (field, ", ".join(FIELDS)))
    k = int(k)
    if k < 2:
        raise ValueError("k must be at least 2")
    per_doc = _per_document(corpus, field, 1,
                            TOPIC_STOPWORDS | set(extra_stopwords or ()))
    eids = sorted(per_doc)
    df = Counter()
    for e in eids:
        df.update(per_doc[e])
    n_all = len(eids)
    kept = [t for t, c in df.items()
            if c >= min_documents and 100.0 * c / max(n_all, 1) <= max_share]
    kept.sort(key=lambda t: (-df[t], t))
    vocab = sorted(kept[:max_terms])
    col = {t: j for j, t in enumerate(vocab)}
    rows = [e for e in eids if any(t in col for t in per_doc[e])]
    n, m = len(rows), len(vocab)
    if n < k or m < k:
        return _empty("Too few documents or terms for %d topics." % k)

    X = np.zeros((n, m))
    for i, e in enumerate(rows):
        for t in per_doc[e]:
            j = col.get(t)
            if j is not None:
                X[i, j] = math.log(n / df[t])
    X = X / np.sqrt((X * X).sum(axis=1))[:, None]

    seeds = [_argmax(X.sum(axis=1))]
    while len(seeds) < k:
        near = (X @ X[seeds].T).max(axis=1)
        dist = [-1.0 if i in seeds else 1.0 - near[i] for i in range(n)]
        seeds.append(_argmax(dist))
    H = X[seeds] + _START
    W = X @ H.T
    # X @ H.T and W.T @ X, the costly products, two ways: dense (fast with an
    # optimised BLAS) or through the non-zero cells only (about 5 % of the table;
    # the same sums without one). The first iteration times both and the faster
    # one does the rest: minutes become seconds where numpy has a slow BLAS.
    r_idx, c_idx = np.nonzero(X)
    vals = X[r_idx, c_idx]

    def wt_x_sparse(W):
        g = W[r_idx] * vals[:, None]
        return np.vstack([np.bincount(c_idx, weights=g[:, t], minlength=m) for t in range(k)])

    def x_ht_sparse(H):
        g = H[:, c_idx].T * vals[:, None]
        return np.column_stack([np.bincount(r_idx, weights=g[:, t], minlength=n)
                                for t in range(k)])

    def wt_x_dense(W):
        return W.T @ X

    def x_ht_dense(H):
        return X @ H.T

    wt_x, x_ht = wt_x_dense, x_ht_dense
    for step in range(int(iterations)):
        if step == 0:
            t0 = time.perf_counter()
            num_h = wt_x_dense(W)
            t1 = time.perf_counter()
            wt_x_sparse(W)
            if time.perf_counter() - t1 < t1 - t0:
                wt_x, x_ht = wt_x_sparse, x_ht_sparse
        else:
            num_h = wt_x(W)
        H = H * num_h / (W.T @ W @ H + _EPS)
        W = W * x_ht(H) / (W @ (H @ H.T) + _EPS)
    scale = H.sum(axis=1)
    H = H / scale[:, None]
    W = W * scale[None, :]
    P = W / W.sum(axis=1)[:, None]

    weight = P.sum(axis=0) / n
    order = _order(list(weight))
    dominant = [order.index(_argmax(P[i])) for i in range(n)]

    docs = _doc_frame(corpus)
    docs["label"] = _labels(docs)
    docs = docs.set_index("eid", drop=False)
    years = [docs.at[e, "year"] if e in docs.index else None for e in rows]
    years = [None if y is None or pd.isna(y) else int(y) for y in years]

    topics, terms, top_docs, by_year = [], [], [], []
    known = [y for y in years if y is not None]
    span = range(min(known), max(known) + 1) if known else range(0)
    for rank, t in enumerate(order, start=1):
        heavy = _order(list(H[t]))[:n_terms]
        words = [vocab[j] for j in heavy]
        members = [i for i in range(n) if dominant[i] == rank - 1]
        member_years = [years[i] for i in members if years[i] is not None]
        topics.append({
            "topic": rank, "label": " / ".join(words[:3]), "terms": "; ".join(words),
            "documents": len(members), "share": round(100.0 * len(members) / n, 1),
            "weight": round(100.0 * float(weight[t]), 1),
            "mean_year": (round(sum(member_years) / len(member_years), 2)
                          if member_years else None),
        })
        for j in heavy:
            terms.append({"topic": rank, "term": vocab[j], "weight": round(float(H[t, j]), 4)})
        for i in _order(list(P[:, t]))[:5]:
            e = rows[i]
            top_docs.append({"topic": rank,
                             "label": docs.at[e, "label"] if e in docs.index else e,
                             "title": docs.at[e, "title"] if e in docs.index else None,
                             "year": years[i], "share": round(100.0 * float(P[i, t]), 1)})
        for y in span:
            by_year.append({"topic": rank, "year": y,
                            "documents": sum(1 for i in members if years[i] == y)})
    return {"topics": pd.DataFrame(topics, columns=TOPIC_COLUMNS),
            "terms": pd.DataFrame(terms, columns=TERM_COLUMNS),
            "documents": pd.DataFrame(top_docs, columns=DOCUMENT_COLUMNS),
            "by_year": pd.DataFrame(by_year, columns=YEAR_COLUMNS),
            "n_documents": n, "n_terms": m, "message": None}
