"""Who works on what: the themes and the keywords of each source, author,
institution or country.

The themes are those of the thematic map (`thematic_map`): the clusters of the
co-word network, each named after its most frequent keyword. A document belongs
to the themes its author keywords belong to. It counts once in all: when its
keywords fall in several themes, it is divided between them in proportion to
its keywords in each. A document without any keyword of the map counts under
"no theme", so that the shares of a source, an author... always add up to 100.

    share(e, t) = 100 / D_e × Σ_{d of e} k_{d,t} / k_d

D_e: documents of e; k_{d,t}: keywords of d in theme t; k_d: keywords of d in a
theme (a document with k_d = 0 counts entirely under "no theme").
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Set

import pandas as pd

from .._stable import top_by_count
from ..io.language import keyword_table
from .flows import _values_by_doc

#: Units a profile describes, and the column that names them.
UNITS = {"sources": "source", "authors": "author", "institutions": "institution",
         "countries": "country"}


def _unit_column(unit: str) -> str:
    if unit not in UNITS:
        raise ValueError("unknown unit %r (expected: %s)" % (unit, ", ".join(UNITS)))
    return UNITS[unit]


def _keywords_by_doc(corpus, kind: str) -> pd.DataFrame:
    """(eid, norm, keyword): each author keyword of each document once, written as
    the co-word network writes it (``norm``, lower case) and as the document does."""
    k = keyword_table(corpus.keywords, kind)
    k = k[k["keyword"].notna()]
    if k.empty:
        return pd.DataFrame(columns=["eid", "norm", "keyword"])
    k = k[["eid", "keyword"]].copy()
    k["norm"] = k["keyword"].map(str).str.strip().str.lower()
    return k.drop_duplicates(subset=["eid", "norm"])[["eid", "norm", "keyword"]]


def document_themes(corpus, top_n: int = 100, min_weight: int = 2, kind: str = "author",
                    exclude: Optional[Iterable[str]] = None,
                    resolution: float = 1.0, algorithm: str = "louvain") -> pd.DataFrame:
    """Each document's themes: one row per document and theme of the thematic map
    (same options), with how many of its keywords are in the theme.

    Columns: ``eid``, ``cluster``, ``theme`` (the theme's name on the map),
    ``keywords``. A document without any keyword of the map has no row.
    """
    if exclude:
        corpus = corpus.without_keywords(exclude)
    return _document_themes(corpus, top_n, min_weight, kind, resolution, algorithm)[0]


def _document_themes(corpus, top_n: int, min_weight: int, kind: str,
                     resolution: float, algorithm: str = "louvain") -> tuple:
    """`document_themes`, and the clusters in the map's order (most occurrences first)."""
    from .themes import theme_clusters

    cols = ["eid", "cluster", "theme", "keywords"]
    result, membership = theme_clusters(corpus, top_n, min_weight, kind=kind,
                                        resolution=resolution, algorithm=algorithm)
    clusters = result["clusters"]
    order = [int(c) for c in clusters["cluster"]]
    if clusters.empty or not membership:
        return pd.DataFrame(columns=cols), order
    k = _keywords_by_doc(corpus, kind)
    k = k[k["norm"].isin(membership)]
    if k.empty:
        return pd.DataFrame(columns=cols), order
    k = k.assign(cluster=k["norm"].map(membership))
    out = k.groupby(["eid", "cluster"]).size().rename("keywords").reset_index()
    rank = {c: i for i, c in enumerate(order)}
    names = dict(zip(clusters["cluster"].map(int), clusters["label"]))
    out["cluster"] = out["cluster"].astype(int)
    out["theme"] = out["cluster"].map(names)
    out["_rank"] = out["cluster"].map(rank)
    out = out.sort_values(["eid", "_rank"], kind="stable").drop(columns="_rank")
    return out[cols].reset_index(drop=True), order


def _documents_by_unit(corpus, unit: str) -> Dict[str, Set[str]]:
    """{value of the unit -> its documents}."""
    out: Dict[str, Set[str]] = defaultdict(set)
    for eid, values in _values_by_doc(corpus, unit).items():
        for v in values:
            if v:
                out[v].add(eid)
    return out


def _theme_weights(themes: pd.DataFrame) -> Dict[str, Dict[int, float]]:
    """{eid -> {cluster -> part of the document}}, the parts of a document adding up to 1."""
    out: Dict[str, Dict[int, float]] = {}
    if themes.empty:
        return out
    totals = themes.groupby("eid")["keywords"].sum().to_dict()
    for eid, cluster, n in zip(themes["eid"], themes["cluster"], themes["keywords"]):
        out.setdefault(eid, {})[int(cluster)] = float(n) / float(totals[eid])
    return out


def thematic_profile(corpus, unit: str = "sources", n: Optional[int] = 15,
                     top_n: int = 100, min_weight: int = 2, kind: str = "author",
                     exclude: Optional[Iterable[str]] = None,
                     resolution: float = 1.0, algorithm: str = "louvain") -> pd.DataFrame:
    """The themes of each of the ``n`` most productive sources, authors,
    institutions or countries (``unit``): what share of its documents each theme
    of the thematic map holds (see the module's formula).

    Columns: the unit (``source``, ``author``, ``institution`` or ``country``),
    ``documents`` (its documents), ``cluster``, ``theme``, ``theme_documents`` (its
    documents with at least one keyword in the theme), ``share`` (%). The row
    without a cluster is "no theme": its documents without any keyword of the map.
    Units by documents, then name; within a unit, the largest share first, "no
    theme" last.
    """
    col = _unit_column(unit)
    cols = [col, "documents", "cluster", "theme", "theme_documents", "share"]
    if exclude:
        corpus = corpus.without_keywords(exclude)
    by_unit = _documents_by_unit(corpus, unit)
    if not by_unit:
        return pd.DataFrame(columns=cols)
    themes, _ = _document_themes(corpus, top_n, min_weight, kind, resolution, algorithm)
    names = dict(zip(themes["cluster"], themes["theme"])) if not themes.empty else {}
    weights = _theme_weights(themes)

    rows: List[dict] = []
    for value, count in top_by_count({v: len(d) for v, d in by_unit.items()}, n):
        docs = by_unit[value]
        share: Dict[int, float] = defaultdict(float)
        touched: Counter = Counter()
        none = 0
        # In a fixed order: a sum of fractions depends on it in its last bits, and a set's order
        # changes with PYTHONHASHSEED.
        for eid in sorted(docs):
            parts = weights.get(eid)
            if not parts:
                none += 1
                continue
            for cluster, part in parts.items():
                share[cluster] += part
                touched[cluster] += 1
        ranked = sorted(share.items(), key=lambda kv: (-kv[1], names[kv[0]].lower(), kv[0]))
        for cluster, weight in ranked:
            rows.append({col: value, "documents": int(count), "cluster": cluster,
                         "theme": names[cluster], "theme_documents": int(touched[cluster]),
                         "share": round(100.0 * weight / count, 1)})
        if none:
            rows.append({col: value, "documents": int(count), "cluster": None, "theme": None,
                         "theme_documents": int(none), "share": round(100.0 * none / count, 1)})
    out = pd.DataFrame(rows, columns=cols)
    out["cluster"] = out["cluster"].astype("Int64")
    return out


def theme_leaders(corpus, unit: str = "sources", per_theme: Optional[int] = 5,
                  top_n: int = 100, min_weight: int = 2, kind: str = "author",
                  exclude: Optional[Iterable[str]] = None,
                  resolution: float = 1.0, algorithm: str = "louvain") -> pd.DataFrame:
    """Who works on each theme of the thematic map: the ``per_theme`` sources,
    authors, institutions or countries (``unit``) with the most documents in it.

    Columns: ``cluster``, ``theme``, the unit (``source``...), ``documents`` (its
    documents with at least one keyword in the theme), ``share`` (% of the theme's
    documents). Themes in the map's order (most occurrences first); within a
    theme, by documents, then name.
    """
    col = _unit_column(unit)
    cols = ["cluster", "theme", col, "documents", "share"]
    if exclude:
        corpus = corpus.without_keywords(exclude)
    themes, order = _document_themes(corpus, top_n, min_weight, kind, resolution, algorithm)
    by_doc = _values_by_doc(corpus, unit)
    if themes.empty or not by_doc:
        return pd.DataFrame(columns=cols)
    groups = {int(c): g for c, g in themes.groupby("cluster")}
    rows: List[dict] = []
    for cluster in order:
        group = groups.get(cluster)
        if group is None:
            continue
        docs = set(group["eid"])
        counts: Counter = Counter()
        for eid in docs:
            counts.update(v for v in by_doc.get(eid, ()) if v)
        for value, count in top_by_count(counts, per_theme):
            rows.append({"cluster": cluster, "theme": group["theme"].iat[0], col: value,
                         "documents": int(count),
                         "share": round(100.0 * count / len(docs), 1)})
    return pd.DataFrame(rows, columns=cols)


def keyword_profile(corpus, unit: str = "sources", n: Optional[int] = 15,
                    per_unit: Optional[int] = 5, kind: str = "author",
                    exclude: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """The keywords of each of the ``n`` most productive sources, authors,
    institutions or countries (``unit``): its ``per_unit`` author keywords found
    in the most of its documents.

    Columns: the unit, ``documents`` (its documents), ``keyword`` (written as most
    documents of the corpus write it), ``keyword_documents``. Units by documents,
    then name; keywords by documents, then alphabetically.
    """
    col = _unit_column(unit)
    cols = [col, "documents", "keyword", "keyword_documents"]
    if exclude:
        corpus = corpus.without_keywords(exclude)
    by_unit = _documents_by_unit(corpus, unit)
    k = _keywords_by_doc(corpus, kind)
    if not by_unit or k.empty:
        return pd.DataFrame(columns=cols)
    labels = k.groupby("norm")["keyword"].agg(lambda s: s.mode().iat[0]).to_dict()
    words = k.groupby("eid")["norm"].apply(list).to_dict()
    rows: List[dict] = []
    for value, count in top_by_count({v: len(d) for v, d in by_unit.items()}, n):
        counts: Counter = Counter()
        for eid in by_unit[value]:
            counts.update(words.get(eid, ()))
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], str(labels[kv[0]]).lower(), kv[0]))
        for norm, docs in (ranked if per_unit is None else ranked[:per_unit]):
            rows.append({col: value, "documents": int(count), "keyword": labels[norm],
                         "keyword_documents": int(docs)})
    return pd.DataFrame(rows, columns=cols)


def theme_timeline(corpus, top_n: int = 100, min_weight: int = 2, kind: str = "author",
                   exclude: Optional[Iterable[str]] = None, resolution: float = 1.0,
                   algorithm: str = "louvain") -> pd.DataFrame:
    """Each theme of the thematic map (same options), year by year: when a
    cluster of the field appears, grows and fades.

    A document counts once, divided between its themes by its keywords (see
    the module's formula); a document without a year is left out. Columns:
    ``cluster``, ``theme``, ``year``, ``documents`` (the theme's part of the
    year's documents), ``share`` (% of the year's documents that have a
    theme), ``mean_year`` (the theme's mean year, its documents weighted: an
    early theme has a low one). Every year between the first and the last;
    the themes in the map's order.
    """
    cols = ["cluster", "theme", "year", "documents", "share", "mean_year"]
    if exclude:
        corpus = corpus.without_keywords(exclude)
    themes, order = _document_themes(corpus, top_n, min_weight, kind, resolution, algorithm)
    if themes.empty:
        return pd.DataFrame(columns=cols)
    weights = _theme_weights(themes)
    years = pd.to_numeric(corpus.documents.set_index("eid")["year"], errors="coerce")
    per: Dict[tuple, float] = defaultdict(float)
    year_total: Counter = Counter()
    for eid in sorted(weights):
        y = years.get(eid)
        if y is None or pd.isna(y):
            continue
        year_total[int(y)] += 1
        for cluster, part in weights[eid].items():
            per[(cluster, int(y))] += part
    if not year_total:
        return pd.DataFrame(columns=cols)
    names = dict(zip(themes["cluster"].map(int), themes["theme"]))
    span = range(min(year_total), max(year_total) + 1)
    rows: List[dict] = []
    for cluster in order:
        if cluster not in names:
            continue
        total = sum(per.get((cluster, y), 0.0) for y in span)
        mean_year = (sum(y * per.get((cluster, y), 0.0) for y in span) / total) if total else None
        for y in span:
            d = per.get((cluster, y), 0.0)
            rows.append({"cluster": cluster, "theme": names[cluster], "year": y,
                         "documents": round(d, 2),
                         "share": round(100.0 * d / year_total[y], 1) if year_total[y] else None,
                         "mean_year": round(mean_year, 2) if mean_year is not None else None})
    return pd.DataFrame(rows, columns=cols)
