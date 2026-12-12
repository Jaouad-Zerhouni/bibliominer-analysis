"""Thematic analysis: Callon's strategic map and topics over time.

The thematic map (Callon, 1991) places each keyword cluster on two axes:
centrality, the strength of its links to the other clusters, and density,
the strength of its internal links. Cut at the medians:

    density ↑
      niche themes       │   motor themes
      (developed,        │   (developed,
       weakly linked)    │    central)
    ─────────────────────┼────────────────────► centrality
      emerging or        │   basic themes
      declining          │   (central,
                         │    little developed)

The bottom-left quadrant holds both emerging and declining themes; the
timeline tells them apart.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd
from ..io.language import keyword_table


def spread_over_years(table: pd.DataFrame, n: Optional[int],
                      per_year: Optional[int] = None, label: str = "keyword") -> pd.DataFrame:
    """The terms a "topics over time" chart shows: the most frequent of every
    median year.

    ``per_year``: at most that many terms per median year (``n`` is then
    ignored). Otherwise ``n`` terms in all, taken in turn from each year (the
    most frequent of every year, then the second...).

    The result is in chronological order (median year, then frequency).
    """
    if table.empty:
        return table
    t = table.copy()
    t["_rank"] = (t.sort_values(["documents", label], ascending=[False, True], kind="stable")
                    .groupby("year_median").cumcount())
    if per_year is not None:
        t = t[t["_rank"] < int(per_year)]
    elif n is not None:
        t = (t.sort_values(["_rank", "documents", label], ascending=[True, False, True],
                           kind="stable").head(int(n)))
    return (t.drop(columns="_rank")
             .sort_values(["year_median", "documents", label], ascending=[True, False, True],
                          kind="stable")
             .reset_index(drop=True))


def trend_topics(corpus, n: Optional[int] = 25, min_documents: int = 2,
                 kind: str = "author", per_year: Optional[int] = None,
                 exclude: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Topics and their position in time: for each term, the median year of its
    documents, with the first and third quartiles.

    Which terms: the most frequent of every median year (see
    `spread_over_years`), ``n`` in all, or ``per_year`` per year. ``exclude``:
    terms left out (the search query's).
    """
    if exclude:
        corpus = corpus.without_keywords(exclude)
    k = keyword_table(corpus.keywords, kind)
    k = k[k["keyword"].notna()]
    empty = pd.DataFrame(columns=["keyword", "documents", "year_q1",
                                  "year_median", "year_q3"])
    if k.empty:
        return empty

    years = corpus.documents[["eid", "year"]].copy()
    years["year"] = pd.to_numeric(years["year"], errors="coerce")
    k = k.merge(years, on="eid", how="left").dropna(subset=["year"])
    if k.empty:
        return empty

    k = k.copy()
    k["norm"] = k["keyword"].map(str).str.strip().str.lower()
    k = k.drop_duplicates(subset=["eid", "norm"])

    g = (k.groupby("norm")
           .agg(keyword=("keyword", lambda s: s.mode().iat[0]),
                documents=("eid", "nunique"),
                year_q1=("year", lambda s: float(np.percentile(s, 25))),
                year_median=("year", "median"),
                year_q3=("year", lambda s: float(np.percentile(s, 75))))
           .reset_index(drop=True))

    g = g[g["documents"] >= min_documents]
    for c in ("year_q1", "year_median", "year_q3"):
        g[c] = g[c].round().astype("Int64")

    return spread_over_years(g, n, per_year)


def thematic_map(corpus, top_n: int = 100, min_weight: int = 2,
                 min_cluster_size: int = 2,
                 kind: str = "author",
                 exclude: Optional[Iterable[str]] = None,
                 resolution: float = 1.0, algorithm: str = "louvain") -> Dict[str, Any]:
    """Callon's strategic map, computed on the co-word network.

    Returns ``{"clusters": DataFrame, "medians": {...}}``. Each cluster carries
    its ``terms``: the eight most frequent, comma-separated.

    ``exclude``: keywords left out before the clusters are formed, the search
    query's above all: every document carries them, so they link to everything.

    Formulas of Callon et al. (1991):

        centrality = 10 × Σ e_kh   (links between a term of the cluster and one outside)
        density    = 100 × Σ e_ij / w   (internal links, w = number of terms)

    e_ij is the equivalence index c_ij² / (c_i · c_j), between 0 and 1.

    The clusters are the Louvain communities (seeded) of the co-word network
    normalised by association strength, as in ``network("keywords", top_n,
    min_weight, normalization="association")``. ``resolution``: above 1, more
    and smaller themes.
    """
    result, _ = theme_clusters(corpus, top_n, min_weight, min_cluster_size, kind, exclude,
                               resolution, algorithm)
    return result


def theme_clusters(corpus, top_n: int = 100, min_weight: int = 2,
                   min_cluster_size: int = 2, kind: str = "author",
                   exclude: Optional[Iterable[str]] = None,
                   resolution: float = 1.0, algorithm: str = "louvain"):
    """`thematic_map`, and the theme of each keyword: ``(result, {keyword: cluster})``, the
    keyword written as the co-word network names it (lower case). Only the clusters the map
    keeps carry keywords."""
    from ..networks import build as nets
    from ..networks.analysis import communities, normalize
    from .._stable import ordered_graph

    if exclude:
        corpus = corpus.without_keywords(exclude)
    graph = normalize(nets.co_word(corpus, top_n=top_n, min_weight=min_weight,
                                   kind=kind), "association")
    empty = pd.DataFrame(columns=["cluster", "label", "terms", "n_terms",
                                  "occurrences", "centrality", "density",
                                  "quadrant"])
    if graph["n_nodes"] == 0:
        return {"clusters": empty, "medians": {"centrality": 0.0, "density": 0.0}}, {}

    # Fixed order of construction and numbering (see `_stable`).
    G = ordered_graph(graph["nodes"], graph["edges"])
    groups = communities(G, resolution, algorithm)

    # `min_weight` detects the clusters; centrality and density use every co-occurrence
    # between the kept terms, or a small corpus breaks into zero-centrality islands.
    kept = set(G.nodes)
    full = normalize(nets.co_word(corpus, top_n=top_n, min_weight=1, kind=kind),
                     "equivalence")
    measured = [(e["source"], e["target"], float(e.get("weight", 1)))
                for e in full["edges"]
                if e["source"] in kept and e["target"] in kept]

    rows = []
    membership: Dict[str, int] = {}
    for i, members in enumerate(groups, start=1):
        members = set(members)
        if len(members) < min_cluster_size:
            continue
        membership.update({str(m): i for m in members})

        internal = external = 0.0
        for u, v, w in measured:
            u_in, v_in = u in members, v in members
            if u_in and v_in:
                internal += w
            elif u_in or v_in:
                external += w

        occ = {n: G.nodes[n]["occurrences"] for n in members}
        # On a frequency tie, alphabetical order picks the cluster's name.
        ordered = sorted(members, key=lambda n: (-occ[n], str(G.nodes[n]["label"]).lower(), str(n)))
        labels = [G.nodes[n]["label"] for n in ordered]

        rows.append({
            "cluster": i,
            # The cluster is named after its most frequent term.
            "label": labels[0],
            "terms": ", ".join(labels[:8]),
            "n_terms": len(members),
            "occurrences": int(sum(occ.values())),
            "centrality": round(10.0 * external, 2),
            "density": round(100.0 * internal / len(members), 2),
        })

    if not rows:
        return {"clusters": empty, "medians": {"centrality": 0.0, "density": 0.0}}, {}

    df = pd.DataFrame(rows)
    med_c = float(df["centrality"].median())
    med_d = float(df["density"].median())

    def quadrant(r) -> str:
        high_c, high_d = r["centrality"] >= med_c, r["density"] >= med_d
        if high_c and high_d:
            return "motor"
        if high_c and not high_d:
            return "basic"
        if not high_c and high_d:
            return "niche"
        return "emerging_declining"

    df["quadrant"] = df.apply(quadrant, axis=1)
    df = df.sort_values("occurrences", ascending=False, kind="stable").reset_index(drop=True)
    return ({"clusters": df, "medians": {"centrality": round(med_c, 2),
                                         "density": round(med_d, 2)}}, membership)
