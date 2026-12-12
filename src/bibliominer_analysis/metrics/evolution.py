"""Thematic evolution: how themes carry over from one period to the next.

The co-word clusters of successive periods are linked by the weighted
inclusion index:

    inclusion = Σ_{shared t} min(occ_A(t), occ_B(t))
                ────────────────────────────────────────
                min(Σ occurrences of A, Σ occurrences of B)

Dividing by the smaller cluster, not the union, gives 1 to a small cluster
absorbed by a large one.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import pandas as pd


def _period_clusters(sub, top_n: int, min_weight: int,
                     min_cluster_size: int, kind: str,
                     resolution: float = 1.0, algorithm: str = "louvain") -> List[dict]:
    """Co-word clusters of a sub-corpus, with their terms: the same detection
    as the thematic map (Louvain on the association strength,
    `networks.analysis.communities`)."""
    from ..networks import build as nets
    from ..networks.analysis import communities, normalize

    graph = normalize(nets.co_word(sub, top_n=top_n, min_weight=min_weight, kind=kind),
                      "association")
    if graph["n_nodes"] == 0:
        return []

    from .._stable import ordered_graph

    G = ordered_graph(graph["nodes"], graph["edges"])

    out = []
    for members in communities(G, resolution, algorithm):
        members = set(members)
        if len(members) < min_cluster_size:
            continue
        occ = {G.nodes[m]["label"]: int(G.nodes[m]["occurrences"]) for m in members}
        ordered = sorted(occ, key=lambda w: (-occ[w], w.lower(), w))
        out.append({
            "label": ordered[0],
            "terms": occ,                       # term -> occurrences
            "n_terms": len(occ),
            "occurrences": int(sum(occ.values())),
            "top_terms": ", ".join(ordered[:8]),
        })
    # The largest cluster first.
    return sorted(out, key=lambda c: (-c["occurrences"], c["label"]))


def _slice_bounds(corpus, cuts: Optional[Sequence[int]],
                  n_periods: int) -> List[tuple]:
    """Inclusive (start, end) bounds of each period."""
    years = pd.to_numeric(corpus.documents["year"], errors="coerce").dropna()
    if years.empty:
        return []
    lo, hi = int(years.min()), int(years.max())

    if cuts:
        pts = sorted({int(c) for c in cuts if lo <= int(c) < hi})
    else:
        # Without cut points: periods of comparable size, not equal duration, so that a
        # corpus whose production grows fast does not get an empty first period.
        if n_periods < 2:
            return [(lo, hi)]
        qs = [years.quantile(i / n_periods) for i in range(1, n_periods)]
        pts = sorted({int(round(q)) for q in qs if lo <= int(round(q)) < hi})

    bounds, start = [], lo
    for p in pts:
        bounds.append((start, p))
        start = p + 1
    bounds.append((start, hi))
    return [b for b in bounds if b[0] <= b[1]]


def thematic_evolution(corpus, cuts: Optional[Sequence[int]] = None,
                       n_periods: int = 3, top_n: int = 60,
                       min_weight: int = 2, min_cluster_size: int = 2,
                       kind: str = "author",
                       min_inclusion: float = 0.05,
                       resolution: float = 1.0, algorithm: str = "louvain") -> Dict[str, Any]:
    """Thematic flows between successive periods.

    Returns ::

        {"periods": [{"label", "year_min", "year_max", "documents", "clusters"}],
         "nodes":   [{"name", "period", "label", "occurrences", "terms"}],
         "flows":   [{"source", "target", "value", "inclusion", "shared_terms"}]}

    ``source`` and ``target`` are node names, prefixed with their period so
    that two periods' clusters of the same name stay apart.
    """
    bounds = _slice_bounds(corpus, cuts, n_periods)
    if len(bounds) < 2:
        return {"periods": [], "nodes": [], "flows": []}

    periods, nodes, per_period = [], [], []
    for lo, hi in bounds:
        sub = corpus.filter(years=(lo, hi))
        clusters = _period_clusters(sub, top_n, min_weight, min_cluster_size, kind,
                                    resolution, algorithm)
        label = f"{lo}-{hi}" if lo != hi else str(lo)
        periods.append({"label": label, "year_min": lo, "year_max": hi,
                        "documents": len(sub), "clusters": len(clusters)})
        for c in clusters:
            name = f"{label}: {c['label']}"
            nodes.append({"name": name, "period": label, "label": c["label"],
                          "occurrences": c["occurrences"],
                          "n_terms": c["n_terms"], "terms": c["top_terms"]})
            per_period.append((label, name, c["terms"]))

    flows = []
    for i in range(len(bounds) - 1):
        left = [x for x in per_period if x[0] == periods[i]["label"]]
        right = [x for x in per_period if x[0] == periods[i + 1]["label"]]
        for _, src, a in left:
            for _, dst, b in right:
                shared = set(a) & set(b)
                if not shared:
                    continue
                num = sum(min(a[w], b[w]) for w in shared)
                den = min(sum(a.values()), sum(b.values()))
                inc = num / den if den else 0.0
                if inc < min_inclusion:
                    continue
                flows.append({
                    "source": src, "target": dst,
                    "value": int(num),
                    "inclusion": round(inc, 3),
                    "shared_terms": ", ".join(sorted(shared)[:6]),
                })

    flows.sort(key=lambda f: -f["value"])
    # Only the clusters with a flow are kept.
    linked = {f["source"] for f in flows} | {f["target"] for f in flows}
    nodes = [n for n in nodes if n["name"] in linked]
    return {"periods": periods, "nodes": nodes, "flows": flows}
