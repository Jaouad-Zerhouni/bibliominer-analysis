"""Network measures: centralities, clustering, normalisations.

- degree: the number of links;
- betweenness: how often a node lies on the shortest path between two
  others, so how much it bridges groups;
- closeness: the mean distance to the rest;
- PageRank: links from central nodes count more.

Normalisations relate a co-occurrence to what chance would produce
(association strength), so that frequent entities do not dominate.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional

#: Fixed seed for Louvain, so that the communities do not change between runs.
SEED = 20240101

NORMALIZATIONS = ("none", "association", "jaccard", "salton", "inclusion", "equivalence")


def _adjacency(G, order):
    """Weighted adjacency matrix, dense: these networks fit in memory."""
    import numpy as np

    index = {n: i for i, n in enumerate(order)}
    A = np.zeros((len(order), len(order)), dtype=float)
    for u, v, d in G.edges(data=True):
        w = float(d.get("weight", 1.0))
        i, j = index[u], index[v]
        A[i, j] = A[j, i] = w
    return A


def _pagerank(A, alpha: float = 0.85, iters: int = 200, tol: float = 1e-10):
    """Weighted PageRank by power iteration (`nx.pagerank` needs scipy since
    networkx 3).
    """
    import numpy as np

    n = A.shape[0]
    if n == 0:
        return np.zeros(0)
    out = A.sum(axis=1)
    dangling = out == 0
    M = np.zeros_like(A)
    nz = ~dangling
    M[nz] = A[nz] / out[nz, None]

    r = np.full(n, 1.0 / n)
    teleport = np.full(n, 1.0 / n)
    for _ in range(iters):
        new = alpha * (M.T @ r + dangling @ r * teleport) + (1 - alpha) * teleport
        if np.abs(new - r).sum() < tol:
            r = new
            break
        r = new
    total = r.sum()
    return r / total if total else r


def _eigenvector(A, iters: int = 2000, tol: float = 1e-12):
    """Eigenvector centrality by power iteration on A + I: same eigenvectors as
    A, but a unique dominant eigenvalue, so the iteration converges on bipartite
    graphs (stars, trees) too.
    """
    import numpy as np

    n = A.shape[0]
    if n == 0 or not A.any():
        return np.zeros(n)
    shifted = A + np.eye(n)
    x = np.full(n, 1.0 / np.sqrt(n))
    for _ in range(iters):
        y = shifted @ x
        norm = np.linalg.norm(y)
        if norm == 0:
            return np.zeros(n)
        y /= norm
        if np.abs(y - x).sum() < tol:
            x = y
            break
        x = y
    # The dominant eigenvector of a matrix with positive coefficients has a
    # constant sign (Perron-Frobenius): it is made positive.
    return np.abs(x)


def _to_networkx(graph: Dict[str, Any]):
    from .._stable import ordered_graph

    # Fixed insertion order: Louvain, even with its seed, depends on it.
    return ordered_graph(graph.get("nodes", []), graph.get("edges", []))


def communities(G, resolution: float = 1.0, algorithm: str = "louvain") -> List[set]:
    """The communities of a graph, seeded, numbered from the largest. The networks, the
    thematic map, the thematic evolution and the coupling clusters all use it.
    `resolution`: above 1, more and smaller groups (Louvain and Leiden). `algorithm`:
    "louvain" (default), "leiden", "walktrap" or "infomap" (see `networks.community`).
    """
    import networkx as nx
    from .._stable import ordered_communities
    if algorithm != "louvain":
        from .community import detect
        return ordered_communities(detect(G, algorithm, resolution, SEED))
    louvain = getattr(nx.community, "louvain_communities", None)
    if louvain is None:                                  # networkx < 2.8
        warnings.warn("This networkx has no Louvain (2.8 or later): greedy modularity "
                      "is used, its communities differ.", RuntimeWarning, stacklevel=2)
        groups = nx.community.greedy_modularity_communities(G, weight="weight")
    else:
        groups = louvain(G, weight="weight", seed=SEED, resolution=float(resolution))
    return ordered_communities(groups)


def normalize(graph: Dict[str, Any], method: str = "association") -> Dict[str, Any]:
    """Reweights the links by a similarity measure.

    With ``c_ij`` the co-occurrence and ``s_i`` the total of entity *i*
    (its ``occurrences``, or the node field the graph names in
    ``normalize_by``: the references of a document in bibliographic coupling):

    - ``association``: c_ij / (s_i · s_j), the association strength;
    - ``jaccard``: c_ij / (s_i + s_j - c_ij);
    - ``salton``: c_ij / √(s_i · s_j);
    - ``inclusion``: c_ij / min(s_i, s_j);
    - ``equivalence``: c_ij² / (s_i · s_j).

    The raw weight stays in ``raw_weight``.
    """
    if method == "none" or not graph.get("edges"):
        return graph
    if method not in NORMALIZATIONS:
        raise ValueError(f"unknown normalization {method!r}: use {', '.join(NORMALIZATIONS)}")

    field = graph.get("normalize_by") or "occurrences"
    totals = {n["id"]: float(n.get(field, 0) or 0) for n in graph["nodes"]}
    # A node without a total (a graph built elsewhere) uses its total link weight.
    strength: Dict[Any, float] = {}
    for e in graph["edges"]:
        w = float(e.get("weight", 1))
        strength[e["source"]] = strength.get(e["source"], 0.0) + w
        strength[e["target"]] = strength.get(e["target"], 0.0) + w
    for node, total in list(totals.items()):
        if total <= 0:
            totals[node] = strength.get(node, 0.0)
    out = dict(graph)
    edges = []
    for e in graph["edges"]:
        c = float(e.get("weight", 1))
        si, sj = totals.get(e["source"], 0.0), totals.get(e["target"], 0.0)
        if si <= 0 or sj <= 0:
            value = 0.0
        elif method == "association":
            value = c / (si * sj)
        elif method == "jaccard":
            denom = si + sj - c
            value = c / denom if denom > 0 else 0.0
        elif method == "salton":
            value = c / math.sqrt(si * sj)
        elif method == "inclusion":
            value = c / min(si, sj)
        else:                                              # equivalence
            value = (c * c) / (si * sj)
        # Six significant digits: association strengths are often below 1e-6,
        # which six decimals would turn into 0.
        edges.append({**e, "raw_weight": int(c) if c.is_integer() else c,
                      "weight": float(f"{value:.6g}")})

    out["edges"] = sorted(edges, key=lambda x: -x["weight"])
    out["normalization"] = method
    return out


#: The scores a network can be coloured by, and the node field each one fills.
OVERLAY_FIELDS = {"year": "overlay_year", "citations": "overlay_citations",
                  "normalized_citations": "overlay_normalized_citations"}


def annotate(graph: Dict[str, Any], communities: bool = True,
             overlay: Optional[Dict[str, float]] = None,
             resolution: float = 1.0, algorithm: str = "louvain",
             overlay_score: str = "year") -> Dict[str, Any]:
    """Adds centralities, community and overlay to the nodes.

    Every node receives ``degree_centrality``, ``betweenness``, ``closeness``,
    ``pagerank``, ``eigenvector``, ``clustering``, and on request ``community``
    and the overlay. ``overlay`` maps a node identifier to its score
    (`overlay_values`); ``overlay_score`` names it and chooses the field
    (`OVERLAY_FIELDS`: ``overlay_year`` for the mean year).
    """
    if not graph.get("nodes"):
        return graph

    import networkx as nx

    G = _to_networkx(graph)

    degree = nx.degree_centrality(G)
    clustering = nx.clustering(G, weight="weight")
    # Weights are similarities; shortest paths need distances, hence the inversion.
    for _, _, d in G.edges(data=True):
        w = float(d.get("weight", 1)) or 1e-9
        d["distance"] = 1.0 / w

    betweenness = nx.betweenness_centrality(G, weight="distance", normalized=True)
    closeness = nx.closeness_centrality(G, distance="distance")
    order = list(G.nodes())
    A = _adjacency(G, order)
    pagerank = dict(zip(order, _pagerank(A)))
    eigen = dict(zip(order, _eigenvector(A)))

    membership = {}
    names = {}
    if communities and G.number_of_edges():
        # `resolution`: above 1 more and smaller groups, below 1 larger ones. Groups are
        # numbered from the largest.
        weight_of = {n["id"]: float(n.get("occurrences", 0) or 0) for n in graph["nodes"]}
        label_of = {n["id"]: str(n.get("label", n["id"])) for n in graph["nodes"]}
        for i, members in enumerate(_communities(G, resolution, algorithm), start=1):
            for m in members:
                membership[m] = i
            # A community is named after its heaviest node.
            head = sorted(members, key=lambda m: (-weight_of.get(m, 0.0),
                                                  label_of.get(m, "").lower(), str(m)))[0]
            names[i] = label_of.get(head, str(head))

    out = dict(graph)
    out["nodes"] = [{
        **node,
        "degree_centrality": round(degree.get(node["id"], 0.0), 4),
        "betweenness": round(betweenness.get(node["id"], 0.0), 4),
        "closeness": round(closeness.get(node["id"], 0.0), 4),
        "pagerank": round(pagerank.get(node["id"], 0.0), 5),
        "eigenvector": round(float(eigen.get(node["id"], 0.0)), 4),
        "clustering": round(float(clustering.get(node["id"], 0.0)), 4),
        **({"community": membership.get(node["id"], 0),
            "community_label": names.get(membership.get(node["id"], 0), "")}
           if communities else {}),
        **({OVERLAY_FIELDS[overlay_score]: overlay.get(node["id"])} if overlay else {}),
    } for node in graph["nodes"]]
    # A summary computed before belongs to another partition: its modularity is
    # recomputed on the communities found here.
    if "summary" in graph:
        out["summary"] = graph_summary(out)
    return out


def warn_single_community(graph: Dict[str, Any], algorithm: str) -> None:
    """Warns when the communities of an annotated network are a single group:
    the algorithm found no structure (Infomap on a dense network, often)."""
    nodes = graph.get("nodes") or []
    if (len(nodes) > 1 and graph.get("edges")
            and {n.get("community") for n in nodes} == {1}):
        warnings.warn(f"{algorithm} found a single community: try another algorithm, "
                      "a higher resolution or a higher min_weight", RuntimeWarning, stacklevel=3)


def _communities_on_nodes(graph: Dict[str, Any]) -> Optional[List[set]]:
    """The partition already set by `annotate`, if the nodes carry it, so the
    summary's modularity is that of the communities shown.
    """
    nodes = graph.get("nodes") or []
    if not nodes or any("community" not in n for n in nodes):
        return None
    groups: Dict[Any, set] = {}
    for n in nodes:
        groups.setdefault(n["community"], set()).add(n["id"])
    return list(groups.values())


def graph_summary(graph: Dict[str, Any]) -> Dict[str, Any]:
    """Shape indicators of the whole network.

    ``density``: share of the possible links present. ``transitivity``:
    probability that two neighbours of a node are neighbours. ``components``:
    number of disjoint pieces. ``mean_path_length`` and ``diameter``: over the
    largest component, counted in links (hops), whatever the weights.
    """
    if not graph.get("nodes"):
        return {"nodes": 0, "edges": 0, "density": 0.0, "transitivity": 0.0,
                "components": 0, "mean_degree": 0.0, "mean_path_length": None,
                "diameter": None, "modularity": None}

    import networkx as nx

    G = _to_networkx(graph)
    comps = list(nx.connected_components(G))
    degrees = [d for _, d in G.degree()]

    mean_path = diameter = None
    if comps:
        largest = G.subgraph(max(comps, key=len))
        if largest.number_of_nodes() > 1:
            mean_path = round(nx.average_shortest_path_length(largest), 3)
            diameter = int(nx.diameter(largest))

    modularity = None
    if G.number_of_edges():
        groups = _communities_on_nodes(graph)
        if groups is None:
            groups = _communities(G)
        try:
            modularity = round(nx.community.modularity(G, groups, weight="weight"), 3)
        except nx.NetworkXError as exc:
            # Communities that do not cover the graph: no modularity.
            warnings.warn(f"modularity not computed: {exc}", RuntimeWarning, stacklevel=2)
            modularity = None

    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "density": round(nx.density(G), 4),
        "transitivity": round(nx.transitivity(G), 4),
        "components": len(comps),
        "mean_degree": round(sum(degrees) / len(degrees), 2) if degrees else 0.0,
        "mean_path_length": mean_path,
        "diameter": diameter,
        "modularity": modularity,
    }


def overlay_years(corpus, unit: str, level: str = "parent",
                  kind: str = "author") -> Dict[str, float]:
    """Mean publication year of each node of a network, for the overlay view.
    The identifiers are those of `networks.build`.
    """
    return overlay_values(corpus, unit, "year", level, kind)


def overlay_values(corpus, unit: str, score: str = "year", level: str = "parent",
                   kind: str = "author") -> Dict[str, float]:
    """A score of each node of a network, for the overlay view, over the node's documents:
    ``"year"`` the mean publication year (1 decimal), ``"citations"`` the mean citations
    per document, ``"normalized_citations"`` the mean of the documents' citations relative
    to their year's mean (`metrics.impact.normalized_citations`; 2 decimals). The
    identifiers are those of `networks.build`.
    """
    import pandas as pd

    if score not in OVERLAY_FIELDS:
        raise ValueError(f"unknown overlay {score!r}: use " + ", ".join(OVERLAY_FIELDS))
    if score == "year":
        years = corpus.documents[["eid", "year"]].copy()
        years["year"] = pd.to_numeric(years["year"], errors="coerce")
        years = years.dropna(subset=["year"])
    elif score == "citations":
        years = corpus.documents[["eid"]].copy()
        years["year"] = pd.to_numeric(corpus.documents["cited_by"],
                                      errors="coerce").fillna(0).astype(float)
    else:
        years = corpus.normalized_citations()[["eid", "normalized_citations"]].rename(
            columns={"normalized_citations": "year"}).dropna(subset=["year"])
    if years.empty:
        return {}
    digits = 1 if score == "year" else 2

    if unit == "keywords":
        # The keywords of the network's `kind`.
        from ..io.language import keyword_table
        k = keyword_table(corpus.keywords, kind)
        t = k[k["keyword"].notna()].copy()
        t["id"] = t["keyword"].map(str).str.strip().str.lower()
    elif unit == "authors":
        t = corpus.authors
        t = t[t["name"].notna() & (t["name"].map(str).str.strip() != "")].copy()
        t["id"] = t["scopus_id"].fillna("name:" + t["name"].map(str))
    elif unit == "countries":
        t = corpus.affiliations
        t = t[t["country"].notna() & (t["country"].map(str).str.strip() != "")].copy()
        t["id"] = t["country"]
    elif unit == "institutions":
        from ..metrics.production import _org_frame
        t = _org_frame(corpus, level).copy()
        t["id"] = t["org"]
    elif unit == "documents":
        t = years.copy()
        t["id"] = t["eid"]
    else:
        return {}

    t = t[["eid", "id"]].drop_duplicates().merge(years, on="eid", how="inner")
    if t.empty:
        return {}
    return {k: round(float(v), digits) for k, v in t.groupby("id")["year"].mean().items()}


# Layout and density map

def _shortest_paths(G, index: Dict[str, int]):
    """All shortest paths (``distance`` weights) as a matrix: Floyd-Warshall,
    vectorised with numpy.
    """
    import numpy as np

    size = len(index)
    D = np.full((size, size), np.inf)
    np.fill_diagonal(D, 0.0)
    for a, b, data in G.edges(data=True):
        i, j = index[a], index[b]
        if i != j:
            value = min(D[i, j], float(data["distance"]))
            D[i, j] = D[j, i] = value
    for k in range(size):
        D = np.minimum(D, D[:, k, None] + D[None, k, :])
    return D


def _mds_component(G, nodes: list) -> Dict[str, list]:
    """Places the nodes of one connected component by MDS on its paths."""
    if len(nodes) == 1:
        return {nodes[0]: [0.0, 0.0]}
    if len(nodes) == 2:
        return {nodes[0]: [-0.5, 0.0], nodes[1]: [0.5, 0.0]}

    index = {node: i for i, node in enumerate(nodes)}
    D = _shortest_paths(G.subgraph(nodes), index)
    D = (D + D.T) / 2.0

    from ..metrics.factorial import _classical_mds

    coords, _ = _classical_mds(D, 2)
    start = {node: [float(coords[i, 0]), float(coords[i, 1])]
             for node, i in index.items()}
    return _readable(G.subgraph(nodes), start)


#: Fixed seed of the spring layout, so that the map is the same on screen and in
#: the figure.
_LAYOUT_SEED = 7


def _readable(G, start: Dict[str, list]) -> Dict[str, list]:
    """From MDS to a readable map. Classical MDS puts a tightly linked group on
    almost one point, so two deterministic passes follow:

    1. a spring layout started from the MDS (fixed seed), which keeps the shape
       and loosens the groups;
    2. pairs too close are pushed apart, to a minimum distance that depends on
       the number of nodes.
    """
    import networkx as nx
    import numpy as np

    nodes = sorted(start)
    if len(nodes) < 3:
        return start
    pos = nx.spring_layout(G, pos={n: np.array(start[n]) for n in nodes},
                           weight="weight", iterations=150, seed=_LAYOUT_SEED)
    xy = np.array([pos[n] for n in nodes], dtype=float)
    xy = _spread(xy)
    return {n: [float(xy[i, 0]), float(xy[i, 1])] for i, n in enumerate(nodes)}


def _spread(xy, passes: int = 80):
    """Pushes apart the points that are too close, the rest untouched.
    Coordinates in [-1, 1], minimum distance 1.6/√n; two coincident points move
    apart along a direction fixed by their rank.
    """
    import numpy as np

    n = len(xy)
    span = np.ptp(xy, axis=0).max() or 1.0
    xy = (xy - xy.mean(axis=0)) / span * 2.0
    min_d = 1.6 / np.sqrt(n)
    angles = np.arange(n) * 2.399963          # golden angle: fixed directions
    fallback = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    for _ in range(passes):
        diff = xy[:, None, :] - xy[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        np.fill_diagonal(dist, np.inf)
        close = dist < min_d
        if not close.any():
            break
        safe = np.where(dist == 0, 1.0, dist)
        unit = diff / safe[..., None]
        same = dist == 0
        unit[same] = (fallback[:, None, :] - fallback[None, :, :])[same]
        push = np.where(close, (min_d - np.where(np.isinf(dist), min_d, dist)) / 2, 0.0)
        xy = xy + (unit * push[..., None]).sum(axis=1)
    return xy


#: The frame of the layout: the shape of the map on screen (≈ 1100 × 600 px) and
#: of an exported figure.
LAYOUT_WIDTH, LAYOUT_HEIGHT = 860.0, 480.0


def _pack(blocks: List[Dict[str, list]], gap: float = 0.6) -> Dict[str, list]:
    """Arranges the components in rows, in the shape of the map.

    Disconnected components have no distance between them, so each is placed by
    its own MDS and they are set side by side: in rows, from the largest to the
    smallest. Each block is scaled by √n.
    """
    import math

    import numpy as np

    boxes = []
    for block in blocks:
        ids = list(block)
        xy = np.array([block[i] for i in ids], dtype=float)
        span = max(float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])), 1e-9)
        # A component with all its nodes at one place gets a minimum width.
        scale = math.sqrt(len(ids)) / span if len(ids) > 1 else 1.0
        xy = (xy - xy.min(axis=0)) * scale
        width = max(float(xy[:, 0].max()), 0.4)
        height = max(float(xy[:, 1].max()), 0.4)
        boxes.append((ids, xy, width, height))

    aspect = LAYOUT_WIDTH / LAYOUT_HEIGHT
    area = sum((w + gap) * (h + gap) for _, _, w, h in boxes)
    row_width = max(max(w for _, _, w, _ in boxes), math.sqrt(area * aspect))

    rows, row, used = [], [], 0.0
    for box in boxes:
        if row and used + box[2] > row_width:
            rows.append(row)
            row, used = [], 0.0
        row.append(box)
        used += box[2] + gap
    rows.append(row)

    placed: Dict[str, list] = {}
    top = 0.0
    for row in rows:
        height = max(box[3] for box in row)
        total = sum(box[2] for box in row) + gap * (len(row) - 1)
        x = (row_width - total) / 2              # centred row
        for ids, xy, width, box_height in row:
            offset = top - (height - box_height) / 2 - box_height
            for node, (px, py) in zip(ids, xy):
                placed[node] = [x + float(px), offset + float(py)]
            x += width + gap
        top -= height + gap                      # the y axis goes up
    return placed


def _declutter(graph: Dict[str, Any], coords: Dict[str, list],
               rounds: int = 4, passes: int = 150, gap: float = 4.0) -> Dict[str, list]:
    """No disc on another, at the size the map is drawn.

    The coordinates are brought to the map frame (`LAYOUT_WIDTH` ×
    `LAYOUT_HEIGHT`, screen pixels); each node gets the radius the interface
    gives it (diameter 10 + 26·√(occurrences / max) px), and pairs too close are
    pushed apart symmetrically. Two coincident points move apart along a
    direction fixed by their rank.
    """
    import numpy as np

    ids = sorted(coords)
    if len(ids) < 2:
        return coords
    xy = np.array([coords[i] for i in ids], dtype=float)
    occurrences = {str(n["id"]): float(n.get("occurrences") or 1.0)
                   for n in graph.get("nodes", [])}
    top = max(occurrences.values(), default=1.0) or 1.0
    radius = np.array([(10.0 + 26.0 * np.sqrt(occurrences.get(i, 1.0) / top)) / 2.0
                       for i in ids])
    need = radius[:, None] + radius[None, :] + gap
    # Each pair once (upper triangle).
    upper = np.triu(np.ones((len(ids), len(ids)), dtype=bool), 1)
    angles = np.arange(len(ids)) * 2.399963       # golden angle: fixed directions
    fallback = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    for _ in range(rounds):
        # Reframed at every round: spreading enlarges the map.
        span = np.ptp(xy, axis=0)
        span[span == 0] = 1.0
        xy = (xy - xy.min(axis=0)) * min(LAYOUT_WIDTH / span[0], LAYOUT_HEIGHT / span[1])
        moved = False
        for _ in range(passes):
            diff = xy[:, None, :] - xy[None, :, :]
            dist2 = (diff ** 2).sum(-1)
            i, j = np.nonzero(upper & (dist2 < need ** 2))
            if not len(i):
                break
            moved = True
            dist = np.sqrt(dist2[i, j])
            unit = diff[i, j] / np.where(dist == 0, 1.0, dist)[:, None]
            same = dist == 0
            unit[same] = (fallback[i] - fallback[j])[same]
            # Each of the two covers half of the missing distance.
            push = unit * ((need[i, j] - dist) / 2.0)[:, None]
            np.add.at(xy, i, push)
            np.add.at(xy, j, -push)
        if not moved:
            break
    return {node: [round(float(xy[k, 0]), 2), round(float(xy[k, 1]), 2)]
            for k, node in enumerate(ids)}


#: Node placements: "mds" (classical MDS on the shortest paths, loosened by a spring
#: layout) or "vos" (the VOS mapping of van Eck and Waltman 2007).
LAYOUTS = ("mds", "vos")


def _row_sums(M):
    """Row sums term after term, in column order (the R package sums the same way)."""
    import numpy as np

    acc = np.zeros(M.shape[0])
    for j in range(M.shape[1]):
        acc = acc + M[:, j]
    return acc


def _seq_total(values) -> float:
    total = 0.0
    for v in values:
        total += float(v)
    return total


def _halton(index: int, base: int) -> float:
    """The `index`-th term of Halton's sequence in `base`: points spread evenly in [0, 1)
    without randomness, by divisions alone, so that the R package starts from the same
    bits (sine and cosine differ in their last bit from one library to another)."""
    f, r = 1.0, 0.0
    while index > 0:
        f = f / base
        r = r + f * (index % base)
        index //= base
    return r


def _vos_component(C, nodes: list, max_iterations: int = 1000) -> Dict[str, list]:
    """VOS mapping of one connected component (van Eck and Waltman 2007).

    Similarities are association strengths s_ij = c_ij * 2m / (k_i k_j), from the raw
    co-occurrences ``C``. The positions minimise  sum_{i<j} s_ij d_ij^2 / 2 - sum_{i<j} d_ij:
    linked nodes attract in proportion to their similarity, every pair repels, so related
    nodes end up close and unrelated ones apart. Gradient descent from Halton points
    (no random start): every node moves one step along its gradient; a step that does not
    lower the quality is refused and shortened (x 0.75), five accepted in a row lengthen it
    (/ 0.75); it stops below 0.001. Qualities are compared on 10 significant digits.
    """
    import numpy as np
    from .community import _r

    n = len(nodes)
    if n == 1:
        return {nodes[0]: [0.0, 0.0]}
    if n == 2:
        return {nodes[0]: [-0.5, 0.0], nodes[1]: [0.5, 0.0]}
    k = _row_sums(C)
    total = _seq_total(k)
    kk = np.outer(k, k)
    S = np.where(kk > 0, C * total / np.where(kk > 0, kk, 1.0), 0.0)
    X = np.array([[_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5] for i in range(n)])

    def distances(X):
        dx = X[:, 0, None] - X[None, :, 0]
        dy = X[:, 1, None] - X[None, :, 1]
        return dx, dy, np.sqrt(dx * dx + dy * dy)

    def quality(X) -> float:
        _, _, d = distances(X)
        return _r(_seq_total(_row_sums(S * d * d / 2 - d)) / 2)

    step, accepted = 1.0, 0
    q = quality(X)
    for _ in range(max_iterations):
        dx, dy, d = distances(X)
        inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
        gx = _row_sums(S * dx - dx * inv)
        gy = _row_sums(S * dy - dy * inv)
        norm = np.sqrt(gx * gx + gy * gy)
        safe = np.where(norm > 0, norm, 1.0)
        moved = np.stack([X[:, 0] - np.where(norm > 0, step * (gx / safe), 0.0),
                          X[:, 1] - np.where(norm > 0, step * (gy / safe), 0.0)], axis=1)
        q_moved = quality(moved)
        if q_moved < q:
            X, q = moved, q_moved
            accepted += 1
            if accepted >= 5:
                step, accepted = step / 0.75, 0
        else:
            step, accepted = step * 0.75, 0
        if step < 0.001:
            break
    return {node: [float(X[i, 0]), float(X[i, 1])] for i, node in enumerate(nodes)}


def _co_occurrences(graph: Dict[str, Any], nodes: list):
    """The raw link weights between `nodes` (``raw_weight`` when the links were
    normalised), as a symmetric matrix."""
    import numpy as np

    index = {node: i for i, node in enumerate(nodes)}
    C = np.zeros((len(nodes), len(nodes)))
    for e in sorted(graph.get("edges", []), key=lambda e: (str(e["source"]), str(e["target"]))):
        i, j = index.get(e["source"]), index.get(e["target"])
        if i is None or j is None or i == j:
            continue
        C[i, j] = C[j, i] = float(e.get("raw_weight", e.get("weight", 1)) or 0.0)
    return C


def layout(graph: Dict[str, Any], method: str = "mds") -> Dict[str, list]:
    """2D coordinates of the nodes.

    ``method="mds"`` (default): MDS on the shortest paths, loosened by a spring layout.
    Weights are similarities; paths use distances, hence the inversion.
    ``method="vos"``: the VOS mapping (`_vos_component`).
    Both are deterministic, so the same network gives the same map. Each connected
    component is placed separately, then packed (`_pack`). The coordinates are
    pixels of a `LAYOUT_WIDTH` × `LAYOUT_HEIGHT` map where no disc covers
    another (`_declutter`).
    """
    import networkx as nx

    if method not in LAYOUTS:
        raise ValueError(f"unknown layout {method!r}: use " + ", ".join(LAYOUTS))
    if not graph.get("nodes"):
        return {}

    G = _to_networkx(graph)
    for _, _, d in G.edges(data=True):
        w = float(d.get("weight", 1)) or 1e-9
        d["distance"] = 1.0 / w

    # Components sorted on their smallest node, for a stable order.
    components = sorted((sorted(c) for c in nx.connected_components(G)),
                        key=lambda c: (-len(c), c[0]))
    if method == "vos":
        blocks = [_vos_component(_co_occurrences(graph, nodes), nodes) for nodes in components]
    else:
        blocks = [_mds_component(G, nodes) for nodes in components]
    return _declutter(graph, _pack(blocks))


def attach_layout(graph: Dict[str, Any], method: str = "mds") -> Dict[str, Any]:
    """The network, each node carrying the ``x`` and ``y`` of `layout`, the
    positions of `render_network` and of the interface's map.

    ``y`` points up, as in matplotlib; a screen rendering inverts it.
    """
    if not graph.get("nodes"):
        return graph
    coords = layout(graph, method)
    out = dict(graph)
    out["nodes"] = [{**node,
                     "x": coords.get(node["id"], [0.0, 0.0])[0],
                     "y": coords.get(node["id"], [0.0, 0.0])[1]}
                    for node in graph["nodes"]]
    return out


#: Where a label can sit around its node, in the order tried.
LABEL_POSITIONS = ("right", "left", "top", "bottom")


def label_layout(graph: Dict[str, Any], coords: Optional[Dict[str, list]] = None,
                 limit: Optional[int] = None, chars: int = 28, font_size: float = 11.0,
                 gap: float = 5.0) -> Dict[str, Optional[str]]:
    """Where to write each node's name so that no name covers another name or another
    node: ``"right"``, ``"left"``, ``"top"``, ``"bottom"``, or ``None`` (left unwritten;
    the interface shows it on hover).

    The nodes are taken from the largest (occurrences, then id), at most ``limit`` of
    them. Each tries the four sides in that order and keeps the first whose text box
    touches neither a name already written nor the disc of another node. Distances are
    those of the map (`layout`, pixels of `LAYOUT_WIDTH` x `LAYOUT_HEIGHT`): discs of
    diameter 10 + 26 sqrt(occurrences / max), names of ``font_size`` px cut at ``chars``
    characters (`figures.network.short_label`), a character taken 0.6 font size wide and
    a line 1.25 high. A name is hidden, never moved off its node.
    """
    from ..figures.network import short_label

    nodes = graph.get("nodes", [])
    if coords is None:
        # The positions the network carries (`attach_layout`), else its own layout.
        coords = {str(n["id"]): [n["x"], n["y"]] for n in nodes
                  if n.get("x") is not None and n.get("y") is not None} or layout(graph)
    occ = {str(n["id"]): float(n.get("occurrences") or 1.0) for n in nodes}
    top = max(occ.values(), default=1.0) or 1.0
    radius = {i: (10.0 + 26.0 * math.sqrt(occ[i] / top)) / 2.0 for i in occ}
    ids = [i for i in occ if i in coords]
    order = sorted(ids, key=lambda i: (-occ[i], i))
    if limit is not None:
        order = order[:limit]
    label_of = {str(n["id"]): n.get("label") or n["id"] for n in nodes}
    height = 1.25 * font_size

    def box(i: str, side: str):
        x, y = coords[i]
        r = radius[i]
        w = 0.6 * font_size * len(short_label(label_of[i], chars))
        if side == "right":
            return (x + r + gap, y - height / 2, x + r + gap + w, y + height / 2)
        if side == "left":
            return (x - r - gap - w, y - height / 2, x - r - gap, y + height / 2)
        if side == "top":
            return (x - w / 2, y + r + gap, x + w / 2, y + r + gap + height)
        return (x - w / 2, y - r - gap - height, x + w / 2, y - r - gap)

    def hits_disc(b, j: str) -> bool:
        x, y = coords[j]
        nx_ = min(max(x, b[0]), b[2])
        ny_ = min(max(y, b[1]), b[3])
        return (x - nx_) ** 2 + (y - ny_) ** 2 < radius[j] ** 2

    placed: List[tuple] = []
    out: Dict[str, Optional[str]] = {i: None for i in occ}
    for i in order:
        for side in LABEL_POSITIONS:
            b = box(i, side)
            if any(b[0] < p[2] and p[0] < b[2] and b[1] < p[3] and p[1] < b[3]
                   for p in placed):
                continue
            if any(j != i and hits_disc(b, j) for j in ids):
                continue
            placed.append(b)
            out[i] = side
            break
    return out


def attach_labels(graph: Dict[str, Any], limit: Optional[int] = None,
                  chars: int = 28) -> Dict[str, Any]:
    """The network (with its ``x``, ``y``) whose nodes carry ``label_position`` from
    `label_layout`."""
    if not graph.get("nodes"):
        return graph
    where = label_layout(graph, limit=limit, chars=chars)
    out = dict(graph)
    out["nodes"] = [{**n, "label_position": where.get(str(n["id"]))} for n in graph["nodes"]]
    return out


def density_grid(graph: Dict[str, Any], coords: Dict[str, list],
                 size: int = 48, bandwidth: Optional[float] = None) -> Dict[str, Any]:
    """Density map: each node spreads its weight with a Gaussian kernel, and
    the contributions are summed into a surface.

    Returns ``{"x": [...], "y": [...], "cells": [[i, j, value], ...], "max"}``.
    """
    import numpy as np

    nodes = [n for n in graph.get("nodes", []) if n["id"] in coords]
    if not nodes:
        return {"x": [], "y": [], "cells": [], "max": 0.0}

    P = np.array([coords[n["id"]] for n in nodes], dtype=float)
    w = np.array([float(n.get("occurrences", 1) or 1) for n in nodes])

    lo, hi = P.min(axis=0), P.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    # Nodes on a line (three countries in a star) would give a strip: each
    # side spans at least 60 % of the other.
    centre = (lo + hi) / 2.0
    span = np.maximum(span, 0.6 * span.max())
    lo, hi = centre - span / 2.0, centre + span / 2.0
    # A margin, so that the nodes at the edge are not cut.
    lo, hi = lo - 0.08 * span, hi + 0.08 * span

    xs = np.linspace(lo[0], hi[0], size)
    ys = np.linspace(lo[1], hi[1], size)
    if bandwidth is None:
        # Kernel from the typical gap between neighbours, not the extent (small islands in
        # the margin would inflate it).
        if len(P) > 1:
            d = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
            np.fill_diagonal(d, np.inf)
            bandwidth = float(np.median(d.min(axis=1)))
        else:
            bandwidth = float(max(hi - lo)) / 8.0
    bandwidth = max(bandwidth, 1e-6)

    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    field = np.zeros_like(gx)
    for (px, py), weight in zip(P, w):
        d2 = (gx - px) ** 2 + (gy - py) ** 2
        field += weight * np.exp(-d2 / (2.0 * bandwidth ** 2))

    peak = float(field.max()) or 1.0
    cells = [[i, j, round(float(field[i, j] / peak), 4)]
             for i in range(size) for j in range(size)]
    return {
        "x": [round(float(v), 4) for v in xs],
        "y": [round(float(v), 4) for v in ys],
        "cells": cells,
        "max": round(peak, 3),
    }


_communities = communities
