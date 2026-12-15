"""Tie-breaks that never depend on chance.

Python randomises the order of strings in a ``set`` between runs, so a tie
broken by that order can change a result. Here ties are always broken the
same way: most frequent first, then alphabetical order.
"""

from __future__ import annotations

from typing import Any, Dict, Hashable, Iterable, List, Mapping, Optional, Set, Tuple


def top_by_count(counts: Mapping[Hashable, float],
                 n: Optional[int] = None) -> List[Tuple[Hashable, float]]:
    """``Counter.most_common`` without its tie-break by insertion order."""
    items = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return items if n is None else items[:n]


def ordered_graph(nodes: Iterable[Dict[str, Any]], edges: Iterable[Dict[str, Any]],
                  node_attrs: bool = True):
    """A networkx graph built in a fixed order (sorted nodes, then edges).

    Louvain and greedy modularity depend on the node order: with the same seed,
    another order gives other clusters.
    """
    import networkx as nx

    G = nx.Graph()
    for node in sorted(nodes, key=lambda n: str(n["id"])):
        attrs = {k: v for k, v in node.items() if k != "id"} if node_attrs else {}
        G.add_node(node["id"], **attrs)
    for e in sorted(edges, key=lambda e: (str(e["source"]), str(e["target"]))):
        w = float(e.get("weight", 1))
        # A directed network (A cites B, B cites A) gives two links for one pair:
        # their weights add up instead of the second replacing the first.
        if G.has_edge(e["source"], e["target"]):
            w += G[e["source"]][e["target"]]["weight"]
        G.add_edge(e["source"], e["target"], weight=w)
    return G


def ordered_communities(groups: Iterable[Iterable[Hashable]]) -> List[Set[Hashable]]:
    """The largest cluster first; at equal size, by its members."""
    return sorted((set(g) for g in groups),
                  key=lambda g: (-len(g), sorted(str(m) for m in g)))
