"""A network as a file: GraphML or GEXF, two open formats.

- every node: its label, weight (``occurrences``), degree, community and
  centralities when computed, and position on the package's map (``x``,
  ``y``);
- every link: its weight (and its raw co-occurrence count once normalised).

GEXF also carries the drawing (``viz``): the positions, sizes and community
colours of the package's figure.
"""

from __future__ import annotations

import io
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional, Union

__all__ = ["FORMATS", "to_networkx", "network_bytes", "write_network"]

FORMATS = ("graphml", "gexf")

#: GEXF positions: the package's coordinates (about -1..1) scaled to hundreds.
_GEXF_SCALE = 500.0


#: Characters XML 1.0 refuses (control characters other than tab and line
#: breaks): one in a label would make the whole file unreadable.
_NOT_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _xml_text(value: Any) -> str:
    return _NOT_XML.sub(" ", str(value))


def _scalar(value: Any):
    """A value both formats accept: text, integer, real, boolean; None for
    what they cannot carry (lists, missing values)."""
    if value is None or isinstance(value, (list, tuple, dict, set)):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return None if math.isnan(value) else float(value)
    try:
        import numpy as np
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return None if math.isnan(float(value)) else float(value)
        if isinstance(value, np.bool_):
            return bool(value)
    except ImportError:  # pragma: no cover
        pass
    return _xml_text(value)


def _one_type_per_attribute(items) -> None:
    """Both formats declare one type per attribute: an attribute holding a real
    anywhere ("degree" 2.5 under fractional counting) is written as a real
    everywhere, its integers included."""
    real = {k for d in items for k, v in d.items() if isinstance(v, float)}
    for d in items:
        for k in real & d.keys():
            v = d[k]
            if isinstance(v, int) and not isinstance(v, bool):
                d[k] = float(v)


def _prepared(graph: Dict[str, Any]) -> Dict[str, Any]:
    """The network with communities and positions: those of the package's
    figure (`render_network`), computed if it does not carry them yet."""
    from .analysis import annotate, attach_layout
    nodes = graph.get("nodes") or []
    if nodes and not any(n.get("community") is not None for n in nodes):
        graph = annotate(graph)
    if graph.get("nodes") and not all("x" in n and "y" in n for n in graph["nodes"]):
        graph = attach_layout(graph)
    return graph


def to_networkx(graph: Dict[str, Any], directed: Optional[bool] = None):
    """The network as a networkx graph, every attribute a plain value."""
    import networkx as nx
    if directed is None:
        directed = bool(graph.get("directed"))
    G = nx.DiGraph() if directed else nx.Graph()
    for key in ("normalization",):
        if graph.get(key) is not None:
            G.graph[key] = str(graph[key])
    for node in graph.get("nodes") or []:
        attrs = {}
        for k, v in node.items():
            if k == "id":
                continue
            v = _scalar(v)
            if v is not None:
                attrs[k] = v
        attrs.setdefault("label", _xml_text(node.get("id")))
        G.add_node(_xml_text(node["id"]), **attrs)
    for edge in graph.get("edges") or []:
        attrs = {k: _scalar(v) for k, v in edge.items() if k not in ("source", "target")}
        G.add_edge(_xml_text(edge["source"]), _xml_text(edge["target"]),
                   **{k: v for k, v in attrs.items() if v is not None})
    _one_type_per_attribute([d for _, d in G.nodes(data=True)])
    _one_type_per_attribute([d for _, _, d in G.edges(data=True)])
    return G


def _with_viz(G, graph: Dict[str, Any]) -> None:
    """GEXF drawing: position, size and colour of every node, as on the
    package's figure."""
    from ..figures.network import _node_areas
    from ..figures.palette import categorical
    from matplotlib.colors import to_rgb
    nodes = graph.get("nodes") or []
    areas = dict(zip((_xml_text(n["id"]) for n in nodes), _node_areas(nodes, "weight")))
    palette = categorical("light")
    for node in nodes:
        nid = _xml_text(node["id"])
        viz: Dict[str, Any] = {"size": round(math.sqrt(areas.get(nid, 30.0)), 2)}
        if "x" in node and "y" in node:
            viz["position"] = {"x": float(node["x"]) * _GEXF_SCALE,
                               "y": float(node["y"]) * _GEXF_SCALE, "z": 0.0}
        community = node.get("community")
        colour = palette[int(community) % len(palette)] if community else "#9aa0a6"
        r, g, b = (int(round(255 * c)) for c in to_rgb(colour))
        viz["color"] = {"r": r, "g": g, "b": b, "a": 1.0}
        G.nodes[nid]["viz"] = viz


def network_bytes(graph: Dict[str, Any], fmt: str = "graphml",
                  directed: Optional[bool] = None) -> bytes:
    """The file's bytes: ``fmt`` "graphml" or "gexf"."""
    import networkx as nx
    fmt = str(fmt).lower().lstrip(".")
    if fmt not in FORMATS:
        raise ValueError(f"unknown network format {fmt!r}: use {', '.join(FORMATS)}")
    if not graph.get("nodes"):
        raise ValueError("empty network: nothing to write")
    graph = _prepared(graph)
    G = to_networkx(graph, directed)
    buffer = io.BytesIO()
    if fmt == "gexf":
        _with_viz(G, graph)
        nx.write_gexf(G, buffer, version="1.2draft")
    else:
        nx.write_graphml(G, buffer)
    return buffer.getvalue()


def write_network(graph: Dict[str, Any], path: Union[str, Path, None] = None,
                  fmt: Optional[str] = None, directed: Optional[bool] = None) -> bytes:
    """Writes the network to ``path`` (format from its extension, or
    ``fmt``) and returns the bytes."""
    if fmt is None:
        fmt = Path(path).suffix.lstrip(".") if path is not None else "graphml"
    data = network_bytes(graph, fmt, directed)
    if path is not None:
        Path(path).write_bytes(data)
    return data
