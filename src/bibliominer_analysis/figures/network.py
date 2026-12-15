"""Drawing a bibliometric network with matplotlib.

The positions come from `networks.analysis.layout` (MDS on shortest paths),
so the same data give the same map. A disc's area carries a computed
quantity (its weight, or a centrality), its colour its community; a node
without a community is grey.
"""

from __future__ import annotations

import functools
import io
from typing import Any, Dict, List, Optional

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ..networks.analysis import layout as compute_layout
from .palette import RENDER_RC, categorical, chrome, fitted_size, no_timestamp

__all__ = ["render_network", "NetworkFigureError"]

_FORMATS = {"png", "jpg", "svg", "pdf"}
_MPL_FORMAT = {"jpg": "jpeg"}

#: Bounds of the disc area, in points²: smaller discs vanish, larger ones
#: hide their neighbours.
_MIN_AREA, _MAX_AREA = 30.0, 700.0

#: Groups named in the legend; the following ones are summed up in one line.
_LEGEND_MAX = 10


class NetworkFigureError(ValueError):
    """The network cannot be drawn, and the figure says why."""


def _node_areas(nodes: List[Dict[str, Any]], size_by: str) -> List[float]:
    """Area of each disc, proportional to the requested quantity (the area,
    not the radius, is what the eye compares). Equal values give equal discs.
    """
    # Without the requested quantity (``weight`` comes from `annotate`), size by occurrences.
    if not any(node.get(size_by) is not None for node in nodes):
        size_by = "occurrences"
    values = [float(node.get(size_by) or 0.0) for node in nodes]
    low, high = min(values), max(values)
    if high <= low:
        return [(_MIN_AREA + _MAX_AREA) / 2] * len(values)
    span = high - low
    return [_MIN_AREA + (value - low) / span * (_MAX_AREA - _MIN_AREA)
            for value in values]


def _node_colours(nodes: List[Dict[str, Any]], palette: List[str],
                  neutral: str) -> List[str]:
    """One colour per community, from the community number set by `annotate`,
    so that the same groups keep their colour between drawings.
    """
    out: List[str] = []
    for node in nodes:
        community = node.get("community")
        if community is None:
            out.append(neutral)
        else:
            out.append(palette[int(community) % len(palette)])
    return out


def _draw_edges(ax, edges, positions, colour, n_nodes: int) -> None:
    """The links, under the nodes, their width following their weight. Beyond
    three links per node the weak links fade, so that the nodes stay visible.
    """
    weights = [float(edge.get("weight") or 0.0) for edge in edges]
    heaviest = max(weights) if weights else 0.0
    if heaviest <= 0:
        heaviest = 1.0
    floor = min(0.15, max(0.04, 0.15 * 3 * n_nodes / max(len(edges), 1)))

    for edge, weight in zip(edges, weights):
        source, target = str(edge.get("source")), str(edge.get("target"))
        if source not in positions or target not in positions:
            continue
        share = weight / heaviest
        ax.plot([positions[source][0], positions[target][0]],
                [positions[source][1], positions[target][1]],
                color=colour, zorder=1,
                linewidth=0.3 + 1.7 * share,
                alpha=floor + (0.6 - floor) * share)


def _draw_arrows(ax, edges, positions, radius_of, colour) -> None:
    """Directed links: an arrow from the citing to the cited node, stopping at
    the edge of its disc."""
    for edge in edges:
        source, target = str(edge.get("source")), str(edge.get("target"))
        if source not in positions or target not in positions:
            continue
        ax.annotate("", xy=positions[target], xytext=positions[source], zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=0.8,
                                    alpha=0.7, mutation_scale=9,
                                    shrinkA=radius_of.get(source, 0.0),
                                    shrinkB=radius_of.get(target, 0.0) + 1.0))


def chronological_layout(graph: Dict[str, Any]) -> Dict[str, List[float]]:
    """Garfield's historiograph: each document at its year on the horizontal
    axis; the documents of one year stacked around the axis, the most locally
    cited in the middle. A document without a year goes before the first."""
    nodes = list(graph.get("nodes") or [])
    years = [n.get("year") for n in nodes if n.get("year") is not None]
    first = min(years) - 1 if years else 0
    by_year: Dict[Any, list] = {}
    for n in nodes:
        by_year.setdefault(n.get("year") if n.get("year") is not None else first, []).append(n)
    coords: Dict[str, List[float]] = {}
    for year, group in by_year.items():
        group.sort(key=lambda n: (-float(n.get("local_citations") or 0), str(n["id"])))
        for k, n in enumerate(group):
            # 0, 1, -1, 2, -2...: the most cited on the axis line.
            offset = (k + 1) // 2 * (1 if k % 2 else -1)
            coords[str(n["id"])] = [float(year), 0.8 * offset]
    return coords


def _place_labels(fig, ax, nodes, areas, positions, colour, limit: int,
                  chars: int = 28) -> None:
    """Names the largest nodes, each on the first side (right, left, above, below) where
    its text touches neither a name already written nor the disc of another node; a name
    with no free side is left out. The rendered text boxes are measured, not estimated
    (the rule of `networks.analysis.label_layout`).
    """
    ranked = sorted(zip(nodes, areas),
                    key=lambda pair: (-pair[1], str(pair[0].get("id"))))[:limit]
    fig.canvas.draw()                       # a rendering is needed to measure
    renderer = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72.0

    # Every disc, in display pixels: centre and radius.
    discs = []
    for node, area in zip(nodes, areas):
        cx, cy = ax.transData.transform(positions[str(node["id"])])
        discs.append((str(node["id"]), cx, cy, (area ** 0.5) / 2 * px_per_pt))

    def hits_disc(box, own: str) -> bool:
        for node_id, cx, cy, r in discs:
            if node_id == own:
                continue
            nx_ = min(max(cx, box.x0), box.x1)
            ny_ = min(max(cy, box.y0), box.y1)
            if (cx - nx_) ** 2 + (cy - ny_) ** 2 < r * r:
                return True
        return False

    kept = []
    for node, area in ranked:
        node_id = str(node["id"])
        x, y = positions[node_id]
        # The offset follows the disc's radius.
        off = (area ** 0.5) / 2 + 3.5
        text = ax.annotate(
            short_label(node.get("label") or node_id, chars), (x, y),
            xytext=(off, 0), zorder=4, fontsize=7.5, color=colour,
            textcoords="offset points")
        for xytext, ha, va in (((off, 0), "left", "center"), ((-off, 0), "right", "center"),
                               ((0, off), "center", "bottom"), ((0, -off), "center", "top")):
            text.set_position(xytext)
            text.set_ha(ha)
            text.set_va(va)
            box = text.get_window_extent(renderer=renderer).expanded(1.03, 1.15)
            if not any(box.overlaps(other) for other in kept) and not hits_disc(box, node_id):
                kept.append(box)
                break
        else:
            text.remove()                   # no free side: it would hide another name


def short_label(label: Any, limit: int = 28) -> str:
    """The on-screen label of a node, cut at ``limit`` characters with "…"
    (``limit=0``: never cut). A co-cited reference keeps its author and year
    ("Ana Varela (2015)"); a final "(year)" is always kept:
    "Baboo Lesh Gowreesu… (2013)".
    """
    import re
    from .palette import printable
    text = printable(label).strip()
    if " · " in text:
        text = text.split(" · ", 1)[0].strip()
    if limit <= 0 or len(text) <= limit:
        return text
    year = re.search(r"\s*\(\d{4}[a-z]?\)$", text)
    if year and limit - len(year.group(0)) >= 6:
        head = text[: year.start()]
        room = limit - len(year.group(0)) - 1
        return head[:room].rstrip() + "…" + year.group(0)
    return text[: limit - 1].rstrip() + "…"


def _below_axis(ax) -> float:
    """The height, in axes units, just under the year axis and its title."""
    ax.figure.canvas.draw()
    box = ax.xaxis.get_tightbbox(ax.figure.canvas.get_renderer())
    return ax.transAxes.inverted().transform((0, box.y0))[1] - 0.02 if box else -0.12


def _add_community_legend(ax, nodes, palette, skin, below_axis: bool = False) -> None:
    """A legend of the communities, when there is more than one."""
    from matplotlib.lines import Line2D

    counts: Dict[int, int] = {}
    names: Dict[int, str] = {}
    for node in nodes:
        community = node.get("community")
        if community is not None:
            counts[int(community)] = counts.get(int(community), 0) + 1
            if node.get("community_label"):
                names.setdefault(int(community), str(node["community_label"]))
    if len(counts) < 2:
        return

    # The ten largest groups are named; the others are summed up in one legend line.
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    shown, rest = sorted(ranked[:_LEGEND_MAX]), ranked[_LEGEND_MAX:]
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=7,
               markerfacecolor=palette[community % len(palette)],
               markeredgecolor=skin["surface"],
               label=(f"{community} · {short_label(names[community], 24)} · {size} nodes"
                      if community in names else f"Cluster {community} · {size} nodes"))
        for community, size in shown
    ]
    if rest:
        handles.append(Line2D([], [], linestyle="none", label=(
            f"+ {len(rest)} smaller clusters · {sum(s for _, s in rest)} nodes")))
    # Below the map, so that it covers no node.
    legend = ax.legend(handles=handles, loc="upper left",
                       bbox_to_anchor=(0, _below_axis(ax) if below_axis else -0.02),
                       # About 2.6 inches a column: a single-column figure keeps its width.
                       ncol=min(len(handles), 4, max(1, int(ax.figure.get_figwidth() // 2.6))),
                       frameon=False, fontsize=7.5,
                       handletextpad=0.4, columnspacing=1.6)
    for text in legend.get_texts():
        text.set_color(skin["text_secondary"])


def _fit_margins(fig, ax, areas) -> None:
    """Widens the frame so that the largest disc fits: its radius, in points,
    is converted to data units from the axes' real size.
    """
    fig.canvas.draw()
    box = ax.get_window_extent()
    side_pt = min(box.width, box.height) * 72.0 / fig.dpi
    radius_pt = (max(areas) ** 0.5) / 2 if areas else 0.0
    ax.margins(0.06 + (radius_pt / side_pt if side_pt > 0 else 0.08))


def _min_aspect(ax, points: List[List[float]], ratio: float = 0.6) -> None:
    """Nodes on a line (three countries in a star) would give a strip a few
    pixels high: the drawn extent spans, on each side, at least `ratio` of the
    other (an invisible segment widens it before the margins are fitted)."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    cx, cy = (max(xs) + min(xs)) / 2.0, (max(ys) + min(ys)) / 2.0
    if w <= 0 and h <= 0:
        return
    if h < ratio * w:
        ax.plot([cx, cx], [cy - ratio * w / 2.0, cy + ratio * w / 2.0], alpha=0)
    elif w < ratio * h:
        ax.plot([cx - ratio * h / 2.0, cx + ratio * h / 2.0], [cy, cy], alpha=0)


def _in_render_rc(func):
    """Applies `RENDER_RC` for the duration of the rendering, and restores it
    untouched afterwards."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with matplotlib.rc_context(RENDER_RC):
            return func(*args, **kwargs)
    return wrapper


@_in_render_rc
def render_network(
    graph: Dict[str, Any],
    *,
    coords: Optional[Dict[str, List[float]]] = None,
    size_by: str = "weight",
    label_top: int = 15,
    label_chars: int = 28,
    title: str = "",
    fmt: str = "png",
    mode: str = "light",
    width: float = 9.0,
    height: float = 7.0,
    dpi: int = 200,
    directed: bool = False,
    year_axis: bool = False,
) -> bytes:
    """Draws a network and returns the image's bytes.

    ``graph``: the network from `networks.build`, annotated by
    `networks.analysis.annotate` for communities. ``coords``: the positions,
    computed by MDS if not given. ``size_by``: what the disc size carries,
    ``weight`` or a key set by `annotate` (``pagerank``, ``betweenness``...).
    ``label_top``: how many of the largest nodes are labelled. ``label_chars``:
    longest label in characters, 0 for full labels (a final "(year)" is kept).
    ``directed``: arrows from source to target. ``year_axis``: the horizontal
    coordinate is a year, and the axis shows it (`chronological_layout`).

    Raises `NetworkFigureError` on an empty network.
    """
    nodes = list(graph.get("nodes") or [])
    edges = list(graph.get("edges") or [])
    if not nodes:
        raise NetworkFigureError("Empty network: nothing to draw.")
    if fmt not in _FORMATS:
        raise NetworkFigureError(
            f"Unsupported format '{fmt}'. Use one of {sorted(_FORMATS)}.")

    # Communities computed when the network has none, so the map shows its groups.
    if not any(node.get("community") is not None for node in nodes):
        from ..networks.analysis import annotate
        graph = annotate({"nodes": nodes, "edges": edges})
        nodes = list(graph.get("nodes") or [])

    positions = coords if coords else compute_layout(graph)
    placed = [node for node in nodes if str(node.get("id")) in positions]
    if not placed:
        raise NetworkFigureError(
            "No node could be placed: the layout returned no coordinates.")

    skin = chrome(mode)
    palette = categorical(mode)

    # A `Figure` with its Agg canvas, never `pyplot`: no window, and the user's
    # backend is left alone.
    fig = Figure(figsize=fitted_size(width, height), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    fig.patch.set_facecolor(skin["surface"])
    ax.set_facecolor(skin["surface"])

    areas = _node_areas(placed, size_by)
    if edges and directed:
        radius_of = {str(node["id"]): (area ** 0.5) / 2 for node, area in zip(placed, areas)}
        _draw_arrows(ax, edges, positions, radius_of, skin["muted"])
    elif edges:
        _draw_edges(ax, edges, positions, skin["muted"], len(placed))

    ax.scatter([positions[str(node["id"])][0] for node in placed],
               [positions[str(node["id"])][1] for node in placed],
               s=areas, c=_node_colours(placed, palette, skin["muted"]),
               zorder=2, edgecolors=skin["surface"], linewidths=0.8)

    # Equal aspect, the frame shrunk rather than the data stretched; `bbox_inches="tight"`
    # crops the white space.
    ax.set_aspect("equal", adjustable="box")

    if title:
        ax.set_title(title, fontsize=11, color=skin["text_primary"],
                     loc="left", pad=12)

    # No axes: MDS coordinates have no unit; a chronology keeps its years.
    ax.set_yticks([])
    for name, side in ax.spines.items():
        side.set_visible(year_axis and name == "bottom")
    if year_axis:
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.tick_params(axis="x", labelsize=8, colors=skin["text_secondary"])
        ax.spines["bottom"].set_color(skin["muted"])
        ax.set_xlabel("Year", fontsize=9, color=skin["text_secondary"])
    else:
        ax.set_xticks([])
    # A chronology is wide by nature: a lower floor, or the documents sit in a
    # band of empty space.
    _min_aspect(ax, [positions[str(node["id"])] for node in placed],
                ratio=0.35 if year_axis else 0.6)
    _fit_margins(fig, ax, areas)

    if label_top > 0:
        _place_labels(fig, ax, placed, areas, positions, skin["text_primary"],
                      label_top, label_chars)

    _add_community_legend(ax, placed, palette, skin, below_axis=year_axis)

    buffer = io.BytesIO()
    fig.savefig(buffer, format=_MPL_FORMAT.get(fmt, fmt),
                facecolor=fig.get_facecolor(), bbox_inches="tight",
                **no_timestamp(fmt))
    return buffer.getvalue()
