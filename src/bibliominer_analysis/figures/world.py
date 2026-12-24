"""World maps: a country map (choropleth) and a map of collaborations.

The base map is the interface's (`world-atlas` countries-110m, Natural
Earth, ISC licence in ``data_ref``), decoded here from its TopoJSON and drawn
in equirectangular projection. Corpus names ("Russian Federation", "Viet
Nam") are turned into base-map names by `atlas_name` (see `io.countries`).
"""

from __future__ import annotations

import io
import math
from typing import Dict, Iterable, List, Optional, Tuple

from ..io.countries import (ATLAS_ALIASES, _atlas, _key, atlas_name, centroids,  # noqa: F401
                            is_country, position)
from .palette import fitted_size, in_render_rc, no_timestamp, render_rc

#: Colour of the countries beyond the eight hues of the palette.
_OTHER = "#9aa0a6"


def _locate(country: object) -> Optional[Tuple[str, Tuple[float, float], bool]]:
    """(key, position, is-a-point) of a country: its territory on the base map,
    or a point at its capital if it is too small to appear on it."""
    name = atlas_name(country)
    if name:
        return name, centroids()[name], False
    where = position(country)
    if where:
        return "point:" + _key(country), where, True
    return None


def _base(ax, fills: Dict[str, str], empty: str, edge: str) -> None:
    from matplotlib.collections import PolyCollection
    shapes, _ = _atlas()
    polys, colors = [], []
    for name, rings in shapes.items():
        if name == "Antarctica":
            continue
        for r in rings:
            polys.append(r)
            colors.append(fills.get(name, empty))
    ax.add_collection(PolyCollection(polys, facecolors=colors, edgecolors=edge,
                                     linewidths=0.3))
    ax.set_xlim(-170, 190)
    ax.set_ylim(-58, 85)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


class _Countries:
    """The countries of a map, sorted: key (base-map name, or "point:..." for a
    small country), cumulative value, displayed name, position."""

    def __init__(self, values: Dict[str, float]):
        self.value: Dict[str, float] = {}
        self.shown: Dict[str, str] = {}
        self.where: Dict[str, Tuple[float, float]] = {}
        self.dots = set()
        self.missing: List[str] = []
        for country, value in values.items():
            self.add(country, value)

    def add(self, country: object, value: object) -> None:
        found = _locate(country)
        if found is None:
            self.missing.append(str(country))
            return
        k, xy, is_dot = found
        self.value[k] = self.value.get(k, 0.0) + float(value or 0)
        self.shown.setdefault(k, str(country))
        self.where[k] = xy
        if is_dot:
            self.dots.add(k)

    @property
    def top(self) -> float:
        return max(self.value.values(), default=1.0) or 1.0

    def ranked(self) -> List[Tuple[str, float]]:
        return sorted(self.value.items(), key=lambda kv: (-kv[1], kv[0]))


def _tint(color: str) -> str:
    from matplotlib import colors as mcolors
    r, g, b = mcolors.to_rgb(color)
    return mcolors.to_hex((0.8 * r + 0.2, 0.8 * g + 0.2, 0.8 * b + 0.2))


def _arc(ax, start: Tuple[float, float], end: Tuple[float, float], width: float) -> None:
    """An arc rather than a segment, so that overlapping links stay distinct; in
    a neutral colour, since colour stands for the countries."""
    (x0, y0), (x1, y1) = start, end
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2 + 0.15 * abs(x1 - x0)
    steps = [i / 30 for i in range(31)]
    xs = [(1 - s) ** 2 * x0 + 2 * (1 - s) * s * mx + s ** 2 * x1 for s in steps]
    ys = [(1 - s) ** 2 * y0 + 2 * (1 - s) * s * my + s ** 2 * y1 for s in steps]
    ax.plot(xs, ys, color="#6b7280", alpha=0.45, linewidth=width, zorder=3)


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.1f}"


#: The scales of a country map.
SCALES = ("linear", "log", "classes")


def class_breaks(values: Iterable[float], classes: int = 5) -> List[float]:
    """Upper bounds of ``classes`` classes holding about as many countries
    each (quantiles), the last one the maximum. Ties merge classes: ten
    countries with 1 document make one class, not three."""
    import numpy as np
    vals = sorted(float(v) for v in values)
    if not vals:
        return []
    classes = max(2, int(classes))
    integer = all(v.is_integer() for v in vals)
    bounds = []
    for i in range(1, classes):
        q = float(np.quantile(vals, i / classes))
        q = float(math.ceil(q)) if integer else round(q, 2)
        if q < vals[-1] and (not bounds or q > bounds[-1]):
            bounds.append(q)
    return bounds + [vals[-1]]


def _class_labels(bounds: List[float], low: float) -> List[str]:
    integer = all(float(b).is_integer() for b in bounds) and float(low).is_integer()
    out, start = [], low
    for b in bounds:
        if integer:
            out.append(_fmt(start) if start == b else f"{_fmt(start)}–{_fmt(b)}")
            start = b + 1
        else:
            out.append(f"{_fmt(start)}–{_fmt(b)}")
            start = b
    return out


def _choropleth(fig, ax, countries: _Countries, value_label: str,
                scale: str = "linear", classes: int = 5) -> None:
    """Country map in a single hue, from light to dark.

    ``scale``: "linear" (the value), "log" (orders of magnitude, so that one
    large country does not flatten the others) or "classes" (``classes``
    classes of about as many countries each).
    """
    import matplotlib
    from matplotlib import cm, colors as mcolors
    if scale not in SCALES:
        raise ValueError(f"unknown scale {scale!r}: use {', '.join(SCALES)}")
    cmap = matplotlib.colormaps["Blues"]
    top = countries.top
    values = countries.value
    if scale == "classes":
        positive = [v for v in values.values() if v > 0] or [0.0]
        bounds = class_breaks(positive, classes)
        steps = [0.25 + 0.75 * i / max(len(bounds) - 1, 1) for i in range(len(bounds))]
        shade = [mcolors.to_hex(cmap(x)) for x in steps]

        def colour(v: float) -> str:
            for b, c in zip(bounds, shade):
                if v <= b:
                    return c
            return shade[-1]
        fills = {k: colour(v) for k, v in values.items()}
    elif scale == "log":
        low = min((v for v in values.values() if v > 0), default=1.0)
        norm = mcolors.LogNorm(vmin=min(low, top), vmax=max(top, low * 1.0001))
        fills = {k: mcolors.to_hex(cmap(0.15 + 0.85 * float(norm(max(v, low)))))
                 for k, v in values.items()}
    else:
        norm = mcolors.Normalize(vmin=0, vmax=top)
        fills = {k: mcolors.to_hex(cmap(0.15 + 0.85 * v / top)) for k, v in values.items()}
    _base(ax, fills, "#eceef1", "#ffffff")
    for k in countries.dots:
        ax.scatter([countries.where[k][0]], [countries.where[k][1]], s=36, color=fills[k],
                   edgecolors="#5f6368", linewidths=0.6, zorder=4)
    if scale == "classes":
        from matplotlib.patches import Patch
        low = min((v for v in values.values() if v > 0), default=0.0)
        handles = [Patch(facecolor=c, edgecolor="#c3c7cd", label=label)
                   for c, label in zip(shade, _class_labels(bounds, low))]
        legend = ax.legend(handles=handles, title=value_label, loc="lower left",
                           frameon=False, fontsize=8, title_fontsize=8.5)
        legend.get_title().set_color("#5f6368")
    else:
        # The colour bar spans the same 15 %-100 % of the colour map as the
        # countries, so that a tick reads the colour it sits beside.
        trimmed = mcolors.LinearSegmentedColormap.from_list(
            "blues_trimmed", [cmap(0.15 + 0.85 * i / 255) for i in range(256)])
        bar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=trimmed),
                           ax=ax, fraction=0.025, pad=0.01)
        bar.set_label(value_label + (" (log scale)" if scale == "log" else ""))
        if scale == "log":
            from matplotlib.ticker import FuncFormatter
            bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _fmt(v)))
    if countries.missing:
        fig.text(0.01, 0.01, _missing_label(sorted(countries.missing)),
                 fontsize=7, color="#5f6368")


def _collaboration(ax, countries: _Countries, links: List[Tuple[str, str, float]],
                   value_label: str) -> None:
    """Collaboration map: one colour per country, named in the legend below the
    map. Beyond the palette's eight hues, countries share the "Other" grey.
    """
    from .palette import categorical
    palette = categorical("light")
    ranked = countries.ranked()
    colour = {k: palette[i] if i < len(palette) else _OTHER for i, (k, _) in enumerate(ranked)}
    _base(ax, {k: (_tint(colour[k]) if colour[k] != _OTHER else "#c3c7cd")
               for k in countries.value if k not in countries.dots}, "#eceef1", "#ffffff")
    for k in countries.dots:
        ax.scatter([countries.where[k][0]], [countries.where[k][1]], s=30, color=colour[k],
                   edgecolors="white", linewidths=0.6, zorder=5)

    placed = []
    for a, b, w in links:
        start, end = _locate(a), _locate(b)
        if start and end and start[0] != end[0]:
            placed.append((start[1], end[1], float(w)))
    wmax = max((w for _, _, w in placed), default=1.0) or 1.0
    for start, end, w in sorted(placed, key=lambda arc: arc[2]):
        _arc(ax, start, end, 0.6 + 3.4 * w / wmax)
    _legend(ax, countries, ranked, colour, len(palette), value_label)


def _legend(ax, countries: _Countries, ranked: List[Tuple[str, float]],
            colour: Dict[str, str], n_colours: int, value_label: str) -> None:
    import textwrap
    from matplotlib.lines import Line2D
    square = dict(marker="s", linestyle="none", markersize=9)
    handles = [Line2D([], [], markerfacecolor=_tint(colour[k]), markeredgecolor=colour[k],
                      label=f"{countries.shown[k]} ({_fmt(v)})", **square)
               for k, v in ranked[:n_colours]]
    others = ranked[n_colours:]
    # The grey countries are counted, not named: named one by one, they took more room than the
    # map on a large corpus. The table lists them.
    if others:
        handles.append(Line2D([], [], markerfacecolor="#c3c7cd", markeredgecolor=_OTHER,
                              label=_other_label(len(others)), **square))
    if countries.missing:
        handles.append(Line2D([], [], linestyle="none",
                              label=_missing_label(sorted(countries.missing))))
    legend = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
                       ncol=4, frameon=False, fontsize=8, handletextpad=0.3,
                       columnspacing=1.4, title_fontsize=8,
                       title=f"Colour: country ({value_label.lower()}) · "
                             "arc: co-authored documents, thicker = more")
    legend.get_title().set_color("#5f6368")
    for text in legend.get_texts():
        text.set_color("#1f2328")
        if len(text.get_text()) > 90:
            text.set_text(chr(10).join(textwrap.wrap(text.get_text(), 90)))


def _other_label(n: int) -> str:
    return f"Other: {n} {'country' if n == 1 else 'countries'}"


def _missing_label(names: List[str], shown: int = 5) -> str:
    """The names a map cannot place, the first few of them."""
    text = "Not a recognised country: " + ", ".join(names[:shown])
    return text + (f" and {len(names) - shown} more" if len(names) > shown else "")


@in_render_rc
def render_world_map(values: Dict[str, float], value_label: str = "Documents",
                     links: Optional[Iterable[Tuple[str, str, float]]] = None,
                     fmt: str = "png", dpi: int = 200, scale: str = "linear",
                     classes: int = 5) -> bytes:
    """World map.

    ``values``: {corpus country -> value}. Without ``links``, a country map:
    each country coloured by its value, light grey when absent. With ``links``,
    triples (country, country, weight), a collaboration map: one colour per
    country and an arc per pair, thicker as the weight grows. ``scale`` (country
    map): "linear", "log" or "classes", see `_choropleth`.

    A country too small for the base map (Singapore, Bahrain, Malta...) is a
    point at its capital; a name that is not a known country is listed below
    the map.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    countries = _Countries(values)
    fig, ax = plt.subplots(figsize=fitted_size(11, 5.6), dpi=dpi)
    fig.patch.set_facecolor("white")
    if links is None:
        _choropleth(fig, ax, countries, value_label, scale, classes)
    else:
        _collaboration(ax, countries, list(links), value_label)
    buf = io.BytesIO()
    # Seed of the SVG identifiers (`RENDER_RC`), so that the bytes do not change.
    with matplotlib.rc_context(render_rc()):
        fig.savefig(buf, format=fmt, bbox_inches="tight", facecolor="white",
                    **no_timestamp(fmt))
    plt.close(fig)
    return buf.getvalue()
