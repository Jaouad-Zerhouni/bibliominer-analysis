"""The interface charts that are not bars, lines or scatters: treemap, word
cloud, Sankey diagrams (three fields, thematic evolution), topics over time,
bursts, PRISMA flow, thematic map, dendrogram, density map, heatmap.

Each takes the result of its analysis and draws it with matplotlib, in the
palette of `render_figure`.
"""

from __future__ import annotations

import io
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .palette import (DIVERGING, SEQUENTIAL_BLUE, box_label, categorical, in_render_rc, render_rc,
                      fitted_size, no_timestamp, short_text, tick_label)

_INK = "#3b3f45"


def _figure(width: float, height: float, dpi: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=fitted_size(width, height), dpi=dpi)
    fig.patch.set_facecolor("white")
    return plt, fig, ax


def _bytes(plt, fig, fmt: str) -> bytes:
    """The figure's bytes, the same on every export: no date (`no_timestamp`)
    and SVG identifiers drawn from the fixed seed of `RENDER_RC`."""
    buf = io.BytesIO()
    with plt.rc_context(render_rc()):
        fig.savefig(buf, format=fmt, bbox_inches="tight", facecolor="white",
                    **no_timestamp(fmt))
    plt.close(fig)
    return buf.getvalue()


def _bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


# Treemap

def _squarify(values: Sequence[float]) -> List[Tuple[float, float, float, float]]:
    """Rectangles (x, y, w, h) of the squarified treemap (Bruls et al., 2000) in
    the unit square, in the order of the values (descending)."""
    total = float(sum(values)) or 1.0
    scaled = [v / total for v in values]
    x, y, w, h = 0.0, 0.0, 1.0, 1.0
    out: List[Tuple[float, float, float, float]] = []
    row: List[float] = []

    def worst(r: List[float], side: float) -> float:
        s = sum(r)
        return max(max(side * side * v / (s * s), (s * s) / (side * side * v)) for v in r)

    i = 0
    while i < len(scaled):
        side = min(w, h)
        v = scaled[i]
        if not row or worst(row + [v], side) <= worst(row, side):
            row.append(v)
            i += 1
            if i < len(scaled):
                continue
        s = sum(row)
        if w >= h:
            dx, cy = s / h, y
            for v_ in row:
                out.append((x, cy, dx, v_ / dx))
                cy += v_ / dx
            x, w = x + dx, w - dx
        else:
            dy, cx = s / w, x
            for v_ in row:
                out.append((cx, y, v_ / dy, dy))
                cx += v_ / dy
            y, h = y + dy, h - dy
        row = []
    return out


@in_render_rc
def render_treemap(table: pd.DataFrame, label: str = "keyword", value: str = "documents",
                   n: int = 60, fmt: str = "png", dpi: int = 200) -> bytes:
    """Treemap of a ranking (keywords by default): the area is the value."""
    t = table[[label, value]].dropna()
    t = t[t[value] > 0].sort_values(value, ascending=False, kind="stable").head(n)
    plt, fig, ax = _figure(10, 6, dpi)
    fw, fh = fig.get_size_inches()
    pal = categorical("light")
    from matplotlib.patches import Rectangle
    for i, ((rx, ry, rw, rh), name) in enumerate(zip(_squarify(list(t[value])), t[label])):
        ax.add_patch(Rectangle((rx, ry), rw, rh, facecolor=pal[i % len(pal)],
                               edgecolor="white", linewidth=2))
        if rw * rh > 0.004:
            # Wrapped inside its box, the font reduced before a word is cut.
            text, size = box_label(name, rw * fw * 0.88, rh * fh * 0.85,
                                   max(6, min(13, 6 * fw * min(rw, rh))))
            ax.text(rx + rw / 2, ry + rh / 2, text, ha="center", va="center",
                    fontsize=size, color="white", linespacing=1.05)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _bare(ax)
    return _bytes(plt, fig, fmt)


# Word cloud

@in_render_rc
def render_word_cloud(table: pd.DataFrame, label: str = "keyword", value: str = "documents",
                      n: int = 70, fmt: str = "png", dpi: int = 200) -> bytes:
    """Word cloud: the most frequent word in the centre, then in a spiral,
    without overlap; a word that finds no room is left out."""
    t = table[[label, value]].dropna().sort_values(value, ascending=False,
                                                   kind="stable").head(n)
    plt, fig, ax = _figure(10, 6, dpi)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    _bare(ax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    top = float(t[value].max() or 1)
    pal = categorical("light")
    placed: List[Tuple[float, float, float, float]] = []
    for i, (word, weight) in enumerate(zip(t[label], t[value])):
        text = ax.text(0, 0, str(word), fontsize=8 + 26 * (float(weight) / top) ** 0.7,
                       ha="center", va="center", color=pal[i % len(pal)])
        # The word's box is measured once, at the centre; each spiral position is an
        # offset from it (measuring at every try is slow).
        bb = text.get_window_extent(renderer)
        (bx0, by0), (bx1, by1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        for step in range(2500):
            angle, radius = step * 0.35, step * 0.0022
            cx, cy = radius * math.cos(angle), 0.7 * radius * math.sin(angle)
            x0, y0, x1, y1 = cx + bx0, cy + by0, cx + bx1, cy + by1
            box = (x0 - 0.01, y0 - 0.01, x1 + 0.01, y1 + 0.01)
            inside = x0 > -1 and x1 < 1 and y0 > -1 and y1 < 1
            if inside and all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]
                              for b in placed):
                text.set_position((cx, cy))
                placed.append(box)
                break
        else:
            text.remove()
    return _bytes(plt, fig, fmt)


# Sankey

def _sankey(ax, columns: List[List[str]], links: List[Tuple[str, str, float]],
            titles: List[str], weight: Optional[Dict[str, float]] = None,
            empty_note: Optional[str] = None) -> None:
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch, Rectangle
    out_w: Dict[str, float] = {}
    in_w: Dict[str, float] = {}
    for s, t, v in links:
        out_w[s] = out_w.get(s, 0) + v
        in_w[t] = in_w.get(t, 0) + v
    weight = weight or {}
    size = {n: max(out_w.get(n, 0), in_w.get(n, 0), weight.get(n, 0), 1e-9)
            for col in columns for n in col}
    gap = 0.02
    scale = min((1 - gap * (len(col) - 1)) / max(sum(size[n] for n in col), 1)
                for col in columns if col)
    # No node taller than half the plot: a lone theme per period stays a bar, not a wall.
    scale = min(scale, 0.5 / max(size.values()))
    pos: Dict[str, list] = {}
    for ci, col in enumerate(columns):
        y = 1.0
        for n in sorted(col, key=lambda n: -size[n]):
            hgt = size[n] * scale
            pos[n] = [ci, y - hgt, y, y, y]  # column, bottom, top, outgoing, incoming
            y -= hgt + gap
    pal = categorical("light")
    colour = {n: pal[i % len(pal)]
              for i, n in enumerate(sorted(columns[0], key=lambda n: -size[n]))}
    width = 0.06
    for s, t, v in sorted(links, key=lambda link: -link[2]):
        if s not in pos or t not in pos:
            continue
        hs, ht = pos[s], pos[t]
        h = v * scale
        x0, x1 = hs[0] + width, ht[0]
        y0, y1 = hs[3], ht[4]
        hs[3] -= h
        ht[4] -= h
        c = colour.get(s) or colour.get(t) or "#9aa0a6"
        colour.setdefault(t, c)
        xm = (x0 + x1) / 2
        verts = [(x0, y0), (xm, y0), (xm, y1), (x1, y1), (x1, y1 - h), (xm, y1 - h),
                 (xm, y0 - h), (x0, y0 - h), (x0, y0)]
        codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO,
                 MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MPath(verts, codes), facecolor=c, alpha=0.35,
                               edgecolor="none"))
    last = len(columns) - 1
    from matplotlib import patheffects
    halo = [patheffects.withStroke(linewidth=2.5, foreground="white")]
    for n, (ci, bottom, top, _, _) in pos.items():
        ax.add_patch(Rectangle((ci, bottom), width, top - bottom, facecolor=_INK))
        # The outer columns name their nodes outside, away from the flows; the
        # inner ones on a white outline over them.
        outside = ci in (0, last) and last > 0
        right = ci == last if outside else True
        ax.text(ci + width + 0.02 if right else ci - 0.02, (bottom + top) / 2,
                tick_label(n.split(": ", 1)[-1], 30, 2), fontsize=7, linespacing=1.05,
                ha="left" if right else "right", va="center", color=_INK,
                path_effects=None if outside else halo, zorder=4)
    for ci, title in enumerate(titles):
        ax.text(ci + width / 2, 1.04, title, ha="center", fontsize=9, weight="bold",
                color=_INK)
        if empty_note and ci < len(columns) and not columns[ci]:
            ax.text(ci + width / 2, 0.99, empty_note, ha="center", va="top", fontsize=7.5,
                    style="italic", color="#6b6f76", linespacing=1.2)
    ax.set_xlim(-0.6, last + 0.6)
    # When the height cap leaves the lower part empty, the figure loses that part
    # instead of showing a blank band.
    low = min(p[1] for p in pos.values()) if pos else 0.0
    if low > 0.1:
        ax.set_ylim(low - 0.04, 1.08)
        fig = ax.figure
        w, h = fig.get_size_inches()
        fig.set_size_inches(w, h * max((1.12 - low) / 1.10, 0.45))
    else:
        ax.set_ylim(-0.02, 1.08)
    _bare(ax)


@in_render_rc
def render_three_fields(links: pd.DataFrame,
                        titles: Sequence[str] = ("Authors", "Keywords", "Sources"),
                        fmt: str = "png", dpi: int = 200) -> bytes:
    """Three-field plot, from the result of `Corpus.three_fields`."""
    # A node is its column and its name ("Energies" can be a keyword and a journal);
    # the "column:" prefix is removed for display.
    first, second = links[links["depth"] == 0], links[links["depth"] == 1]
    def tag(col, names):
        return [f"{col}: {v}" for v in names]
    columns = [list(dict.fromkeys(tag(0, first["source"]))),
               list(dict.fromkeys(tag(1, first["target"]) + tag(1, second["source"]))),
               list(dict.fromkeys(tag(2, second["target"])))]
    flows = [(f"{d}: {s}", f"{d + 1}: {t}", v)
             for s, t, v, d in zip(links["source"], links["target"], links["value"],
                                   links["depth"].astype(int))]
    plt, fig, ax = _figure(11, 7, dpi)
    _sankey(ax, columns, flows, list(titles))
    return _bytes(plt, fig, fmt)


@in_render_rc
def render_thematic_evolution(evolution: Dict[str, Any], fmt: str = "png",
                              dpi: int = 200) -> bytes:
    """Thematic evolution, from the result of `Corpus.thematic_evolution`.
    A theme without a successor keeps the height of its occurrences."""
    periods = [p["label"] for p in evolution.get("periods", [])]
    nodes = pd.DataFrame(evolution.get("nodes", []))
    if nodes.empty:
        raise ValueError("thematic evolution without themes")
    columns = [list(nodes[nodes["period"] == p]["name"]) for p in periods]
    flows = [(f["source"], f["target"], f["value"]) for f in evolution.get("flows", [])]
    plt, fig, ax = _figure(11, 7, dpi)
    _sankey(ax, columns, flows, periods, dict(zip(nodes["name"], nodes["occurrences"])),
            empty_note="No theme:\ntoo few keywords\nshared by two\ndocuments")
    return _bytes(plt, fig, fmt)


# Topics over time

@in_render_rc
def render_trend_topics(table: pd.DataFrame, label: str = "keyword", fmt: str = "png",
                        dpi: int = 200) -> bytes:
    """Topics over time, from `Corpus.trend_topics` (or `text_trend`, with
    ``label="term"``): one row per term, a bar from its first to its third
    quartile year, a dot at its median year whose area follows its number of
    documents. The axis spans the corpus's years.
    """
    t = table.dropna(subset=["year_median"]).reset_index(drop=True)
    if t.empty:
        raise ValueError("topics over time without terms")
    from matplotlib.ticker import MaxNLocator
    from .palette import chrome, tick_label
    skin = chrome("light")
    base = categorical("light")[0]
    plt, fig, ax = _figure(8.4, max(3.2, 0.3 * len(t) + 1.3), dpi)
    q1 = [float(v) for v in t["year_q1"]]
    med = [float(v) for v in t["year_median"]]
    q3 = [float(v) for v in t["year_q3"]]
    docs = [float(v) for v in t["documents"]]
    top = max(docs) or 1.0
    rows = list(range(len(t)))
    ax.hlines(rows, q1, q3, color=base, alpha=0.35, linewidth=5, zorder=2,
              capstyle="round")
    ax.scatter(med, rows, s=[18 + 140 * d / top for d in docs], color=base, zorder=3,
               edgecolors="white", linewidths=1)
    lo, hi = min(q1), max(q3)
    for y, (end, d) in enumerate(zip(q3, docs)):
        ax.annotate(f"{int(d)}", (end, y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=7, color=skin["text_secondary"])
    ax.set_yticks(rows)
    ax.set_yticklabels([tick_label(v, 34, 2) for v in t[label]], fontsize=8)
    ax.invert_yaxis()                       # the oldest at the top
    ax.set_xlim(lo - 0.8, hi + 1.2)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Year (dot: median; bar: first to third quartile; number: documents)",
                  fontsize=8.5, color=skin["text_secondary"])
    ax.grid(axis="x", color=skin["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(skin["axis"])
    ax.tick_params(colors=skin["text_secondary"], labelsize=8)
    return _bytes(plt, fig, fmt)


# Bursts

@in_render_rc
def render_bursts(table: pd.DataFrame, span: Tuple[int, int], fmt: str = "png",
                  dpi: int = 200) -> bytes:
    """The strongest bursts, from `Corpus.bursts`: one row per burst, a thin
    bar over the corpus's years and a thick one over the burst years, with its
    strength and years beside it, ordered by start year."""
    t = table.sort_values(["start", "strength"], ascending=[True, False],
                          kind="stable").reset_index(drop=True)
    if t.empty:
        raise ValueError("bursts without any burst")
    from matplotlib.ticker import MaxNLocator
    from .palette import chrome, tick_label
    skin = chrome("light")
    hue = categorical("light")[7]
    lo, hi = int(span[0]), int(span[1])
    plt, fig, ax = _figure(7.2, max(3.0, 0.32 * len(t) + 1.4), dpi)
    rows = list(range(len(t)))
    ax.hlines(rows, lo - 0.45, hi + 0.45, color=skin["grid"], linewidth=3, zorder=1)
    ax.hlines(rows, t["start"] - 0.45, t["end"] + 0.45, color=hue, linewidth=6, zorder=2)
    for y, (strength, a, b) in enumerate(zip(t["strength"], t["start"], t["end"])):
        years = f"{a}" if a == b else f"{a}–{b}"
        ax.annotate(f"{strength:.2f}   {years}", (hi + 0.45, y), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=8.5,
                    color=skin["text_secondary"])
    ax.set_yticks(rows)
    ax.set_yticklabels([tick_label(v, 40, 2) for v in t["term"]], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(lo - 1, hi + 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Year (thick bar: burst; numbers: strength, burst years)", fontsize=9.5,
                  color=skin["text_secondary"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(skin["axis"])
    ax.tick_params(colors=skin["text_secondary"], labelsize=9, left=False)
    return _bytes(plt, fig, fmt)


# PRISMA

@in_render_rc
def render_prisma(flow: Dict[str, Any], fmt: str = "png", dpi: int = 200) -> bytes:
    """The PRISMA 2020 flow diagram, from `Corpus.prisma`: the main boxes in
    one column (identified, screened, assessed, included), the removals and
    exclusions beside them with their reasons, the phases named on the
    left."""
    import textwrap
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from .palette import chrome
    skin = chrome("light")
    band = categorical("light")[0]

    def n(v) -> str:
        return f"{int(v):,}"

    def lines(title: str, items: List[Tuple[str, int]] = ()) -> str:
        out = [title] + [f"{name} (n = {n(v)})" for name, v in items]
        return "\n".join(textwrap.fill(line, 46) for line in out)

    screening = [s for s in flow["steps"] if s["stage"] == "screening"]
    eligibility = [s for s in flow["steps"] if s["stage"] == "eligibility"]
    after_screening = screening[-1]["remaining"] if screening else flow["screened"]
    rows = [("Identification",
             lines("Records identified from:", list(flow["identified"].items())),
             lines("Records removed before screening:",
                   [("Duplicate records removed", flow["duplicates"])]))]
    rows.append(("Screening", lines(f"Records screened (n = {n(flow['screened'])})"),
                 lines(f"Records excluded (n = {n(sum(s['excluded'] for s in screening))}):",
                       [(s["reason"], s["excluded"]) for s in screening])
                 if screening else None))
    if eligibility:
        rows.append(("Eligibility",
                     lines(f"Records assessed for eligibility (n = {n(after_screening)})"),
                     lines(f"Records excluded (n = {n(sum(s['excluded'] for s in eligibility))}):",
                           [(s["reason"], s["excluded"]) for s in eligibility])))
    rows.append(("Included", lines(f"Documents included in the analysis "
                                    f"(n = {n(flow['included'])})"), None))

    # Tall enough for its text, and for the phase written sideways in its band.
    heights = [max(max(t.count("\n") + 1, (side or "").count("\n") + 1) * 0.36 + 0.45,
                   0.135 * len(phase))
               for phase, t, side in rows]
    gap = 0.55
    total = sum(heights) + gap * (len(rows) - 1)
    plt, fig, ax = _figure(10, 0.8 + 0.75 * total, dpi)
    y = total
    main_x, main_w, side_x, side_w = 1.2, 4.2, 6.2, 4.6
    previous = None
    for (phase, text, side), h in zip(rows, heights):
        top = y
        ax.add_patch(FancyBboxPatch((0.1, top - h), 0.7, h, boxstyle="round,pad=0.02",
                                    facecolor=band, edgecolor="none", alpha=0.85))
        ax.text(0.45, top - h / 2, phase, rotation=90, ha="center", va="center",
                fontsize=9, color="white", fontweight="bold")
        ax.add_patch(FancyBboxPatch((main_x, top - h), main_w, h, boxstyle="round,pad=0.02",
                                    facecolor="white", edgecolor=skin["text_secondary"]))
        ax.text(main_x + 0.15, top - h / 2, text, ha="left", va="center", fontsize=8.5,
                color=skin["text_primary"], linespacing=1.4)
        if side:
            ax.add_patch(FancyBboxPatch((side_x, top - h), side_w, h,
                                        boxstyle="round,pad=0.02", facecolor="white",
                                        edgecolor=skin["text_secondary"]))
            ax.text(side_x + 0.15, top - h / 2, side, ha="left", va="center", fontsize=8.5,
                    color=skin["text_primary"], linespacing=1.4)
            ax.add_patch(FancyArrowPatch((main_x + main_w, top - h / 2), (side_x, top - h / 2),
                                         arrowstyle="-|>", mutation_scale=10,
                                         color=skin["text_secondary"]))
        if previous is not None:
            ax.add_patch(FancyArrowPatch((main_x + main_w / 2, previous),
                                         (main_x + main_w / 2, top), arrowstyle="-|>",
                                         mutation_scale=10, color=skin["text_secondary"]))
        previous = top - h
        y = top - h - gap
    ax.set_xlim(0, side_x + side_w + 0.2)
    ax.set_ylim(-0.1, total + 0.1)
    _bare(ax)
    return _bytes(plt, fig, fmt)


# Thematic map

#: Callon's quadrants: where each one sits, its name, its hue (fixed order of
#: the validated palette).
_QUADRANTS = {
    "motor": ("Motor themes", "upper right", 0),
    "niche": ("Niche themes", "upper left", 2),
    "emerging_declining": ("Emerging or declining themes", "lower left", 1),
    "basic": ("Basic themes", "lower right", 6),
}


def _box_hits_disc(box, disc) -> bool:
    """Whether a display box covers a disc (centre x, centre y, radius, in pixels)."""
    cx, cy, r = disc
    nx = min(max(cx, box.x0), box.x1)
    ny = min(max(cy, box.y0), box.y1)
    return (nx - cx) ** 2 + (ny - cy) ** 2 < r * r


def _free_label(fig, ax, renderer, kept, x, y, lines: List[str], radius_pt: float,
                others: Optional[List[Tuple[float, float, float]]] = None):
    """A cluster's label, as many of its terms as fit without covering
    another label: first in the bubble, then above, below, beside it. A place
    that also keeps clear of the other bubbles (`others`, display discs) is
    preferred; only when none exists may the label lie over one."""
    offsets = [(0, 0), (0, radius_pt + 4), (0, -radius_pt - 4),
               (radius_pt + 4, 0), (-radius_pt - 4, 0)]
    for avoid_bubbles in ((True, False) if others else (False,)):
        for count in range(len(lines), 0, -1):
            text_lines = lines[:count]
            for dx, dy in offsets:
                va = "center" if dy == 0 else ("bottom" if dy > 0 else "top")
                ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
                text = ax.annotate("\n".join(text_lines), (x, y), xytext=(dx, dy),
                                   textcoords="offset points", ha=ha, va=va, fontsize=7,
                                   color=_INK, zorder=5, linespacing=1.15)
                box = text.get_window_extent(renderer=renderer).expanded(1.04, 1.1)
                if any(box.overlaps(other) for other in kept) or (
                        avoid_bubbles and any(_box_hits_disc(box, d) for d in others)):
                    text.remove()
                    continue
                kept.append(box)
                return text
    return None


@in_render_rc
def render_thematic_map(result: Dict[str, Any], labels: int = 3, fmt: str = "png",
                        dpi: int = 200) -> bytes:
    """Callon's strategic map, from `Corpus.thematic_map`.

    The four quadrants (motor, niche, emerging or declining, basic) are cut at
    the medians of the clusters. A bubble's area follows the occurrences of its
    terms; each cluster is named by up to ``labels`` of its most frequent terms,
    as many as fit without covering another name.
    """
    clusters = result.get("clusters")
    if clusters is None or len(clusters) == 0:
        raise ValueError("thematic map without clusters")
    t = pd.DataFrame(clusters).reset_index(drop=True)
    medians = result.get("medians") or {}
    from .palette import chrome
    skin = chrome("light")
    pal = categorical("light")
    plt, fig, ax = _figure(9, 7, dpi)
    scale = fig.get_figwidth() / 9      # below 1 at a journal's column width
    narrow = fig.get_figwidth() < 6

    occ = [float(v) for v in t["occurrences"]]
    top = max(occ) or 1.0
    # Area proportional to the occurrences: `s` is an area (points²).
    sizes = [max(30.0 * scale, 2200.0 * scale * scale * v / top) for v in occ]
    colours = [pal[_QUADRANTS.get(q, ("", "", 0))[2]] for q in t["quadrant"]]
    xs, ys = [float(v) for v in t["centrality"]], [float(v) for v in t["density"]]
    order = sorted(range(len(t)), key=lambda i: -occ[i])   # the large ones underneath
    ax.scatter([xs[i] for i in order], [ys[i] for i in order],
               s=[sizes[i] for i in order], c=[colours[i] for i in order], alpha=0.55,
               edgecolors="white", linewidths=1.2, zorder=3)

    mc = float(medians.get("centrality", pd.Series(xs).median()))
    md = float(medians.get("density", pd.Series(ys).median()))
    ax.axvline(mc, color=skin["muted"], linestyle="--", linewidth=0.9, zorder=1)
    ax.axhline(md, color=skin["muted"], linestyle="--", linewidth=0.9, zorder=1)
    ax.margins(0.16)
    ax.set_xlabel("Centrality" if narrow else "Centrality (relevance degree)",
                  fontsize=8 if narrow else 9.5, color=skin["text_secondary"])
    ax.set_ylabel("Density" if narrow else "Density (development degree)",
                  fontsize=8 if narrow else 9.5, color=skin["text_secondary"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(skin["axis"])
    ax.tick_params(colors=skin["text_secondary"], labelsize=8)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    kept = []
    corners = {"upper right": (0.99, 0.99, "right", "top"),
               "upper left": (0.01, 0.99, "left", "top"),
               "lower left": (0.01, 0.01, "left", "bottom"),
               "lower right": (0.99, 0.01, "right", "bottom")}
    for name, where, _ in _QUADRANTS.values():
        x, y, ha, va = corners[where]
        if narrow:                           # "Emerging or / declining themes"
            name = tick_label(name, 16, 2)
        text = ax.text(x, y, name, transform=ax.transAxes, ha=ha, va=va,
                       fontsize=7 if narrow else 9,
                       fontweight="bold", color=skin["text_secondary"], zorder=2)
        kept.append(text.get_window_extent(renderer=renderer).expanded(1.02, 1.1))

    # Every bubble as a disc on the screen, for the labels to keep clear of.
    px = fig.dpi / 72.0
    discs = [(*ax.transData.transform((xs[j], ys[j])), (sizes[j] ** 0.5) / 2 * px)
             for j in range(len(t))]
    for i in order:                          # the largest first: named first
        terms = [s.strip() for s in str(t.loc[i, "terms"]).split(",") if s.strip()]
        terms = [short_text(s, 26) for s in (terms or [str(t.loc[i, "label"])])[:max(1, labels)]]
        others = [discs[j] for j in range(len(t)) if j != i]
        _free_label(fig, ax, renderer, kept, xs[i], ys[i], terms, (sizes[i] ** 0.5) / 2,
                    others)

    from matplotlib.lines import Line2D
    counts = t["quadrant"].value_counts()
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=8, alpha=0.7,
                      markerfacecolor=pal[hue], markeredgecolor="white",
                      label=f"{name} ({int(counts.get(q, 0))})")
               for q, (name, _, hue) in _QUADRANTS.items()]
    legend = ax.legend(handles=handles, loc="upper center",
                       bbox_to_anchor=(0.5, -0.24 if narrow else -0.09),
                       ncol=1 if narrow else 4, frameon=False, fontsize=7 if narrow else 8,
                       title="Bubble area: occurrences of the cluster's terms"
                             + ("\n" if narrow else " · ") + "dashed lines: medians",
                       title_fontsize=6.5 if narrow else 7.5)
    legend.get_title().set_color(skin["text_secondary"])
    for text in legend.get_texts():
        text.set_color(skin["text_secondary"])
    return _bytes(plt, fig, fmt)


# Dendrogram

@in_render_rc
def render_dendrogram(dendrogram: Dict[str, Any], fmt: str = "png", dpi: int = 200) -> bytes:
    """Keyword dendrogram, from `Corpus.topic_dendrogram`."""
    tree = dendrogram.get("tree")
    if not tree:
        raise ValueError("dendrogram without tree")
    plt, fig, ax = _figure(12, 6, dpi)
    leaves: List[str] = []

    def place(node) -> Tuple[float, float]:
        kids = node.get("children") or []
        if not kids:
            leaves.append(node.get("name", ""))
            return len(leaves) - 1, 0.0
        xs = [place(k) for k in kids]
        h = float(node.get("height", 0))
        for x, y in xs:
            ax.plot([x, x], [y, h], color=_INK, linewidth=1)
        ax.plot([min(x for x, _ in xs), max(x for x, _ in xs)], [h, h],
                color=_INK, linewidth=1)
        return sum(x for x, _ in xs) / len(xs), h

    place(tree)
    ax.set_xticks(range(len(leaves)))
    ax.set_xticklabels([short_text(link, 26) for link in leaves], rotation=90, fontsize=7)
    ax.set_xlabel("Keyword")
    ax.set_ylabel("Distance (1 - association)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return _bytes(plt, fig, fmt)


# Density map

# Heat colours, the interface's: lightness rises from blue to yellow, so the
# order still reads without the hue.
HEAT = ["#253494", "#2c7fb8", "#41b6c4", "#7fcdbb", "#c7e9b4", "#ffffcc", "#fed976",
        "#fd8d3c", "#e31a1c"]


@in_render_rc
def render_density_map(density: Dict[str, Any], graph: Dict[str, Any], labels: int = 15,
                       fmt: str = "png", dpi: int = 200, heat: bool = False) -> bytes:
    """Density map, from `Corpus.network_density`; ``graph`` must carry the
    positions (`Corpus.attach_layout`) to write the main terms in their
    place. One blue hue, light to dark, by default; ``heat`` for the heat
    colours of the interface."""
    import numpy as np
    xs, ys = density["x"], density["y"]
    if not xs:
        raise ValueError("empty density map")
    grid = np.zeros((len(ys), len(xs)))
    for i, j, v in density["cells"]:
        grid[j][i] = v
    plt, fig, ax = _figure(10, 7, dpi)
    from matplotlib import patheffects
    # Smoothed between the cells: the grid is a sampling of a continuous surface.
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "bm_density", HEAT if heat else ["#ffffff"] + SEQUENTIAL_BLUE)
    ax.imshow(grid, origin="lower", cmap=cmap, aspect="equal",
              extent=(xs[0], xs[-1], ys[0], ys[-1]), interpolation="bicubic")
    # A white outline keeps the labels readable on the dark centre.
    halo = [patheffects.withStroke(linewidth=2.5, foreground="white")]
    for node in sorted(graph.get("nodes", []), key=lambda n: -n.get("occurrences", 0))[:labels]:
        if "x" in node and "y" in node:
            ax.text(node["x"], node["y"], tick_label(node["label"], 22, 2), fontsize=8,
                    ha="center", va="center", color="#1f2328", path_effects=halo)
    _bare(ax)
    return _bytes(plt, fig, fmt)


# Heatmap

@in_render_rc
def render_heatmap(table: pd.DataFrame, value: str = "documents", unit: str = "",
                   row: str = "row", column: str = "column", fmt: str = "png",
                   dpi: int = 200, diverging: bool = False) -> bytes:
    """A matrix in one hue, light to dark, from a long table (`cross_table`,
    `collaboration_matrix`): rows and columns in the order of the table, every
    cell written. A cell the table does not list stays blank (the diagonal of a
    collaboration matrix). ``diverging``: two hues around a neutral zero, for a
    value with a sign (`specialization`'s RSI)."""
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    t = table.dropna(subset=[row, column])
    if t.empty:
        raise ValueError("empty matrix")
    rows = list(dict.fromkeys(t[row].map(str)))
    # Columns in the rows' order when they are the same units (a collaboration matrix).
    present = set(t[column].map(str))
    cols = [v for v in dict.fromkeys(rows + list(t[column].map(str))) if v in present]
    grid = np.full((len(rows), len(cols)), np.nan)
    r_at = {v: i for i, v in enumerate(rows)}
    c_at = {v: j for j, v in enumerate(cols)}
    for a, b, v in zip(t[row].map(str), t[column].map(str), t[value]):
        grid[r_at[a], c_at[b]] = float(v)
    if diverging:
        top = float(np.nanmax(np.abs(grid))) if np.isfinite(grid).any() else 0.0
        cmap = LinearSegmentedColormap.from_list(
            "bm_div", DIVERGING).with_extremes(bad="#f3f3f1")
        low = -(top or 1)
    else:
        top = float(np.nanmax(grid)) if np.isfinite(grid).any() else 0.0
        cmap = LinearSegmentedColormap.from_list(
            "bm_seq", ["#ffffff"] + SEQUENTIAL_BLUE).with_extremes(bad="#f3f3f1")
        low = 0
    width = max(6.0, 1.2 + 0.62 * len(cols))
    height = max(3.5, 1.4 + 0.42 * len(rows))
    plt, fig, ax = _figure(width, height, dpi)
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=low, vmax=top or 1,
              aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([tick_label(c, 22, 2) for c in cols], rotation=40, ha="right",
                       fontsize=8, color=_INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([tick_label(r, 30, 2) for r in rows], fontsize=8, color=_INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # A 2px white gap between the cells, not a border.
    ax.set_xticks([j - 0.5 for j in range(1, len(cols))], minor=True)
    ax.set_yticks([i - 0.5 for i in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = grid[i, j]
            if np.isnan(v):
                continue
            text = ("%g" % v) + unit
            ax.text(j, i, text, ha="center", va="center", fontsize=7,
                    color="#ffffff" if top and abs(v) > 0.55 * top else _INK)
    return _bytes(plt, fig, fmt)
