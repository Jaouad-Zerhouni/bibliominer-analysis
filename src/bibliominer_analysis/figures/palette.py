"""The interface's palette, so that an exported figure has the colours seen
on screen. The interface's copy is the one validated (lightness, chroma,
colour-blind separation): change both together.
"""

from __future__ import annotations

import contextlib as _contextlib
import functools as _functools
import contextvars as _contextvars
from typing import Any, Dict, List, Optional

CATEGORICAL_LIGHT: List[str] = [
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#4a3aa7",  # 7 violet
    "#e34948",  # 8 red
]

CATEGORICAL_DARK: List[str] = [
    "#3987e5", "#d95926", "#199e70", "#c98500",
    "#d55181", "#008300", "#9085e9", "#e66767",
]

#: Sequential ramp, one hue, light to dark (the interface's `SEQUENTIAL_BLUE`).
SEQUENTIAL_BLUE: List[str] = [
    "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b",
]

#: Diverging ramp, for a value with a sign: orange below zero, a neutral grey
#: at zero, blue above.
DIVERGING: List[str] = [
    "#8f3a14", "#d95926", "#f2a37c", "#f4f3ef", "#9ec5f4", "#3987e5", "#184f95",
]

CHROME: Dict[str, Dict[str, str]] = {
    "light": {
        "surface": "#fcfcfb",
        "text_primary": "#0b0b0b",
        "text_secondary": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
    },
    "dark": {
        "surface": "#1a1a19",
        "text_primary": "#ffffff",
        "text_secondary": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
    },
}


#: Typographic hyphens that Arial and DejaVu lack, written as a plain hyphen.
_HYPHENS = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-"})


def printable(text: object) -> str:
    """A text the font knows how to draw."""
    return str(text if text is not None else "").translate(_HYPHENS)


def short_text(text: object, limit: int = 24) -> str:
    """A short text on one line, shortened with "…"."""
    s = printable(text).strip()
    return s if len(s) <= limit else s[: limit - 1].rstrip() + "…"


#: Journal column widths, in millimetres.
FIGURE_WIDTHS = {"single": 90.0, "double": 190.0}
#: The narrowest figure accepted, in millimetres.
MIN_WIDTH_MM = 30.0


_TARGET_WIDTH_IN = _contextvars.ContextVar("target_width_in", default=None)


def width_inches(width: Any) -> Optional[float]:
    """"single" (90 mm), "double" (190 mm) or a width in millimetres -> inches."""
    if width is None:
        return None
    mm = FIGURE_WIDTHS.get(width) if isinstance(width, str) else float(width)
    if mm is None or mm <= 0:
        raise ValueError("width: 'single', 'double' or a number of millimetres, not %r" % (width,))
    # 3.5 is a width in inches read as millimetres: no figure is that narrow.
    if mm < MIN_WIDTH_MM:
        raise ValueError(f"width {width!r} is read in millimetres: at least {MIN_WIDTH_MM:g} "
                         f"(a column is about 90; {width!r} inches is {float(mm) * 25.4:g} mm)")
    return mm / 25.4


@_contextlib.contextmanager
def target_width(width: Any):
    """Within the block, every figure is drawn at this width, its height in
    proportion: the fonts keep their size in points, the plot makes room."""
    token = _TARGET_WIDTH_IN.set(width_inches(width))
    try:
        yield
    finally:
        _TARGET_WIDTH_IN.reset(token)


def fitted_size(width_in: float, height_in: float) -> "tuple[float, float]":
    """The size a figure is drawn at: its own, or the target width."""
    target = _TARGET_WIDTH_IN.get()
    if target is None:
        return width_in, height_in
    return target, height_in * target / width_in


def box_label(text: object, width_in: float, height_in: float, largest: float = 13,
              smallest: float = 6) -> "tuple[str, float]":
    """A text fitted in a box of ``width_in`` x ``height_in`` inches: the
    largest font size, down to ``smallest``, at which every word fits whole on
    the lines the box holds; at the smallest size, shortened with "…"."""
    s = printable(text).strip()
    # Whole words first; then a compound may break after its hyphens.
    for candidate in (s, s.replace("-", "- ")):
        words = candidate.split()
        size = float(largest)
        while size >= smallest:
            per_line = int(width_in * 72 / (size * 0.8))
            rows = int(height_in * 72 / (size * 1.3))
            if per_line >= 3 and rows >= 1 and words and max(len(w) for w in words) <= per_line:
                wrapped = tick_label(candidate, per_line, rows)
                if "".join(wrapped.split()) == "".join(words):
                    return wrapped.replace("- ", "-"), size
            size -= 1
    per_line = max(3, int(width_in * 72 / (smallest * 0.8)))
    rows = max(1, int(height_in * 72 / (smallest * 1.3)))
    return tick_label(s, per_line, rows), float(smallest)


def tick_label(text: object, width: int = 34, lines: int = 2) -> str:
    """An axis label wrapped at word boundaries on ``lines`` lines of at most
    ``width`` characters, then shortened with "…", so that a long journal name
    leaves room for the plot.
    """
    words = printable(text).split()
    out, current = [], ""
    for word in words:
        candidate = (current + " " + word).strip()
        if len(candidate) <= width or not current:
            current = candidate
            continue
        out.append(current)
        current = word
        if len(out) == lines:
            break
    else:
        out.append(current)
        return "\n".join(line if len(line) <= width else line[: width - 1].rstrip() + "\u2026"
                         for line in out)
    # Some text is left: the last line ends with "…".
    last = out[-1]
    out[-1] = (last[: width - 1].rstrip() + "…") if len(last) >= width else last + " …"
    return "\n".join(out)


def categorical(mode: str) -> List[str]:
    return list(CATEGORICAL_DARK if mode == "dark" else CATEGORICAL_LIGHT)


def chrome(mode: str) -> Dict[str, str]:
    return CHROME["dark"] if mode == "dark" else CHROME["light"]


#: matplotlib settings applied for one rendering only, never to the session. Fonts are a
#: fallback stack ending in DejaVu Sans; `svg.hashsalt` makes identical SVGs byte-identical.
RENDER_RC = {
    "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "svg.hashsalt": "bibliominer-analysis",
}

# Faces for the scripts the Latin ones lack (Chinese, Japanese, Korean, Arabic,
# Devanagari, Thai), on Windows, macOS and Linux. matplotlib takes each glyph
# from the first face of the list that has it, so a Chinese institution is
# written instead of drawn as boxes.
_OTHER_SCRIPTS = ["Microsoft YaHei", "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC",
                  "WenQuanYi Zen Hei", "Malgun Gothic", "Noto Sans CJK KR", "Segoe UI",
                  "Noto Sans Arabic", "Nirmala UI", "Noto Sans Devanagari", "Leelawadee UI",
                  "Noto Sans Thai"]
_RC_WITH_SCRIPTS: Optional[Dict[str, Any]] = None


def render_rc() -> Dict[str, Any]:
    """`RENDER_RC`, its font list followed by the faces of other scripts,
    only those installed: matplotlib warns for every missing one."""
    global _RC_WITH_SCRIPTS
    if _RC_WITH_SCRIPTS is None:
        from matplotlib import font_manager
        installed = {f.name for f in font_manager.fontManager.ttflist}
        stack = [f for f in RENDER_RC["font.sans-serif"] + _OTHER_SCRIPTS
                 if f in installed or f == "DejaVu Sans"]
        _RC_WITH_SCRIPTS = dict(RENDER_RC)
        # Named one by one: through the generic "sans-serif", matplotlib keeps
        # the first face only and falls back to none.
        _RC_WITH_SCRIPTS["font.sans-serif"] = stack
        _RC_WITH_SCRIPTS["font.family"] = stack
    return _RC_WITH_SCRIPTS

#: No date or software version in the files, so the same data give the same bytes in every
#: format (matplotlib writes no JPEG metadata).
NO_TIMESTAMP = {
    "png": {"Software": None, "Date": None},
    "svg": {"Date": None},
    "pdf": {"CreationDate": None},
}


def no_timestamp(fmt: str) -> dict:
    """The `savefig` arguments that remove the date; none for JPEG, since
    matplotlib 3.6 rejects any `metadata` argument for it.
    """
    meta = NO_TIMESTAMP.get(fmt)
    return {"metadata": meta} if meta else {}


def in_render_rc(func):
    """Draws the whole figure under `render_rc`, then restores the session's
    settings: a text takes its font list when it is created, not when it is
    saved."""
    @_functools.wraps(func)
    def wrapper(*args, **kwargs):
        import matplotlib
        with matplotlib.rc_context(render_rc()):
            return func(*args, **kwargs)
    return wrapper
