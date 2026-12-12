"""The interface's palette, so that an exported figure has the colours seen
on screen. The interface's copy is the one validated (lightness, chroma,
colour-blind separation): change both together.
"""

from __future__ import annotations

from typing import Dict, List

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
        return "\n".join(line[:width] for line in out)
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
