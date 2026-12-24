"""The figure catalogue: every figure of the interface.

>>> corpus.figure_catalog()                       # the list, by page
>>> corpus.figure("top-authors", n=10, fmt="svg", path="top_authors.svg")
>>> corpus.filter(years=(2023, 2025)).figure("documents-per-year")

A figure's name is the file name the interface exports (``top-authors``,
``network-keywords``...); ``top_authors`` is accepted too. The default
options are those of the screen (top 20 authors, top 15 countries...).

A simple figure (bars, lines, scatter) also has a `figure_spec`, editable
before rendering; the others (network, world map, treemap, word cloud,
Sankey, dendrogram, density map) are only drawn by `figure`.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import pandas as pd

from .charts import (render_bursts, render_dendrogram, render_density_map, render_heatmap,
                     render_prisma,
                     render_thematic_evolution, render_thematic_map, render_three_fields,
                     render_treemap, render_trend_topics, render_word_cloud)
from .network import render_network
from .palette import target_width, width_inches
from .render import FigureSpec, Series, render_figure
from .world import render_world_map

__all__ = ["CATALOG", "Entry", "catalog_table", "figure_spec", "figure_bytes", "entry"]

#: Axis titles: every figure names both its axes.
AXIS = {
    "doc_type": "Document type", "year": "Year", "documents": "Documents",
    "citations": "Citations", "cumulative": "Cumulative documents",
    "h_index": "h-index", "local_citations": "Local citations",
    "global_citations": "Global citations", "self_rate": "Self-citation rate (%)",
    "self_citations": "Self-citations", "external_citations": "External citations",
    "year_median": "Median year", "rank": "Source rank (by documents)",
    "documents_written": "Documents written per author", "age": "Reference age (years)",
    "period": "Period", "authors": "Authors per document",
    "affiliations": "Affiliations per document", "label": "Document", "author": "Author",
    "source": "Source", "institution": "Institution", "city": "City", "country": "Country",
    "keyword": "Keyword", "term": "Term", "area": "Subject area", "quartile": "SCImago quartile",
    "scale": "Collaboration scale", "group": "Authorship group", "zone": "Bradford zone",
    "price_index": "Price index (%)", "references": "Cited references",
    "deviation": "Deviation from the 5-year median", "fitted": "Fitted documents",
    "open_access": "Open access documents", "share_observed": "Observed",
    "share_fitted": "Fitted (power law)", "share_lotka": "Lotka (exponent 2)",
    "median_5": "5-year median", "cai_single": "Single-authored", "cai_two": "Two authors",
    "cai_three": "Three authors", "cai_multi": "Four or more", "rgr": "RGR",
    "doubling_time": "Doubling time (years)", "scp": "Single-country (SCP)",
    "mcp": "Multi-country (MCP)", "documents_fractional": "Documents (fractional counting)",
}

#: The groups of the interface menu, by page.
_SECTION = {
    "Overview": "Corpus", "Production": "Corpus", "Documents": "Corpus",
    "Corpus profile": "Corpus", "Quality": "Corpus", "Compare periods": "Corpus", "Compare groups": "Corpus",
    "Authors": "Actors", "Institutions": "Actors", "Sources": "Actors",
    "Cities": "Actors", "Countries": "Actors",
    "Local impact": "Impact", "Spectroscopy": "Impact", "Indicators": "Impact",
    "Laws": "Impact",
    "Themes": "Concepts", "Text mining": "Concepts", "Thematic map": "Concepts",
    "Thematic evolution": "Concepts", "Conceptual structure": "Concepts",
    "Three fields": "Concepts",
    "Networks": "Networks", "Network lab": "Networks", "Citation network": "Networks",
    "Coupling clusters": "Networks",
}

#: A figure drawn by a dedicated renderer: ``(fmt, dpi) -> bytes``.
Renderer = Callable[[str, int], bytes]
Built = Union[FigureSpec, Renderer, None]


@dataclasses.dataclass(frozen=True)
class Entry:
    name: str
    title: str
    page: str
    build: Callable[..., Built]
    #: on-screen options, the defaults of `figure`
    options: Dict[str, Any] = dataclasses.field(default_factory=dict)
    #: the `Corpus` method that carries the data, for the README
    source: str = ""

    @property
    def section(self) -> str:
        return _SECTION.get(self.page, "Other")


# Generic forms

def axis(column: str) -> str:
    return AXIS.get(column, column.replace("_", " ").capitalize())


def _num(values, keep_gaps: bool = False) -> List[float]:
    out = []
    for v in values:
        try:
            x = float(v)
        except (TypeError, ValueError):
            x = math.nan
        out.append(x if (keep_gaps or not math.isnan(x)) else 0.0)
    return out


def _empty(table: Optional[pd.DataFrame], *columns: str) -> bool:
    return table is None or table.empty or not set(columns) <= set(table.columns)


def hbar(table, label: str, values: Union[str, List[str]], n: Optional[int] = None,
         value_label: str = "", sort: bool = True) -> Optional[FigureSpec]:
    """A ranking: horizontal bars, the first at the top (``sort=False``: in
    the table's order)."""
    values = [values] if isinstance(values, str) else values
    if _empty(table, label, values[0]):
        return None
    t = table.sort_values(values[0], ascending=False, kind="stable") if sort else table
    t = t.head(n) if n else t
    return FigureSpec(kind="bar", orientation="horizontal",
                      categories=[str(x) for x in t[label]],
                      series=[Series(name=axis(v), values=_num(t[v])) for v in values if v in t],
                      x_label=value_label or axis(values[0]), y_label=axis(label),
                      # A page holds about 9 inches: a longer list would be unreadable.
                      height_in=min(9.0, max(3.6, 0.3 * len(t) * max(1, len(values) * 0.6)
                                             + 1.2)))


def _stacked(spec: Optional[FigureSpec]) -> Optional[FigureSpec]:
    """SCP and MCP are the two parts of a country's documents: one bar each,
    one after the other, of a single bar per country."""
    if spec is not None:
        spec.stacked = True
        spec.height_in = min(9.0, max(3.6, 0.3 * len(spec.categories or []) + 1.2))
    return spec


def _compared(table, n: int):
    """The `n` values most present in the two periods or groups together: each
    period's top `n` makes up to twice as many rows."""
    if table is None or table.empty:
        return table
    total = table["documents_first"] + table["documents_second"]
    order = total.reset_index(drop=True).sort_values(ascending=False, kind="stable").index
    return table.iloc[order].head(n)


def _named(table, first: str, second: str):
    """The two count columns named after what they count (the periods, the
    groups), for the legend."""
    if table is None or table.empty:
        return table
    return table.rename(columns={"documents_first": first, "documents_second": second})


def _two_bars(table, n: int, field: str, first: str, second: str):
    """Two periods or groups side by side, the bars named after them and the
    rows after the field compared."""
    spec = hbar(_named(_compared(table, n), first, second), "value", [first, second],
                sort=False, value_label="Documents")
    if spec is not None:
        spec.y_label = axis(field[:-1] if field.endswith("s") else field)
    return spec


def _period_name(period) -> str:
    lo, hi = (list(period) + [None, None])[:2]
    if lo is None and hi is None:
        return "All years"
    if lo is None:
        return f"Until {hi}"
    if hi is None:
        return f"From {lo}"
    return str(lo) if lo == hi else f"{lo}-{hi}"


def _every_year(table, cat: str, fill: Optional[float]):
    """On a year axis every year between the first and the last keeps its
    place: a year without data would otherwise vanish, and 2010 to 2013 look
    like one year. Missing counts are `fill` (0), missing rates a gap (None)."""
    if cat != "year" or table is None or table.empty or "year" not in table:
        return table
    years = pd.to_numeric(table["year"], errors="coerce")
    if years.isna().any() or years.duplicated().any():
        return table
    t = table.assign(year=years.astype(int)).set_index("year")
    t = t.reindex(range(int(years.min()), int(years.max()) + 1))
    if fill is not None:
        numeric = t.select_dtypes("number").columns
        t[numeric] = t[numeric].fillna(fill)
    return t.reset_index()


def _cited_years(table, share: float = 0.01):
    """RPYS without its long empty past: the axis starts at the year by which
    1 % of the references are published (the table keeps every year)."""
    if table is None or table.empty:
        return table
    cumulative = table["references"].cumsum()
    start = int((cumulative < share * cumulative.iloc[-1]).sum())
    return table.iloc[start:]


def vbar(table, cat: str, values: List[str], y_label: str = "") -> Optional[FigureSpec]:
    """Vertical bars, one series per column."""
    table = _every_year(table, cat, 0)
    cols = [v for v in values if table is not None and v in table]
    if _empty(table, cat) or not cols:
        return None
    return FigureSpec(kind="bar", categories=[str(x) for x in table[cat]],
                      series=[Series(name=axis(v), values=_num(table[v])) for v in cols],
                      x_label=axis(cat), y_label=y_label or axis(cols[0]))


def lines(table, cat: str, values: List[str], y_label: str = "") -> Optional[FigureSpec]:
    table = _every_year(table, cat, None)
    cols = [v for v in values if table is not None and v in table]
    if _empty(table, cat) or not cols:
        return None
    return FigureSpec(kind="line", categories=[str(x) for x in table[cat]],
                      series=[Series(name=axis(v), values=_num(table[v], keep_gaps=True))
                              for v in cols],
                      x_label=axis(cat), y_label=y_label or axis(cols[0]))


def mixed(table, cat: str, bars: List[str], trend: List[str],
          y_label: str = "") -> Optional[FigureSpec]:
    """A count as bars, its trend as a line, on the same axis."""
    if _empty(table, cat):
        return None
    series = ([Series(name=axis(b), values=_num(table[b]), kind="bar") for b in bars if b in table]
              + [Series(name=axis(t), values=_num(table[t], keep_gaps=True), kind="line")
                 for t in trend if t in table])
    if not series:
        return None
    return FigureSpec(kind="bar", categories=[str(x) for x in table[cat]], series=series,
                      x_label=axis(cat), y_label=y_label or series[0].name)


#: Lines one figure can tell apart: the categorical palette's hues.
MAX_LINES = 8


def over_time(table, entity: str, value: str = "documents", top: int = 8,
              y_label: str = "") -> Optional[FigureSpec]:
    """A long table (entity, year, value) -> one line per leading entity, at
    most eight: the palette has eight hues, and a ninth line would repeat one."""
    if _empty(table, entity, "year", value):
        return None
    top = min(top, MAX_LINES)
    leaders = (table.groupby(entity)[value].sum().sort_values(ascending=False, kind="stable")
               .head(top).index.tolist())
    wide = (table[table[entity].isin(leaders)]
            .pivot_table(index="year", columns=entity, values=value, aggfunc="sum")
            .fillna(0).sort_index())
    years = pd.to_numeric(pd.Series(wide.index), errors="coerce")
    if len(wide) and years.notna().all():
        # Every year keeps its place on the axis, at 0 when nothing was published.
        wide.index = years.astype(int)
        wide = wide.reindex(range(int(years.min()), int(years.max()) + 1), fill_value=0)
    return FigureSpec(kind="line", categories=[str(y) for y in wide.index],
                      series=[Series(name=str(e), values=_num(wide[e])) for e in leaders if e in wide],
                      x_label="Year", y_label=y_label or axis(value))


def points(groups: Dict[str, pd.DataFrame], x: str, y: str, label: Optional[str] = None,
           x_label: str = "", y_label: str = "", x_log: bool = False,
           y_log: bool = False) -> Optional[FigureSpec]:
    """A scatter, one series per group, labelled if ``label``."""
    series = []
    for name, t in groups.items():
        if t is None or t.empty or not {x, y} <= set(t.columns):
            continue
        t = t.dropna(subset=[x, y])
        if x_log:
            t = t[t[x] > 0]
        if y_log:
            t = t[t[y] > 0]
        if len(t):
            series.append(Series(name=name, points=list(zip(_num(t[x]), _num(t[y]))),
                                 labels=[str(v) for v in t[label]] if label else None))
    if not series:
        return None
    return FigureSpec(kind="scatter", series=series, x_label=x_label or axis(x),
                      y_label=y_label or axis(y), x_log=x_log, y_log=y_log)


#: The options every network figure takes: how many nodes are named, and how
#: long a name may be (a final "(year)" is always kept; 0 = full names).
NETWORK_LABELS = {"label_top": 15, "label_chars": 28}


def _network(graph_of: Callable[[], Dict[str, Any]], title: str,
             size_by: str = "occurrences", label_top: int = 15, label_chars: int = 28,
             directed: bool = False, chronological: bool = False) -> Optional[Renderer]:
    """A network figure. Asked as ``graphml`` or ``gexf`` (``path="x.gexf"``),
    the network file is written instead, with the figure's positions and
    communities (see `networks.export`)."""
    graph = graph_of()
    if not graph.get("nodes"):
        return None

    def draw(fmt: str, dpi: int) -> bytes:
        from ..networks.export import FORMATS, network_bytes
        if fmt in FORMATS:
            return network_bytes(graph, fmt, directed=directed)
        from .network import chronological_layout
        return render_network(graph, title=title, fmt=fmt, dpi=dpi, size_by=size_by,
                              label_top=label_top, label_chars=label_chars,
                              directed=directed,
                              coords=chronological_layout(graph) if chronological else None,
                              year_axis=chronological)
    return draw


def _world(values: Dict[str, float], label: str, links=None, scale: str = "linear",
           classes: int = 5) -> Optional[Renderer]:
    if not values:
        return None
    return lambda fmt, dpi: render_world_map(values, label, links=links, fmt=fmt, dpi=dpi,
                                             scale=scale, classes=classes)


def _kw(c, exclude):
    """The corpus without the keywords ``exclude`` (the query's terms)."""
    return c.without_keywords(exclude) if exclude else c


# The interface's figures, page by page

CATALOG: Dict[str, Entry] = {}


def _add(name: str, title: str, page: str, build, source: str = "", **options) -> None:
    CATALOG[name] = Entry(name, title, page, build, options, source)


# Corpus
_add("document-types", "Document types", "Overview",
     lambda c: hbar(c.document_types(), "doc_type", "documents"), "document_types()")
_add("document-languages", "Languages", "Overview",
     lambda c: hbar(c.document_languages(), "language", "documents"), "document_languages()")
_add("documents-per-year", "Documents per year", "Production",
     lambda c: vbar(c.production_by_year(), "year", ["documents"]), "production_by_year()")
_add("citations-per-year", "Citations per year", "Production",
     lambda c: lines(c.production_by_year(), "year", ["citations"]), "production_by_year()")
_add("production-per-country", "Most productive countries", "Production",
     lambda c, n: hbar(c.production_by_country(n), "country", "documents"),
     "production_by_country(n)", n=15)


def _by_topic(c, topics, by_year: bool, fields):
    if not topics:
        raise ValueError("no data without topics: pass topics=['term', ...] or "
                         "{'topic': ['term', ...]}")
    return c.production_by_topic(topics, by_year=by_year, fields=fields)


_add("documents-by-topic", "Documents by topic", "Production",
     lambda c, topics, fields: hbar(_by_topic(c, topics, False, fields), "topic", "documents"),
     "production_by_topic(topics, by_year=False)", topics=None,
     fields=("title", "abstract", "keywords"))
_add("topics-per-year", "Documents per year, by topic", "Production",
     lambda c, topics, value, fields: over_time(
         _by_topic(c, topics, True, fields), "topic", value, top=12,
         y_label="Share of the year's documents (%)" if value == "share" else "Documents"),
     "production_by_topic(topics)", topics=None, value="documents",
     fields=("title", "abstract", "keywords"))


def _prisma(c, steps, records, duplicates) -> Optional[Renderer]:
    flow = c.prisma(steps or (), records, duplicates)
    return lambda fmt, dpi: render_prisma(flow, fmt=fmt, dpi=dpi)


_add("prisma", "PRISMA flow diagram", "Overview", _prisma,
     "prisma(steps, records, duplicates)", steps=None, records=None, duplicates=None)


def _bursts(c, field, n, min_documents, s, gamma, exclude=None) -> Optional[Renderer]:
    table = c.bursts(field, n, min_documents, s, gamma, exclude)
    span = c.year_range()
    if table.empty or span is None:
        return None
    return lambda fmt, dpi: render_bursts(table, span, fmt=fmt, dpi=dpi)


_add("keyword-bursts", "Keywords with the strongest bursts", "Themes",
     lambda c, n, min_documents, s, gamma, exclude: _bursts(c, "keywords", n, min_documents,
                                                            s, gamma, exclude),
     "bursts('keywords', n, min_documents, s, gamma, exclude=...)", n=25, min_documents=3,
     s=2.0, gamma=1.0, exclude=None)
_add("reference-bursts", "References with the strongest citation bursts", "Local impact",
     lambda c, n, min_documents, s, gamma: _bursts(c, "references", n, min_documents, s, gamma),
     "bursts('references', n, min_documents, s, gamma)", n=25, min_documents=3, s=2.0,
     gamma=1.0)
_add("term-bursts", "Terms with the strongest bursts", "Text mining",
     lambda c, n, min_documents, s, gamma: _bursts(c, "terms", n, min_documents, s, gamma),
     "bursts('terms', n, min_documents, s, gamma)", n=25, min_documents=3, s=2.0, gamma=1.0)
_add("price-index", "Price index by year", "Corpus profile",
     lambda c, window: lines(c.price_index_by_year(window), "year", ["price_index"]),
     "price_index_by_year(window)", window=5)
_add("reference-ages", "Age of cited references", "Corpus profile",
     lambda c, max_age: vbar(c.reference_age_distribution(max_age), "age", ["references"]),
     "reference_age_distribution(max_age)", max_age=40)
def _lorenz(c, unit: str) -> Optional[FigureSpec]:
    """The Lorenz curve as a line, the diagonal of equality dashed, and the
    Gini coefficient in the legend."""
    result = c.concentration(unit)
    t = pd.DataFrame(result["lorenz"])
    if t.empty:
        return None
    gini = result.get("gini")
    name = "Lorenz curve" + (" (Gini %.2f)" % gini if gini is not None else "")
    return FigureSpec(
        kind="scatter",
        series=[Series(name=name, kind="line",
                       points=list(zip(_num(t["population_share"]), _num(t["value_share"])))),
                Series(name="Equality", kind="reference", points=[(0.0, 0.0), (100.0, 100.0)])],
        x_label=f"Cumulative share of {unit} (%)",
        y_label="Cumulative share of documents (%)")


_add("lorenz", "Lorenz curve", "Corpus profile", _lorenz, "concentration(unit)", unit="authors")
_add("self-citation-authors", "Self-citations by author", "Corpus profile",
     lambda c, n: hbar(c.authors_self_citation(n), "author",
                       ["self_citations", "external_citations"], value_label="Citations"),
     "authors_self_citation(n)", n=15)
_add("subject-areas", "Subject areas", "Corpus profile",
     lambda c: hbar(c.subject_areas(), "area", "documents"), "subject_areas()")
_add("open-access-over-time", "Open access over time", "Corpus profile",
     lambda c: vbar(c.access_over_time(), "year", ["documents", "open_access"], "Documents"),
     "access_over_time()")

# Actors
_add("top-authors", "Authors ranked by h-index", "Authors",
     lambda c, n: hbar(c.authors_impact(n), "author", "h_index"), "authors_impact(n)", n=20)
_add("productive-authors", "Most productive authors", "Authors",
     lambda c, n, counting: hbar(c.top_authors(n, counting), "author",
                                 "documents" if counting == "full" else "documents_fractional"),
     "top_authors(n, counting)", n=20, counting="full")
_add("productive-institutions", "Most productive institutions", "Institutions",
     lambda c, n, level, counting: hbar(c.top_institutions(n, level, counting), "institution",
                                        "documents" if counting == "full"
                                        else "documents_fractional"),
     "top_institutions(n, level, counting)", n=20, level="parent", counting="full")
_add("authorship-groups", "Authorship groups", "Authors",
     lambda c: vbar(c.authorship_groups(), "group", ["documents"]), "authorship_groups()")
_add("authors-over-time", "Authors' production over time", "Authors",
     lambda c, n: over_time(c.authors_over_time(n), "author", top=n),
     "authors_over_time(n)", n=10)
for _level, _who in (("parent", "institutions"), ("subparent", "units")):
    _add(f"top-{_who}", f"{_who.capitalize()} ranked by h-index", "Institutions",
         lambda c, n, level=_level: hbar(c.institutions_impact(n, level), "institution",
                                         "h_index"),
         "institutions_impact(n, level)", n=20)
    _add(f"{_who}-over-time", f"{_who.capitalize()} over time", "Institutions",
         lambda c, n, value, level=_level: over_time(c.institutions_over_time(n, level),
                                                     "institution", value, top=n),
         "institutions_over_time(n, level)", n=8, value="cumulative")
    _add(f"collaboration-between-{_who}", f"Collaboration between {_who}", "Institutions",
         lambda c, top_n, min_weight, label_top, label_chars, level=_level, who=_who: _network(
             lambda: c.network("institutions", top_n, min_weight, level=level),
             f"Collaboration between {who}", label_top=label_top, label_chars=label_chars),
         "network('institutions', top_n, min_weight, level=level)", top_n=40, min_weight=1,
         **NETWORK_LABELS)
_add("documents-by-affiliation-count", "Documents by number of affiliations", "Institutions",
     lambda c: vbar(c.documents_by_affiliation_count(), "affiliations", ["documents"]),
     "documents_by_affiliation_count()")
def _ranked_journals(table):
    """A quartile figure needs journals found in a SCImago list: with none,
    every document is "Not indexed" and the figure would only mislead."""
    if table is not None and not table.empty and \
            (table.loc[table["quartile"] != "Not indexed", "documents"] > 0).any():
        return table
    raise ValueError("No quartiles without a SCImago list holding the corpus's journals: "
                     "install one with install_scimago(path).")


_add("scimago-quartiles", "SCImago quartiles", "Sources",
     lambda c: vbar(_ranked_journals(c.quartile_distribution()), "quartile", ["documents"]),
     "quartile_distribution()")
_add("quartiles-over-time", "SCImago quartiles over time", "Sources",
     lambda c: over_time(_ranked_journals(c.quartile_over_time()), "quartile", top=5),
     "quartile_over_time()")
_add("source-impact", "Sources ranked by h-index", "Sources",
     lambda c, n: hbar(c.sources_impact(n), "source", "h_index"), "sources_impact(n)", n=15)
_add("sources-over-time", "Sources over time", "Sources",
     lambda c, n: over_time(c.sources_over_time(n), "source", top=n),
     "sources_over_time(n)", n=6)
_add("local-cited-sources", "Most locally cited sources", "Sources",
     lambda c, n: hbar(c.most_local_cited_sources(n), "source", "local_citations"),
     "most_local_cited_sources(n)", n=15)
_add("collaboration-scale", "Collaboration scale", "Cities",
     lambda c: vbar(c.collaboration_scale(), "scale", ["documents"]), "collaboration_scale()")
_add("cities", "Most productive cities", "Cities",
     lambda c, n: hbar(c.top_cities(n), "city", "documents"), "top_cities(n)", n=15)
_add("cities-over-time", "Cities over time", "Cities",
     lambda c, n: over_time(c.cities_over_time(n), "city", top=n), "cities_over_time(n)", n=6)
_add("city-network", "Inter-city collaboration", "Cities",
     lambda c, top_n, min_weight, label_top, label_chars: _network(
         lambda: c.network("cities", top_n, min_weight), "Inter-city collaboration",
         label_top=label_top, label_chars=label_chars),
     "network('cities', top_n, min_weight)", top_n=30, min_weight=1, **NETWORK_LABELS)


def _country_values(c, column: str) -> Dict[str, float]:
    t = c.country_map()
    return {} if t.empty else dict(zip(t["country"], _num(t[column])))


def _collaboration_links(c, top_n: int, min_weight: int):
    g = c.co_country(top_n, min_weight)
    label = {n["id"]: n["label"] for n in g["nodes"]}
    return [(label[e["source"]], label[e["target"]], e.get("weight", 1)) for e in g["edges"]]


_add("country-map", "Country map", "Countries",
     lambda c, value, scale, classes: _world(_country_values(c, value), axis(value),
                                             scale=scale, classes=classes),
     "country_map()", value="documents", scale="log", classes=5)
_add("collaboration-map", "International collaboration map", "Countries",
     lambda c, top_n, min_weight: _world(_country_values(c, "documents"), "Documents",
                                         links=_collaboration_links(c, top_n, min_weight)),
     "country_map(), co_country(top_n, min_weight)", top_n=60, min_weight=1)
_add("scp-mcp", "First author's country: SCP / MCP", "Countries",
     lambda c, n: _stacked(hbar(c.first_author_countries(n), "country", ["scp", "mcp"],
                                value_label="Documents")),
     "first_author_countries(n)", n=20)
_add("corresponding-author-countries", "Corresponding author's country: SCP / MCP",
     "Countries",
     lambda c, n: _stacked(hbar(c.corresponding_author_countries(n), "country", ["scp", "mcp"],
                                value_label="Documents")),
     "corresponding_author_countries(n)", n=20)

# Impact
_add("local-cited-documents", "Most locally cited documents", "Local impact",
     # Local citations only: the global ones, often ten times larger, would
     # flatten them on a shared axis.
     lambda c, n: hbar(c.most_local_cited_documents(n), "label", "local_citations",
                       value_label="Local citations"),
     "most_local_cited_documents(n)", n=20)
_add("local-cited-authors", "Most locally cited authors", "Local impact",
     lambda c, n: hbar(c.most_local_cited_authors(n), "author", "local_citations"),
     "most_local_cited_authors(n)", n=15)
_add("historiograph", "Historiograph", "Local impact",
     lambda c, n, label_top, label_chars: _network(
         lambda: c.historiograph(n), "Historiograph", size_by="local_citations",
         label_top=label_top, label_chars=label_chars, directed=True, chronological=True),
     "historiograph(n)", n=25, **NETWORK_LABELS)
_add("main-path", "Main path of the local citations", "Local impact",
     lambda c, label_top, label_chars: _network(
         lambda: c.main_path(), "Main path", size_by="local_citations",
         label_top=label_top, label_chars=label_chars, directed=True, chronological=True),
     "main_path()", **NETWORK_LABELS)
def _positive(table, column):
    """The rows whose `column` is above 0: a coefficient of 0 says nothing."""
    if table is None or getattr(table, "empty", True):
        return table
    return table[pd.to_numeric(table[column], errors="coerce") > 0]


def _not_negative(table, columns):
    """A fitted curve below 0 is not drawn: a count cannot be negative."""
    if table is None or getattr(table, "empty", True):
        return table
    table = table.copy()
    for col in columns:
        if col in table.columns:
            v = pd.to_numeric(table[col], errors="coerce")
            table[col] = v.where(v >= 0)
    return table


_add("sleeping-beauties", "Sleeping beauties: beauty coefficient", "Local impact",
     lambda c, n: hbar(_positive(c.sleeping_beauties(None, 3), "beauty").head(n), "label",
                       "beauty", value_label="Beauty coefficient"),
     "sleeping_beauties(None, 3), the positive coefficients", n=15)
_add("disruption", "Disruption index (CD)", "Local impact",
     lambda c, n: hbar(c.disruption(n), "label", "disruption", value_label="CD index"),
     "disruption(n)", n=15)
_add("rpys-counts", "Reference publication year spectroscopy", "Spectroscopy",
     lambda c: mixed(_cited_years(c.reference_spectroscopy()), "year", ["references"],
                     ["median_5"]),
     "reference_spectroscopy()")
_add("rpys-deviation", "Deviation from the 5-year median", "Spectroscopy",
     lambda c: vbar(_cited_years(c.reference_spectroscopy()), "year", ["deviation"]),
     "reference_spectroscopy()")
_add("rgr", "Relative growth rate", "Indicators",
     lambda c: lines(c.rgr_doubling_time(), "year", ["rgr"]), "rgr_doubling_time()")
_add("doubling-time", "Doubling time", "Indicators",
     lambda c: lines(c.rgr_doubling_time(), "year", ["doubling_time"]), "rgr_doubling_time()")
_add("trend-and-projection", "Trend and projection", "Indicators",
     lambda c, horizon, model: lines(c.trend_forecast(horizon, model).get("table"), "year",
                                     ["documents", "fitted"], "Documents"),
     "trend_forecast(horizon, model)", horizon=5, model="linear")
_add("laws-of-growth", "Laws of growth fitted to the cumulative count", "Indicators",
     lambda c: lines(_not_negative(c.growth_models()["table"],
                                   ["linear", "exponential", "logistic", "gompertz"]), "year",
                     ["cumulative", "linear", "exponential", "logistic", "gompertz"],
                     "Cumulative documents"), "growth_models()")
_add("top-cited-share", "Share in the 10 % most cited of their year and type", "Documents",
     lambda c, unit: hbar(c.top_cited_share(unit), {"authors": "author",
                                                    "institutions": "institution",
                                                    "countries": "country",
                                                    "sources": "source"}[unit],
                          "pp_top", value_label="Documents in the top decile (%)"),
     "top_cited_share(unit)", unit="countries")
_add("authors-per-document-over-time", "Authors per document over time", "Indicators",
     lambda c: lines(c.collaboration_over_time(), "year", ["authors_per_document"]),
     "collaboration_over_time()")
_add("international-collaboration-over-time", "International collaboration over time",
     "Indicators",
     lambda c: lines(c.collaboration_over_time(), "year", ["international_share"],
                     "Documents from two countries or more (%)"),
     "collaboration_over_time()")
def _topic_bars(c, k):
    spec = hbar(c.topic_model(k)["topics"], "label", "documents", sort=False,
                value_label="Documents where the topic dominates")
    if spec is not None:
        spec.y_label = "Topic"
    return spec


_add("topic-model", "Topics found by NMF in titles and abstracts", "Themes", _topic_bars,
     "topic_model(k)", k=6)
_add("funders", "Main funders", "Indicators",
     lambda c: hbar(c.funders(), "funder", "documents", value_label="Documents"), "funders()")
_add("funded-share-over-time", "Share of funded documents over time", "Indicators",
     lambda c: lines(c.funding_summary()["table"], "year", ["funded_share"],
                     "Funded documents (%)"),
     "funding_summary()")
_add("authorship-pattern", "Documents by number of authors", "Indicators",
     lambda c: vbar(c.authorship_pattern(), "authors", ["documents"]), "authorship_pattern()")
_add("cai-by-period", "Co-authorship index (CAI) by period", "Indicators",
     lambda c, block_years: lines(c.cai(block_years), "period",
                                  ["cai_single", "cai_two", "cai_three", "cai_multi"], "CAI"),
     "cai(block_years)", block_years=5)
_add("lotka", "Lotka: author productivity", "Laws",
     lambda c: mixed(c.lotka()["table"], "documents_written", ["share_observed"],
                     ["share_fitted", "share_lotka"], "Share of authors"), "lotka()")
_add("bradford", "Bradford: cumulative documents by source rank", "Laws",
     lambda c: lines(c.bradford()["table"], "rank", ["cumulative"]), "bradford()")


def _bradford_zones(c) -> Optional[FigureSpec]:
    zones = pd.DataFrame(c.bradford()["zones"])
    if zones.empty:
        return None
    return FigureSpec(kind="bar", categories=[f"Zone {z}" for z in zones["zone"]],
                      series=[Series(name="Sources", values=_num(zones["sources"]), kind="bar"),
                              Series(name="Cumulative documents",
                                     values=_num(zones["documents"].cumsum()), kind="line")],
                      x_label="Bradford zone", y_label="Count")


_add("bradford-zones", "Bradford zones", "Laws", _bradford_zones, "bradford()")
_add("bradford-core-journals", "Bradford core journals (zone 1)", "Laws",
     lambda c: hbar(c.bradford()["table"].query("zone == 1"), "source", "documents"),
     "bradford()")
_add("zipf", "Zipf: term frequency (log-log)", "Laws",
     lambda c, n: points({"Observed": c.zipf(n)["table"].rename(columns={"frequency": "f"}),
                          "Predicted": c.zipf(n)["table"].drop(columns=["frequency"])
                                                        .rename(columns={"predicted": "f"})},
                         "rank", "f", x_label="Rank", y_label="Frequency",
                         x_log=True, y_log=True),
     "zipf(n)", n=60)

# Concepts
_add("word-cloud", "Word cloud", "Themes",
     lambda c, n, kind, exclude: (lambda t: None if t.empty else
                                  (lambda fmt, dpi: render_word_cloud(t, fmt=fmt, dpi=dpi)))(
         _kw(c, exclude).top_keywords(n, kind)),
     "top_keywords(n, kind)", n=120, kind="author", exclude=None)
_add("keyword-treemap", "Keyword treemap", "Themes",
     lambda c, n, kind, exclude: (lambda t: None if t.empty else
                                  (lambda fmt, dpi: render_treemap(t, fmt=fmt, dpi=dpi)))(
         _kw(c, exclude).top_keywords(n, kind)),
     "top_keywords(n, kind)", n=120, kind="author", exclude=None)
_add("word-dynamics", "Keyword dynamics", "Themes",
     lambda c, n, kind, value, exclude: over_time(
         _kw(c, exclude).word_dynamics(n, kind), "keyword", value, top=n,
         y_label="Cumulative occurrences" if value == "cumulative" else "Occurrences"),
     "word_dynamics(n, kind)", n=8, kind="author", value="cumulative", exclude=None)
_add("co-word-network", "Co-word network", "Themes",
     lambda c, top_n, min_weight, kind, exclude, normalization, resolution, label_top,
     label_chars: _network(
         lambda: c.network("keywords", top_n, min_weight, normalization, kind=kind,
                           exclude=exclude, resolution=resolution),
         "Co-word network", label_top=label_top, label_chars=label_chars),
     "network('keywords', top_n, min_weight, normalization, kind=kind, exclude=...)",
     top_n=50, min_weight=2, kind="author", exclude=None, normalization="none",
     resolution=1.0, **NETWORK_LABELS)
_add("text-terms", "Most frequent terms", "Text mining",
     lambda c, field, ngram, n, min_documents: hbar(
         c.top_terms(field, ngram, n, min_documents), "term", "documents"),
     "top_terms(field, ngram, n, min_documents)", field="abstract", ngram=2, n=30,
     min_documents=3)
_add("text-trend", "Terms by median year", "Text mining",
     lambda c, field, ngram, n: _trend(c.text_trend(field, ngram, n), "term"),
     "text_trend(field, ngram, n)", field="abstract", ngram=2, n=20)
_add("text-network", "Term co-occurrence network", "Text mining",
     lambda c, field, ngram, top_n, min_weight, normalization, label_top, label_chars: _network(
         lambda: c.term_network(field, ngram, top_n, min_weight, normalization=normalization),
         "Term co-occurrence network", label_top=label_top, label_chars=label_chars),
     "term_network(field, ngram, top_n, min_weight, normalization=...)",
     field="abstract", ngram=2, top_n=35, min_weight=3, normalization="association",
     **NETWORK_LABELS)


def _thematic_map(c, top_n, min_weight, kind, exclude, labels) -> Optional[Renderer]:
    result = c.thematic_map(top_n, min_weight, kind, exclude=exclude)
    if result["clusters"].empty:
        return None
    return lambda fmt, dpi: render_thematic_map(result, labels=labels, fmt=fmt, dpi=dpi)


def _trend(table, label: str) -> Optional[Renderer]:
    if table is None or table.empty:
        return None
    return lambda fmt, dpi: render_trend_topics(table, label=label, fmt=fmt, dpi=dpi)


_add("thematic-map", "Thematic map", "Thematic map", _thematic_map,
     "thematic_map(top_n, min_weight, kind, exclude=...)", top_n=100, min_weight=2,
     kind="author", exclude=None, labels=3)
_add("theme-timeline", "Themes of the thematic map over time", "Thematic map",
     lambda c, top_n, min_weight, kind, exclude: over_time(
         c.theme_timeline(top_n, min_weight, kind, exclude=exclude), "theme", "documents"),
     "theme_timeline(top_n, min_weight, kind, exclude=...)", top_n=100, min_weight=2,
     kind="author", exclude=None)
_add("topics-over-time", "Topics over time", "Thematic map",
     lambda c, n, per_year, min_documents, kind, exclude: _trend(
         c.trend_topics(n, min_documents, kind, per_year=per_year, exclude=exclude),
         "keyword"),
     "trend_topics(n, min_documents, kind, per_year=..., exclude=...)", n=25,
     per_year=None, min_documents=2, kind="author", exclude=None)
_add("thematic-evolution", "Thematic evolution", "Thematic evolution",
     lambda c, cuts, n_periods, top_n, min_weight, kind, exclude: (
         lambda e: None if not e.get("nodes") else
         (lambda fmt, dpi: render_thematic_evolution(e, fmt=fmt, dpi=dpi)))(
         c.thematic_evolution(cuts=cuts, n_periods=n_periods, top_n=top_n,
                              min_weight=min_weight, kind=kind, exclude=exclude)),
     "thematic_evolution(cuts, n_periods, top_n, min_weight, kind, exclude=...)",
     cuts=None, n_periods=3, top_n=60, min_weight=2, kind="author", exclude=None)


def _conceptual(c, method, kind, top_n, exclude) -> Optional[FigureSpec]:
    terms = pd.DataFrame(_kw(c, exclude).conceptual_structure(method, kind, top_n)["terms"])
    if terms.empty:
        return None
    return points({f"Cluster {k}": g for k, g in terms.groupby("cluster")},
                  "dim1", "dim2", "keyword", "Dimension 1", "Dimension 2")


_add("conceptual-map", "Conceptual structure", "Conceptual structure", _conceptual,
     "conceptual_structure(method, kind, top_n)", method="CA", kind="author", top_n=50,
     exclude=None)
_add("dendrogram", "Topic dendrogram", "Conceptual structure",
     lambda c, kind, top_n, max_clusters, exclude: (
         lambda d: None if not d.get("tree") else
         (lambda fmt, dpi: render_dendrogram(d, fmt=fmt, dpi=dpi)))(
         _kw(c, exclude).topic_dendrogram(kind, top_n, max_clusters=max_clusters)),
     "topic_dendrogram(kind, top_n, max_clusters=...)", kind="author", top_n=50, max_clusters=5,
     exclude=None)
_THREE = {"authors": "Authors", "keywords": "Keywords", "sources": "Sources",
          "countries": "Countries", "institutions": "Institutions", "references": "References"}
_add("three-fields", "Three-field plot", "Three fields",
     lambda c, left, middle, right, n: (lambda t: None if t.empty else
                                        (lambda fmt, dpi: render_three_fields(
                                            t, tuple(_THREE.get(x, x.capitalize())
                                                     for x in (left, middle, right)),
                                            fmt=fmt, dpi=dpi)))(
         c.three_fields(left, middle, right, n)),
     "three_fields(left, middle, right, n)", left="authors", middle="keywords",
     right="sources", n=10)


def _several_rows(table, unit):
    """A specialisation compares several row values: with a single one, every
    index is 0 by definition and the figure would say nothing."""
    if table is not None and not table.empty and table["row"].nunique() < 2:
        raise ValueError(f"a specialisation compares several {unit}; this corpus has "
                         f"only one with enough documents ({table['row'].iloc[0]})")
    return table


def _heatmap(table: pd.DataFrame, value: str, unit: str = "",
             diverging: bool = False) -> Optional[Renderer]:
    if table.empty:
        return None
    return lambda fmt, dpi: render_heatmap(table, value, unit, fmt=fmt, dpi=dpi,
                                           diverging=diverging)


_add("country-themes", "Countries by themes", "Countries",
     lambda c, n_rows, n_columns: _heatmap(
         c.cross_table("countries", "keywords", n_rows, n_columns), "share", "%"),
     "cross_table('countries', 'keywords', n_rows, n_columns)", n_rows=10, n_columns=10)
_add("institution-themes", "Institutions by themes", "Institutions",
     lambda c, n_rows, n_columns: _heatmap(
         c.cross_table("institutions", "keywords", n_rows, n_columns), "share", "%"),
     "cross_table('institutions', 'keywords', n_rows, n_columns)", n_rows=10, n_columns=10)
_add("country-specialization", "Countries' specialisation by theme (RSI)", "Countries",
     lambda c, n_rows, n_columns, min_documents: _heatmap(
         _several_rows(c.specialization("countries", "keywords", n_rows, n_columns, min_documents), "countries"), "rsi", diverging=True),
     "specialization('countries', 'keywords', n_rows, n_columns, min_documents)", n_rows=10,
     n_columns=10, min_documents=5)
_add("institution-specialization", "Institutions' specialisation by theme (RSI)",
     "Institutions",
     lambda c, n_rows, n_columns, min_documents: _heatmap(
         _several_rows(c.specialization("institutions", "keywords", n_rows, n_columns, min_documents), "institutions"), "rsi",
         diverging=True),
     "specialization('institutions', 'keywords', n_rows, n_columns, min_documents)", n_rows=10,
     n_columns=10, min_documents=5)
for _unit, _page in (("countries", "Countries"), ("institutions", "Institutions")):
    _add(f"collaboration-matrix-{_unit}", f"Collaboration matrix: {_unit}", _page,
         (lambda u: lambda c, n: _heatmap(c.collaboration_matrix(u, n), "documents"))(_unit),
         f"collaboration_matrix('{_unit}', n)", n=15)
_add("period-comparison", "Ranking in two periods", "Compare periods",
     lambda c, first, second, field, n: _two_bars(
         c.compare_periods(first, second, field, n), n, field,
         _period_name(first), _period_name(second)),
     "compare_periods(first, second, field, n)", first=(2015, 2019), second=(2020, 2024),
     field="keywords", n=20)
_add("group-comparison", "Ranking in two groups", "Compare groups",
     lambda c, first, second, field, n: _two_bars(
         c.compare_groups(first, second, field, n), n, field, "First group",
         "Second group"),
     "compare_groups(first, second, field, n)", first={"doc_types": ["Article"]},
     second={"doc_types": ["Review"]}, field="keywords", n=20)

# Networks
for _unit, _label, _mw in (("authors", "authors", 1), ("institutions", "institutions", 1),
                           ("countries", "countries", 1)):
    _add(f"collaboration-{_label}", f"Collaboration: {_label}", "Networks",
         lambda c, top_n, min_weight, label_top, label_chars, unit=_unit, label=_label: _network(
             lambda: c.network(unit, top_n, min_weight), f"Collaboration: {label}",
             label_top=label_top, label_chars=label_chars),
         f"network('{_unit}', top_n, min_weight)", top_n=50, min_weight=_mw, **NETWORK_LABELS)
for _unit, _label in (("references", "references"), ("coupling", "coupling"),
                      ("cited-authors", "cited authors")):
    _slug = _label.replace(" ", "-")
    _add(f"co-citation-{_slug}", f"Co-citation: {_label}", "Networks",
         lambda c, top_n, min_weight, label_top, label_chars, unit=_unit, label=_label: _network(
             lambda: c.network(unit, top_n, min_weight), f"Co-citation: {label}",
             label_top=label_top, label_chars=label_chars),
         f"network('{_unit}', top_n, min_weight)", top_n=50, min_weight=2, **NETWORK_LABELS)

_LAB_UNITS = ("authors", "keywords", "institutions", "countries", "references",
              "cited-authors", "coupling")
for _unit in _LAB_UNITS:
    _add(f"network-{_unit}", f"Network lab: {_unit.replace('-', ' ')}", "Network lab",
         lambda c, top_n, min_weight, normalization, resolution, label_top, label_chars,
         exclude=None, unit=_unit: _network(
             lambda: c.network(unit, top_n, min_weight, normalization, resolution=resolution,
                               exclude=exclude),
             f"{unit.replace('-', ' ').capitalize()} network",
             label_top=label_top, label_chars=label_chars),
         f"network('{_unit}', top_n, min_weight, normalization, resolution=...)",
         top_n=50, min_weight=1, normalization="association", resolution=1.0,
         **NETWORK_LABELS, **({"exclude": None} if _unit == "keywords" else {}))


def _density(c, unit, top_n, min_weight, exclude=None) -> Optional[Renderer]:
    from ..views import _unit_graph
    graph = _unit_graph(_kw(c, exclude), unit, top_n, min_weight, "author", "parent")
    if not graph.get("nodes"):
        return None
    laid = c.attach_layout(graph)
    grid = c.network_density(graph)
    return lambda fmt, dpi: render_density_map(grid, laid, fmt=fmt, dpi=dpi)


for _unit in _LAB_UNITS:
    _add(f"density-{_unit}", f"Density map: {_unit.replace('-', ' ')}", "Network lab",
         lambda c, top_n, min_weight, exclude=None, unit=_unit: _density(
             c, unit, top_n, min_weight, exclude),
         f"density_map('{_unit}', top_n, min_weight)", top_n=50, min_weight=1,
         **({"exclude": None} if _unit == "keywords" else {}))

for _unit in ("sources", "authors", "countries", "institutions", "documents"):
    _add(f"citation-network-{_unit}", f"{_unit.capitalize()} citing {_unit}", "Citation network",
         lambda c, top_n, min_weight, label_top, label_chars, unit=_unit: _network(
             lambda: c.citation_graph(unit, top_n, min_weight), f"{unit.capitalize()} citing {unit}",
             label_top=label_top, label_chars=label_chars, directed=True),
         # Two documents cite each other at most once: between documents a link
         # always weighs 1, and a threshold of 2 would leave the map empty.
         f"citation_graph('{_unit}', top_n, min_weight)", top_n=30,
         min_weight=1 if _unit == "documents" else 2,
         **NETWORK_LABELS)
_add("coupling-map", "Coupling clusters", "Coupling clusters",
     lambda c, top_n, min_weight, impact: points(
         {"Clusters": c.clustering_by_coupling(top_n, min_weight, impact)["clusters"]},
         "centrality", "impact", "label", "Centrality", f"Impact ({impact} citations)"),
     "clustering_by_coupling(top_n, min_weight, impact)", top_n=100, min_weight=3,
     impact="local")


# Access

def entry(name: str) -> Entry:
    """The entry of a figure; ``top_authors`` means ``top-authors``."""
    key = str(name).strip().lower().replace("_", "-")
    if key not in CATALOG:
        close = sorted(k for k in CATALOG if key.split("-")[0] in k)[:8]
        hint = f" Close names: {', '.join(close)}." if close else ""
        raise KeyError(f"no figure named {name!r}.{hint} See Corpus.figure_catalog().")
    return CATALOG[key]


def _build(corpus, name: str, options: Dict[str, Any]) -> tuple:
    e = entry(name)
    unknown = set(options) - set(e.options)
    if unknown:
        accepted = ", ".join(sorted(e.options)) or "none"
        raise TypeError(f"{e.name}: unknown option(s) {sorted(unknown)}; accepted: {accepted}")
    built = e.build(corpus, **{**e.options, **options})
    if built is None:
        raise ValueError(f"{e.name}: no data to draw for this corpus and these options")
    return e, built


def figure_spec(corpus, name: str, **options) -> FigureSpec:
    """The description of a simple figure (bars, lines, scatter), with its title."""
    e, built = _build(corpus, name, options)
    if not isinstance(built, FigureSpec):
        raise TypeError(f"{e.name} is drawn by a dedicated renderer (network, map…): "
                        "use Corpus.figure() to get the image")
    return dataclasses.replace(built, title=e.title)


#: What ``style`` can change: the dressing, never the data.
STYLE_FIELDS = ("kind", "orientation", "title", "show_title", "subtitle", "palette",
                "color", "value_labels", "x_label", "y_label", "width_in", "height_in",
                "mode")


def _styled(spec: FigureSpec, style: Optional[Dict[str, Any]]) -> FigureSpec:
    """The figure dressed as in the interface's export dialog: form
    (``kind="pie"``), title written on it, subtitle, colours."""
    if not style:
        return spec
    unknown = set(style) - set(STYLE_FIELDS)
    if unknown:
        raise TypeError(f"unknown style key(s) {sorted(unknown)}; accepted: "
                        + ", ".join(STYLE_FIELDS))
    return dataclasses.replace(spec, **style)


def figure_bytes(corpus, name: str, fmt: Optional[str] = None,
                 path: Union[str, Path, None] = None, dpi: int = 300,
                 style: Optional[Dict[str, Any]] = None, width: Any = None,
                 **options) -> bytes:
    """The image of a figure; written to ``path`` if given (the format is then
    deduced from the extension). ``style``: the export dialog's settings,
    ``{"kind": "pie", "show_title": True, "subtitle": "Years 2010-2013",
    "palette": "gradient", "value_labels": True}``. ``width``: "single"
    (90 mm), "double" (190 mm) or millimetres, the journal's column; the
    height follows and the fonts keep their size in points."""
    target = width_inches(width)
    drawn = target
    for _ in range(5 if target is not None else 0):
        # Labels and legends outside the frame widen the cropped image: a small
        # PNG measures the real width, the drawing width is corrected.
        with target_width(25.4 * drawn):
            probe = _figure_bytes(corpus, name, "png", None, 72, style, **options)
        real = int.from_bytes(probe[16:20], "big") / 72   # the PNG header's width
        if real <= 0 or abs(real - target) <= 0.03:
            break
        drawn = drawn * target / real
    if target is not None:
        width = 25.4 * drawn
    with target_width(width):
        return _figure_bytes(corpus, name, fmt, path, dpi, style, **options)


def _figure_bytes(corpus, name, fmt, path, dpi, style, **options) -> bytes:
    fmt = (fmt or (Path(path).suffix.lstrip(".") if path else "") or "png").lower()
    fmt = "jpg" if fmt == "jpeg" else fmt
    e, built = _build(corpus, name, options)
    if isinstance(built, FigureSpec):
        spec = _styled(dataclasses.replace(built, title=e.title, dpi=dpi), style)
        data = render_figure(spec, fmt=fmt)
    elif style:
        raise TypeError(f"{e.name} is drawn by a dedicated renderer (network, map…): "
                        "its style cannot be changed")
    else:
        data = built(fmt, dpi)
    if path is not None:
        Path(path).write_bytes(data)
    return data


def catalog_table() -> pd.DataFrame:
    """All the figures: name, title, page and section of the interface, options
    (with their on-screen value) and the method that carries the data."""
    return pd.DataFrame([{
        "name": e.name, "title": e.title, "page": e.page, "section": e.section,
        "options": ", ".join(f"{k}={v!r}" for k, v in e.options.items()),
        "data": f"corpus.{e.source}" if e.source else "",
    } for e in CATALOG.values()])


def _check_signatures() -> None:
    """Checks at import time that every entry's function accepts its
    options."""
    for e in CATALOG.values():
        params = inspect.signature(e.build).parameters
        missing = [k for k in e.options if k not in params]
        if missing:
            raise AssertionError(f"{e.name}: options {missing} not accepted by its builder")


_check_signatures()
