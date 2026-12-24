"""Results as the interface shows them: each function is what a page
displays, for the same options; the API only calls them. Available through
the `Corpus` (`corpus.document_list()`, `corpus.network("keywords")`...).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import pandas as pd

from .networks.analysis import normalize

#: The "Network lab" networks: screen unit -> Corpus method.
NETWORK_UNITS = ("authors", "keywords", "institutions", "countries", "cities",
                 "references", "cited-authors", "coupling")

#: Overlay by mean year applies to these units (and to coupling, carried by the
#: documents).
_OVERLAY = {"authors": "authors", "keywords": "keywords",
            "institutions": "institutions", "countries": "countries",
            "coupling": "documents"}


def _first_authors(corpus) -> pd.DataFrame:
    authors = corpus.authors
    first = authors[pd.to_numeric(authors["position"], errors="coerce").eq(1)]
    return (first[["eid", "name"]].drop_duplicates("eid")
            .rename(columns={"name": "first_author"}))


def document_list(corpus, n: Optional[int] = 100, sort: str = "citations") -> pd.DataFrame:
    """The documents themselves: title, first author, year, source, type, global
    and local citations, DOI. `sort`: ``citations`` (descending), ``year``
    (most recent first) or ``title``."""
    if sort not in ("citations", "year", "title"):
        raise ValueError("sort must be 'citations', 'year' or 'title'")
    d = corpus.documents[["eid", "title", "year", "source", "doc_type",
                          "doi", "cited_by"]].copy()
    d["year"] = pd.to_numeric(d["year"], errors="coerce").astype("Int64")
    d["citations"] = pd.to_numeric(d["cited_by"], errors="coerce").fillna(0).astype(int)
    d = d.drop(columns=["cited_by"])
    d = d.merge(corpus.local_citations(), on="eid", how="left")
    d["local_citations"] = d["local_citations"].fillna(0).astype(int)
    d = d.merge(_first_authors(corpus), on="eid", how="left")
    ascending = sort == "title"
    d = d.sort_values(sort, ascending=ascending, na_position="last")
    cols = ["title", "first_author", "year", "source", "doc_type", "citations",
            "local_citations", "doi"]
    d = d[cols].reset_index(drop=True)
    return d if n is None else d.head(n)


def most_normalized_documents(corpus, n: Optional[int] = 25) -> pd.DataFrame:
    """Documents ranked by normalised citations: relative to the mean of the
    documents of the same year."""
    d = corpus.documents[["eid", "title", "year", "source"]].copy()
    d["year"] = pd.to_numeric(d["year"], errors="coerce").astype("Int64")
    d = d.merge(corpus.normalized_citations(), on="eid", how="left")
    d = d.merge(_first_authors(corpus), on="eid", how="left")
    d = d.sort_values("normalized_citations", ascending=False)
    cols = ["title", "first_author", "year", "source", "citations",
            "year_mean_citations", "normalized_citations"]
    d = d[cols].reset_index(drop=True)
    return d if n is None else d.head(n)


def _unit_graph(corpus, unit: str, top_n: int, min_weight: int,
                kind: str, level: str, select: str = "citations",
                exclude_reviews: bool = False, counting: str = "full") -> Dict[str, Any]:
    from .networks import build as nets
    if unit == "coupling":
        if counting != "full":
            raise ValueError("A coupling link counts shared references: counting='full' only")
        return corpus.bibliographic_coupling(top_n, min_weight, select, exclude_reviews)
    if unit == "authors":
        return nets.co_authorship(corpus, top_n, min_weight, counting)
    if unit == "keywords":
        return nets.co_word(corpus, top_n, min_weight, kind, counting)
    if unit == "institutions":
        return nets.co_institution(corpus, top_n, min_weight, level, counting)
    if unit == "countries":
        return nets.co_country(corpus, top_n, min_weight, counting)
    if unit == "cities":
        return nets.co_city(corpus, top_n, min_weight, counting)
    if unit == "references":
        return nets.co_citation(corpus, top_n, min_weight, counting)
    if unit == "cited-authors":
        return nets.co_citation_authors(corpus, top_n, min_weight, counting)
    raise ValueError(f"unit must be one of {', '.join(NETWORK_UNITS)}")


def network(corpus, unit: str = "authors", top_n: int = 50, min_weight: int = 1,
            normalization: str = "none", overlay: bool = False,
            kind: str = "author", level: str = "parent",
            resolution: float = 1.0,
            exclude: Optional[Iterable[str]] = None,
            select: str = "citations",
            exclude_reviews: bool = False,
            algorithm: str = "louvain",
            overlay_score: str = "year",
            counting: str = "full") -> Dict[str, Any]:
    """The "Network lab" network: normalised links, communities, centralities,
    overlay by mean year (`overlay`) and summary (density, transitivity,
    modularity...). `counting`: "full" (a document gives each pair of its
    items 1) or "fractional" (1/(n - 1), every document weighing the same). `resolution`: granularity of the communities (above 1,
    more clusters). `exclude`: keywords left out (keywords network).
    `algorithm`: "louvain", "leiden", "walktrap" or "infomap". `overlay_score`: what the
    overlay shows, "year", "citations" or "normalized_citations"."""
    if exclude:
        corpus = corpus.without_keywords(exclude)
    graph = normalize(_unit_graph(corpus, unit, top_n, min_weight, kind, level, select,
                                  exclude_reviews, counting), normalization)
    overlay_unit = _OVERLAY.get(unit) if overlay else None
    graph = corpus.network_metrics(graph, overlay_unit=overlay_unit,
                                   level=level, resolution=resolution, kind=kind,
                                   algorithm=algorithm, overlay_score=overlay_score)
    graph["summary"] = corpus.network_summary(graph)
    return graph


def density_map(corpus, unit: str = "keywords", top_n: int = 50,
                min_weight: int = 1, size: int = 48, kind: str = "author",
                level: str = "parent",
                exclude: Optional[Iterable[str]] = None,
                layout: str = "mds", counting: str = "full") -> Dict[str, Any]:
    """The density map of a network: the grid, and every node at its
    position. `exclude`: keywords left out; `layout`: "mds" or "vos", the
    placement the density is drawn on (`networks.analysis.layout`)."""
    if exclude:
        corpus = corpus.without_keywords(exclude)
    graph = _unit_graph(corpus, unit, top_n, min_weight, kind, level, counting=counting)
    coords = corpus.network_layout(graph, layout)
    return {
        "nodes": [{"id": n["id"], "label": n["label"],
                   "occurrences": n["occurrences"],
                   "x": coords.get(n["id"], [0, 0])[0],
                   "y": coords.get(n["id"], [0, 0])[1]}
                  for n in graph["nodes"] if n["id"] in coords],
        "grid": corpus.network_density(graph, size=size, layout=layout),
        "n_nodes": graph["n_nodes"],
        "n_edges": graph["n_edges"],
    }


def term_network(corpus, field: str = "abstract", ngram: int = 2, top_n: int = 40,
                 min_weight: int = 2, min_documents: int = 2,
                 normalization: str = "none",
                 stopwords: Optional[Iterable[str]] = None,
                 base_stopwords: Optional[Iterable[str]] = None,
                 method: str = "ngram",
                 algorithm: str = "louvain") -> Dict[str, Any]:
    """The co-occurrence network of the text terms, measured (communities,
    centralities, summary), the one of the Text mining page. `stopwords` adds
    to the stop list, `base_stopwords` replaces the default one; `method` and
    `algorithm`: see `Corpus.top_terms` and `Corpus.network_metrics`."""
    graph = corpus.text_co_occurrence(field, ngram, top_n, min_weight,
                                      min_documents, stopwords, base_stopwords, method)
    graph = corpus.network_metrics(normalize(graph, normalization), algorithm=algorithm)
    graph["summary"] = corpus.network_summary(graph)
    return graph


def citation_graph(corpus, unit: str = "sources", top_n: int = 40,
                   min_weight: int = 1, level: str = "parent") -> Dict[str, Any]:
    """The direct citation network, measured, the one of the Citation network
    page."""
    graph = corpus.network_metrics(corpus.citation_network(unit, top_n, min_weight, level))
    graph["summary"] = corpus.network_summary(graph)
    return graph


def citation_balance(corpus, unit: str = "sources", top_n: int = 40,
                     min_weight: int = 1, level: str = "parent") -> pd.DataFrame:
    """Citations received minus citations given, per entity of the citation
    network. Positive: the entity is a source of ideas for the corpus;
    negative: it consumes more than it provides."""
    graph = corpus.citation_network(unit, top_n, min_weight, level)
    rows = {n["id"]: {"label": n["label"], "received": 0, "emitted": 0}
            for n in graph["nodes"]}
    for edge in graph["edges"]:
        weight = edge.get("weight", 1)
        if edge["target"] in rows:
            rows[edge["target"]]["received"] += weight
        if edge["source"] in rows:
            rows[edge["source"]]["emitted"] += weight
    table = pd.DataFrame(list(rows.values()),
                         columns=["label", "received", "emitted"])
    table["balance"] = table["received"] - table["emitted"]
    return table.sort_values("balance", ascending=False, kind="stable").reset_index(drop=True)
