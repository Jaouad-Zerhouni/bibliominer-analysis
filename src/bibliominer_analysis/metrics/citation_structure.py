"""The shape of the local citation network: late recognition, disruption, the
main path. All three read the citations between the documents of the corpus
(`local.citation_pairs`): a Scopus export gives each document's total
citations, not the year they came in, nor who cited it.

- Sleeping beauties (Ke, Ferrara, Radicchi & Flammini, 2015): with c_t the
  local citations received t years after publication and t_m the year of the
  peak,

      B = Σ_{t=0..t_m} ((c_{t_m} - c_0)/t_m · t + c_0 - c_t) / max(1, c_t)

  the area between the straight line from c_0 to the peak and the actual
  history: a long sleep, then a sudden peak, gives a high B. The awakening
  year is the one farthest below that line.
- Disruption index (Funk & Owen-Smith, 2017; Wu, Wang & Evans, 2019): among
  the later documents citing a document f or its references,
  ``CD = (n_i - n_j) / (n_i + n_j + n_k)``, n_i citing f alone, n_j citing f
  and one of its references, n_k citing its references but not f. 1: the
  field cites f in place of what came before (disruptive); -1: f is cited
  along with its sources (consolidating).
- Main path (Hummon & Doreian, 1989): the search path count (SPC) of a
  citation, the number of paths from the first documents to the last that go
  through it; the main path follows, from the start, the citation with the
  highest count, the backbone of the field's development.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional

import pandas as pd

from .local import _doc_frame, _labels, citation_pairs


def _documents(corpus) -> pd.DataFrame:
    """The documents with their label, year (number) and local citations."""
    d = _doc_frame(corpus)
    d["label"] = _labels(d)
    return d.set_index("eid", drop=False)


#: The columns of `sleeping_beauties`.
BEAUTY_COLUMNS = ["label", "title", "year", "local_citations", "awakening_year",
                  "peak_year", "peak_citations", "beauty"]


#: A sleeping beauty sleeps this many years at least before its awakening.
BEAUTY_MIN_SLEEP = 3


def sleeping_beauties(corpus, n: Optional[int] = 20,
                      min_citations: int = 5) -> pd.DataFrame:
    """The documents recognised late within the corpus, by beauty coefficient
    B (see the module).

    Only documents with ``min_citations`` local citations or more: a B on
    three citations says nothing. Only a positive B and an awakening
    `BEAUTY_MIN_SLEEP` years after publication or later: a document cited
    from its first years never slept. A citation dated before the document (an
    article in press) counts in its publication year. Columns: ``label``,
    ``title``, ``year``, ``local_citations``, ``awakening_year``,
    ``peak_year``, ``peak_citations``, ``beauty``. Sorted by B, then local
    citations.
    """
    pairs = citation_pairs(corpus)
    docs = _documents(corpus)
    last = docs["year"].max()
    if pairs.empty or pd.isna(last):
        return pd.DataFrame(columns=BEAUTY_COLUMNS)
    citing_year = docs["year"].reindex(pairs["citing"]).to_numpy()
    histories: Dict[str, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for cited, cy in zip(pairs["cited"], citing_year):
        if not pd.isna(cy):
            histories[cited][int(cy)] += 1
    rows = []
    for eid in sorted(histories):
        year = docs.at[eid, "year"]
        hist = histories[eid]
        total = sum(hist.values())
        if pd.isna(year) or total < min_citations:
            continue
        year = int(year)
        span = int(last) - year
        if span < 0:
            continue
        c = [0] * (span + 1)
        for cy, k in hist.items():
            c[min(max(cy - year, 0), span)] += k
        tm = max(range(len(c)), key=lambda t: (c[t], -t))
        beauty, ta = 0.0, 0
        if tm > 0:
            slope = (c[tm] - c[0]) / tm
            beauty = sum((slope * t + c[0] - c[t]) / max(1, c[t]) for t in range(tm + 1))
            norm = math.sqrt((c[tm] - c[0]) ** 2 + tm ** 2)
            dist = [abs((c[tm] - c[0]) * t - tm * c[t] + tm * c[0]) / norm
                    for t in range(tm + 1)]
            ta = max(range(tm + 1), key=lambda t: (dist[t], -t))
        if beauty <= 0 or ta < BEAUTY_MIN_SLEEP:
            continue
        rows.append({"eid": eid, "label": docs.at[eid, "label"], "title": docs.at[eid, "title"],
                     "year": year, "local_citations": int(total),
                     "awakening_year": year + ta, "peak_year": year + tm,
                     "peak_citations": int(c[tm]), "beauty": round(beauty, 2)})
    if not rows:
        return pd.DataFrame(columns=BEAUTY_COLUMNS)
    out = pd.DataFrame(rows).sort_values(["beauty", "local_citations", "eid"],
                                         ascending=[False, False, True], kind="stable")
    out = out[BEAUTY_COLUMNS].reset_index(drop=True)
    return out.head(n) if n else out


#: The columns of `disruption`.
DISRUPTION_COLUMNS = ["label", "title", "year", "local_citations", "local_references",
                      "citing_alone", "citing_both", "citing_references", "disruption"]


def disruption(corpus, n: Optional[int] = 20, min_citations: int = 3) -> pd.DataFrame:
    """Disruption index (CD) of the documents of the corpus, on its local
    citations (see the module).

    A document needs at least one reference in the corpus and
    ``min_citations`` local citations; the documents counted are those of
    its year or later. Columns: ``label``, ``title``, ``year``,
    ``local_citations``, ``local_references``, ``citing_alone`` (n_i),
    ``citing_both`` (n_j), ``citing_references`` (n_k), ``disruption``.
    Sorted by CD, then local citations.
    """
    pairs = citation_pairs(corpus)
    docs = _documents(corpus)
    if pairs.empty:
        return pd.DataFrame(columns=DISRUPTION_COLUMNS)
    cites: Dict[str, set] = defaultdict(set)      # citing -> cited
    cited_by: Dict[str, set] = defaultdict(set)   # cited -> citing
    for a, b in zip(pairs["citing"], pairs["cited"]):
        cites[a].add(b)
        cited_by[b].add(a)
    rows = []
    for f in sorted(cited_by):
        refs = cites.get(f, set())
        citers = cited_by[f]
        if not refs or len(citers) < min_citations:
            continue
        year = docs.at[f, "year"]
        later = set()
        for r in refs:
            later |= cited_by.get(r, set())
        later.discard(f)
        if not pd.isna(year):
            later = {x for x in later
                     if not pd.isna(docs.at[x, "year"]) and docs.at[x, "year"] >= year}
        n_j = sum(1 for x in citers if cites[x] & refs)
        n_i = len(citers) - n_j
        n_k = len(later - citers)
        rows.append({"eid": f, "label": docs.at[f, "label"], "title": docs.at[f, "title"],
                     "year": None if pd.isna(year) else int(year),
                     "local_citations": len(citers), "local_references": len(refs),
                     "citing_alone": n_i, "citing_both": n_j, "citing_references": n_k,
                     "disruption": round((n_i - n_j) / (n_i + n_j + n_k), 3)})
    if not rows:
        return pd.DataFrame(columns=DISRUPTION_COLUMNS)
    out = pd.DataFrame(rows).sort_values(["disruption", "local_citations", "eid"],
                                         ascending=[False, False, True], kind="stable")
    out = out[DISRUPTION_COLUMNS].reset_index(drop=True)
    out["year"] = out["year"].astype("Int64")
    return out.head(n) if n else out


def _flow_edges(pairs: pd.DataFrame, years: pd.Series) -> List[tuple]:
    """The citations as a flow of knowledge, cited -> citing: a citation to a
    later document (an article in press) is dropped, and of two documents of
    the same year citing each other, only the first citation in identifier
    order is kept."""
    out = []
    seen = set()
    for citing, cited in sorted(zip(pairs["citing"], pairs["cited"])):
        yc, yd = years.get(citing), years.get(cited)
        if pd.isna(yc) or pd.isna(yd) or yd > yc:
            continue
        if yd == yc and (citing, cited) in seen:
            continue
        seen.add((cited, citing))
        out.append((cited, citing))
    return out


def _topological(nodes: List[str], edges: List[tuple]) -> Optional[List[str]]:
    """Kahn's order, the smallest identifier first; None when a cycle is left."""
    succ: Dict[str, List[str]] = defaultdict(list)
    indeg = {v: 0 for v in nodes}
    for a, b in edges:
        succ[a].append(b)
        indeg[b] += 1
    ready = sorted(v for v in nodes if indeg[v] == 0)
    order = []
    while ready:
        v = ready.pop(0)
        order.append(v)
        for w in sorted(succ[v]):
            indeg[w] -= 1
            if indeg[w] == 0:
                ready.append(w)
                ready.sort()
    return order if len(order) == len(nodes) else None


def main_path(corpus) -> Dict[str, Any]:
    """The main path of the local citation network, by search path count
    (SPC; see the module), searched forward from the start.

    Each citation is a flow from the cited document to the citing one, older
    to newer; a cycle (two documents of the same year citing each other) is
    broken first. ``spc`` of a citation u -> v: the paths from a source (a
    document citing nothing in the corpus) to u, times those from v to a
    sink; ``spc_share`` divides by the number of source-to-sink paths. The
    main path starts with the citation of highest SPC leaving a source and
    then follows, from each document, its highest outgoing citation.

    Returns a graph to draw (``nodes``: ``id``, ``label``, ``year``,
    ``local_citations``, ``title``; ``edges``: ``source`` the citing
    document, ``target`` the cited one, ``spc``, ``spc_share``; ``directed``),
    and ``table``, the path in order: ``step``, ``label``, ``year``,
    ``title``, ``spc_share`` of the citation leading to it.
    """
    empty = {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0, "directed": True,
             "table": pd.DataFrame(columns=["step", "label", "year", "title", "spc_share"])}
    pairs = citation_pairs(corpus)
    if pairs.empty:
        return empty
    docs = _documents(corpus)
    edges = _flow_edges(pairs, docs["year"])
    if not edges:
        return empty
    nodes = sorted({v for e in edges for v in e})
    order = _topological(nodes, edges)
    if order is None:
        # A longer cycle within one year: the citations within a year are dropped.
        years = docs["year"]
        edges = [(a, b) for a, b in edges if years.get(a) != years.get(b)]
        nodes = sorted({v for e in edges for v in e})
        order = _topological(nodes, edges) if edges else None
        if order is None:
            return empty
    succ: Dict[str, List[str]] = defaultdict(list)
    pred: Dict[str, List[str]] = defaultdict(list)
    for a, b in edges:
        succ[a].append(b)
        pred[b].append(a)
    before = {v: 1.0 if not pred[v] else 0.0 for v in nodes}
    for v in order:
        for w in succ[v]:
            before[w] += before[v]
    after = {v: 1.0 if not succ[v] else 0.0 for v in nodes}
    for v in reversed(order):
        for w in succ[v]:
            after[v] += after[w]
    total = sum(before[v] for v in nodes if not succ[v])
    spc = {(a, b): before[a] * after[b] for a, b in edges}

    def best(candidates):
        # The highest count; a tie goes to the first identifiers.
        return min(candidates, key=lambda e: (-spc[e], e[0], e[1]))

    starts = [e for e in edges if not pred[e[0]]]
    path = [best(starts)]
    while succ[path[-1][1]]:
        v = path[-1][1]
        path.append(best([(v, w) for w in succ[v]]))
    on_path = [path[0][0]] + [b for _, b in path]

    def node(eid):
        y = docs.at[eid, "year"]
        return {"id": str(eid), "label": str(docs.at[eid, "label"]),
                "year": None if pd.isna(y) else int(y),
                "local_citations": int(len(pred_all[eid])),
                "title": None if pd.isna(docs.at[eid, "title"]) else str(docs.at[eid, "title"])}

    pred_all: Dict[str, set] = defaultdict(set)
    for a, b in zip(pairs["citing"], pairs["cited"]):
        pred_all[b].add(a)
    share = {e: round(spc[e] / total, 4) if total else 0.0 for e in path}
    table = pd.DataFrame([{"step": i + 1, "label": docs.at[eid, "label"],
                           "year": docs.at[eid, "year"], "title": docs.at[eid, "title"],
                           "spc_share": None if i == 0 else share[path[i - 1]]}
                          for i, eid in enumerate(on_path)])
    table["year"] = table["year"].astype("Int64")
    return {
        "nodes": [node(e) for e in on_path],
        # Drawn as the historiograph: from the citing document to the cited one.
        "edges": [{"source": str(b), "target": str(a), "spc": spc[(a, b)],
                   "spc_share": share[(a, b)]} for a, b in path],
        "n_nodes": len(on_path), "n_edges": len(path), "directed": True,
        "table": table,
    }
