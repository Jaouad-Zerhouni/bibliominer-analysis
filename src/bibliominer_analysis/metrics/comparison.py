"""Tables that set parts of a corpus side by side.

- `cross_table`: the documents of each value of one field carrying each value of
  another (countries by themes, institutions by themes);
- `specialization`: the activity index and the relative specialisation
  index of each country or institution in each theme;
- `collaboration_matrix`: the documents co-signed by two countries or two
  institutions, the units grouped by community;
- `compare_periods`: the ranking of one field in two periods, with the change
  of rank.

The values of a field are those of the three-field plot (`flows`): a value
counts once per document.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Optional, Sequence, Set

import pandas as pd

from .._stable import top_by_count
from .flows import FIELDS, _values_by_doc

UNITS = ("countries", "institutions")


def _check(field: str) -> None:
    if field not in FIELDS:
        raise ValueError("unknown field %r (expected: %s)" % (field, ", ".join(FIELDS)))


def _counts(by_doc: Dict[str, Set[str]], eids: Optional[Set[str]] = None) -> Counter:
    counts: Counter = Counter()
    for eid, vals in by_doc.items():
        if eids is None or eid in eids:
            counts.update(vals)
    return counts


def cross_table(corpus, rows: str = "countries", columns: str = "keywords",
                n_rows: int = 10, n_columns: int = 10) -> pd.DataFrame:
    """The documents of each row value that carry each column value.

    Columns: ``row``, ``column``, ``documents``, ``share``. ``share`` is the
    percentage of the row value's documents, so that a large country and a
    small one compare. The `n_rows` and `n_columns` values found in most
    documents are kept, in that order; every pair is listed, zeros included.
    """
    _check(rows)
    _check(columns)
    if rows == columns:
        raise ValueError("rows and columns must be two different fields")
    empty = pd.DataFrame(columns=["row", "column", "documents", "share"])
    by_row, by_col = _values_by_doc(corpus, rows), _values_by_doc(corpus, columns)
    if not by_row or not by_col:
        return empty
    row_counts = _counts(by_row)
    top_rows = [v for v, _ in top_by_count(row_counts, n_rows)]
    top_cols = [v for v, _ in top_by_count(_counts(by_col), n_columns)]
    keep_rows, keep_cols = set(top_rows), set(top_cols)
    pairs: Counter = Counter()
    for eid, rvals in by_row.items():
        cvals = by_col.get(eid)
        if not cvals:
            continue
        for a in rvals & keep_rows:
            for b in cvals & keep_cols:
                pairs[(a, b)] += 1
    t = pd.DataFrame([{"row": a, "column": b, "documents": int(pairs.get((a, b), 0)),
                       "total": int(row_counts[a])} for a in top_rows for b in top_cols])
    t["share"] = (100 * t["documents"] / t["total"]).round(1)
    return t.drop(columns="total")


def specialization(corpus, rows: str = "countries", columns: str = "keywords",
                   n_rows: int = 10, n_columns: int = 10,
                   min_documents: int = 1) -> pd.DataFrame:
    """Activity index and relative specialisation index (RSI) of each row
    value in each column value: is a country more present in a theme than
    in the corpus as a whole?

        AI = (D_rc / D_r) / (D_c / D)        RSI = (AI - 1) / (AI + 1)

    D counts the documents that have a value of both fields, D_r those of row
    value r, D_c those of column value c, D_rc those of both (full counting).
    AI = 1 (RSI = 0): the same weight as in the corpus; AI = 2: twice;
    RSI runs from -1 (absent) to 1. The `n_rows` and `n_columns` values
    found in most of those documents are kept, every pair listed; a row value
    needs ``min_documents`` documents (with one or two, every theme it lacks
    reads -1).

    Columns: ``row``, ``column``, ``documents``, ``activity_index``, ``rsi``.
    """
    _check(rows)
    _check(columns)
    if rows == columns:
        raise ValueError("rows and columns must be two different fields")
    empty = pd.DataFrame(columns=["row", "column", "documents", "activity_index", "rsi"])
    by_row, by_col = _values_by_doc(corpus, rows), _values_by_doc(corpus, columns)
    both = {eid for eid, vals in by_row.items() if vals and by_col.get(eid)}
    if not both:
        return empty
    total = len(both)
    row_counts, col_counts = _counts(by_row, both), _counts(by_col, both)
    top_rows = [v for v, _ in top_by_count(
        Counter({v: c for v, c in row_counts.items() if c >= min_documents}), n_rows)]
    if not top_rows:
        return empty
    top_cols = [v for v, _ in top_by_count(col_counts, n_columns)]
    keep_rows, keep_cols = set(top_rows), set(top_cols)
    pairs: Counter = Counter()
    for eid in both:
        for a in by_row[eid] & keep_rows:
            for b in by_col[eid] & keep_cols:
                pairs[(a, b)] += 1
    out = []
    for a in top_rows:
        for b in top_cols:
            d = int(pairs.get((a, b), 0))
            ai = (d / row_counts[a]) / (col_counts[b] / total)
            out.append({"row": a, "column": b, "documents": d,
                        "activity_index": round(ai, 2),
                        "rsi": round((ai - 1) / (ai + 1), 3)})
    return pd.DataFrame(out, columns=list(empty.columns))


def collaboration_matrix(corpus, unit: str = "countries", n: int = 15) -> pd.DataFrame:
    """The documents co-signed by two of the `n` most productive countries or
    institutions (parent organisations).

    Columns: ``row``, ``column``, ``documents``, ``community``. The units are
    grouped by their Louvain community in the collaboration network (the
    largest community first), then by documents; every ordered pair of two
    different units is listed, zeros included, so the table reads as a
    symmetric matrix.
    """
    if unit not in UNITS:
        raise ValueError("unknown unit %r (expected: %s)" % (unit, ", ".join(UNITS)))
    from ..networks.analysis import annotate
    from ..networks.build import co_country, co_institution
    graph = (co_country(corpus, n, 1) if unit == "countries"
             else co_institution(corpus, n, 1))
    empty = pd.DataFrame(columns=["row", "column", "documents", "community"])
    if not graph.get("nodes"):
        return empty
    graph = annotate(graph)
    nodes = sorted(graph["nodes"], key=lambda x: (int(x["community"]),
                                                  -int(x.get("occurrences", 0)),
                                                  str(x["label"])))
    weight = {}
    for e in graph.get("edges", []):
        weight[(str(e["source"]), str(e["target"]))] = int(e["weight"])
        weight[(str(e["target"]), str(e["source"]))] = int(e["weight"])
    rows = [{"row": a["label"], "column": b["label"],
             "documents": weight.get((str(a["id"]), str(b["id"])), 0),
             "community": int(a["community"])}
            for a in nodes for b in nodes if a["id"] != b["id"]]
    return pd.DataFrame(rows, columns=["row", "column", "documents", "community"])


def _years(corpus, period: Sequence[int]) -> Set[str]:
    first, last = int(period[0]), int(period[1])
    d = corpus.documents
    year = pd.to_numeric(d["year"], errors="coerce")
    return set(d.loc[(year >= first) & (year <= last), "eid"])


def _ranks(counts: Counter) -> Dict[str, int]:
    return {v: i + 1 for i, (v, _) in enumerate(top_by_count(counts))}


def compare_periods(corpus, first: Sequence[int], second: Sequence[int],
                    field: str = "keywords", n: int = 20) -> pd.DataFrame:
    """The ranking of one field in two periods, each ``(first_year, last_year)``.

    Columns: ``value``, ``documents_first``, ``documents_second``,
    ``rank_first``, ``rank_second``, ``rank_change``. The `n` first values of
    each period are kept; a rank is empty when the value has no document in
    that period. ``rank_change``: places gained from the first period to the
    second (negative when the value fell). Sorted on the second period's rank.
    """
    return _compare(corpus, _years(corpus, first), _years(corpus, second), field, n)


def compare_groups(corpus, first: Dict[str, Any], second: Dict[str, Any],
                   field: str = "keywords", n: int = 20) -> pd.DataFrame:
    """The ranking of one field in two groups of documents, each given by the
    arguments of `Corpus.filter` (``{"countries": ["Morocco"]}``,
    ``{"sources": [...], "years": (2015, 2024)}``). A document can belong to both.

    Same columns and order as `compare_periods`: ``value``, ``documents_first``,
    ``documents_second``, ``rank_first``, ``rank_second``, ``rank_change``.
    """
    eids = [set(corpus.filter(**dict(group)).documents["eid"]) for group in (first, second)]
    return _compare(corpus, eids[0], eids[1], field, n)


def _compare(corpus, first: Set[str], second: Set[str], field: str, n: int) -> pd.DataFrame:
    _check(field)
    cols = ["value", "documents_first", "documents_second", "rank_first", "rank_second",
            "rank_change"]
    by_doc = _values_by_doc(corpus, field)
    c1, c2 = _counts(by_doc, first), _counts(by_doc, second)
    r1, r2 = _ranks(c1), _ranks(c2)
    kept = list(dict.fromkeys([v for v, _ in top_by_count(c2, n)]
                              + [v for v, _ in top_by_count(c1, n)]))
    if not kept:
        return pd.DataFrame(columns=cols)
    rows = []
    for v in kept:
        a, b = r1.get(v), r2.get(v)
        rows.append({"value": v, "documents_first": int(c1.get(v, 0)),
                     "documents_second": int(c2.get(v, 0)), "rank_first": a,
                     "rank_second": b, "rank_change": (a - b) if a and b else None})
    last = len(kept) + max(len(r1), len(r2)) + 1
    rows.sort(key=lambda r: (r["rank_second"] or last, r["rank_first"] or last, r["value"]))
    return pd.DataFrame(rows, columns=cols)
