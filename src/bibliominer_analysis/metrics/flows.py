"""Flows between three dimensions of the corpus, for a Sankey diagram
(typically authors -> keywords -> sources).

Two values are linked when they appear in the same document; the width of
the link is the number of shared documents. Only the most frequent values of
each column are kept.
"""

from __future__ import annotations

from .._stable import top_by_count

from collections import Counter
from typing import Dict, List, Set

import pandas as pd

#: Available dimensions and how to extract their values per document.
FIELDS = ("authors", "keywords", "sources", "countries", "institutions")


def _values_by_doc(corpus, field: str) -> Dict[str, Set[str]]:
    """{eid -> values} for the requested dimension."""
    if field == "authors":
        # One node per person (Scopus identifier), not per name: see `people`.
        from .people import person_labels, person_rows
        a = person_rows(corpus)
        src = pd.DataFrame({"eid": a["eid"], "v": a["key"].map(person_labels(a))})
    elif field == "keywords":
        k = corpus.keywords
        k = k[(k["kind"] == "author") & k["keyword"].notna()]
        src = k[["eid", "keyword"]].rename(columns={"keyword": "v"})
    elif field == "sources":
        d = corpus.documents
        d = d[d["source"].notna() & (d["source"].map(str).str.strip() != "")]
        src = d[["eid", "source"]].rename(columns={"source": "v"})
    elif field == "countries":
        f = corpus.affiliations
        f = f[f["country"].notna() & (f["country"].map(str).str.strip() != "")]
        src = f[["eid", "country"]].rename(columns={"country": "v"})
    elif field == "institutions":
        from .production import _org_frame
        f = _org_frame(corpus, "parent")
        src = f[["eid", "org"]].rename(columns={"org": "v"})
    else:
        raise ValueError("unknown field %r (expected: %s)"
                         % (field, ", ".join(FIELDS)))

    out: Dict[str, Set[str]] = {}
    if src.empty:
        return out
    for eid, v in zip(src["eid"], src["v"]):
        out.setdefault(eid, set()).add(str(v).strip())
    return out


def _top_values(by_doc: Dict[str, Set[str]], n: int) -> Set[str]:
    counts: Counter = Counter()
    for vals in by_doc.values():
        counts.update(vals)
    return {v for v, _ in top_by_count(counts, n)}


def _links(left: Dict[str, Set[str]], right: Dict[str, Set[str]],
           keep_left: Set[str], keep_right: Set[str],
           depth: int) -> List[Dict[str, object]]:
    """Links between two columns, weighted by shared documents."""
    pairs: Counter = Counter()
    for eid, lvals in left.items():
        rvals = right.get(eid)
        if not rvals:
            continue
        for a in lvals & keep_left:
            for b in rvals & keep_right:
                pairs[(a, b)] += 1
    return [{"source": a, "target": b, "value": int(w), "depth": depth}
            for (a, b), w in pairs.items()]


def three_fields(corpus, left: str = "authors", middle: str = "keywords",
                 right: str = "sources", n: int = 10,
                 min_weight: int = 1) -> pd.DataFrame:
    """Links of a three-field plot.

    Columns: ``source``, ``target``, ``value``, ``depth``.

    ``depth`` is the source column (0 left, 1 middle), used to place the nodes.
    Values are prefixed with their column when two columns carry the same
    dimension, so that a node does not appear on both sides.
    """
    empty = pd.DataFrame(columns=["source", "target", "value", "depth"])
    fields = [left, middle, right]
    for f in fields:
        if f not in FIELDS:
            raise ValueError("unknown field %r (expected: %s)"
                             % (f, ", ".join(FIELDS)))

    cols = [_values_by_doc(corpus, f) for f in fields]
    if any(not c for c in cols):
        return empty

    # Disambiguation prefix: only if the dimension repeats.
    prefixes = ["", "", ""]
    for i, f in enumerate(fields):
        if fields.count(f) > 1:
            prefixes[i] = "%d· " % (i + 1)

    tops = [_top_values(c, n) for c in cols]
    for i, pfx in enumerate(prefixes):
        if pfx:
            cols[i] = {eid: {pfx + v for v in vals} for eid, vals in cols[i].items()}
            tops[i] = {pfx + v for v in tops[i]}

    links = (_links(cols[0], cols[1], tops[0], tops[1], 0)
             + _links(cols[1], cols[2], tops[1], tops[2], 1))
    links = [link for link in links if link["value"] >= min_weight]
    if not links:
        return empty

    return (pd.DataFrame(links)
              .sort_values(["depth", "value", "source", "target"],
                           ascending=[True, False, True, True], kind="stable")
              .reset_index(drop=True))
