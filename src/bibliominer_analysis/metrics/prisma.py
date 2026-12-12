"""The PRISMA 2020 flow of the corpus (Page et al., 2021, BMJ 372:n71): the
records each database returned, the duplicates removed, the exclusions of
each step with their reason, and the documents included.

The numbers are computed: identification from the "Databases" column the
cleaning writes when it combines Scopus and Web of Science (a document found
in both is one duplicate), each exclusion by applying its rule to the
corpus. What happened before the cleaned file can be given with
``records`` and ``duplicates``.

A step is ``(reason, rule)`` or ``(reason, rule, "eligibility")``; the rule
is what `Corpus.filter` takes (``{"years": (2006, 2025)}``,
``{"doc_types": ["Article", "Review"]}``), a function ``corpus -> corpus``,
or the EIDs of the excluded documents.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

#: The stages a step can belong to.
STAGES = ("screening", "eligibility")


def _identified(corpus) -> Dict[str, int]:
    """Records per database, read in the "Databases" column (or the single
    database of the export)."""
    docs = corpus.documents
    cells = docs.get("databases")
    if cells is None or cells.notna().sum() == 0:
        return {"Records": int(len(docs))}
    out: Dict[str, int] = {}
    for cell in cells.dropna().map(str):
        for name in (p.strip() for p in cell.split(";")):
            if name:
                out[name] = out.get(name, 0) + 1
    unknown = int(cells.isna().sum())
    if unknown:
        out["Database not stated"] = unknown
    return out


def _apply(corpus, rule: Any):
    """The corpus after one rule (see the module)."""
    if callable(rule):
        return rule(corpus)
    if isinstance(rule, Mapping):
        return corpus.filter(**rule)
    if isinstance(rule, (str, bytes)):
        rule = [rule]
    excluded = {str(e) for e in rule}
    keep = corpus.documents.loc[~corpus.documents["eid"].map(str).isin(excluded), "eid"]
    return corpus.filter(eids=list(keep))


def prisma(corpus, steps: Sequence[Tuple] = (), records: Optional[Mapping[str, int]] = None,
           duplicates: Optional[int] = None) -> Dict[str, Any]:
    """The PRISMA 2020 flow, from the corpus to the documents analysed.

    Returns ``{"identified": {database: n}, "duplicates": n, "screened": n,
    "steps": [{"reason", "stage", "excluded", "remaining"}], "included": n,
    "corpus": the included Corpus}``.

    ``records``: the records each database returned, when they differ from the
    file; ``duplicates``: removed before screening. Both are read from the
    corpus by default.
    """
    identified = dict(records) if records is not None else _identified(corpus)
    found = int(sum(identified.values()))
    if duplicates is None:
        duplicates = max(found - len(corpus), 0)
    current = corpus
    flow: List[Dict[str, Any]] = []
    for step in steps:
        if len(step) not in (2, 3):
            raise ValueError("a step is (reason, rule) or (reason, rule, stage)")
        reason, rule = step[0], step[1]
        stage = step[2] if len(step) == 3 else "screening"
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {', '.join(STAGES)}, not {stage!r}")
        after = _apply(current, rule)
        flow.append({"reason": str(reason), "stage": stage,
                     "excluded": len(current) - len(after), "remaining": len(after)})
        current = after
    order = [s["stage"] for s in flow]
    if order != sorted(order, key=STAGES.index):
        raise ValueError("eligibility steps come after the screening steps")
    return {"identified": identified, "duplicates": int(duplicates),
            "screened": int(len(corpus)), "steps": flow, "included": int(len(current)),
            "corpus": current}


def prisma_table(flow: Dict[str, Any]) -> pd.DataFrame:
    """The flow as a table, one row per box of the diagram: stage, box, n."""
    rows = [{"stage": "Identification", "box": f"Records identified from {db}", "n": n}
            for db, n in flow["identified"].items()]
    rows.append({"stage": "Identification", "box": "Duplicate records removed",
                 "n": flow["duplicates"]})
    rows.append({"stage": "Screening", "box": "Records screened", "n": flow["screened"]})
    for s in flow["steps"]:
        rows.append({"stage": s["stage"].capitalize(), "box": f"Excluded: {s['reason']}",
                     "n": s["excluded"]})
    rows.append({"stage": "Included", "box": "Documents included in the analysis",
                 "n": flow["included"]})
    return pd.DataFrame(rows, columns=["stage", "box", "n"])
