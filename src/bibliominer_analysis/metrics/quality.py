"""Data quality: what the corpus allows to compute.

Without references, no local citations; without an ISSN, no quartile;
without an abstract, no text mining. This module lists these limits before
the analysis.

A missing value can be written "", "nan" or "None": each counts as missing.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List

import pandas as pd

#: All the ways of writing a missing value, whatever its origin.
_MISSING = frozenset(["", "nan", "none", "na", "null", "<na>", "nat", "-"])

#: Reading thresholds, markers of caution: a "partial" indicator is cited with its coverage.
READY, PARTIAL, LIMITED = "ready", "partial", "limited"
_READY_AT = 90.0
_PARTIAL_AT = 50.0


def is_filled(series: pd.Series) -> pd.Series:
    """Mask of the values that are really filled in: converted to text,
    stripped, and compared with every way of writing a missing value.
    """
    if series is None or len(series) == 0:
        return pd.Series([], dtype=bool)
    text = series.map(str).str.strip().str.lower()
    return ~text.isin(_MISSING)


def _share(series: pd.Series) -> float:
    n = len(series)
    return round(100.0 * int(is_filled(series).sum()) / n, 1) if n else 0.0


def _status(share: float) -> str:
    if share >= _READY_AT:
        return READY
    if share >= _PARTIAL_AT:
        return PARTIAL
    return LIMITED


#: Field -> the analyses it makes possible.
_DOCUMENT_FIELDS = [
    ("title", "Title", "Document lists, local citation matching by title"),
    ("year", "Year", "Everything time-based: production, growth, trends"),
    ("source", "Source", "Sources, Bradford, SCImago"),
    ("doc_type", "Document type", "Type filter and breakdown"),
    ("cited_by", "Citations", "All impact indices: h, g, i10, e, m"),
    ("doi", "DOI", "Local citation matching, deduplication"),
    ("issn", "ISSN", "SCImago matching, hence quartiles and SJR"),
    ("abstract", "Abstract", "Text mining on abstracts"),
    ("open_access", "Open access", "Open access status and routes"),
    ("publisher", "Publisher", "Publisher breakdown"),
    ("language", "Language", "Language breakdown"),
]


def field_completeness(corpus) -> pd.DataFrame:
    """Fill rate of every field, and what it conditions.

    Columns: ``field``, ``label``, ``filled``, ``total``, ``share``,
    ``status``, ``unlocks``.
    """
    cols = ["field", "label", "filled", "total", "share", "status", "unlocks"]
    docs = corpus.documents
    if docs.empty:
        return pd.DataFrame(columns=cols)

    total = len(docs)
    rows = []
    for field, label, unlocks in _DOCUMENT_FIELDS:
        if field not in docs.columns:
            rows.append({"field": field, "label": label, "filled": 0,
                         "total": total, "share": 0.0, "status": LIMITED,
                         "unlocks": unlocks})
            continue
        filled = int(is_filled(docs[field]).sum())
        share = round(100.0 * filled / total, 1) if total else 0.0
        rows.append({"field": field, "label": label, "filled": filled,
                     "total": total, "share": share, "status": _status(share),
                     "unlocks": unlocks})
    return pd.DataFrame(rows, columns=cols)


def _with_a_city(affiliations: pd.DataFrame) -> pd.DataFrame:
    """The affiliations that must have a city: "site: virtual" (a virtual
    laboratory, several sites) has none by decision. A dataset without this
    column keeps every affiliation.
    """
    if "site" not in affiliations.columns:
        return affiliations
    site = affiliations["site"].map(lambda v: str(v).strip().lower()
                                    if isinstance(v, str) else "")
    from ..io.schema import VIRTUAL_SITE
    return affiliations[site != VIRTUAL_SITE]


def table_completeness(corpus) -> pd.DataFrame:
    """Fill rate of the linked tables: authors, affiliations, keywords,
    references.

    Columns: ``table``, ``field``, ``filled``, ``total``, ``share``,
    ``status``.
    """
    cols = ["table", "field", "filled", "total", "share", "status"]
    checks = [
        ("authors", "name"), ("authors", "scopus_id"),
        ("affiliations", "parent1"), ("affiliations", "subparent"),
        ("affiliations", "city"), ("affiliations", "country"),
        ("keywords", "keyword"),
        ("references", "ref_doi"), ("references", "ref_year"),
        ("references", "ref_title"),
    ]
    rows = []
    for table_name, field in checks:
        table = getattr(corpus, table_name, None)
        if table is None or table.empty or field not in table.columns:
            rows.append({"table": table_name, "field": field, "filled": 0,
                         "total": 0 if table is None else len(table),
                         "share": 0.0, "status": LIMITED})
            continue
        if table_name == "affiliations" and field == "city":
            table = _with_a_city(table)
        filled = int(is_filled(table[field]).sum()) if len(table) else 0
        share = round(100.0 * filled / len(table), 1) if len(table) else 0.0
        rows.append({"table": table_name, "field": field, "filled": filled,
                     "total": len(table), "share": share,
                     "status": _status(share)})
    return pd.DataFrame(rows, columns=cols)


from ..io.reader import DUPLICATES_REMOVED, _year_text  # noqa: E402


def _norm_title(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    s = unicodedata.normalize("NFKD", value)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def duplicates(corpus) -> pd.DataFrame:
    """Duplicates found in the corpus.

    Columns: ``kind``, ``key``, ``documents``, ``titles``, ``status``. A
    document listed twice (same DOI, or same title, year and authors without
    DOI) is counted once: its row says which version stays and which were left
    out (`reader.drop_duplicate_documents`). Two documents that share only a
    title, a conference and a journal version for instance, are listed too;
    both are counted.
    """
    cols = ["kind", "key", "documents", "titles", "status"]
    docs = corpus.documents
    if docs.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    if DUPLICATES_REMOVED in docs.columns:
        kept = docs[is_filled(docs[DUPLICATES_REMOVED])]
        has_doi = (is_filled(kept["doi"]) if "doi" in kept.columns
                   else pd.Series(False, index=kept.index))
        found = []
        for i in kept.index:
            left = str(kept.at[i, DUPLICATES_REMOVED])
            if has_doi[i]:
                kind, key = "DOI", str(kept.at[i, "doi"]).strip().lower()
            else:
                kind, key = "Title", _norm_title(kept.at[i, "title"])[:80]
            year = _year_text(kept.at[i, "year"])
            here = "%s (%s)" % (kept.at[i, "eid"], year) if year else str(kept.at[i, "eid"])
            found.append({"kind": kind, "key": key, "documents": 1 + len(left.split("; ")),
                          "titles": str(kept.at[i, "title"])[:60],
                          "status": "Counted once: %s kept, %s left out" % (here, left)})
        rows += sorted(found, key=lambda r: (r["kind"], r["key"]))

    if "title" in docs.columns:
        d = docs.copy()
        d["key"] = d["title"].map(_norm_title)
        d = d[d["key"].str.len() >= 25]
        for key, g in d.groupby("key"):
            if len(g) > 1:
                rows.append({"kind": "Title", "key": key[:80], "documents": len(g),
                             "titles": " | ".join(str(t)[:60] for t in g["title"]),
                             "status": "Counted separately: different DOI, year or authors"})

    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows, columns=cols).sort_values(
        "documents", ascending=False, kind="stable").reset_index(drop=True)


def anomalies(corpus) -> pd.DataFrame:
    """Inconsistencies that distort the indicators without raising an error.

    Columns: ``check``, ``documents``, ``share``, ``severity``, ``detail``.
    """
    cols = ["check", "documents", "share", "severity", "detail"]
    docs = corpus.documents
    if docs.empty:
        return pd.DataFrame(columns=cols)

    total = len(docs)
    years = pd.to_numeric(docs.get("year"), errors="coerce")
    cites = pd.to_numeric(docs.get("cited_by"), errors="coerce")
    from .growth import complete_years, is_in_press
    pressed = is_in_press(docs)
    complete = complete_years(corpus)
    final_last = int(complete.index.max()) if not complete.empty else None

    with_authors = set(corpus.authors["eid"]) if not corpus.authors.empty else set()
    with_aff = set(corpus.affiliations["eid"]) if not corpus.affiliations.empty else set()
    with_refs = set(corpus.references["eid"]) if not corpus.references.empty else set()
    with_kw = set(corpus.keywords["eid"]) if not corpus.keywords.empty else set()
    eids = set(docs["eid"])

    def row(check, n, severity, detail):
        return {"check": check, "documents": int(n),
                "share": round(100.0 * n / total, 1) if total else 0.0,
                "severity": severity, "detail": detail}

    rows = [
        row("Missing year", int(years.isna().sum()), "high",
            "Excluded from every time-based indicator."),
        row("Article in press", int(pressed.sum()), "low",
            "Not yet in a volume, often dated to the next year: left out of the "
            "growth rates (CAGR, AGR, RGR)."),
        # After the last complete year (`growth.partial_years`).
        row("Year after the last complete year",
            int((years > final_last).sum()) if final_last is not None else 0, "low",
            "An unfinished last year (indexing in progress, or dated to the next "
            "volume): left out of the growth rates; it stretches the time axis."),
        row("Negative or unreadable citations", int((cites < 0).sum()), "high",
            "Impact indices would be wrong."),
        row("No author", len(eids - with_authors), "high",
            "Absent from author rankings and from co-authorship."),
        row("No affiliation", len(eids - with_aff), "medium",
            "Absent from institutions, cities and countries."),
        row("No reference", len(eids - with_refs), "medium",
            "Cannot cite locally, nor take part in coupling."),
        row("No keyword", len(eids - with_kw), "medium",
            "Absent from co-word, thematic map and evolution."),
    ]
    return pd.DataFrame(rows, columns=cols)


def indicator_readiness(corpus) -> pd.DataFrame:
    """Which analysis is reliable on this corpus.

    Columns: ``analysis``, ``status``, ``coverage``, ``basis``, ``note``. Each
    row links a family of analyses to the field it depends on, with its real
    coverage.
    """
    cols = ["analysis", "status", "coverage", "basis", "note"]
    docs = corpus.documents
    if docs.empty:
        return pd.DataFrame(columns=cols)

    def share_of(table, field) -> float:
        t = getattr(corpus, table, None)
        if t is None or t.empty or field not in t.columns:
            return 0.0
        if table == "affiliations" and field == "city":
            t = _with_a_city(t)
            if t.empty:
                return 0.0
        return round(100.0 * int(is_filled(t[field]).sum()) / len(t), 1)

    rows: List[Dict[str, Any]] = []

    def add(analysis, coverage, basis, note):
        rows.append({"analysis": analysis, "status": _status(coverage),
                     "coverage": coverage, "basis": basis, "note": note})

    add("Production and growth", _share(docs.get("year", pd.Series(dtype=object))),
        "Publication year",
        "Documents without a year are excluded from every time series.")

    add("Impact indices (h, g, i10, e, m)",
        _share(docs.get("cited_by", pd.Series(dtype=object))), "Citation count",
        "Computed on THIS corpus, not on each person's whole body of work.")

    add("Author analysis", share_of("authors", "name"), "Author names",
        "Scopus identifier present on %.0f %% of rows, homonyms are only "
        "separable where it is." % share_of("authors", "scopus_id"))

    add("Institutions", share_of("affiliations", "parent1"), "Parent organisation",
        "Internal units filled on %.0f %% of affiliations."
        % share_of("affiliations", "subparent"))

    add("Cities and geography", share_of("affiliations", "city"), "City",
        "Drives the local / national / international collaboration scale.")

    add("Keywords and thematic map", share_of("keywords", "keyword"), "Keywords",
        "Co-word, thematic map and evolution all rest on this field.")

    add("Text mining", _share(docs.get("abstract", pd.Series(dtype=object))),
        "Abstract", "Terms are extracted from titles and abstracts.")

    # Local citations depend on the references' DOIs and on the matches actually found.
    ref_doi = share_of("references", "ref_doi")
    from .local import citation_pairs
    pairs = len(citation_pairs(corpus))
    add("Local citations and historiograph", ref_doi, "Reference DOIs",
        "%d internal citation links actually matched." % pairs)

    from .scimago import scimago_coverage
    try:
        cov = scimago_coverage(corpus)
    except (OSError, ValueError) as exc:
        # An unreadable reference file is reported in the table.
        add("SCImago quartiles and SJR", 0.0, "ISSN matching",
            "Reference file unreadable: %s" % exc)
    else:
        add("SCImago quartiles and SJR", cov["document_share"], "ISSN matching",
            "%d of %d sources matched." % (cov["matched_sources"], cov["sources"]))

    add("Open access", _share(docs.get("open_access", pd.Series(dtype=object))),
        "Open access flag",
        "Scopus only flags OPEN articles; a blank is not a closed article.")

    return pd.DataFrame(rows, columns=cols)


def quality_summary(corpus) -> Dict[str, Any]:
    """Overview: how many analyses are fully usable."""
    readiness = indicator_readiness(corpus)
    dup = duplicates(corpus)
    anom = anomalies(corpus)
    if readiness.empty:
        return {"documents": 0, "analyses": 0, "ready": 0, "partial": 0,
                "limited": 0, "duplicate_groups": 0, "high_severity_issues": 0,
                "mean_coverage": 0.0}

    counts = readiness["status"].value_counts()
    high = anom[(anom["severity"] == "high") & (anom["documents"] > 0)]
    return {
        "documents": int(len(corpus.documents)),
        "analyses": int(len(readiness)),
        "ready": int(counts.get(READY, 0)),
        "partial": int(counts.get(PARTIAL, 0)),
        "limited": int(counts.get(LIMITED, 0)),
        "duplicate_groups": int(len(dup)),
        "high_severity_issues": int(len(high)),
        "mean_coverage": round(float(readiness["coverage"].mean()), 1),
    }
