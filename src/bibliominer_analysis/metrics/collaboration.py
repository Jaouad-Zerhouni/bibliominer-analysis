"""Collaboration and productivity indicators.

- Degree of collaboration (Subramanyam, 1983): ``C = Nm / (Nm + Ns)``, the
  share of co-authored documents.
- Collaborative index (Lawani, 1980): ``CI = Σ(j · f_j) / N``, the mean
  number of authors per document.
- Collaboration coefficient (Ajiferuke, Burrell & Tague, 1988):
  ``CC = 1 - [Σ(f_j / j)] / N``, between 0 and 1.
- Modified collaboration coefficient (Savanur & Srikanth, 2010):
  ``MCC = (A / (A - 1)) × [1 - Σ(f_j / j) / N]``, A the distinct authors of
  the collection; it can reach 1, which CC cannot.
- Co-authorship index (Garg & Padhi, 2001):
  ``CAI = [(N_ij / N_i0) / (N_0j / N_00)] × 100``, an authorship type's
  share in a period against its overall share (100 = the average).
- Average author productivity: ``AAPP = documents / distinct authors``.
- Price's law: the square root of the authors produces half of the
  signatures; the gap to observation is given.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import pandas as pd


def _authors_per_doc(corpus) -> pd.Series:
    """Number of distinct authors per document: people, by their Scopus
    identifier (see `people`)."""
    from .people import authors_per_document
    return authors_per_document(corpus)


def collaboration_indicators(corpus) -> Dict[str, Any]:
    """All the collaboration indicators in one call."""
    per_doc = _authors_per_doc(corpus)
    n = int(len(per_doc))
    if n == 0:
        return {"documents": 0, "single_authored": 0, "multi_authored": 0,
                "degree_of_collaboration": None, "collaborative_index": None,
                "collaborative_coefficient": None,
                "modified_collaborative_coefficient": None,
                "authors": 0, "aapp": None, "max_authors": 0}

    single = int((per_doc == 1).sum())
    multi = n - single

    # f_j: number of documents with j authors.
    f = per_doc.value_counts().sort_index()
    j = f.index.to_numpy(dtype=float)
    fj = f.to_numpy(dtype=float)

    ci = float((j * fj).sum() / n)
    cc = float(1 - (fj / j).sum() / n)
    a_max = int(per_doc.max())
    n_authors = corpus.n_authors()
    # A = distinct authors of the collection, not the maximum per document.
    mcc = float(cc * n_authors / (n_authors - 1)) if n_authors > 1 else 0.0
    return {
        "documents": n,
        "single_authored": single,
        "multi_authored": multi,
        "degree_of_collaboration": round(multi / n, 4),
        # Lawani's (1980) collaborative index, over all documents; `main_information`'s
        # "collaboration_index" (Elango & Rajendran, 2012) covers co-authored documents only.
        "collaborative_index": round(ci, 4),
        "collaborative_coefficient": round(cc, 4),
        "modified_collaborative_coefficient": round(mcc, 4),
        "authors": n_authors,
        # Average productivity: documents per distinct author.
        "aapp": round(n / n_authors, 4) if n_authors else None,
        "max_authors": a_max,
    }


def authorship_pattern(corpus) -> pd.DataFrame:
    """Distribution of documents by number of authors."""
    per_doc = _authors_per_doc(corpus)
    empty = pd.DataFrame(columns=["authors", "documents", "share"])
    if per_doc.empty:
        return empty
    f = per_doc.value_counts().sort_index()
    df = pd.DataFrame({"authors": f.index.astype(int),
                       "documents": f.to_numpy(dtype=int)})
    df["share"] = (100 * df["documents"] / df["documents"].sum()).round(2)
    return df.reset_index(drop=True)


#: Authorship categories of the CAI, as used in the literature.
_CAI_BINS = [("single", 1, 1), ("two", 2, 2), ("three", 3, 3),
             ("multi", 4, None)]


def cai(corpus, block_years: int = 5) -> pd.DataFrame:
    """Co-authorship index per period of `block_years` years (100 = the
    corpus average; 150 = 1.5 times more documents of this type than expected).
    """
    per_doc = _authors_per_doc(corpus)
    empty = pd.DataFrame(columns=["period", "documents", "single", "two",
                                  "three", "multi", "cai_single", "cai_two",
                                  "cai_three", "cai_multi"])
    if per_doc.empty:
        return empty

    years = pd.to_numeric(corpus.documents.set_index("eid")["year"],
                          errors="coerce")
    df = pd.DataFrame({"n_authors": per_doc})
    df["year"] = years.reindex(df.index)
    df = df.dropna(subset=["year"])
    if df.empty:
        return empty

    y0 = int(df["year"].min())
    df["block"] = ((df["year"].astype(int) - y0) // block_years).astype(int)

    def band(k: int) -> str:
        for name, lo, hi in _CAI_BINS:
            if k >= lo and (hi is None or k <= hi):
                return name
        return "multi"

    df["band"] = df["n_authors"].map(band)

    n00 = len(df)                                   # all documents
    n0j = df["band"].value_counts()                 # per type, all blocks

    rows = []
    for block, g in df.groupby("block"):
        ni0 = len(g)                                # documents of the block
        start = y0 + block * block_years
        end = min(start + block_years - 1, int(df["year"].max()))
        row: Dict[str, Any] = {
            "period": "%d-%d" % (start, end) if end > start else str(start),
            "documents": ni0,
        }
        counts = g["band"].value_counts()
        for name, _lo, _hi in _CAI_BINS:
            nij = int(counts.get(name, 0))
            row[name] = nij
            total_j = int(n0j.get(name, 0))
            # CAI undefined if this authorship type exists nowhere.
            row["cai_" + name] = (round(((nij / ni0) / (total_j / n00)) * 100, 1)
                                  if ni0 and total_j else None)
        rows.append(row)

    return pd.DataFrame(rows)


def price_law(corpus) -> Dict[str, Any]:
    """Price's law: √N authors should produce half of the signatures. Theory
    and observation side by side."""
    a = corpus.authors
    a = a[a["name"].notna() & (a["name"].map(str).str.strip() != "")]
    if a.empty:
        return {"authors": 0, "expected_core": 0, "observed_share": None,
                "half_reached_with": None}

    key = a["scopus_id"].fillna("name:" + a["name"].map(str))
    per_author = (a.assign(key=key).drop_duplicates(subset=["key", "eid"])
                   .groupby("key").size().sort_values(ascending=False, kind="stable"))

    n_authors = int(len(per_author))
    total = int(per_author.sum())
    core = int(round(math.sqrt(n_authors)))

    observed = int(per_author.head(core).sum()) if core else 0
    cum = per_author.cumsum()
    reached = int((cum < total / 2).sum() + 1) if total else 0

    return {
        "authors": n_authors,
        "signatures": total,
        # Number of authors the law designates as the "core".
        "expected_core": core,
        # Share actually produced by this core (the law predicts 50 %).
        "observed_share": round(100 * observed / total, 1) if total else None,
        # Number of authors actually needed to reach half.
        "half_reached_with": reached,
    }


def authorship_groups(corpus) -> pd.DataFrame:
    """Documents by number of authors: 1, 2, 3, 4+.

    Columns: ``group``, ``min_authors``, ``documents``, ``share``,
    ``citations``, ``citations_per_document``. The four rows are always present.
    """
    labels = [(1, "1 author"), (2, "2 authors"), (3, "3 authors"), (4, "4+ authors")]
    cols = ["group", "min_authors", "documents", "share", "citations",
            "citations_per_document"]

    a = corpus.authors
    a = a[a["name"].notna() & (a["name"].map(str).str.strip() != "")]
    docs = corpus.documents[["eid"]].copy()
    docs["citations"] = pd.to_numeric(corpus.documents["cited_by"],
                                      errors="coerce").fillna(0).astype(int)
    if a.empty or docs.empty:
        return pd.DataFrame([{"group": lab, "min_authors": k, "documents": 0,
                              "share": 0.0, "citations": 0,
                              "citations_per_document": 0.0}
                             for k, lab in labels], columns=cols)

    per_doc = _authors_per_doc(corpus).rename("n_authors")
    docs = docs.merge(per_doc, left_on="eid", right_index=True, how="left")
    docs["n_authors"] = docs["n_authors"].fillna(0).astype(int)
    # A document without an identified author is left out.
    docs = docs[docs["n_authors"] > 0]
    total = len(docs)

    rows = []
    for k, label in labels:
        sub = docs[docs["n_authors"] == k] if k < 4 else docs[docs["n_authors"] >= 4]
        n = int(len(sub))
        cites = int(sub["citations"].sum())
        rows.append({
            "group": label,
            "min_authors": k,
            "documents": n,
            "share": round(100.0 * n / total, 1) if total else 0.0,
            "citations": cites,
            "citations_per_document": round(cites / n, 2) if n else 0.0,
        })
    return pd.DataFrame(rows, columns=cols)


#: The columns of `collaboration_over_time`.
COLLABORATION_YEAR_COLUMNS = ["year", "documents", "single_authored", "authors_per_document",
                              "degree_of_collaboration", "collaborative_coefficient",
                              "international_documents", "international_share"]


def collaboration_over_time(corpus) -> pd.DataFrame:
    """The collaboration of each publication year.

    Columns: ``year``; ``documents``, those with at least one author;
    ``single_authored``; ``authors_per_document`` (Lawani's CI of the year);
    ``degree_of_collaboration`` (Subramanyam); ``collaborative_coefficient``
    (Ajiferuke); ``international_documents``, signed from two countries or
    more, and ``international_share``, their percentage of the year's
    documents with a known country. Every year between the first and the
    last, empty ones included (their indicators empty).
    """
    per_doc = _authors_per_doc(corpus)
    years = pd.to_numeric(corpus.documents["year"], errors="coerce")
    docs = pd.DataFrame({"eid": corpus.documents["eid"], "year": years}).dropna()
    if docs.empty:
        return pd.DataFrame(columns=COLLABORATION_YEAR_COLUMNS)
    aff = corpus.affiliations
    aff = aff[aff["country"].notna() & (aff["country"].map(str).str.strip() != "")]
    countries = aff.groupby("eid")["country"].nunique()
    rows = []
    for y in range(int(docs["year"].min()), int(docs["year"].max()) + 1):
        eids = docs.loc[docs["year"] == y, "eid"]
        a = per_doc.reindex(eids).dropna().to_numpy(dtype=float)
        c = countries.reindex(eids).dropna()
        n = int(a.size)
        intl = int((c > 1).sum())
        rows.append({
            "year": y, "documents": n,
            "single_authored": int((a == 1).sum()),
            "authors_per_document": round(float(a.mean()), 2) if n else None,
            "degree_of_collaboration": round(float((a > 1).sum()) / n, 4) if n else None,
            "collaborative_coefficient": round(float(1 - (1 / a).sum() / n), 4) if n else None,
            "international_documents": intl,
            "international_share": round(100 * intl / len(c), 1) if len(c) else None,
        })
    return pd.DataFrame(rows, columns=COLLABORATION_YEAR_COLUMNS)


#: The values of ``Corpus.filter(collaboration=...)``.
COLLABORATION_KINDS = ("single", "national", "international")


def collaboration_kinds(corpus) -> Dict[str, str]:
    """eid -> the document's collaboration: ``"international"`` (affiliations in two
    countries or more, whatever the number of authors), ``"single"`` (one author),
    ``"national"`` (several authors, at most one country known). A document without any
    author and in fewer than two countries has no kind."""
    from .people import authors_per_document
    per_doc = authors_per_document(corpus)
    aff = corpus.affiliations
    aff = aff[aff["country"].notna() & (aff["country"].map(str).str.strip() != "")]
    countries = aff.groupby("eid")["country"].nunique()
    out: Dict[str, str] = {}
    for eid in corpus.documents["eid"]:
        if countries.get(eid, 0) >= 2:
            out[eid] = "international"
        elif per_doc.get(eid, 0) == 1:
            out[eid] = "single"
        elif per_doc.get(eid, 0) >= 2:
            out[eid] = "national"
    return out
