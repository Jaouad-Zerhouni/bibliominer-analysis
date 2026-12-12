"""Impact indices: h, g, and derived ones.

- h (Hirsch, 2005): the largest *h* such that *h* documents each have at
  least *h* citations.
- g (Egghe, 2006): the largest *g* such that the *g* most cited documents
  total at least *g²* citations; always ≥ h.

Citations are the database's (`Cited by`): global citations, not only those
received within the corpus.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


def h_index(citations: Iterable[int]) -> int:
    """h-index of a series of citation counts."""
    c = np.sort(np.asarray([x for x in citations if x is not None and x >= 0],
                           dtype=float))[::-1]
    if c.size == 0:
        return 0
    ranks = np.arange(1, c.size + 1)
    return int(np.max(np.where(c >= ranks, ranks, 0)))


def g_index(citations: Iterable[int]) -> int:
    """g-index of a series of citation counts."""
    c = np.sort(np.asarray([x for x in citations if x is not None and x >= 0],
                           dtype=float))[::-1]
    if c.size == 0:
        return 0
    ranks = np.arange(1, c.size + 1)
    cumulative = np.cumsum(c)
    ok = cumulative >= ranks ** 2
    return int(np.max(np.where(ok, ranks, 0)))


def i10_index(citations: Iterable[int]) -> int:
    """Number of documents with at least 10 citations."""
    return int(sum(1 for x in citations if x is not None and x >= 10))


def e_index(citations: Iterable[int]) -> float:
    """e-index (Zhang, 2009): the citations of the h-core beyond h².

        e = √(sum of the citations of the h core articles - h²)

    Two authors with h = 10 can have 100 or 5,000 citations in their core; e
    tells them apart. Always ≥ 0.
    """
    c = np.sort(np.asarray([x for x in citations if x is not None and x >= 0],
                           dtype=float))[::-1]
    if c.size == 0:
        return 0.0
    h = h_index(c)
    if h == 0:
        return 0.0
    excess = float(c[:h].sum()) - h ** 2
    return round(float(np.sqrt(max(excess, 0.0))), 2)


def m_index(h: int, first_year, last_year) -> Optional[float]:
    """m = h / years of activity, to compare careers of different lengths.
    `last_year` is the corpus's last year, never the current year.
    """
    if first_year is None or last_year is None:
        return None
    if pd.isna(first_year) or pd.isna(last_year):
        return None
    span = int(last_year) - int(first_year) + 1
    if span <= 0:
        return None
    return round(h / span, 2)


# At corpus level

def citation_summary(documents: pd.DataFrame) -> dict:
    """What the citation counts of a corpus are made of.

    - an unknown count (empty in the export) adds nothing to the indices and is
      left out of the mean and of the uncited (`citations_unknown`);
    - `citation_sources`: the documents counted by each database. Scopus and
      Web of Science do not index the same citing documents.
    """
    cites = pd.to_numeric(documents["cited_by"], errors="coerce").fillna(0).astype(int)
    known = (documents["cited_known"].fillna(True).astype(bool)
             if "cited_known" in documents.columns else pd.Series(True, index=documents.index))
    sources = (documents.loc[known, "cited_by_source"].dropna().map(str).value_counts()
               if "cited_by_source" in documents.columns else pd.Series(dtype=int))
    n_known = int(known.sum())
    return {
        "citations": int(cites.sum()),
        "citations_known": n_known,
        "citations_unknown": int(len(cites) - n_known),
        "citations_per_doc": round(float(cites[known].sum()) / n_known, 2) if n_known else 0.0,
        "uncited": int(((cites == 0) & known).sum()),
        "citation_sources": {str(k): int(v) for k, v in sources.items()},
    }


def corpus_impact(corpus) -> dict:
    """Impact indices of the whole corpus (see `citation_summary` for what
    the counts are made of)."""
    cites = pd.to_numeric(corpus.documents["cited_by"],
                          errors="coerce").fillna(0).astype(int)
    summary = citation_summary(corpus.documents)
    return {
        "documents": int(len(cites)),
        "citations": summary["citations"],
        "citations_per_doc": summary["citations_per_doc"],
        "h_index": h_index(cites),
        "g_index": g_index(cites),
        "i10_index": i10_index(cites),
        "e_index": e_index(cites),
        "uncited": summary["uncited"],
        "citations_unknown": summary["citations_unknown"],
        "citation_sources": summary["citation_sources"],
    }


# Per author

def _rank_counts(ranks, total: int) -> dict:
    """An author's signatures by rank: 1st, 2nd, 3rd, 4th and later.

    The four counts add up to the documents: "4th and later" is computed by
    difference, so an unreadable rank falls into it.
    """
    r = pd.to_numeric(ranks, errors="coerce")
    first = int((r == 1).sum())
    second = int((r == 2).sum())
    third = int((r == 3).sum())
    return {
        "first_author": first,
        "second_author": second,
        "third_author": third,
        "later_author": int(total - first - second - third),
    }


_IMPACT_INDICES = ["documents", "citations", "h_index", "g_index", "m_index", "e_index",
                   "i10_index", "first_author", "second_author", "third_author",
                   "later_author", "first_year", "last_year"]

#: The columns of `authors_impact`, in their order.
AUTHOR_IMPACT_COLUMNS = (["author", "scopus_id", "institution", "country"] + _IMPACT_INDICES
                         + ["affiliations"])


def authors_impact(corpus, n: Optional[int] = 20,
                   min_documents: int = 1) -> pd.DataFrame:
    """Ranking of the authors with their impact indices.

    Columns (`AUTHOR_IMPACT_COLUMNS`, the same on an empty corpus): ``author``,
    ``scopus_id``, ``institution``, ``country``, ``documents``, ``citations``,
    ``h_index``, ``g_index``, ``m_index``, ``e_index``, ``i10_index``,
    ``first_author``, ``second_author``, ``third_author``, ``later_author``,
    ``first_year``, ``last_year``, ``affiliations``.

    An author is their Scopus identifier, otherwise their name: two namesakes
    without an identifier are one author; with identifiers, they are told apart
    beside the name (see `people`). The indices cover the corpus's documents,
    not the person's whole work. ``institution``, ``country`` and
    ``affiliations``: where they sign from (`people.author_affiliations`).
    """
    from .people import with_affiliations

    a = corpus.authors
    a = a[a["name"].notna() & (a["name"].map(str).str.strip() != "")]
    # The same columns whether the corpus has authors or not.
    empty = pd.DataFrame(columns=AUTHOR_IMPACT_COLUMNS)
    if a.empty:
        return empty

    docs = corpus.documents[["eid", "year"]].copy()
    docs["citations"] = pd.to_numeric(corpus.documents["cited_by"],
                                      errors="coerce").fillna(0).astype(int)
    a = a.merge(docs, on="eid", how="left")
    a["citations"] = a["citations"].fillna(0).astype(int)
    a["rank"] = pd.to_numeric(a["position"], errors="coerce")
    a["key"] = a["scopus_id"].fillna("name:" + a["name"].map(str))

    corpus_last = pd.to_numeric(corpus.documents["year"], errors="coerce").max()

    # One pass over the table. An author appearing twice on a document counts once.
    per_doc = a.drop_duplicates(subset=["key", "eid"])
    per_doc = per_doc.assign(year_num=pd.to_numeric(per_doc["year"], errors="coerce"),
                             r1=(per_doc["rank"] == 1).astype(int),
                             r2=(per_doc["rank"] == 2).astype(int),
                             r3=(per_doc["rank"] == 3).astype(int))
    grouped = per_doc.groupby("key", sort=False)
    stats = pd.DataFrame({
        "documents": grouped.size(),
        "first_year": grouped["year_num"].min(),
        "last_year": grouped["year_num"].max(),
        "first_author": grouped["r1"].sum(),
        "second_author": grouped["r2"].sum(),
        "third_author": grouped["r3"].sum(),
    })
    cites = grouped["citations"].agg(list)
    # The most frequent name, namesakes told apart by their identifier.
    from .people import person_labels
    names = person_labels(a)
    scopus = a.groupby("key", sort=False)["scopus_id"].first()

    rows = []
    for key in grouped.size().index:
        c = cites[key]
        h = h_index(c)
        s = stats.loc[key]
        first_year = s["first_year"]
        documents = int(s["documents"])
        first, second, third = int(s["first_author"]), int(s["second_author"]), int(s["third_author"])
        rows.append({
            "key": key,
            "m_index": m_index(h, first_year if pd.notna(first_year) else None, corpus_last),
            "author": names.get(key),
            "scopus_id": scopus.get(key) if pd.notna(scopus.get(key)) else None,
            "documents": documents,
            "citations": int(sum(c)),
            "h_index": h,
            "g_index": g_index(c),
            "i10_index": i10_index(c),
            "e_index": e_index(c),
            "first_author": first,
            "second_author": second,
            "third_author": third,
            "later_author": documents - first - second - third,
            "first_year": int(first_year) if pd.notna(first_year) else None,
            "last_year": int(s["last_year"]) if pd.notna(s["last_year"]) else None,
        })

    out = pd.DataFrame(rows, columns=["key", "author", "scopus_id"] + _IMPACT_INDICES)
    if out.empty:
        return empty
    out = out[out["documents"] >= min_documents]
    out = out.sort_values(["h_index", "citations", "documents"],
                          ascending=False, kind="stable").reset_index(drop=True)
    out = out.head(n) if n else out
    if out.empty:
        return empty
    return with_affiliations(out, corpus)[AUTHOR_IMPACT_COLUMNS]


def institutions_impact(corpus, n: Optional[int] = 20,
                        level: str = "parent") -> pd.DataFrame:
    """The same indices per organisation. `level`: "parent" (the institution)
    or "subparent" (laboratory, school, department). A document counts once per
    organisation, however many of its authors it has.
    """
    from .production import _org_frame

    aff = _org_frame(corpus, level)
    empty = pd.DataFrame(columns=["institution", "documents", "citations",
                                  "h_index", "g_index", "country"])
    if aff.empty:
        return empty

    pairs = aff[["eid", "org", "country"]].drop_duplicates(subset=["eid", "org"])
    pairs = pairs.rename(columns={"org": "parent1"})
    docs = corpus.documents[["eid"]].copy()
    docs["citations"] = pd.to_numeric(corpus.documents["cited_by"],
                                      errors="coerce").fillna(0).astype(int)
    docs["year"] = pd.to_numeric(corpus.documents["year"], errors="coerce")
    pairs = pairs.merge(docs, on="eid", how="left")
    pairs["citations"] = pairs["citations"].fillna(0).astype(int)
    corpus_last = docs["year"].max()

    rows = []
    for inst, g in pairs.groupby("parent1", sort=False):
        cites = g["citations"].tolist()
        countries = g["country"].dropna()
        years = g["year"].dropna()
        h = h_index(cites)
        rows.append({
            "institution": inst,
            "documents": int(g["eid"].nunique()),
            "citations": int(sum(cites)),
            "h_index": h,
            "g_index": g_index(cites),
            "m_index": m_index(h, years.min() if not years.empty else None,
                               corpus_last),
            "first_year": int(years.min()) if not years.empty else None,
            "country": countries.mode().iat[0] if not countries.empty else None,
        })

    out = pd.DataFrame(rows).sort_values(
        ["h_index", "citations", "documents"], ascending=False, kind="stable").reset_index(drop=True)
    return out.head(n) if n else out


def normalized_citations(corpus) -> pd.DataFrame:
    """Citations relative to the mean of their publication year.

    Columns: ``eid``, ``citations``, ``year_mean_citations``,
    ``normalized_citations``.

    1.0 is the mean of the year, 3.0 three times it: articles of different
    years can be ranked together. A year without citations gives 0.
    """
    d = corpus.documents[["eid"]].copy()
    d["citations"] = pd.to_numeric(corpus.documents["cited_by"],
                                   errors="coerce").fillna(0).astype(int)
    d["year"] = pd.to_numeric(corpus.documents["year"], errors="coerce")

    means = d.groupby("year")["citations"].transform("mean")
    d["year_mean_citations"] = means.round(2)
    d["normalized_citations"] = np.where(
        means > 0, (d["citations"] / means).round(3), 0.0)
    return d[["eid", "citations", "year_mean_citations", "normalized_citations"]]
