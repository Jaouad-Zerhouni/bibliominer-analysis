"""Impact indices: h, g, and derived ones.

- h (Hirsch, 2005): the largest *h* such that *h* documents each have at
  least *h* citations.
- g (Egghe, 2006): the largest *g* such that the *g* most cited documents
  total at least *g²* citations; always ≥ h.
- Variants of h (`h_variants`), on the h core (the h most cited documents,
  ties in identifier order):
  A (Jin, 2006), the mean citations of the core; R (Jin et al., 2007), the
  square root of its citations; AR, the same with each document's citations
  divided by its age; hc (Sidiropoulos et al., 2007), the h of the scores
  ``4·c / age``, which favours recent work; hI (Batista et al., 2006),
  ``h² / N_a``, N_a the authors of the core documents (one name per
  signature); hm (Schreiber, 2008), h with each document counted for
  ``1/authors`` of a rank. The age is the corpus's last year minus the
  document's year, plus one.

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


def h_variants(citations, years, authors=None, last_year=None) -> dict:
    """A, R, AR, hc, hI and hm of a set of documents (see the module).

    The three lists are in the same order, ties of citations kept in that
    order: give them in identifier order. ``authors``: the number of authors
    of each document (1 when missing). A document without a year is left out
    of AR and hc.
    """
    c = np.asarray([x if x is not None and x >= 0 else 0 for x in citations], dtype=float)
    y = pd.to_numeric(pd.Series(list(years), dtype=object), errors="coerce").to_numpy(dtype=float)
    a = (np.ones(c.size) if authors is None
         else np.asarray([x if x is not None and x >= 1 else 1 for x in authors], dtype=float))
    out = {"hi_index": 0.0, "hm_index": 0.0, "hc_index": 0, "a_index": 0.0,
           "r_index": 0.0, "ar_index": 0.0}
    if c.size == 0:
        return out
    order = np.argsort(-c, kind="stable")
    c, y, a = c[order], y[order], a[order]
    h = h_index(c)
    known = ~np.isnan(y)
    if last_year is not None and not pd.isna(last_year) and known.any():
        age = np.where(known, float(last_year) - y + 1.0, np.nan)
        age = np.where(age < 1.0, 1.0, age)
        scores = np.where(known, 4.0 * c / age, -1.0)
        out["hc_index"] = h_index(scores)
        if h:
            core = known[:h]
            out["ar_index"] = round(float(np.sqrt(np.sum(c[:h][core] / age[:h][core]))), 2)
    effective = np.cumsum(1.0 / a)
    ok = c >= effective
    out["hm_index"] = round(float(effective[ok].max()), 2) if ok.any() else 0.0
    if h:
        out["a_index"] = round(float(c[:h].sum()) / h, 2)
        out["r_index"] = round(float(np.sqrt(c[:h].sum())), 2)
        out["hi_index"] = round(h * h / float(a[:h].sum()), 2)
    return out


#: The columns added by `h_variants`.
H_VARIANTS = ["hi_index", "hm_index", "hc_index", "a_index", "r_index", "ar_index"]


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
        **{k: v for k, v in _corpus_variants(corpus).items()
           if k in ("hc_index", "a_index", "r_index", "ar_index")},
        "uncited": summary["uncited"],
        "citations_unknown": summary["citations_unknown"],
        "citation_sources": summary["citation_sources"],
    }


def _corpus_variants(corpus) -> dict:
    d = corpus.documents.sort_values("eid", kind="stable")
    cites = pd.to_numeric(d["cited_by"], errors="coerce").fillna(0)
    years = pd.to_numeric(d["year"], errors="coerce")
    return h_variants(cites.tolist(), years.tolist(), None, years.max())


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
                   "i10_index"] + H_VARIANTS + [
                   "first_author", "second_author", "third_author",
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
    ``hi_index``, ``hm_index``, ``hc_index``, ``a_index``, ``r_index``,
    ``ar_index`` (`h_variants`), ``first_author``, ``second_author``, ``third_author``, ``later_author``,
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
    # The variants of h read the documents in identifier order.
    from .people import authors_per_document
    n_authors = authors_per_document(corpus)
    by_eid = per_doc.sort_values("eid", kind="stable")
    by_eid = by_eid.assign(n_authors=by_eid["eid"].map(n_authors))
    variants = {key: h_variants(g["citations"].tolist(), g["year_num"].tolist(),
                                g["n_authors"].tolist(), corpus_last)
                for key, g in by_eid.groupby("key", sort=False)}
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
            **variants[key],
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
                                  "h_index", "g_index", "m_index", "hc_index",
                                  "a_index", "r_index", "ar_index", "first_year",
                                  "country"])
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
        ordered = g.sort_values("eid", kind="stable")
        v = h_variants(ordered["citations"].tolist(), ordered["year"].tolist(), None,
                       corpus_last)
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
            **{k: v[k] for k in ("hc_index", "a_index", "r_index", "ar_index")},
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
    years can be ranked together. A year without citations gives 0. No value
    (NaN) for the documents of an unfinished last year (`growth.partial_years`:
    its documents have had no time to be cited, three citations would rank
    first).
    """
    from .growth import _docs_per_year, partial_years
    d = corpus.documents[["eid"]].copy()
    d["citations"] = pd.to_numeric(corpus.documents["cited_by"],
                                   errors="coerce").fillna(0).astype(int)
    d["year"] = pd.to_numeric(corpus.documents["year"], errors="coerce")

    means = d.groupby("year")["citations"].transform("mean")
    d["year_mean_citations"] = means.round(2)
    d["normalized_citations"] = np.where(
        means > 0, (d["citations"] / means).round(3), 0.0)
    unfinished = partial_years(_docs_per_year(corpus))
    d.loc[d["year"].isin(unfinished), "normalized_citations"] = np.nan
    return d[["eid", "citations", "year_mean_citations", "normalized_citations"]]


# Share of the most cited

#: Units of `top_cited_share`.
TOP_SHARE_UNITS = ("authors", "institutions", "countries", "sources")


def top_cited_weights(corpus, share: float = 0.10) -> pd.DataFrame:
    """Each document's part in the ``share`` most cited documents of its year
    and type (Waltman & Schreiber, 2013).

    In a group of n documents the top holds ``share × n`` places. Documents
    tied at the threshold share the places left between them, so a group
    always gives exactly ``share × n``, however many ties; an uncited
    document never belongs to the top. A missing year or type is a group of
    its own. Columns: ``eid``, ``year``, ``doc_type``, ``citations``,
    ``top``.
    """
    d = corpus.documents[["eid", "year", "doc_type"]].copy()
    d["citations"] = pd.to_numeric(corpus.documents["cited_by"],
                                   errors="coerce").fillna(0).astype(float)
    d["top"] = 0.0
    group_key = (d["year"].map(lambda v: "" if pd.isna(v) else str(int(v)))
                 + "|" + d["doc_type"].map(lambda v: "" if pd.isna(v) else str(v)))
    for _, idx in d.groupby(group_key, sort=False).groups.items():
        c = d.loc[idx, "citations"]
        places = share * len(c)
        weights = pd.Series(0.0, index=idx)
        for value in sorted(c.unique(), reverse=True):
            if value <= 0:
                break
            above = float((c > value).sum())
            tied = c == value
            overlap = max(0.0, min(above + tied.sum(), places) - above)
            if overlap <= 0:
                break
            weights[tied[tied].index] = overlap / tied.sum()
        d.loc[idx, "top"] = weights
    return d


def top_cited_share(corpus, unit: str = "countries", share: float = 0.10,
                    n: Optional[int] = 20, min_documents: int = 5) -> pd.DataFrame:
    """Share of each actor's documents among the ``share`` most cited of their
    year and type (PP(top 10 %)), by full counting.

    Columns: the actor (``author``, ``institution``, ``country`` or
    ``source``), ``documents``, ``top_documents`` (their sum of
    `top_cited_weights`), ``pp_top`` (%), ``relative`` (``pp_top`` over the
    corpus's own share: above 1, more than its share of the most cited).
    Actors with fewer than ``min_documents`` are left out: a share on two
    documents says little. Sorted by ``pp_top``, then documents.
    """
    if unit not in TOP_SHARE_UNITS:
        raise ValueError("unit must be one of %s" % ", ".join(TOP_SHARE_UNITS))
    name = {"authors": "author", "institutions": "institution",
            "countries": "country", "sources": "source"}[unit]
    cols = [name, "documents", "top_documents", "pp_top", "relative"]
    w = top_cited_weights(corpus, share)
    if w.empty:
        return pd.DataFrame(columns=cols)
    corpus_share = 100.0 * float(w["top"].sum()) / len(w)
    if unit == "sources":
        pairs = corpus.documents[["eid", "source"]].rename(columns={"source": "key"})
        labels = None
    elif unit == "countries":
        pairs = corpus.affiliations[["eid", "country"]].rename(columns={"country": "key"})
        labels = None
    elif unit == "institutions":
        from .production import _org_frame
        pairs = _org_frame(corpus, "parent")[["eid", "org"]].rename(columns={"org": "key"})
        labels = None
    else:
        from .people import person_labels
        a = corpus.authors
        a = a[a["name"].notna() & (a["name"].map(str).str.strip() != "")]
        a = a.assign(key=a["scopus_id"].fillna("name:" + a["name"].map(str)))
        pairs = a[["eid", "key"]]
        labels = person_labels(a)
    pairs = pairs.dropna()
    pairs = pairs[pairs["key"].map(str).str.strip() != ""].drop_duplicates()
    if pairs.empty:
        return pd.DataFrame(columns=cols)
    pairs = pairs.merge(w[["eid", "top"]], on="eid", how="inner")
    g = pairs.groupby("key", sort=True).agg(documents=("eid", "size"), top_documents=("top", "sum"))
    g = g[g["documents"] >= min_documents]
    if g.empty:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame({
        name: [labels.get(k, k) if labels else k for k in g.index],
        "documents": g["documents"].astype(int).to_numpy(),
        "top_documents": g["top_documents"].round(2).to_numpy(),
        "pp_top": (100.0 * g["top_documents"] / g["documents"]).round(1).to_numpy(),
    })
    out["relative"] = ((100.0 * g["top_documents"].to_numpy() / g["documents"].to_numpy())
                       / corpus_share).round(2) if corpus_share > 0 else None
    out = out.sort_values(["pp_top", "documents"], ascending=False,
                          kind="stable").reset_index(drop=True)
    return out.head(n) if n else out
