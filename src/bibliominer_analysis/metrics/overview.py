"""Main information about the corpus: the summary table of a bibliometric
article, each value with its definition.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def main_information(corpus) -> Dict[str, Any]:
    """Descriptive indicators of the corpus.

    - annual growth rate: compound rate between the first and the last complete
      year, ``(N_end/N_start)^(1/years) - 1``, over two years at least;
    - average document age: years since publication, counted from the corpus's
      last complete year (the last year of the growth figures, `growth.complete_years`),
      not from today, so that it does not change with the day of the analysis
      (1.34 for a 2019-2025 corpus; counted from 2026 it would be 2.34: add the
      years between that year and today to compare with a count from the
      current year); a document of a later year (unfinished year, article in
      press) counts as 0;
    - authors per document: mean number of distinct authors;
    - single-authored documents: one author;
    - international collaboration: share of documents signed by at least two
      countries.
    """
    docs = corpus.documents
    n_docs = int(len(docs))
    years = pd.to_numeric(docs["year"], errors="coerce").dropna()
    from .impact import citation_summary
    citations = citation_summary(docs)

    y_min = int(years.min()) if not years.empty else None
    y_max = int(years.max()) if not years.empty else None

    # Compound annual growth
    growth = None
    # Articles in press left out, as in `growth.cagr`: Scopus dates them to the next year.
    from .growth import cagr, in_press_count
    if y_min is not None and y_max is not None and y_max > y_min:
        growth = cagr(corpus)

    # Average age
    age = None
    if not years.empty and y_max is not None:
        from .growth import complete_years
        complete = complete_years(corpus)
        ref = int(complete.index.max()) if not complete.empty else y_max
        age = round(float((ref - years).clip(lower=0).mean()), 2)

    # Authors
    from .people import authors_per_document
    per_doc = authors_per_document(corpus)
    single = int((per_doc == 1).sum())
    authors_per_doc = round(float(per_doc.mean()), 2) if not per_doc.empty else 0.0

    # Collaboration index: authors per document over co-authored documents only.
    multi = per_doc[per_doc > 1]
    collab_index = round(float(multi.mean()), 2) if not multi.empty else 0.0

    # International collaboration
    aff = corpus.affiliations
    aff = aff[aff["country"].notna() & (aff["country"].map(str).str.strip() != "")]
    countries_per_doc = aff.groupby("eid")["country"].nunique()
    intl = int((countries_per_doc > 1).sum())
    docs_with_country = int(len(countries_per_doc))
    intl_share = round(100 * intl / docs_with_country, 1) if docs_with_country else 0.0

    # Keywords and references
    kw = corpus.keywords
    n_kw_author = int(kw.loc[kw["kind"] == "author", "keyword"]
                        .map(str).str.lower().nunique())
    from ..io.language import (documents_without_english_keywords, language_breakdown,
                               set_aside_keywords)
    languages = language_breakdown(docs)
    aside = set_aside_keywords(docs)
    lost = documents_without_english_keywords(docs, kw)

    refs = corpus.references
    refs_per_doc = (round(float(refs.groupby("eid").size().mean()), 1)
                    if not refs.empty else 0.0)

    # Versions of a document listed twice, left out of every count.
    left = docs["duplicates_removed"].dropna() if "duplicates_removed" in docs.columns else []
    return {
        "documents": n_docs,
        "duplicates_removed": int(sum(len(str(v).split("; ")) for v in left)),
        "year_min": y_min,
        "year_max": y_max,
        "timespan": ("%d-%d" % (y_min, y_max)) if y_min is not None else None,
        "annual_growth_rate": growth,
        "document_average_age": age,
        "sources": int(docs["source"].nunique(dropna=True)),
        "document_types": int(docs["doc_type"].nunique(dropna=True)),
        "total_citations": citations["citations"],
        # Over the documents whose count is known: an empty count is not 0.
        "citations_per_document": citations["citations_per_doc"],
        "citations_unknown": citations["citations_unknown"],
        "citation_sources": citations["citation_sources"],
        # Documents by the database(s) they come from, for a corpus combining two.
        "database_coverage": ({str(k): int(v) for k, v in
                               docs["databases"].dropna().map(str).value_counts().items()}
                              if "databases" in docs.columns else {}),
        # Documents and authors found in each database, in both, in one only.
        "source_coverage": source_coverage(corpus),
        "references": int(len(refs)),
        "references_per_document": refs_per_doc,
        "keywords_author": n_kw_author,
        # Author keywords in another language than English: left out of the
        # keyword analyses, which read one language.
        "keywords_set_aside": int(len(aside)),
        # Documents that lose every keyword that way, listed (title, language), at most ten.
        "documents_without_english_keywords": int(len(lost)),
        "documents_without_english_keywords_list": [
            {"title": t, "language": language} for t, language in
            zip(lost["title"].head(10), lost["language"].head(10))],
        # The languages the documents are written in, and how many in each.
        "languages": len(languages),
        "language_breakdown": languages,
        "authors": corpus.n_authors(),
        "authors_per_document": authors_per_doc,
        "single_authored_documents": single,
        # Elango & Rajendran's (2012) Collaboration Index, co-authored documents only; not
        # Lawani's Collaborative Index (`collaboration_indicators()["collaborative_index"]`).
        "collaboration_index": collab_index,
        # Left out of `annual_growth_rate` (see `growth`).
        "in_press_documents": in_press_count(corpus),
        "countries": int(aff["country"].nunique()) if not aff.empty else 0,
        "international_documents": intl,
        "international_share": intl_share,
    }


#: The count of the documents, or authors, whose database the file does not give.
NOT_STATED = "Database not stated"


def _database_sets(cells: pd.Series) -> pd.Series:
    """Each "Databases" cell ("Scopus; Web of Science") as the set of its databases."""
    return cells.map(lambda c: frozenset(p.strip() for p in str(c).split(";") if p.strip())
                     if isinstance(c, str) else frozenset())


def documents_in_databases(docs: pd.DataFrame, databases: Any) -> pd.Series:
    """True for the documents found in one of `databases`: a database's name
    ("Scopus"), two joined by " and " (found in both), or a name followed by
    " only" (found in that one alone)."""
    wanted = [databases] if isinstance(databases, str) else list(databases)
    if "databases" not in docs.columns:
        return pd.Series(False, index=docs.index)
    sets = _database_sets(docs["databases"])

    def match(s: frozenset) -> bool:
        for value in wanted:
            v = str(value).strip()
            if v.endswith(" only"):
                if s == {v[:-len(" only")].strip()}:
                    return True
            elif " and " in v:
                if {p.strip() for p in v.split(" and ")} <= s:
                    return True
            elif v in s:
                return True
        return False

    return sets.map(match).astype(bool)


def _coverage_counts(sets: pd.Series, names) -> Dict[str, int]:
    """In each database, in all of them, in one only; then those without one."""
    out: Dict[str, int] = {}
    for name in names:
        out[name] = int(sum(name in s for s in sets))
    out[" and ".join(names)] = int(sum(set(names) <= s for s in sets))
    for name in names:
        out[f"{name} only"] = int(sum(s == {name} for s in sets))
    unknown = int(sets.map(lambda s: not s).sum())
    if unknown:
        out[NOT_STATED] = unknown
    return out


def source_coverage(corpus) -> Dict[str, Any]:
    """Documents and authors by the database(s) they come from, for a corpus combining Scopus
    and Web of Science: in each database, in both, in one only.

    An author is in a database when they sign at least one document it indexes, so an author
    of a Scopus document and of a Web of Science one is in both. Authors are told apart as in
    `n_authors`: by their Scopus identifier, otherwise by their name.

    Returns ``{}`` for a corpus of one database, otherwise ``{"databases": [names], "documents":
    {name: n, "A and B": n, "A only": n, ...}, "authors": {the same}}``.
    """
    docs = corpus.documents
    if "databases" not in docs.columns or docs.empty:
        return {}
    sets = _database_sets(docs["databases"])
    names = sorted(set().union(*sets)) if len(sets) else []
    if len(names) < 2:
        return {}
    by_doc = dict(zip(docs["eid"].map(str), sets))
    a = corpus.authors
    author_sets = pd.Series([], dtype=object)
    if not a.empty:
        key = a["scopus_id"].fillna("name:" + a["name"].map(str))
        found = pd.DataFrame({"key": key.values,
                              "sets": a["eid"].map(str).map(by_doc).values})
        found["sets"] = found["sets"].map(lambda s: s if isinstance(s, frozenset) else frozenset())
        author_sets = found.groupby("key", sort=True)["sets"].agg(
            lambda col: frozenset().union(*col))
    return {"databases": names,
            "documents": _coverage_counts(sets, names),
            "authors": _coverage_counts(author_sets, names)}


def most_cited_documents(corpus, n: int = 20) -> pd.DataFrame:
    """Most cited documents of the corpus. ``citations_per_year`` relates
    citations to age, so that recent articles compare with old ones.
    """
    d = corpus.documents.copy()
    d["citations"] = pd.to_numeric(d["cited_by"], errors="coerce").fillna(0).astype(int)
    years = pd.to_numeric(d["year"], errors="coerce")
    if years.notna().any():
        latest = int(years.max())
        # +1 year: an article of the most recent year has already "lived" one year.
        d["citations_per_year"] = (d["citations"] / (latest - years + 1)).round(2)
    else:
        d["citations_per_year"] = np.nan

    first = (corpus.authors[corpus.authors["position"] == 1]
             .drop_duplicates(subset=["eid"])[["eid", "name"]]
             .rename(columns={"name": "first_author"}))
    d = d.merge(first, on="eid", how="left")

    cols = ["title", "first_author", "year", "source", "doc_type",
            "citations", "citations_per_year", "doi"]
    return (d.sort_values("citations", ascending=False, kind="stable")
             .head(n)[cols].reset_index(drop=True))


def most_cited_references(corpus, n: int = 20) -> pd.DataFrame:
    """References most cited by the corpus: how many of its documents cite
    each work (not its global citations).
    """
    refs = corpus.references
    empty = pd.DataFrame(columns=["reference", "ref_year", "ref_doi",
                                  "local_citations"])
    if refs.empty:
        return empty

    r = refs.copy()
    # Identity: DOI if present, otherwise the normalised title, as in the co-citation
    # network.
    key = r["ref_doi"].fillna("")
    key = key.where(key.map(str).str.strip() != "",
                    "t:" + r["ref_title"].fillna("").map(str).str.lower().str.strip())
    r["key"] = key.map(str).str.lower().str.strip()
    r = r[r["key"] != ""]
    if r.empty:
        return empty

    r = r.drop_duplicates(subset=["eid", "key"])
    # The n most cited first (ties in key order, as the stable sort below), then
    # their details: the most used title of 170,000 references took seconds.
    counts = r.groupby("key")["eid"].nunique()
    order = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top = [kv[0] for kv in (order if n is None else order[:n])]
    r = r[r["key"].isin(top)]
    g = (r.groupby("key")
           .agg(reference=("ref_title", lambda s: s.dropna().mode().iat[0]
                           if not s.dropna().empty else None),
                ref_year=("ref_year", "first"),
                ref_doi=("ref_doi", "first"),
                local_citations=("eid", "nunique"))
           .reset_index(drop=True)
           .sort_values("local_citations", ascending=False, kind="stable")
           .reset_index(drop=True))
    # A year, not a float ("2021", not "2021.0").
    g["ref_year"] = pd.to_numeric(g["ref_year"], errors="coerce").astype("Int64")
    return g if n is None else g.head(n)
