"""Production and actor indicators.

Each function takes a `Corpus` and returns a DataFrame with stable column
names (the interface relies on them). A document is never counted twice: an
institution of three authors of one article counts one document.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
from ..io.language import keyword_table


def _citations(corpus) -> pd.Series:
    """eid -> number of citations, as an integer, never NaN."""
    d = corpus.documents
    return pd.to_numeric(d["cited_by"], errors="coerce").fillna(0).astype(int)


#: How a document is shared between the countries, organisations or authors
#: that sign it.
COUNTINGS = ("full", "fractional")


def _fractional(pairs: pd.DataFrame, entity: str) -> pd.Series:
    """Weight of each (document, entity) row in fractional counting: 1 divided
    by the entities of that document, so that each document weighs 1 in all.
    Full counting gives 1 to each."""
    return 1.0 / pairs.groupby("eid")[entity].transform("nunique")


def _ranked(g: pd.DataFrame, counting: str) -> pd.DataFrame:
    if counting not in COUNTINGS:
        raise ValueError("counting must be 'full' or 'fractional', not %r" % (counting,))
    first = "documents" if counting == "full" else "documents_fractional"
    g["documents_fractional"] = g["documents_fractional"].round(2)
    return (g.sort_values([first, "citations"], ascending=False, kind="stable")
             .reset_index(drop=True))


def by_year(corpus) -> pd.DataFrame:
    """Documents and citations per year, missing years added at zero."""
    d = corpus.documents.copy()
    d["year"] = pd.to_numeric(d["year"], errors="coerce")
    d["citations"] = _citations(corpus)
    d = d.dropna(subset=["year"])
    if d.empty:
        return pd.DataFrame(columns=["year", "documents", "citations",
                                     "citations_per_doc", "cumulative"])

    g = (d.groupby(d["year"].astype(int))
           .agg(documents=("eid", "nunique"), citations=("citations", "sum"))
           .reset_index())

    full = pd.DataFrame({"year": range(int(g["year"].min()),
                                       int(g["year"].max()) + 1)})
    g = full.merge(g, on="year", how="left").fillna({"documents": 0, "citations": 0})
    g["documents"] = g["documents"].astype(int)
    g["citations"] = g["citations"].astype(int)
    # A year without documents has no mean: empty, not zero. `where` keeps the column numeric
    # for `round`.
    per_doc = g["citations"] / g["documents"].where(g["documents"] > 0)
    g["citations_per_doc"] = per_doc.astype(float).round(2)
    g["cumulative"] = g["documents"].cumsum()
    return g


def by_country(corpus, n: Optional[int] = None, counting: str = "full") -> pd.DataFrame:
    """Documents per country of affiliation.

    A Moroccan-Spanish document counts once for each country (full counting);
    ``documents_fractional`` counts it 1/2 for each (fractional counting).
    ``counting`` chooses which one ranks.
    """
    a = corpus.affiliations
    a = a[a["country"].notna() & (a["country"].map(str).str.strip() != "")]
    if a.empty:
        return pd.DataFrame(columns=["country", "documents", "documents_fractional",
                                     "citations"])

    pairs = a[["eid", "country"]].drop_duplicates()
    pairs = pairs.assign(share=_fractional(pairs, "country"))
    cites = corpus.documents[["eid"]].copy()
    cites["citations"] = _citations(corpus)
    pairs = pairs.merge(cites, on="eid", how="left")

    g = (pairs.groupby("country")
              .agg(documents=("eid", "nunique"), documents_fractional=("share", "sum"),
                   citations=("citations", "sum"))
              .reset_index())
    g = _ranked(g, counting)
    return g.head(n) if n else g


#: Column of `affiliations` for each level: "parent" is the institution (university,
#: company, hospital), "subparent" the unit (laboratory, department).
_ORG_LEVELS = {"parent": "parent1", "subparent": "subparent"}


def org_column(level: str = "parent") -> str:
    """Column to analyse for the requested level."""
    try:
        return _ORG_LEVELS[level]
    except KeyError:
        raise ValueError("level must be 'parent' or 'subparent', not %r"
                         % level) from None


#: The two parent organisations an affiliation can name.
PARENT_COLUMNS = ("parent1", "parent2")


def institution_rows(affiliations: pd.DataFrame) -> pd.DataFrame:
    """One row per (affiliation, parent organisation), column ``institution``.
    An affiliation attached to two organisations ("parent 1: University A,
    parent 2: CNRS") counts for each; a ``parent 2`` identical to ``parent 1``
    counts once.
    """
    frames = []
    for col in PARENT_COLUMNS:
        if col not in affiliations.columns:
            continue
        names = affiliations[col].astype("string").str.strip()
        kept = affiliations[names.notna() & (names != "")].copy()
        kept["institution"] = names[kept.index].map(str)
        frames.append(kept)
    if not frames:
        return affiliations.iloc[0:0].assign(institution=pd.Series(dtype=object))
    out = pd.concat(frames, ignore_index=True)
    key = [c for c in ("eid", "aff_pos") if c in out.columns] + ["institution"]
    return out.drop_duplicates(subset=key).reset_index(drop=True)


def _org_frame(corpus, level: str = "parent") -> pd.DataFrame:
    """Usable affiliations for this level, column renamed `org`. At "parent"
    level an affiliation attached to two organisations gives two rows (see
    `institution_rows`). "Independent researcher" is not an organisation and is
    left out.
    """
    from ..io.schema import INDEPENDENT_LABEL

    col = org_column(level)
    if level == "parent":
        a = institution_rows(corpus.affiliations)
        a = a[a["institution"] != INDEPENDENT_LABEL]
        if a.empty:
            return pd.DataFrame(columns=["eid", "org", "country", "parent1"])
        return pd.DataFrame({
            "eid": a["eid"].to_numpy(),
            "org": a["institution"].to_numpy(),
            "country": a["country"].to_numpy(),
            "parent1": a["institution"].to_numpy(),
        })

    a = corpus.affiliations
    a = a[a[col].notna() & (a[col].map(str).str.strip() != "")]
    a = a[a[col] != INDEPENDENT_LABEL]
    if a.empty:
        return pd.DataFrame(columns=["eid", "org", "country", "parent1"])

    # Built column by column: at "parent" level `col` is "parent1", and pandas cannot group
    # on a duplicated column.
    out = pd.DataFrame({
        "eid": a["eid"].to_numpy(),
        "org": a[col].to_numpy(),
        "country": a["country"].to_numpy(),
        # `parent1` attaches a unit to its organisation; at parent level the two columns
        # are the same.
        "parent1": a["parent1"].to_numpy(),
    })
    return units_told_apart(out)


def units_told_apart(out: pd.DataFrame) -> pd.DataFrame:
    """One unit's name under two institutions names two units (the "Faculty of Sciences" of
    each university): each takes its institution, "Faculty of Sciences (University A)", so no
    ranking or network adds them up. A unit found under one institution keeps its name."""
    parents = out["parent1"].astype("string").str.strip()
    has = (parents.notna() & (parents != "")).fillna(False).astype(bool)
    if not has.any():
        return out
    per = pd.DataFrame({"org": out["org"][has], "p": parents[has]}).groupby("org")["p"].nunique()
    shared = set(per[per >= 2].index)
    if not shared:
        return out
    hit = has & out["org"].isin(shared)
    out.loc[hit, "org"] = (out.loc[hit, "org"].map(str) + " ("
                           + parents[hit].map(str) + ")").astype(object)
    return out


def top_institutions(corpus, n: int = 20, level: str = "parent",
                     counting: str = "full") -> pd.DataFrame:
    """Ranking of the organisations, at the requested level.
    ``documents_fractional``: each document shared equally between its
    organisations (see `by_country`); ``counting`` chooses which one ranks."""
    a = _org_frame(corpus, level)
    if a.empty:
        return pd.DataFrame(columns=["institution", "documents", "documents_fractional",
                                     "citations", "country"])

    pairs = a[["eid", "org", "country"]].drop_duplicates(subset=["eid", "org"])
    pairs = pairs.assign(share=_fractional(pairs, "org"))
    cites = corpus.documents[["eid"]].copy()
    cites["citations"] = _citations(corpus)
    pairs = pairs.merge(cites, on="eid", how="left")

    g = (pairs.groupby("org")
              .agg(documents=("eid", "nunique"),
                   documents_fractional=("share", "sum"),
                   citations=("citations", "sum"),
                   country=("country", lambda s: s.dropna().mode().iat[0]
                            if not s.dropna().empty else None))
              .reset_index()
              .rename(columns={"org": "institution"}))
    return _ranked(g, counting).head(n)


def institutions_over_time(corpus, n: int = 10, cumulative: bool = True,
                           level: str = "parent") -> pd.DataFrame:
    """Yearly production of the top `n` organisations, at the requested level.

    Long format: ``institution``, ``year``, ``documents``, ``cumulative``, every
    year of the corpus present for each organisation.
    """
    aff = _org_frame(corpus, level)
    empty = pd.DataFrame(columns=["institution", "year", "documents", "cumulative"])
    if aff.empty:
        return empty

    years = corpus.documents[["eid", "year"]].copy()
    years["year"] = pd.to_numeric(years["year"], errors="coerce")
    pairs = (aff[["eid", "org"]].drop_duplicates()
                .merge(years, on="eid", how="left")
                .dropna(subset=["year"]))
    if pairs.empty:
        return empty
    pairs["year"] = pairs["year"].astype(int)

    top = (pairs.groupby("org")["eid"].nunique()
                .sort_values(ascending=False, kind="stable").head(n).index)
    pairs = pairs[pairs["org"].isin(top)]

    counts = (pairs.groupby(["org", "year"])["eid"].nunique()
                   .reset_index(name="documents"))

    all_years = range(int(pairs["year"].min()), int(pairs["year"].max()) + 1)
    grid = pd.MultiIndex.from_product([list(top), list(all_years)],
                                      names=["org", "year"]).to_frame(index=False)
    out = grid.merge(counts, on=["org", "year"], how="left").fillna({"documents": 0})
    out["documents"] = out["documents"].astype(int)
    out["cumulative"] = out.groupby("org")["documents"].cumsum()
    if not cumulative:
        out = out.drop(columns=["cumulative"])
    return out.rename(columns={"org": "institution"}).reset_index(drop=True)


def institutions_by_country(corpus, n: int = 20,
                            level: str = "parent") -> pd.DataFrame:
    """Organisations grouped by country: how many, and which ones dominate."""
    aff = _org_frame(corpus, level)
    aff = aff[aff["country"].notna()] if not aff.empty else aff
    empty = pd.DataFrame(columns=["country", "institutions", "documents",
                                  "top_institution"])
    if aff.empty:
        return empty

    pairs = aff[["eid", "org", "country"]].drop_duplicates()
    per_inst = pairs.groupby(["country", "org"])["eid"].nunique()

    rows = []
    for country, g in per_inst.groupby(level=0):
        g = g.droplevel(0).sort_values(ascending=False, kind="stable")
        rows.append({
            "country": country,
            "institutions": int(len(g)),
            "documents": int(pairs.loc[pairs["country"] == country, "eid"].nunique()),
            "top_institution": g.index[0],
        })
    return (pd.DataFrame(rows)
              .sort_values(["documents", "institutions"], ascending=False, kind="stable")
              .reset_index(drop=True).head(n))


def org_hierarchy(corpus, n: int = 20, min_documents: int = 1) -> pd.DataFrame:
    """Organisation -> units hierarchy, as the cleaning established it.

    Columns: ``parent``, ``subparent``, ``documents``, ``citations``,
    ``parent_documents``, ``share`` (the unit's share of its organisation's
    production). A unit attached to two organisations appears under both.
    """
    from ..io.schema import INDEPENDENT_LABEL

    base = institution_rows(corpus.affiliations)
    base = base[base["institution"] != INDEPENDENT_LABEL]
    # "parent1" below is this row's organisation, first or second attachment.
    base = base.assign(parent1=base["institution"])

    # Units come from `a`, the organisation's total from `base`: a document without a unit
    # still counts for its university.
    a = base[base["subparent"].notna()
             & (base["subparent"].map(str).str.strip() != "")]
    empty = pd.DataFrame(columns=["parent", "subparent", "documents",
                                  "citations", "parent_documents", "share"])
    if a.empty:
        return empty

    cites = corpus.documents[["eid"]].copy()
    cites["citations"] = _citations(corpus)

    pairs = a[["eid", "parent1", "subparent"]].drop_duplicates()
    pairs = pairs.merge(cites, on="eid", how="left")

    g = (pairs.groupby(["parent1", "subparent"])
              .agg(documents=("eid", "nunique"), citations=("citations", "sum"))
              .reset_index()
              .rename(columns={"parent1": "parent"}))

    # The organisation's total over distinct documents: two units of one organisation on
    # a document count it once.
    parent_totals = (base[["eid", "parent1"]].drop_duplicates()
                      .groupby("parent1")["eid"].nunique()
                      .rename("parent_documents"))
    g = g.merge(parent_totals, left_on="parent", right_index=True, how="left")
    g["share"] = (100 * g["documents"] / g["parent_documents"]).round(1)

    g = g[g["documents"] >= min_documents]
    return (g.sort_values(["parent_documents", "parent", "documents"],
                          ascending=[False, True, False], kind="stable")
             .reset_index(drop=True).head(n))


def top_authors(corpus, n: int = 20, counting: str = "full") -> pd.DataFrame:
    """Ranking of the authors, with the number of times in first position.

    ``documents_fractional``: each document shared equally between its authors
    (1/3 each for three); ``counting`` chooses which one ranks. ``institution``,
    ``country`` and ``affiliations``: where they sign from
    (`people.author_affiliations`).
    """
    from .people import person_labels, with_affiliations

    a = corpus.authors
    a = a[a["name"].notna() & (a["name"].map(str).str.strip() != "")]
    if a.empty:
        return pd.DataFrame(columns=["author", "scopus_id", "institution", "country",
                                     "documents", "documents_fractional", "citations",
                                     "first_author", "affiliations"])

    cites = corpus.documents[["eid"]].copy()
    cites["citations"] = _citations(corpus)
    a = a.merge(cites, on="eid", how="left")
    a["is_first"] = pd.to_numeric(a["position"], errors="coerce").eq(1)

    # The Scopus identifier if it exists, otherwise the name.
    a["key"] = a["scopus_id"].fillna("name:" + a["name"].map(str))
    a = a.drop_duplicates(["eid", "key"])
    a = a.assign(share=_fractional(a, "key"))

    labels = person_labels(a)
    g = (a.groupby("key")
           .agg(scopus_id=("scopus_id", "first"),
                documents=("eid", "nunique"),
                documents_fractional=("share", "sum"),
                citations=("citations", "sum"),
                first_author=("is_first", "sum"))
           .reset_index())
    g.insert(0, "author", g["key"].map(labels))
    g = _ranked(g, counting)
    g["first_author"] = g["first_author"].astype(int)
    return with_affiliations(g.head(n), corpus)


def top_sources(corpus, n: int = 20) -> pd.DataFrame:
    d = corpus.documents.copy()
    d["citations"] = _citations(corpus)
    d = d[d["source"].notna() & (d["source"].map(str).str.strip() != "")]
    if d.empty:
        return pd.DataFrame(columns=["source", "documents", "citations"])
    return (d.groupby("source")
             .agg(documents=("eid", "nunique"), citations=("citations", "sum"))
             .reset_index()
             .sort_values(["documents", "citations"], ascending=False, kind="stable")
             .reset_index(drop=True)
             .head(n))


def top_keywords(corpus, n: int = 30, kind: str = "author") -> pd.DataFrame:
    """Most frequent keywords. `kind`: 'author', 'index' or 'all'. Case is
    ignored; the spelling shown is the authors' most used one.
    """
    k = keyword_table(corpus.keywords, kind)
    k = k[k["keyword"].notna()]
    if k.empty:
        return pd.DataFrame(columns=["keyword", "documents"])

    k = k.copy()
    k["norm"] = k["keyword"].map(str).str.strip().str.lower()
    g = (k.groupby("norm")
           .agg(keyword=("keyword", lambda s: s.mode().iat[0]),
                documents=("eid", "nunique"))
           .reset_index(drop=True)
           .sort_values("documents", ascending=False, kind="stable")
           .reset_index(drop=True))
    return g.head(n)


def document_types(corpus) -> pd.DataFrame:
    d = corpus.documents
    d = d[d["doc_type"].notna() & (d["doc_type"].map(str).str.strip() != "")]
    if d.empty:
        return pd.DataFrame(columns=["doc_type", "documents", "share"])
    g = (d.groupby("doc_type")
           .agg(documents=("eid", "nunique"))
           .reset_index()
           .sort_values("documents", ascending=False, kind="stable")
           .reset_index(drop=True))
    total = g["documents"].sum()
    g["share"] = (100 * g["documents"] / total).round(1) if total else 0.0
    return g


def document_languages(corpus) -> pd.DataFrame:
    """Documents per language of writing, most frequent first. A document written
    in two languages counts in each; one whose language the file does not state
    counts in none. `share`: percentage of these counts."""
    from ..io.language import language_breakdown
    counts = language_breakdown(corpus.documents)
    if not counts:
        return pd.DataFrame(columns=["language", "documents", "share"])
    g = pd.DataFrame({"language": list(counts), "documents": list(counts.values())})
    total = g["documents"].sum()
    g["share"] = (100 * g["documents"] / total).round(1)
    return g
