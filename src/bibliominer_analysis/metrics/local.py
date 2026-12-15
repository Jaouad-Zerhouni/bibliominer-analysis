"""Local citations: the citations received within the corpus.

- GC (global citations): what the database counts, all sources combined.
- LC (local citations): how many documents of this corpus cite it, the
  influence within the field studied.

A reference is matched to a document:

1. by DOI, when both sides have one;
2. otherwise by normalised title (lower case, no punctuation or accents,
   single spaces), of 25 characters at least, so that generic titles
   ("Introduction") do not match.
"""

from __future__ import annotations

from .._stable import top_by_count

import re
import unicodedata
from typing import Optional

import numpy as np
import pandas as pd

#: The shortest title matched.
MIN_TITLE_LEN = 25


def _norm_doi(value) -> Optional[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip().lower()
    if not s or s == "nan":
        return None
    # Exports mix "10.1000/x", "https://doi.org/10.1000/x" and
    # "doi:10.1000/x": only the part starting at "10." is kept.
    m = re.search(r"10\.\d{4,9}/\S+", s)
    return m.group(0).rstrip(".,;)") if m else None


def _norm_title(value) -> Optional[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = unicodedata.normalize("NFKD", str(value))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def citation_pairs(corpus) -> pd.DataFrame:
    """The citation links internal to the corpus.

    Columns: ``citing`` (eid of the citing document), ``cited`` (eid of the
    cited one), ``via`` ("doi" or "title").

    A pair appears once even if the reference is listed twice; a document
    citing itself is left out.
    """
    empty = pd.DataFrame(columns=["citing", "cited", "via"])
    docs, refs = corpus.documents, corpus.references
    if docs.empty or refs.empty:
        return empty

    # Index of the corpus documents, on the "cited" side.
    by_doi, by_title = {}, {}
    for eid, doi, title in zip(docs["eid"], docs.get("doi"), docs.get("title")):
        d = _norm_doi(doi)
        if d and d not in by_doi:
            by_doi[d] = eid
        t = _norm_title(title)
        if t and len(t) >= MIN_TITLE_LEN and t not in by_title:
            by_title[t] = eid

    if not by_doi and not by_title:
        return empty

    rows = []
    for citing, rdoi, rtitle in zip(refs["eid"], refs.get("ref_doi"),
                                    refs.get("ref_title")):
        cited, via = None, None
        d = _norm_doi(rdoi)
        if d is not None:
            cited = by_doi.get(d)
            via = "doi"
        if cited is None:
            t = _norm_title(rtitle)
            if t is not None and len(t) >= MIN_TITLE_LEN:
                cited = by_title.get(t)
                via = "title"
        if cited is not None and cited != citing:
            rows.append((citing, cited, via))

    if not rows:
        return empty
    out = pd.DataFrame(rows, columns=["citing", "cited", "via"])
    # The DOI takes precedence over the title when both exist for the same pair.
    out["_rank"] = (out["via"] == "title").astype(int)
    out = (out.sort_values("_rank", kind="stable")
              .drop_duplicates(subset=["citing", "cited"])
              .drop(columns="_rank")
              .reset_index(drop=True))
    return out


def local_citations(corpus) -> pd.DataFrame:
    """Count of local citations per document. Columns ``eid``, ``local_citations``."""
    pairs = citation_pairs(corpus)
    base = pd.DataFrame({"eid": corpus.documents["eid"]})
    if pairs.empty:
        base["local_citations"] = 0
        return base
    counts = pairs.groupby("cited").size().rename("local_citations")
    base = base.merge(counts, left_on="eid", right_index=True, how="left")
    base["local_citations"] = base["local_citations"].fillna(0).astype(int)
    return base


def _doc_frame(corpus) -> pd.DataFrame:
    d = corpus.documents[["eid", "title", "year", "source", "doi"]].copy()
    d["global_citations"] = pd.to_numeric(
        corpus.documents["cited_by"], errors="coerce").fillna(0).astype(int)
    d["year"] = pd.to_numeric(d["year"], errors="coerce")
    first = (corpus.authors[pd.to_numeric(corpus.authors["position"],
                                          errors="coerce").eq(1)]
             [["eid", "name"]].drop_duplicates("eid"))
    d = d.merge(first.rename(columns={"name": "first_author"}), on="eid", how="left")
    return d


def most_local_cited_documents(corpus, n: Optional[int] = 20) -> pd.DataFrame:
    """The documents most cited by the other documents of the corpus.

    Columns: ``label``, ``title``, ``first_author``, ``year``, ``source``,
    ``local_citations``, ``global_citations``, ``lc_gc_ratio``,
    ``local_citations_per_year``.

    ``lc_gc_ratio``: the percentage of global citations that come from the
    corpus.
    """
    lc = local_citations(corpus)
    d = _doc_frame(corpus).merge(lc, on="eid", how="left")
    d["local_citations"] = d["local_citations"].fillna(0).astype(int)
    d = d[d["local_citations"] > 0]
    if d.empty:
        return pd.DataFrame(columns=["label", "title", "first_author", "year",
                                     "source", "local_citations",
                                     "global_citations", "lc_gc_ratio",
                                     "local_citations_per_year"])

    last_year = pd.to_numeric(corpus.documents["year"], errors="coerce").max()
    age = (last_year - d["year"] + 1).clip(lower=1)
    d["local_citations_per_year"] = (d["local_citations"] / age).round(2)
    d["lc_gc_ratio"] = np.where(
        d["global_citations"] > 0,
        (100 * d["local_citations"] / d["global_citations"]).round(1), 0.0)
    d["label"] = _labels(d)

    out = d.sort_values(["local_citations", "global_citations", "title", "eid"],
                        ascending=[False, False, True, True], kind="stable")
    out = out[["label", "title", "first_author", "year", "source",
               "local_citations", "global_citations", "lc_gc_ratio",
               "local_citations_per_year"]].reset_index(drop=True)
    out["year"] = out["year"].astype("Int64")
    return out.head(n) if n else out


def _labels(d: pd.DataFrame) -> pd.Series:
    '''"OKAFOR M., 2019": the short label of a document.'''
    author = d["first_author"].fillna("ANONYMOUS").map(str).str.upper()
    year = d["year"].astype("Int64").map(str).replace("<NA>", "n.d.")
    base = author + ", " + year
    # Same author, same year: suffixes a, b, c... in title order, independent of the
    # export's sorting.
    dup = base.duplicated(keep=False)
    if dup.any():
        order = pd.DataFrame({"base": base,
                              "title": d.get("title", pd.Series("", index=d.index)).fillna("").map(str),
                              "eid": d.get("eid", pd.Series("", index=d.index)).map(str)})
        order = order.sort_values(["base", "title", "eid"], kind="stable")
        suffix = order.groupby("base").cumcount().reindex(base.index)
        letters = suffix.map(lambda i: "" if i == 0 else "-" + chr(97 + min(i, 25)))
        base = base + letters.where(dup, "")
    return base


def most_local_cited_authors(corpus, n: Optional[int] = 20) -> pd.DataFrame:
    """Authors ranked by citations received from within the corpus, one row per
    person (see `people`). A document cited 5 times locally gives 5 to each of
    its authors (full counting). ``institution``, ``country`` and
    ``affiliations``: where they sign from (`people.author_affiliations`).
    """
    from .people import person_labels, person_rows, with_affiliations
    columns = ["author", "scopus_id", "institution", "country", "local_citations",
               "documents", "affiliations"]
    lc = local_citations(corpus)
    a = person_rows(corpus)
    if a.empty:
        return pd.DataFrame(columns=columns)
    labels = person_labels(a)
    a = a.merge(lc, on="eid", how="left")
    a["local_citations"] = a["local_citations"].fillna(0).astype(int)
    out = (a.groupby("key")
             .agg(local_citations=("local_citations", "sum"),
                  documents=("eid", "nunique"),
                  scopus_id=("scopus_id", "first"))
             .reset_index())
    out["author"] = out["key"].map(labels)
    out = out[["key", "author", "scopus_id", "local_citations", "documents"]]
    out = out[out["local_citations"] > 0]
    out = out.sort_values(["local_citations", "documents"],
                          ascending=False, kind="stable").reset_index(drop=True)
    out = out.head(n) if n else out
    if out.empty:
        return pd.DataFrame(columns=columns)
    return with_affiliations(out, corpus)[columns]


def most_local_cited_sources(corpus, n: Optional[int] = 20) -> pd.DataFrame:
    """Journals ranked by the cumulative local citations of their articles."""
    lc = local_citations(corpus)
    d = corpus.documents[["eid", "source"]].copy()
    d = d[d["source"].notna() & (d["source"].map(str).str.strip() != "")]
    if d.empty:
        return pd.DataFrame(columns=["source", "local_citations", "documents"])
    d = d.merge(lc, on="eid", how="left")
    d["local_citations"] = d["local_citations"].fillna(0).astype(int)
    out = (d.groupby("source")
             .agg(local_citations=("local_citations", "sum"),
                  documents=("eid", "nunique"))
             .reset_index())
    out = out[out["local_citations"] > 0]
    out = out.sort_values(["local_citations", "documents"],
                          ascending=False, kind="stable").reset_index(drop=True)
    return out.head(n) if n else out


def historiograph(corpus, n: int = 25) -> dict:
    """Direct citation graph between the `n` most locally cited documents
    (Garfield's historiograph): only the citations linking them are kept.

    Returns: ``{"nodes": [...], "edges": [...], "n_nodes", "n_edges"}``. Every
    node carries ``id``, ``label``, ``year``, ``local_citations``,
    ``global_citations``, ``title``.
    """
    pairs = citation_pairs(corpus)
    lc = local_citations(corpus)
    d = _doc_frame(corpus).merge(lc, on="eid", how="left")
    d["local_citations"] = d["local_citations"].fillna(0).astype(int)

    keep = d[d["local_citations"] > 0].sort_values(
        ["local_citations", "global_citations", "eid"],
        ascending=[False, False, True], kind="stable").head(n)
    if keep.empty:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0, "directed": True}

    keep = keep.copy()
    keep["label"] = _labels(keep)
    ids = set(keep["eid"])
    edges = pairs[pairs["citing"].isin(ids) & pairs["cited"].isin(ids)]

    nodes = [{
        "id": str(r.eid),
        "label": str(r.label),
        "year": int(r.year) if pd.notna(r.year) else None,
        "local_citations": int(r.local_citations),
        "global_citations": int(r.global_citations),
        "title": None if pd.isna(r.title) else str(r.title),
    } for r in keep.itertuples()]

    return {
        "nodes": nodes,
        "edges": [{"source": str(s), "target": str(t)}
                  for s, t in zip(edges["citing"], edges["cited"])],
        "n_nodes": len(nodes),
        "n_edges": int(len(edges)),
        "directed": True,
    }


#: Units on which a direct citation network can be aggregated.
CITATION_UNITS = ("documents", "authors", "sources", "countries", "institutions")


def citation_network(corpus, unit: str = "sources", top_n: int = 40,
                     min_weight: int = 1, level: str = "parent") -> dict:
    """Direct citation network, aggregated to the requested unit: a directed
    graph of who cites whom, between authors, journals or countries.
    Citations of an entity to itself are left out.
    """
    from collections import Counter

    pairs = citation_pairs(corpus)
    empty = {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0, "directed": True}
    if pairs.empty:
        return empty

    members = _unit_members(corpus, unit, level)
    if not members:
        return empty

    flows: Counter = Counter()
    for citing, cited in zip(pairs["citing"], pairs["cited"]):
        for a in members.get(citing, ()):
            for b in members.get(cited, ()):
                if a != b:
                    flows[(a, b)] += 1

    if not flows:
        return empty

    weight_of: Counter = Counter()
    for (a, b), w in flows.items():
        weight_of[a] += w
        weight_of[b] += w
    keep = {k for k, _ in top_by_count(weight_of, top_n)}

    edges = [{"source": a, "target": b, "weight": int(w)}
             for (a, b), w in flows.items()
             if w >= min_weight and a in keep and b in keep]
    if not edges:
        return empty

    linked = {e["source"] for e in edges} | {e["target"] for e in edges}
    # A document is identified by its EID and named by its year and title.
    names: dict = {}
    if unit == "documents":
        d = corpus.documents.set_index("eid")
        names = {str(e): "%s%s" % ("(%d) " % int(y) if pd.notna(y) else "", str(t or e)[:70])
                 for e, y, t in zip(d.index, pd.to_numeric(d["year"], errors="coerce"),
                                    d["title"])}
    # `occurrences` = citations exchanged, which gives the node its size.
    nodes = [{"id": k, "label": names.get(k, k), "occurrences": int(weight_of[k]),
              "degree": int(sum(e["weight"] for e in edges
                                if e["source"] == k or e["target"] == k))}
             for k in sorted(linked, key=lambda x: (-weight_of[x], str(x)))]

    return {"nodes": nodes,
            "edges": sorted(edges, key=lambda e: (-e["weight"], str(e["source"]),
                                                  str(e["target"]))),
            "n_nodes": len(nodes), "n_edges": len(edges), "directed": True}


def _unit_members(corpus, unit: str, level: str = "parent") -> dict:
    """eid -> entities of the document, according to the aggregation unit."""
    out: dict = {}

    if unit == "documents":
        # The document's identifier, never its title: two titles can start alike.
        return {str(k): (str(k),) for k in corpus.documents["eid"]}

    if unit == "authors":
        # One node per person, named by `person_labels` (see `people`).
        from .people import person_labels, person_rows
        frame = person_rows(corpus)
        frame = frame.assign(name=frame["key"].map(person_labels(frame)))
        column = "name"
    elif unit == "sources":
        frame = corpus.documents[["eid", "source"]].dropna()
        frame = frame[frame["source"].map(str).str.strip() != ""]
        column = "source"
    elif unit == "countries":
        frame = corpus.affiliations[["eid", "country"]].dropna()
        frame = frame[frame["country"].map(str).str.strip() != ""]
        column = "country"
    elif unit == "institutions":
        from .production import _org_frame
        frame = _org_frame(corpus, level)[["eid", "org"]].dropna()
        column = "org"
    else:
        return {}

    for eid, value in zip(frame["eid"], frame[column]):
        out.setdefault(str(eid), set()).add(str(value))
    return {k: tuple(v) for k, v in out.items()}
