"""Countries of the main author, with single- and multiple-country
publications.

- SCP: all authors from the same country;
- MCP: at least two countries. MCP/total measures international openness.

The main author is either:

- the corresponding author (`corresponding_author_countries`), the author
  of the "Correspondence Address" ("D.L. Trejo-Arroyo; Tecnológico Nacional
  de México, ..., Mexico; email: ..."), matched to the document's authors,
  whose cleaned affiliation gives the country; otherwise the country written
  at the end of the address. A document without a usable address falls
  back on its first author (``first_author_fallback`` counts them);
- the first author (`first_author_countries`).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Optional, Tuple

import pandas as pd

COLS = ["country", "documents", "scp", "mcp", "mcp_ratio", "citations",
        "citations_per_document"]


def _fold(text) -> str:
    s = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def _name_key(name) -> Optional[Tuple[str, str]]:
    """(surname, first initial) of "D.L. Trejo-Arroyo" or "Trejo-Arroyo D.L."."""
    if not isinstance(name, str) or not name.strip():
        return None
    words = [w for w in re.split(r"\s+", name.strip()) if w]
    initials = [w for w in words if "." in w or len(w.strip(".,")) == 1]
    surname = [w for w in words if w not in initials]
    if not surname:
        return None
    key = "".join(c for c in _fold(" ".join(surname)) if c.isalnum())
    first = next((c for c in _fold("".join(initials)) if c.isalpha()), "")
    return key, first


def _countries_of_authors(corpus) -> pd.DataFrame:
    """eid, position, country: every author's countries (cleaned affiliations)."""
    aff = corpus.affiliations
    aff = aff[aff["country"].notna() & (aff["country"].map(str).str.strip() != "")]
    link = corpus.author_affiliations
    if link.empty or aff.empty:
        return pd.DataFrame(columns=["eid", "position", "country", "aff_pos"])
    return (link.merge(aff[["eid", "aff_pos", "country"]], on=["eid", "aff_pos"],
                       how="inner")[["eid", "position", "country", "aff_pos"]]
                .sort_values(["eid", "position", "aff_pos"], kind="stable"))


def _first_author_lead(corpus, aff: pd.DataFrame) -> pd.DataFrame:
    """eid -> country of the first author; the document's first affiliation
    when the cleaning could not link the first author to one."""
    linked = _countries_of_authors(corpus)
    first = linked[pd.to_numeric(linked["position"], errors="coerce").eq(1)]
    lead = first[["eid", "country"]].drop_duplicates("eid")
    missing = set(aff["eid"]) - set(lead["eid"])
    if missing:
        fallback = (aff[aff["eid"].isin(missing)]
                    .sort_values("aff_pos", kind="stable")
                    .drop_duplicates("eid")[["eid", "country"]])
        lead = pd.concat([lead, fallback], ignore_index=True)
    return lead


def _corresponding_lead(corpus, aff: pd.DataFrame) -> pd.DataFrame:
    """eid -> country of the corresponding author, and whether it is the
    first author's fallback (``fallback``)."""
    docs = corpus.documents
    corr = docs.get("correspondence")
    first = _first_author_lead(corpus, aff)
    if corr is None or corr.notna().sum() == 0:
        return first.assign(fallback=True)

    linked = _countries_of_authors(corpus)
    country_of: Dict[Tuple[str, object], str] = {}
    for eid, pos, country in zip(linked["eid"], linked["position"], linked["country"]):
        country_of.setdefault((eid, pos), country)
    authors = corpus.authors[["eid", "position", "name"]].dropna(subset=["name"])
    by_doc: Dict[str, list] = {}
    for eid, pos, name in zip(authors["eid"], authors["position"], authors["name"]):
        by_doc.setdefault(eid, []).append((pos, _name_key(name)))
    known = {"".join(c for c in _fold(k) if c.isalnum()): k
             for k in aff["country"].dropna().unique()}

    rows = []
    for eid, cell in zip(docs["eid"], corr):
        if not isinstance(cell, str) or not cell.strip():
            continue
        parts = [p.strip() for p in cell.split(";")]
        key = _name_key(parts[0])
        country = None
        if key:
            for pos, other in sorted(by_doc.get(eid, []), key=lambda t: (t[0] is None, t[0])):
                if other and other[0] == key[0] and (not key[1] or not other[1]
                                                     or other[1] == key[1]):
                    country = country_of.get((eid, pos))
                    if country:
                        break
        if country is None and len(parts) > 1:
            # The address: its last comma part, or last two ("Korea, Republic of").
            pieces = [p.strip() for p in parts[1].split(",") if p.strip()]
            for size in (1, 2):
                if len(pieces) >= size:
                    tail = "".join(c for c in _fold(", ".join(pieces[-size:])) if c.isalnum())
                    if tail in known:
                        country = known[tail]
                        break
        if country:
            rows.append({"eid": eid, "country": country, "fallback": False})
    lead = pd.DataFrame(rows, columns=["eid", "country", "fallback"])
    rest = first[~first["eid"].isin(set(lead["eid"]))].assign(fallback=True)
    return pd.concat([lead, rest], ignore_index=True)


def _lead_table(corpus, lead: pd.DataFrame, per_doc: pd.Series,
                n: Optional[int]) -> pd.DataFrame:
    if lead.empty:
        return pd.DataFrame(columns=COLS)
    docs = corpus.documents[["eid"]].copy()
    docs["citations"] = pd.to_numeric(corpus.documents["cited_by"],
                                      errors="coerce").fillna(0).astype(int)
    lead = lead.merge(docs, on="eid", how="left")
    lead["citations"] = lead["citations"].fillna(0).astype(int)
    lead["n_countries"] = lead["eid"].map(per_doc).fillna(1).astype(int)
    lead["is_mcp"] = lead["n_countries"] > 1
    agg = dict(documents=("eid", "nunique"), mcp=("is_mcp", "sum"),
               citations=("citations", "sum"))
    cols = list(COLS)
    if "fallback" in lead.columns:
        agg["first_author_fallback"] = ("fallback", "sum")
        cols.append("first_author_fallback")
    out = lead.groupby("country").agg(**agg).reset_index()
    out["mcp"] = out["mcp"].astype(int)
    if "first_author_fallback" in out.columns:
        out["first_author_fallback"] = out["first_author_fallback"].astype(int)
    out["scp"] = out["documents"] - out["mcp"]
    out["mcp_ratio"] = (100 * out["mcp"] / out["documents"]).round(1)
    out["citations_per_document"] = (out["citations"] / out["documents"]).round(2)
    out = out.sort_values(["documents", "citations"],
                          ascending=False, kind="stable").reset_index(drop=True)
    return out[cols].head(n) if n else out[cols]


def _signed(corpus):
    aff = corpus.affiliations
    aff = aff[aff["country"].notna() & (aff["country"].map(str).str.strip() != "")]
    # Distinct countries per document: SCP or MCP.
    return aff, aff.groupby("eid")["country"].nunique()


def first_author_countries(corpus, n: Optional[int] = 20) -> pd.DataFrame:
    """Documents by country of the first author, with SCP and MCP.

    Columns: ``country``, ``documents``, ``scp``, ``mcp``, ``mcp_ratio``,
    ``citations``, ``citations_per_document``.
    """
    aff, per_doc = _signed(corpus)
    if aff.empty:
        return pd.DataFrame(columns=COLS)
    return _lead_table(corpus, _first_author_lead(corpus, aff), per_doc, n)


def corresponding_author_countries(corpus, n: Optional[int] = 20) -> pd.DataFrame:
    """Documents by country of the corresponding author, with SCP and MCP.

    Same columns as `first_author_countries`, plus ``first_author_fallback``:
    the documents counted by their first author, for want of a usable
    correspondence address.
    """
    aff, per_doc = _signed(corpus)
    if aff.empty:
        return pd.DataFrame(columns=COLS + ["first_author_fallback"])
    return _lead_table(corpus, _corresponding_lead(corpus, aff), per_doc, n)


def countries_impact(corpus, n=20, min_documents=1):
    """Impact indices by country: h, g, m, citations. A document co-signed by
    two countries counts for each (full counting).
    """
    from .impact import g_index, h_index, m_index

    cols = ["country", "documents", "citations", "h_index", "g_index",
            "m_index", "first_year", "last_year"]
    aff = corpus.affiliations
    aff = aff[aff["country"].notna() & (aff["country"].map(str).str.strip() != "")]
    if aff.empty:
        return pd.DataFrame(columns=cols)

    pairs = aff[["eid", "country"]].drop_duplicates()
    docs = corpus.documents[["eid"]].copy()
    docs["citations"] = pd.to_numeric(corpus.documents["cited_by"],
                                      errors="coerce").fillna(0).astype(int)
    docs["year"] = pd.to_numeric(corpus.documents["year"], errors="coerce")
    pairs = pairs.merge(docs, on="eid", how="left")
    pairs["citations"] = pairs["citations"].fillna(0).astype(int)
    corpus_last = docs["year"].max()

    rows = []
    for country, g in pairs.groupby("country", sort=False):
        cites = g["citations"].tolist()
        years = g["year"].dropna()
        h = h_index(cites)
        first = int(years.min()) if not years.empty else None
        rows.append({
            "country": country,
            "documents": int(g["eid"].nunique()),
            "citations": int(sum(cites)),
            "h_index": h,
            "g_index": g_index(cites),
            "m_index": m_index(h, first, corpus_last),
            "first_year": first,
            "last_year": int(years.max()) if not years.empty else None,
        })

    out = pd.DataFrame(rows)
    out = out[out["documents"] >= min_documents]
    out = out.sort_values(["h_index", "citations", "documents"],
                          ascending=False, kind="stable").reset_index(drop=True)
    return out.head(n) if n else out
