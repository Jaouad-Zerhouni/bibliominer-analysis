"""Enriching journals with SCImago: SJR, quartile and the rest.

Matching goes from the safest to the least safe:

1. by ISSN (SCImago often lists several per journal, print and electronic:
   all are indexed);
2. by normalised title, when the ISSN is missing or matches nothing.

``matched_by`` gives the method of each match. A journal absent from
SCImago (unindexed proceedings, a recent journal) has no quartile.

The table is not shipped with the package: SCImago's terms allow its data for
non-commercial use only, which a free licence cannot pass on. Each user
downloads it from the portal and installs it once (`install_scimago`); the
table read is, in order, the one given (`path`), the one `BIBLIOMINER_SCIMAGO`
names, the one installed. Without any, the SCImago results are empty and a
warning says how to get the table.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import sys
import unicodedata
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

#: The variable that names a SCImago table to read.
ENV_VAR = "BIBLIOMINER_SCIMAGO"
#: Where to download the table ("Download data").
DOWNLOAD_PAGE = "https://www.scimagojr.com/journalrank.php"
#: How SCImago asks to be cited.
CITATION = "SCImago (n.d.). SJR - SCImago Journal & Country Rank [Portal]. https://www.scimagojr.com"
MISSING = (
    "No SCImago table: it is not shipped with the package (SCImago's terms allow non-commercial "
    f"use only). Download it from {DOWNLOAD_PAGE} (\"Download data\") and call "
    "install_scimago(path) once, or set " + ENV_VAR + ". Cite it as: " + CITATION)

#: Columns kept and their output names: what describes the journal, not the file.
_COLUMNS = {
    "Sourceid": "scimago_id",
    "Title": "scimago_title",
    "Type": "source_type",
    "Publisher": "publisher",
    "Country": "publisher_country",
    "Region": "publisher_region",
    "Coverage": "coverage",
    "Categories": "categories",
    "Areas": "areas",
}

#: Numeric columns: SCImago writes decimals with a comma.
_NUMERIC = {
    "SJR": "sjr",
    "H index": "source_h_index",
    "Total Docs. (2025)": "docs_year",
    "Total Docs. (3years)": "docs_3y",
    "Total Refs.": "total_refs",
    "Total Citations (3years)": "citations_3y",
    "Citable Docs. (3years)": "citable_docs_3y",
    "Citations / Doc. (2years)": "citations_per_doc_2y",
    "Ref. / Doc.": "refs_per_doc",
    "%Female": "female_share",
    "Overton": "overton",
}

QUARTILES = ("Q1", "Q2", "Q3", "Q4")

_cache: Optional[pd.DataFrame] = None
_index_cache: Optional[Dict[str, Any]] = None


# Loading

def _cache_dir() -> Path:
    """The user's cache folder for the package, as each system places it."""
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Caches"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "bibliominer-analysis"


def installed_path() -> Path:
    """Where `install_scimago` keeps the table."""
    return _cache_dir() / "scimagojr.csv"


def default_path() -> Optional[Path]:
    """The table read when none is given: `BIBLIOMINER_SCIMAGO`, then the one installed."""
    named = os.environ.get(ENV_VAR, "").strip()
    for p in ([Path(named)] if named else []) + [installed_path()]:
        if p.is_file():
            return p
    return None


def install_scimago(path: Any) -> Path:
    """Keeps a SCImago table downloaded from the portal (a semicolon-separated CSV, any edition)
    where the package finds it in every session. Returns where it went."""
    source = Path(path)
    with open(source, encoding="utf-8") as f:
        header = f.readline()
    if "Sourceid" not in header or ";" not in header:
        raise ValueError(f"{source}: not a SCImago table (its first line names no Sourceid)")
    target = installed_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    global _cache, _index_cache
    _cache, _index_cache = None, None
    return target


def normalize_issn(raw: Any) -> str:
    """ISSN reduced to its eight characters, same rules as the cleaning."""
    if raw is None:
        return ""
    s = re.sub(r"[^0-9Xx]", "", str(raw)).upper()
    return s if len(s) == 8 else ""


def _split_issn_field(cell: Any) -> List[str]:
    """SCImago lists several ISSNs per journal, separated by commas."""
    if not isinstance(cell, str):
        return []
    out = []
    for part in cell.replace('"', "").split(","):
        n = normalize_issn(part)
        if n:
            out.append(n)
    return out


def normalize_title(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    s = unicodedata.normalize("NFKD", value)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def _to_number(series: pd.Series) -> pd.Series:
    """Decimal commas, no thousands separator."""
    return pd.to_numeric(
        series.map(str).str.replace(".", "", regex=False)
                          .str.replace(",", ".", regex=False)
                          .str.strip(),
        errors="coerce")


def load_scimago(path: Optional[Any] = None, force: bool = False) -> pd.DataFrame:
    """Loads the SCImago table, cached. An empty DataFrame when the file is
    missing.
    """
    global _cache, _index_cache
    if _cache is not None and not force and path is None:
        return _cache

    target = Path(path) if path else default_path()
    if target is None or not target.exists():
        empty = pd.DataFrame(columns=list(_COLUMNS.values()) + list(_NUMERIC.values())
                             + ["quartile", "issns"])
        if path is None:
            warnings.warn(MISSING, stacklevel=2)
            _cache, _index_cache = empty, None
        return empty

    df = pd.read_csv(target, sep=";", dtype=str, encoding="utf-8",
                     on_bad_lines="skip")
    # "Publisher" appears twice in the file; pandas suffixes the second one, which is
    # ignored.
    df = df.loc[:, ~df.columns.duplicated()]
    # The documents of the edition's own year, whatever the edition ("Total Docs. (2024)").
    df = df.rename(columns={c: "Total Docs. (2025)" for c in df.columns
                            if re.fullmatch(r"Total Docs\. \((?:19|20)\d{2}\)", c)})

    out = pd.DataFrame(index=df.index)
    for src, dst in _COLUMNS.items():
        # An empty cell stays empty, not the text "nan".
        out[dst] = (df[src].map(lambda v: (str(v).strip().strip('"') or None)
                                if isinstance(v, str) else None)
                    if src in df.columns else None)
    for src, dst in _NUMERIC.items():
        out[dst] = _to_number(df[src]) if src in df.columns else np.nan

    quartile = (df["SJR Best Quartile"].map(str).str.strip().str.upper()
                if "SJR Best Quartile" in df.columns else pd.Series("", index=df.index))
    out["quartile"] = quartile.where(quartile.isin(QUARTILES), None)
    out["issns"] = df["Issn"].map(_split_issn_field) if "Issn" in df.columns else [[]] * len(df)
    out["scimago_rank"] = _to_number(df["Rank"]) if "Rank" in df.columns else np.nan

    if "Open Access" in df.columns:
        out["open_access"] = df["Open Access"].map(str).str.strip().str.lower().eq("yes")
    if "Open Access Diamond" in df.columns:
        out["open_access_diamond"] = (df["Open Access Diamond"].map(str)
                                      .str.strip().str.lower().eq("yes"))

    if path is None:
        _cache, _index_cache = out, None
    return out


def _index(path: Optional[Any] = None) -> Dict[str, Any]:
    """Index ISSN -> row and normalised title -> row."""
    global _index_cache
    if _index_cache is not None and path is None:
        return _index_cache

    table = load_scimago(path)
    by_issn: Dict[str, int] = {}
    by_title: Dict[str, int] = {}
    if not table.empty:
        for pos, (issns, title) in enumerate(zip(table["issns"], table["scimago_title"])):
            for issn in issns or []:
                by_issn.setdefault(issn, pos)
            t = normalize_title(title)
            # A short title is too ambiguous to serve as a key.
            if len(t) >= 8:
                by_title.setdefault(t, pos)

    idx = {"table": table, "by_issn": by_issn, "by_title": by_title}
    if path is None:
        _index_cache = idx
    return idx


# Yearly editions: the quartile a journal had the year of publication

_EDITION_FILE = re.compile(r"(?:19|20)\d{2}")
_edition_cache: Dict[Any, Dict[str, Any]] = {}


def editions_of(editions: Any) -> Dict[int, Path]:
    """{year -> SCImago file} from a dict {year: path}, or a folder of
    yearly files ("scimagojr 2008.csv", "scimagojr_2019.csv"...: the year is
    read in the file name)."""
    if editions is None:
        return {}
    if isinstance(editions, dict):
        return {int(y): Path(p) for y, p in editions.items()}
    folder = Path(editions)
    if not folder.is_dir():
        raise ValueError(f"{folder}: not a folder of yearly SCImago files")
    out = {}
    for f in sorted(folder.glob("*.csv")):
        m = _EDITION_FILE.findall(f.stem)
        if m:
            out[int(m[-1])] = f
    if not out:
        raise ValueError(f"{folder}: no SCImago file with a year in its name")
    return out


def _edition_index(path: Path) -> Dict[str, Any]:
    key = (str(Path(path).resolve()), Path(path).stat().st_mtime)
    if key not in _edition_cache:
        _edition_cache[key] = _index(path)
    return _edition_cache[key]


def document_quartiles(corpus, editions: Any) -> pd.DataFrame:
    """The quartile of each document's journal the year it was published.

    ``editions``: SCImago's yearly files (see `editions_of`). A document takes
    the edition of its year; without one, the closest earlier edition, failing
    that the closest later one. Columns: ``eid``, ``year``, ``source``,
    ``edition``, ``quartile``, ``matched_by``.
    """
    cols = ["eid", "year", "source", "edition", "quartile", "matched_by"]
    files = editions_of(editions)
    docs = corpus.documents
    if not files or docs.empty:
        return pd.DataFrame(columns=cols)
    years = sorted(files)
    d = docs[["eid", "source"]].copy()
    d["year"] = pd.to_numeric(docs["year"], errors="coerce")
    d["issn"] = docs["issn"].map(normalize_issn) if "issn" in docs.columns else ""

    def edition(y) -> int:
        if pd.isna(y):
            return years[-1]
        earlier = [e for e in years if e <= y]
        return earlier[-1] if earlier else years[0]

    d["edition"] = d["year"].map(edition)
    rows = []
    for ed, group in d.groupby("edition"):
        idx = _edition_index(files[ed])
        table, by_issn, by_title = idx["table"], idx["by_issn"], idx["by_title"]
        for eid, year, source, issn in zip(group["eid"], group["year"],
                                           group["source"], group["issn"]):
            pos = by_issn.get(issn) if issn else None
            method = "issn" if pos is not None else ""
            if pos is None:
                t = normalize_title(source)
                pos = by_title.get(t) if len(t) >= 8 else None
                method = "title" if pos is not None else ""
            q = table.iloc[pos]["quartile"] if pos is not None else None
            rows.append({"eid": eid, "year": None if pd.isna(year) else int(year),
                         "source": source, "edition": int(ed), "quartile": q,
                         "matched_by": method})
    return pd.DataFrame(rows, columns=cols)


def _bucket_per_document(corpus, path, editions) -> pd.DataFrame:
    """eid, year, quartile bucket: of the loaded edition, or of the year."""
    if editions is not None:
        q = document_quartiles(corpus, editions)
        q["quartile"] = q["quartile"].where(q["quartile"].isin(QUARTILES), "Not indexed")
        return q[["eid", "year", "quartile", "source"]]
    enriched = enrich_sources(corpus, path)
    bucket = dict(zip(enriched["source"],
                      enriched["quartile"].where(
                          enriched["quartile"].isin(QUARTILES), "Not indexed")))
    d = corpus.documents[["eid", "source"]].copy()
    d["year"] = pd.to_numeric(corpus.documents["year"], errors="coerce")
    d["quartile"] = d["source"].map(str).str.strip().map(bucket).fillna("Not indexed")
    return d


# Matching

_OUT_COLS = ["source", "documents", "citations", "matched_by", "quartile", "sjr",
             "scimago_rank", "source_h_index", "citations_per_doc_2y",
             "source_type", "publisher", "publisher_country", "publisher_region",
             "open_access", "coverage", "categories", "areas", "docs_3y",
             "citations_3y", "refs_per_doc", "female_share", "scimago_title"]


def enrich_sources(corpus, path: Optional[Any] = None) -> pd.DataFrame:
    """Every journal of the corpus, with what SCImago knows about it.

    Columns: those of the corpus (``source``, ``documents``, ``citations``),
    then ``matched_by`` ("issn", "title" or empty) and the SCImago measures,
    empty for a journal not found (often conference proceedings).
    """
    docs = corpus.documents
    if docs.empty or "source" not in docs.columns:
        return pd.DataFrame(columns=_OUT_COLS)

    d = docs[["eid", "source"]].copy()
    d["source"] = d["source"].map(str).str.strip()
    d = d[(d["source"] != "") & (d["source"].str.lower() != "nan")]
    if d.empty:
        return pd.DataFrame(columns=_OUT_COLS)

    d["citations"] = pd.to_numeric(docs["cited_by"], errors="coerce").fillna(0).astype(int)
    d["issn"] = docs["issn"].map(normalize_issn) if "issn" in docs.columns else ""

    grouped = (d.groupby("source")
                 .agg(documents=("eid", "nunique"),
                      citations=("citations", "sum"),
                      issn=("issn", lambda s: next((x for x in s if x), "")))
                 .reset_index())

    idx = _index(path)
    table, by_issn, by_title = idx["table"], idx["by_issn"], idx["by_title"]

    positions: List[Optional[int]] = []
    methods: List[str] = []
    for issn, title in zip(grouped["issn"], grouped["source"]):
        pos = by_issn.get(issn) if issn else None
        method = "issn" if pos is not None else ""
        if pos is None:
            t = normalize_title(title)
            if len(t) >= 8:
                pos = by_title.get(t)
                method = "title" if pos is not None else ""
        positions.append(pos)
        methods.append(method)

    grouped["matched_by"] = methods
    extra = [c for c in _OUT_COLS if c not in ("source", "documents", "citations",
                                               "matched_by")]
    for col in extra:
        if col in table.columns:
            grouped[col] = [table.iloc[p][col] if p is not None else None
                            for p in positions]
        else:
            grouped[col] = None

    grouped = grouped.sort_values(["documents", "citations"],
                                  ascending=False, kind="stable").reset_index(drop=True)
    return grouped[_OUT_COLS]


def quartile_distribution(corpus, path: Optional[Any] = None,
                          editions: Optional[Any] = None) -> pd.DataFrame:
    """Documents by the SCImago quartile of their journal.

    Columns: ``quartile``, ``sources``, ``documents``, ``share``,
    ``citations``, ``citations_per_document``. The five rows are always
    present, ``Not indexed`` included.

    ``editions``: SCImago's yearly files; each document then counts in its
    journal's quartile of the year it was published (`document_quartiles`).
    """
    cols = ["quartile", "sources", "documents", "share", "citations",
            "citations_per_document"]
    order = list(QUARTILES) + ["Not indexed"]
    if editions is not None:
        d = _bucket_per_document(corpus, path, editions)
        cites = pd.to_numeric(corpus.documents.set_index("eid")["cited_by"],
                              errors="coerce").fillna(0)
        d["citations"] = d["eid"].map(cites).fillna(0).astype(int)
        total = len(d)
        rows = []
        for q in order:
            sub = d[d["quartile"] == q]
            n_docs, n_cites = int(sub["eid"].nunique()), int(sub["citations"].sum())
            rows.append({"quartile": q, "sources": int(sub["source"].nunique()),
                         "documents": n_docs,
                         "share": round(100.0 * n_docs / total, 1) if total else 0.0,
                         "citations": n_cites,
                         "citations_per_document": round(n_cites / n_docs, 2)
                         if n_docs else 0.0})
        return pd.DataFrame(rows, columns=cols)
    enriched = enrich_sources(corpus, path)
    if enriched.empty:
        return pd.DataFrame([{"quartile": q, "sources": 0, "documents": 0,
                              "share": 0.0, "citations": 0,
                              "citations_per_document": 0.0} for q in order],
                            columns=cols)

    e = enriched.copy()
    e["bucket"] = e["quartile"].where(e["quartile"].isin(QUARTILES), "Not indexed")
    total = int(e["documents"].sum())

    rows = []
    for q in order:
        sub = e[e["bucket"] == q]
        docs = int(sub["documents"].sum())
        cites = int(sub["citations"].sum())
        rows.append({
            "quartile": q,
            "sources": int(len(sub)),
            "documents": docs,
            "share": round(100.0 * docs / total, 1) if total else 0.0,
            "citations": cites,
            "citations_per_document": round(cites / docs, 2) if docs else 0.0,
        })
    return pd.DataFrame(rows, columns=cols)


def quartile_over_time(corpus, path: Optional[Any] = None,
                       editions: Optional[Any] = None) -> pd.DataFrame:
    """Publication profile by quartile, year by year.

    Columns: ``year``, ``quartile``, ``documents``, ``share``.

    With one SCImago edition, every year reads the quartiles of that edition,
    not those the journals had at the time; with ``editions`` (yearly files),
    each document takes its journal's quartile of its year
    (`document_quartiles`).
    """
    cols = ["year", "quartile", "documents", "share"]
    if editions is None and enrich_sources(corpus, path).empty:
        return pd.DataFrame(columns=cols)

    d = _bucket_per_document(corpus, path, editions).dropna(subset=["year"])
    if d.empty:
        return pd.DataFrame(columns=cols)

    counts = (d.groupby(["year", "quartile"])["eid"].nunique()
                .rename("documents").reset_index())
    order = list(QUARTILES) + ["Not indexed"]
    years = sorted(counts["year"].unique())
    grid = pd.MultiIndex.from_product([years, order], names=["year", "quartile"])
    counts = (counts.set_index(["year", "quartile"]).reindex(grid, fill_value=0)
                    .reset_index())
    totals = counts.groupby("year")["documents"].transform("sum")
    counts["share"] = np.where(totals > 0,
                               (100.0 * counts["documents"] / totals).round(1), 0.0)
    counts["year"] = counts["year"].astype(int)
    return counts[cols].reset_index(drop=True)


def scimago_coverage(corpus, path: Optional[Any] = None) -> Dict[str, Any]:
    """How many journals and documents the matching found, and how many it
    missed."""
    enriched = enrich_sources(corpus, path)
    available = default_path() is not None or not load_scimago(path).empty
    if enriched.empty:
        return {"available": available, "sources": 0, "matched_sources": 0,
                "matched_by_issn": 0, "matched_by_title": 0,
                "documents": 0, "matched_documents": 0, "document_share": 0.0}

    total_docs = int(enriched["documents"].sum())
    matched = enriched[enriched["matched_by"] != ""]
    matched_docs = int(matched["documents"].sum())
    return {
        "available": available,
        "sources": int(len(enriched)),
        "matched_sources": int(len(matched)),
        "matched_by_issn": int((enriched["matched_by"] == "issn").sum()),
        "matched_by_title": int((enriched["matched_by"] == "title").sum()),
        "documents": total_docs,
        "matched_documents": matched_docs,
        "document_share": round(100.0 * matched_docs / total_docs, 1) if total_docs else 0.0,
    }


# Interdisciplinarity, only possible thanks to the reference table

def _split_areas(cell: Any) -> List[str]:
    '''"Business, Management and Accounting; Computer Science" -> two areas.
    The semicolon separates the areas; a comma belongs to the area's name.
    '''
    if not isinstance(cell, str) or not cell.strip():
        return []
    return [p.strip() for p in cell.split(";") if p.strip()]


def _strip_quartile(label: str) -> str:
    '''"Oncology (Q1)" -> "Oncology": the category, without its rank.'''
    return re.sub(r"\s*\(Q[1-4]\)\s*$", "", label).strip()


def subject_areas(corpus, path: Optional[Any] = None) -> pd.DataFrame:
    """Subject areas of the corpus, according to the journals.

    Columns: ``area``, ``sources``, ``documents``, ``share``, ``citations``. A
    document whose journal covers three areas counts for each.
    """
    cols = ["area", "sources", "documents", "share", "citations"]
    enriched = enrich_sources(corpus, path)
    if enriched.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for r in enriched.itertuples():
        for area in _split_areas(getattr(r, "areas", None)):
            rows.append({"area": area, "source": r.source,
                         "documents": r.documents, "citations": r.citations})
    if not rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(rows)
    total = int(enriched["documents"].sum())
    out = (df.groupby("area")
             .agg(sources=("source", "nunique"),
                  documents=("documents", "sum"),
                  citations=("citations", "sum"))
             .reset_index())
    out["share"] = (100.0 * out["documents"] / total).round(1) if total else 0.0
    return out.sort_values(["documents", "citations"],
                           ascending=False, kind="stable").reset_index(drop=True)[cols]


def subject_categories(corpus, n: Optional[int] = 25,
                       path: Optional[Any] = None) -> pd.DataFrame:
    """Fine-grained categories, more precise than the areas, with their
    quartile.

    Columns: ``category``, ``sources``, ``documents``, ``best_quartile``.
    """
    cols = ["category", "sources", "documents", "best_quartile"]
    enriched = enrich_sources(corpus, path)
    if enriched.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for r in enriched.itertuples():
        for raw in _split_areas(getattr(r, "categories", None)):
            m = re.search(r"\((Q[1-4])\)\s*$", raw)
            rows.append({"category": _strip_quartile(raw), "source": r.source,
                         "documents": r.documents,
                         "quartile": m.group(1) if m else None})
    if not rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(rows)
    out = (df.groupby("category")
             .agg(sources=("source", "nunique"),
                  documents=("documents", "sum"),
                  # The best quartile reached: "Q1" sorts before "Q4".
                  best_quartile=("quartile",
                                 lambda x: x.dropna().min() if x.notna().any() else None))
             .reset_index())
    out = out.sort_values(["documents", "sources"],
                          ascending=False, kind="stable").reset_index(drop=True)
    return (out[cols].head(n) if n else out[cols])


def rao_stirling(corpus, path: Optional[Any] = None) -> Dict[str, Any]:
    """Rao-Stirling diversity of the corpus over the SCImago categories.

        Δ = Σ_{i≠j} p_i · p_j · d_ij

    p_i: the share of the corpus's documents in category i, a journal's
    documents divided equally between its categories; d_ij = 1 - cos_ij, the
    cosine of the two categories over the journals of the whole SCImago table
    (two categories sharing most of their journals are close). Δ grows with
    the number of categories, their balance and their distance (Stirling,
    2007). ``disparity``: the mean distance between the categories present.

    Returns: ``categories``, ``rao_stirling``, ``disparity``.
    """
    base = {"categories": 0, "rao_stirling": None, "disparity": None}
    enriched = enrich_sources(corpus, path)
    shares: Dict[str, float] = {}
    for r in enriched.itertuples():
        cats = sorted({_strip_quartile(c) for c in _split_areas(getattr(r, "categories", None))})
        for cat in cats:
            shares[cat] = shares.get(cat, 0.0) + float(r.documents) / len(cats)
    total = sum(shares.values())
    if not shares or total <= 0:
        return base
    cats = sorted(shares)
    p = [shares[c] / total for c in cats]
    wanted = set(cats)
    journals: Dict[str, set] = {c: set() for c in cats}
    for i, cell in enumerate(load_scimago(path)["categories"]):
        for raw in _split_areas(cell):
            c = _strip_quartile(raw)
            if c in wanted:
                journals[c].add(i)
    delta = 0.0
    distances = 0.0
    pairs = 0
    for i in range(len(cats)):
        for j in range(i + 1, len(cats)):
            a, b = journals[cats[i]], journals[cats[j]]
            cos = len(a & b) / math.sqrt(len(a) * len(b)) if a and b else 0.0
            d = 1.0 - cos
            delta += 2.0 * p[i] * p[j] * d
            distances += d
            pairs += 1
    return {"categories": len(cats), "rao_stirling": round(delta, 4),
            "disparity": round(distances / pairs, 4) if pairs else 0.0}


def interdisciplinarity(corpus, path: Optional[Any] = None) -> Dict[str, Any]:
    """Disciplinary diversity of the corpus.

    Returns: ``areas``, ``shannon``, ``simpson``, ``evenness``, ``top_area``,
    ``top_area_share``, ``coverage``, and from `rao_stirling`: ``categories``,
    ``rao_stirling``, ``disparity``.

    - Simpson: probability that two documents drawn at random belong to
      different areas.
    - Shannon: entropy of the distribution.
    - Evenness: Shannon over its maximum, comparable between corpora with
      different numbers of areas.
    """
    areas = subject_areas(corpus, path)
    base = {"areas": 0, "shannon": None, "simpson": None, "evenness": None,
            "top_area": None, "top_area_share": None, "coverage": 0.0,
            "categories": 0, "rao_stirling": None, "disparity": None}
    if areas.empty:
        return base

    counts = areas["documents"].to_numpy(dtype=float)
    total = counts.sum()
    if total <= 0:
        return base

    p = counts / total
    shannon = float(-(p * np.log(p)).sum())
    k = int(p.size)
    cov = scimago_coverage(corpus, path)
    return {
        "areas": k,
        "shannon": round(shannon, 3),
        "simpson": round(float(1.0 - (p ** 2).sum()), 3),
        "evenness": round(shannon / np.log(k), 3) if k > 1 else 0.0,
        "top_area": str(areas.iloc[0]["area"]),
        "top_area_share": float(areas.iloc[0]["share"]),
        # Diversity covers the matched documents only.
        "coverage": cov["document_share"],
        **rao_stirling(corpus, path),
    }


def journal_open_access(corpus, path: Optional[Any] = None) -> pd.DataFrame:
    """Documents by the access of their journal (a property of the venue; see
    `access.access_status` for the article). "Unknown": a journal absent from
    the SCImago table.
    """
    cols = ["access", "sources", "documents", "share", "citations",
            "citations_per_document"]
    enriched = enrich_sources(corpus, path)
    order = ["Open access", "Subscription", "Unknown"]
    if enriched.empty:
        return pd.DataFrame([{"access": a, "sources": 0, "documents": 0,
                              "share": 0.0, "citations": 0,
                              "citations_per_document": 0.0} for a in order],
                            columns=cols)

    def bucket(v) -> str:
        # `is True` fails on a numpy boolean.
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "Unknown"
        try:
            return "Open access" if bool(v) else "Subscription"
        except (TypeError, ValueError):
            return "Unknown"

    e = enriched.copy()
    e["access"] = e["open_access"].map(bucket)
    total = int(e["documents"].sum())

    rows = []
    for a in order:
        sub = e[e["access"] == a]
        docs = int(sub["documents"].sum())
        cites = int(sub["citations"].sum())
        rows.append({
            "access": a,
            "sources": int(len(sub)),
            "documents": docs,
            "share": round(100.0 * docs / total, 1) if total else 0.0,
            "citations": cites,
            "citations_per_document": round(cites / docs, 2) if docs else 0.0,
        })
    return pd.DataFrame(rows, columns=cols)
