"""Reading a cleaned CSV into six tidy tables.

documents            one row per document
authors              one row per (document, author)            + position
affiliations         one row per (document, affiliation)
author_affiliations  one row per (document, author, affiliation)
keywords             one row per (document, keyword)
references           one row per (document, cited reference)

Reading is the only costly step: every indicator is then a grouping over
these tables.
"""

from __future__ import annotations

import hashlib
import io
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from . import parsers as P
from . import schema as S

PathLike = Union[str, Path]

TABLE_NAMES = ("documents", "authors", "affiliations",
               "author_affiliations", "keywords", "references")


def read_csv(path: PathLike) -> pd.DataFrame:
    """Reads an export with every column as text: an 11-digit Scopus identifier
    must not become a float, nor "0123" lose its zero.

    A file saved again by Excel is read too: in Windows-1252 rather than UTF-8
    (with a warning), and with semicolons between columns where Excel uses them.
    """
    if hasattr(path, "read"):
        raw = path.read()
    else:
        with open(path, "rb") as f:
            raw = f.read()
    if isinstance(raw, str):
        text = raw
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = raw.decode("cp1252")
            except UnicodeDecodeError:
                raise ValueError(NOT_UTF8) from None
            warnings.warn(READ_AS_CP1252, stacklevel=2)
    head = text.split("\n", 1)[0]
    sep = ";" if head.count(";") > head.count(",") else ","
    return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False,
                       na_values=[""], sep=sep, low_memory=False)


#: A file saved again by Excel is often no longer UTF-8 (Windows-1252).
READ_AS_CP1252 = ("The file is not in UTF-8, probably saved again by Excel: it is "
                  "read as Windows-1252. Check the accented letters, or use the file "
                  "exported by the cleaning.")
NOT_UTF8 = ("The file is neither UTF-8 nor Windows-1252. Use the file exported by "
            "the cleaning, or save it as \"CSV UTF-8 (comma delimited)\".")


class NotCleanedError(ValueError):
    """The file is not the one exported by the Bibliominer cleaning."""


_INDEX = re.compile(S.AUTHOR_INDEX_PATTERN)


def _numbered_in_order(cell: str, gaps: bool = False) -> bool:
    '''"1:A.; 2:B.; 3:C." yes; "A.; B." or "1:A.; 3:B." no. With `gaps`
    ("Author(s) ID"), "2:X; 3:Y" yes: the number is the author's place, and a
    Web of Science author without identifier leaves his number out.'''
    parts = [p for p in (x.strip() for x in cell.split(S.LIST_SEP)) if p]
    last = 0
    for part in parts:
        m = _INDEX.match(part)
        place = int(m.group(1)) if m else 0
        if place <= last or (not gaps and place != last + 1):
            return False
        last = place
    return bool(parts)


def check_cleaned(df: pd.DataFrame) -> None:
    """Refuses a file that did not go through the Bibliominer cleaning.

    On a raw export the numbers would be wrong without warning (an author under
    two spellings, missing cities, co-citation on free text). The cleaned file
    is recognised by its authors numbered in order in the three author columns
    ("1:Varela A.; 2:Okafor M."), in every non-empty cell.
    """
    columns = [c for c in (S.COL_AUTHORS, S.COL_AUTHOR_FULL, S.COL_AUTHOR_IDS)
               if c in df.columns]
    filled = bad = 0
    example = ""
    for col in columns:
        for row, value in df[col].items():
            cell = P._cell(value)
            if not cell:
                continue
            filled += 1
            if not _numbered_in_order(cell, gaps=col == S.COL_AUTHOR_IDS):
                bad += 1
                if not example:
                    shown = cell if len(cell) <= 60 else cell[:57] + "..."
                    # +2: the header line, and a numbering that starts at 1.
                    line = row + 2 if isinstance(row, int) else row
                    example = ' For example, line %s, column "%s": "%s".' % (line, col, shown)
    if S.COL_AUTHORS in columns and filled and not bad:
        return
    if bad:
        found = "%d author cell(s) out of %d are not numbered.%s" % (bad, filled, example)
    else:
        found = 'The file has no "%s" column filled in.' % S.COL_AUTHORS
    raise NotCleanedError(
        "This file has not been cleaned with Bibliominer. The analysis reads "
        "the file exported by the Bibliominer cleaning application, where "
        'authors are numbered in order ("1:Varela A.; 2:Okafor M."). %s '
        "Clean the Scopus or Web of Science export first, then import the "
        "file the cleaning exports." % found)


def _doc_id(row: Dict[str, Any], fallback: int) -> str:
    """Stable identifier of a document: EID, otherwise DOI, otherwise a hash of
    the title (made unique by `build_tables`). Needed to join the six tables
    together."""
    for col in (S.COL_EID, S.COL_DOI):
        v = P._cell(row.get(col))
        if v:
            return v
    title = P._cell(row.get(S.COL_TITLE))
    if title:
        return "t:" + hashlib.md5(title.lower().encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
    return "row:%d" % fallback


def _to_int(value: Any) -> Optional[int]:
    s = P._cell(value)
    if not s:
        return None
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return None


def _citation_source(row: Dict[str, Any]) -> Optional[str]:
    """The database that counted this document's citations, if known."""
    named = P._cell(row.get(S.COL_CITED_BY_SOURCE))
    if named:
        return named
    database = P._cell(row.get(S.COL_DATABASE))
    return database if database in S.CITATION_DATABASES else None


def _databases(row: Dict[str, Any]) -> Optional[str]:
    """The database(s) a document comes from, if the file says it."""
    named = P._cell(row.get(S.COL_DATABASES))
    if named:
        return named
    database = P._cell(row.get(S.COL_DATABASE))
    return database if database in S.CITATION_DATABASES else None


def build_tables(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Raw DataFrame -> the six tidy tables."""
    missing = [c for c in S.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "Required columns missing: %s. "
            "This file does not look like a cleaned Scopus or Web of Science "
            "export." % ", ".join(missing)
        )

    docs: List[Dict[str, Any]] = []
    authors: List[Dict[str, Any]] = []
    affs: List[Dict[str, Any]] = []
    auth_affs: List[Dict[str, Any]] = []
    kws: List[Dict[str, Any]] = []
    refs: List[Dict[str, Any]] = []

    has_funding = S.COL_FUNDING in df.columns or S.COL_FUNDING_TEXT in df.columns

    def col(row, name):
        return P._cell(row.get(name)) if name in df.columns else ""

    seen: Dict[str, int] = {}
    for i, row in enumerate(df.to_dict("records")):
        eid = _doc_id(row, i)
        # Two documents without EID or DOI can share a title ("Preface",
        # "Editorial"): the second becomes "t:…-2", the third "t:…-3", in file
        # order, so that they are never merged into one document.
        if eid.startswith("t:"):
            seen[eid] = seen.get(eid, 0) + 1
            if seen[eid] > 1:
                eid = "%s-%d" % (eid, seen[eid])

        docs.append({
            "eid": eid,
            "title": col(row, S.COL_TITLE) or None,
            "year": _to_int(row.get(S.COL_YEAR)),
            "source": col(row, S.COL_SOURCE) or None,
            "source_abbr": col(row, S.COL_SOURCE_ABBR) or None,
            "doc_type": col(row, S.COL_DOC_TYPE) or None,
            "language": col(row, S.COL_LANGUAGE) or None,
            # 0 when unknown, for the indices; `cited_known` keeps the difference for the
            # means and the uncited, `cited_by_source` which database counted it.
            "cited_by": _to_int(row.get(S.COL_CITED_BY)) or 0,
            "cited_known": _to_int(row.get(S.COL_CITED_BY)) is not None,
            "cited_by_source": _citation_source(row),
            "databases": _databases(row),
            "doi": col(row, S.COL_DOI) or None,
            "link": col(row, S.COL_LINK) or None,
            "abstract": col(row, S.COL_ABSTRACT) or None,
            "open_access": col(row, S.COL_OPEN_ACCESS) or None,
            "issn": col(row, S.COL_ISSN) or None,
            "publisher": col(row, S.COL_PUBLISHER) or None,
            "stage": col(row, S.COL_STAGE) or None,
            "correspondence": col(row, S.COL_CORRESPONDENCE) or None,
            "funding": col(row, S.COL_FUNDING) or None,
            # None when the export has neither funding column: unknown, not unfunded.
            "funded": (bool(col(row, S.COL_FUNDING) or col(row, S.COL_FUNDING_TEXT))
                       if has_funding else None),
        })

        # Authors
        parsed_authors = P.parse_authors(row.get(S.COL_AUTHORS),
                                         row.get(S.COL_AUTHOR_FULL),
                                         row.get(S.COL_AUTHOR_IDS))
        for a in parsed_authors:
            authors.append(dict(a, eid=eid))

        # Affiliations
        parsed_affs = P.parse_affiliations(row.get(S.COL_AFFILIATIONS))
        for j, a in enumerate(parsed_affs, start=1):
            affs.append(dict(a, eid=eid, aff_pos=j))

        # Author x affiliation: one block per author, in order, possibly with several
        # affiliations; each row points to the matching affiliation.
        awa = P.split_list(row.get(S.COL_AUTHORS_AFF))
        if awa and parsed_authors:
            for rank, item in enumerate(awa, start=1):
                if rank > len(parsed_authors):
                    break
                for aff_pos, text in P.author_affiliation_positions(item, parsed_affs):
                    auth_affs.append({
                        "eid": eid,
                        "position": parsed_authors[rank - 1]["position"],
                        "aff_pos": aff_pos,
                        "raw": text or None,
                    })

        # Author keywords only: Scopus index keywords and Web of Science Keywords Plus are
        # assigned by the database.
        for kw in P.parse_keywords(row.get(S.COL_AUTHOR_KW)):
            kws.append({"eid": eid, "keyword": kw, "kind": "author"})

        # References
        for r in P.parse_references(row.get(S.COL_REFERENCES)):
            refs.append(dict(r, eid=eid))

    tables = {
        "documents": pd.DataFrame(docs),
        "authors": pd.DataFrame(authors),
        "affiliations": pd.DataFrame(affs),
        "author_affiliations": pd.DataFrame(auth_affs),
        "keywords": pd.DataFrame(kws),
        "references": pd.DataFrame(refs),
    }
    return {name: _ensure_columns(name, t) for name, t in tables.items()}


#: Guaranteed columns of each table, even on an empty corpus.
_EXPECTED = {
    "documents": ["eid", "title", "year", "source", "source_abbr", "doc_type",
                  "language", "cited_by", "cited_known", "cited_by_source", "databases",
                  "doi", "link", "abstract",
                  "open_access", "issn", "publisher", "stage", "correspondence",
                  "funding", "funded"],
    "authors": ["eid", "position", "name", "full_name", "scopus_id"],
    "affiliations": ["eid", "aff_pos", "raw", "labelled"] + list(S.AFF_COLUMNS),
    "author_affiliations": ["eid", "position", "aff_pos", "raw"],
    "keywords": ["eid", "keyword", "kind"],
    "references": ["eid", "ref_pos", "ref_doi", "ref_year", "ref_authors",
                   "ref_title", "ref_raw"],
}


def _ensure_columns(name: str, table: pd.DataFrame) -> pd.DataFrame:
    cols = _EXPECTED[name]
    for c in cols:
        if c not in table.columns:
            table[c] = pd.Series(dtype="object")
    return table[cols]


def _most_used(values: pd.Series) -> str:
    """The most used spelling; on a tie, the first in alphabetical order."""
    counts = values.value_counts()
    return sorted(counts[counts == counts.max()].index)[0]


def most_used_by(keys: pd.Series, text: pd.Series) -> pd.Series:
    """key -> its most used text, ties in alphabetical order, for every group
    at once."""
    frame = pd.DataFrame({"k": keys.to_numpy(), "t": text.to_numpy()})
    counts = frame.groupby(["k", "t"], sort=False).size().reset_index(name="n")
    counts = counts.sort_values(["k", "n", "t"], ascending=[True, False, True],
                                kind="stable")
    return counts.drop_duplicates("k").set_index("k")["t"]


def _loose_key(text: str) -> str:
    """Comparison key: lower case, no accents, letters, digits, "+" and "#" only."""
    import unicodedata
    s = unicodedata.normalize("NFKD", text)
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return "".join(ch for ch in s if ch.isalnum() or ch in "+#")


def countries_told_apart(f: pd.DataFrame) -> pd.DataFrame:
    """One institution's name written in two countries names two institutions ("Northeastern
    University" in Shenyang and in Boston, "National University of Science and Technology" in
    Islamabad and in Dhi Qar): each takes its country, "Northeastern University (China)", so
    no ranking adds them up. A campus abroad counts apart the same way, and so does a city
    ("Cambridge (United Kingdom)", "Cambridge (United States)"). Without a country, the name
    stays as written."""
    from .schema import INDEPENDENT_LABEL
    if "country" not in f.columns:
        return f
    country = f["country"].astype("string").str.strip()
    for col in ("parent1", "parent2", "city"):
        if (col not in f.columns or pd.api.types.is_bool_dtype(f[col])
                or pd.api.types.is_numeric_dtype(f[col])):
            continue
        names = f[col].astype("string").str.strip()
        ok = (names.notna() & (names != "") & country.notna() & (country != "")
              & (names != INDEPENDENT_LABEL)).fillna(False).astype(bool)
        if not ok.any():
            continue
        per = (pd.DataFrame({"n": names[ok], "c": country[ok]}).drop_duplicates()
               .groupby("n")["c"].nunique())
        shared = set(per[per >= 2].index)
        if not shared:
            continue
        hit = ok & names.isin(shared).fillna(False).astype(bool)
        f.loc[hit, col] = (names[hit] + " (" + country[hit] + ")").astype(object)
    return f


def unify_spellings(tables: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """A single spelling per author and per keyword, for all the analyses.

    Scopus writes one author several ways under the same identifier
    ("Martínez-Olmo J.L.", "Martinez-Olmo J.L."), and authors write "Machine
    learning" or "Machine Learning". Each Scopus identifier takes its most used
    name and each keyword (same type, same text up to case) its most used
    spelling; a keyword loses the acronym it defines in brackets ("machine
    unlearning (MU)" is "machine unlearning"). An author without an
    identifier keeps their name as written.
    """
    out = dict(tables)

    a = out.get("authors")
    if a is not None and not a.empty and {"scopus_id", "name"} <= set(a.columns):
        known = a["scopus_id"].notna() & a["name"].notna()
        if known.any():
            a = a.copy()
            names = a.loc[known, "name"].map(str).str.strip()
            ids = a.loc[known, "scopus_id"]
            a.loc[known, "name"] = ids.map(most_used_by(ids, names))
            out["authors"] = a

    # Organisations: names equal up to case, accents and punctuation become one
    # spelling; different names are not matched (the cleaning does that).
    f = out.get("affiliations")
    if f is not None and not f.empty:
        f = f.copy()
        for col in ("subparent", "parent1", "parent2"):
            # Text columns only: a boolean or numeric column has no spelling.
            if (col not in f.columns or pd.api.types.is_bool_dtype(f[col])
                    or pd.api.types.is_numeric_dtype(f[col])):
                continue
            known = f[col].notna() & (f[col].map(str).str.strip() != "")
            if not known.any():
                continue
            text = f.loc[known, col].map(str).str.strip()
            loose = text.map(_loose_key)
            f.loc[known, col] = loose.map(most_used_by(loose, text))
        out["affiliations"] = countries_told_apart(f)

    k = out.get("keywords")
    if k is not None and not k.empty and "keyword" in k.columns:
        known = k["keyword"].notna()
        if known.any():
            k = k.copy()
            from .thesaurus import without_own_acronym
            text = k.loc[known, "keyword"].map(str).str.strip().map(without_own_acronym)
            kind = (k.loc[known, "kind"].map(str) if "kind" in k.columns
                    else pd.Series("", index=text.index))
            norm = kind + "|" + text.str.lower()
            k.loc[known, "keyword"] = norm.map(most_used_by(norm, text))
            out["keywords"] = k
    return out


# Duplicates

DUPLICATES_REMOVED = "duplicates_removed"


def _year_text(value: Any) -> str:
    y = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return "" if pd.isna(y) else str(int(y))


def drop_duplicate_documents(tables: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """One version of each document listed twice, so that no indicator counts it
    twice: the same DOI, or, without DOI, the same title (25 characters or more),
    year and authors. The most complete version stays (most references, then
    most citations, then the first in the file) and names the others, with their
    year, in `duplicates_removed`."""
    docs = tables["documents"]
    if len(docs) < 2:
        return tables
    from ..metrics.quality import _norm_title, is_filled
    filled = (is_filled(docs["doi"]) if "doi" in docs.columns
              else pd.Series(False, index=docs.index))
    key = pd.Series("", index=docs.index, dtype=object)
    key[filled] = "doi:" + docs.loc[filled, "doi"].map(str).str.strip().str.lower()
    title = docs["title"].map(_norm_title)
    a = tables["authors"].sort_values(["eid", "position"], kind="stable")
    names = a.groupby("eid")["name"].agg(lambda s: "; ".join(s.dropna().map(str)))
    years = docs["year"].map(_year_text)
    no_doi = ~filled & (title.str.len() >= 25)
    key[no_doi] = ("title:" + title[no_doi] + "|" + years[no_doi] + "|"
                   + docs.loc[no_doi, "eid"].map(names).fillna(""))
    key = key[key != ""]
    dup = key[key.duplicated(keep=False)]
    if dup.empty:
        return tables
    n_refs = tables["references"].groupby("eid").size()
    cites = pd.to_numeric(docs["cited_by"], errors="coerce").fillna(0)
    removed: set = set()
    notes: Dict[Any, str] = {}
    for k in sorted(set(dup)):
        rows = list(dup.index[dup == k])
        best = sorted(rows, key=lambda i: (-int(n_refs.get(docs.at[i, "eid"], 0)),
                                           -float(cites[i])))[0]
        others = [i for i in rows if i != best]
        removed.update(docs.loc[others, "eid"])
        notes[best] = "; ".join("%s (%s)" % (docs.at[i, "eid"], years[i]) if years[i]
                                else str(docs.at[i, "eid"]) for i in others)
    out = dict(tables)
    for name in TABLE_NAMES:
        t = tables[name]
        out[name] = t[~t["eid"].isin(removed)].reset_index(drop=True)
    kept = docs[~docs["eid"].isin(removed)]
    note = pd.Series([notes.get(i) for i in kept.index], dtype=object)
    out["documents"] = out["documents"].assign(**{DUPLICATES_REMOVED: note})
    return out
