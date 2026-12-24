"""Funding: the funders named in the Funding Details column and the share of
funded documents.

A document counts as funded when Funding Details or Funding Texts is filled:
Scopus does not always extract a funder from the acknowledgement. The funders
come from Funding Details alone. A file without either column, or a corpus
imported before these columns were read, gives no answer rather than zero.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import pandas as pd

from ..io import parsers as P
from ..io.reader import most_used_by

if TYPE_CHECKING:
    from ..model.corpus import Corpus

FUNDER_COLUMNS = ["funder", "acronym", "documents", "share", "citations",
                  "citations_per_document", "first_year", "last_year"]
FUNDING_YEAR_COLUMNS = ["year", "documents", "funded", "funded_share"]

_GRANT_PAREN = re.compile(r"\s*\([^()]*\)\s*$")
_GRANT_COLON = re.compile(r"\s*:[^:]*\d[^:]*$")
_ACRONYM = re.compile(r"^[A-Z][A-Za-z0-9&.\-]{1,14}$")
_SPACES = re.compile(r"\s+")

NO_FUNDING = ("The file has no Funding Details or Funding Texts column, or the "
              "corpus was imported before they were read.")


def parse_funders(cell: Any) -> List[Tuple[str, Optional[str]]]:
    """'Name, ACRONYM (grant); Other: 123' -> [(name, acronym), (name, None)].
    Grant numbers go; a funder named twice in one document counts once."""
    out: List[Tuple[str, Optional[str]]] = []
    seen = set()
    for part in P.split_list(cell):
        prev = None
        while prev != part:
            prev = part
            part = _GRANT_PAREN.sub("", part)
            part = _GRANT_COLON.sub("", part).strip()
        acronym = None
        head, sep, tail = part.rpartition(",")
        tail = tail.strip()
        if sep and head.strip() and _ACRONYM.match(tail) and \
                sum(ch.isupper() or ch.isdigit() for ch in tail) >= 2:   # "H2020"
            part, acronym = head.strip(), tail
        part = _SPACES.sub(" ", part).strip(" ,.")
        if not part or part.isdigit():
            continue
        key = part.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append((part, acronym))
    return out


def _known(docs: pd.DataFrame) -> pd.Series:
    if "funded" not in docs.columns:
        return pd.Series(False, index=docs.index)
    return docs["funded"].notna()


def funders(corpus: "Corpus", n: Optional[int] = 20) -> pd.DataFrame:
    """Funders by documents: share of the corpus, citations, citations per
    document, first and last year. Spellings that differ only in case are
    one funder, shown under its most used spelling."""
    docs = corpus.documents
    total = len(docs)
    rows = []
    if "funding" in docs.columns:
        for eid, cell, year, cited in zip(docs["eid"], docs["funding"], docs["year"],
                                          docs["cited_by"]):
            for name, acronym in parse_funders(cell):
                rows.append({"key": name.lower(), "name": name, "acronym": acronym,
                             "eid": eid, "year": year, "cited": int(cited or 0)})
    if not rows:
        return pd.DataFrame(columns=FUNDER_COLUMNS)
    t = pd.DataFrame(rows)
    # "AFRI" alone is the funder named elsewhere "Agriculture and Food Research
    # Initiative, AFRI", when that acronym points to a single funder.
    targets: Dict[str, set] = {}
    for key, acronym in zip(t["key"], t["acronym"]):
        if isinstance(acronym, str):
            targets.setdefault(acronym.lower(), set()).add(key)
    alias = {a: next(iter(k)) for a, k in targets.items() if len(k) == 1}
    moved = [not isinstance(a, str) and alias.get(k, k) != k for k, a in zip(t["key"], t["acronym"])]
    t["key"] = [alias[k] if m else k for k, m in zip(t["key"], moved)]
    named = t[[not m for m in moved]]
    names = most_used_by(named["key"], named["name"])
    acr = t.dropna(subset=["acronym"])
    acronyms = most_used_by(acr["key"], acr["acronym"]) if len(acr) else pd.Series(dtype=object)
    # A document naming the funder twice, in full and by its acronym, counts once.
    t = t.drop_duplicates(["key", "eid"]).reset_index(drop=True)
    out = []
    for key, g in t.groupby("key", sort=True):
        years = g["year"].dropna()
        docs_n = len(g)
        cites = int(g["cited"].sum())
        out.append({
            "funder": names[key],
            "acronym": acronyms.get(key),
            "documents": docs_n,
            "share": round(100 * docs_n / total, 1) if total else 0.0,
            "citations": cites,
            "citations_per_document": round(cites / docs_n, 2),
            "first_year": int(years.min()) if len(years) else None,
            "last_year": int(years.max()) if len(years) else None,
        })
    res = pd.DataFrame(out, columns=FUNDER_COLUMNS)
    res = res.sort_values(["documents", "citations"], ascending=False, kind="mergesort")
    res = res.reset_index(drop=True)
    return res if n is None else res.head(n)


def funding_summary(corpus: "Corpus") -> Dict[str, Any]:
    """Funded documents, their share, distinct funders, citations per funded
    and per unfunded document, and the funded share year by year."""
    docs = corpus.documents
    known = _known(docs)
    if not len(docs) or not known.any():
        return {"known": False, "documents": len(docs), "funded_documents": None,
                "funded_share": None, "funders": None, "citations_per_funded": None,
                "citations_per_unfunded": None,
                "table": pd.DataFrame(columns=FUNDING_YEAR_COLUMNS), "message": NO_FUNDING}
    d = docs[known]
    funded = d["funded"].astype(bool)
    cited = d["cited_by"].fillna(0).astype(int)
    n_funded = int(funded.sum())
    n_un = int((~funded).sum())
    by_year = []
    years = d["year"].dropna().astype(int)
    if len(years):
        for y in range(int(years.min()), int(years.max()) + 1):
            m = d["year"] == y
            k = int(m.sum())
            f = int((funded & m).sum())
            by_year.append({"year": y, "documents": k, "funded": f,
                            "funded_share": round(100 * f / k, 1) if k else None})
    return {
        "known": True,
        "documents": len(d),
        "funded_documents": n_funded,
        "funded_share": round(100 * n_funded / len(d), 1),
        "funders": len(funders(corpus, None)),
        "citations_per_funded": round(int(cited[funded].sum()) / n_funded, 2) if n_funded else None,
        "citations_per_unfunded": round(int(cited[~funded].sum()) / n_un, 2) if n_un else None,
        "table": pd.DataFrame(by_year, columns=FUNDING_YEAR_COLUMNS),
        "message": None,
    }
