"""Documents selected by what they are about: the words of the title, the
abstract, the author keywords.

- a term is a whole word or phrase; case and accents do not matter, nor the
  space or hyphen between words ("case based" finds "Case-based");
- a final ``*`` continues the word: ``classifier*`` finds "classifiers";
- several terms: a document written with any of them.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence, Set, Union

import pandas as pd

from ..io.thesaurus import keyword_matcher, text_matcher

#: Where a term is looked for, by default.
TEXT_FIELDS = ("title", "abstract", "keywords")

Terms = Union[str, Iterable[str]]
Topics = Union[Mapping[str, Terms], Iterable[str]]


#: The country or city a name is qualified with, at its end: " (United States)".
_QUALIFIER = r"\s*\([^()]*\)\s*$"


def _as_list(terms: Terms) -> List[str]:
    return [terms] if isinstance(terms, str) else [str(t) for t in terms]


def documents_with_keywords(corpus, terms: Terms) -> Set[str]:
    """The documents carrying one of the author keywords ``terms`` (case,
    accents, punctuation and plural do not matter; ``estimat*`` for a prefix)."""
    k = corpus.keywords
    if k.empty:
        return set()
    match = keyword_matcher(_as_list(terms))
    return set(k.loc[k["keyword"].map(match), "eid"])


def documents_with_authors(corpus, authors: Terms) -> Set[str]:
    """The documents signed by one of ``authors``: a Scopus identifier, or a
    name (case and accents do not matter; every namesake)."""
    from ..io.thesaurus import fold
    wanted = {fold(a) for a in _as_list(authors)}
    a = corpus.authors
    if a.empty:
        return set()
    by_id = a["scopus_id"].fillna("").map(str).str.strip().isin(wanted)
    by_name = a["name"].fillna("").map(fold).isin(wanted)
    return set(a.loc[by_id | by_name, "eid"])


def institution_rows(affiliations: pd.DataFrame, institutions: Terms) -> pd.Series:
    """For each affiliation row, whether it names one of ``institutions``, as parent
    (1 or 2) or unit.

    A name the cleaning qualified with its country, "Deloitte (United States)",
    is also found by its plain name, "Deloitte"."""
    from ..io.thesaurus import loose_key
    wanted = {loose_key(i) for i in _as_list(institutions)}
    hit = pd.Series(False, index=affiliations.index)
    for col in ("parent1", "parent2", "subparent"):
        if col in affiliations.columns:
            names = affiliations[col].fillna("")
            hit |= names.map(loose_key).isin(wanted)
            hit |= names.str.replace(_QUALIFIER, "", regex=True).map(loose_key).isin(wanted)
    return hit


def documents_with_institutions(corpus, institutions: Terms) -> Set[str]:
    """The documents with one of ``institutions``, as parent (1 or 2) or unit
    (see `institution_rows`)."""
    f = corpus.affiliations
    if f.empty:
        return set()
    return set(f.loc[institution_rows(f, institutions), "eid"])


def _texts(corpus, fields: Sequence[str]) -> pd.Series:
    """eid -> the text searched: the requested fields, one after the other."""
    unknown = set(fields) - set(TEXT_FIELDS)
    if unknown:
        raise ValueError(f"unknown field(s) {sorted(unknown)}; the fields are "
                         + ", ".join(TEXT_FIELDS))
    d = corpus.documents
    parts = [d[f].fillna("").map(str) for f in fields if f != "keywords" and f in d.columns]
    if "keywords" in fields and not corpus.keywords.empty:
        kw = (corpus.keywords.dropna(subset=["keyword"])
              .groupby("eid")["keyword"].agg(lambda s: " ; ".join(map(str, s))))
        parts.append(d["eid"].map(kw).fillna(""))
    if not parts:
        return pd.Series("", index=d["eid"])
    text = parts[0]
    for p in parts[1:]:
        text = text + " \n " + p
    return pd.Series(text.values, index=d["eid"].values)


def documents_with_text(corpus, terms: Terms,
                        fields: Sequence[str] = TEXT_FIELDS) -> Set[str]:
    """The documents in which one of ``terms`` is written, in ``fields``
    (title, abstract, author keywords)."""
    match = text_matcher(_as_list(terms))
    texts = _texts(corpus, tuple(fields))
    return set(texts.index[texts.map(match).astype(bool)])


def _topic_terms(topics: Topics) -> Dict[str, List[str]]:
    if isinstance(topics, str):
        topics = [topics]
    if isinstance(topics, Mapping):
        out = {str(name): _as_list(terms) for name, terms in topics.items()}
    else:
        out = {str(t): [str(t)] for t in topics}
    if not out:
        raise ValueError("no topic given: pass a list of terms, or "
                         "{topic name: [terms]}")
    return out


def production_by_topic(corpus, topics: Topics, by_year: bool = True,
                        fields: Sequence[str] = TEXT_FIELDS) -> pd.DataFrame:
    """Documents per topic, a topic being a list of terms (see the module).

    ``topics``: ``{"Artificial intelligence": ["artificial intelligence",
    "machine learning"], "Effort estimation": ["effort estimat*", "cost
    estimat*"]}``, or a list of terms (each its own topic).

    ``by_year=True``: one row per (topic, year) with ``documents`` and
    ``share`` (% of that year's documents), every year present.
    ``by_year=False``: one row per topic, ``share`` of the corpus. A document
    about two topics counts in each.
    """
    wanted = _topic_terms(topics)
    texts = _texts(corpus, tuple(fields))
    years = pd.to_numeric(corpus.documents.set_index("eid")["year"], errors="coerce")
    rows = []
    for name, terms in wanted.items():
        match = text_matcher(terms)
        eids = set(texts.index[texts.map(match)])
        rows.append((name, eids))

    if not by_year:
        total = len(corpus.documents) or 1
        return pd.DataFrame([{"topic": name, "documents": len(eids),
                              "share": round(100 * len(eids) / total, 1)}
                             for name, eids in rows],
                            columns=["topic", "documents", "share"])

    known = years.dropna().astype(int)
    if known.empty:
        return pd.DataFrame(columns=["topic", "year", "documents", "share"])
    span = range(int(known.min()), int(known.max()) + 1)
    per_year = known.value_counts()
    out = []
    for name, eids in rows:
        counts = known[known.index.isin(eids)].value_counts()
        for y in span:
            n = int(counts.get(y, 0))
            all_ = int(per_year.get(y, 0))
            out.append({"topic": name, "year": y, "documents": n,
                        "share": round(100 * n / all_, 1) if all_ else 0.0})
    return pd.DataFrame(out, columns=["topic", "year", "documents", "share"])
