"""The text a keyword analysis reads, in one language: English.

- Titles: Scopus writes the English title, then the original one in
  brackets ("...; [近 30 年来...]"). The English part is read; the original is
  kept in `title_original`.
- Author keywords: a keyword plainly in another language is set aside and
  counted, so that "apprentissage automatique" does not stand beside "machine learning".
  It is in another language when it uses another script, or when none of
  its words appears in the corpus's own English text (titles, abstracts,
  keywords). Only the keywords of articles not written in English alone
  are judged.
- Index keywords (Scopus "Index Keywords", WoS "Keywords Plus") are assigned
  by the database and left out of every analysis.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd

#: The original-language title Scopus appends to the English one.
_ORIGINAL_TITLE = re.compile(r"\s*;\s*\[([^\[\]]+)\]\s*$")

#: A language cell that says nothing.
_UNKNOWN = {"", "undefined", "unknown", "nan", "none"}

#: The column of `documents` that records what was set aside; when present, the
#: tables were already read this way (a corpus read back, or filtered).
SET_ASIDE = "keywords_set_aside"

#: A word, in any script.
_WORD = re.compile(r"[^\W\d_]+")


def split_title(title) -> Tuple[str, str]:
    """(English title, original title): "A; [B]" -> ("A", "B")."""
    text = "" if title is None or (isinstance(title, float) and pd.isna(title)) else str(title)
    m = _ORIGINAL_TITLE.search(text)
    if not m or not text[:m.start()].strip():
        return text, ""
    return text[:m.start()].strip(), m.group(1).strip()


def languages_of(cell) -> List[str]:
    """The languages of one document ("English; Spanish" -> two)."""
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return []
    out = []
    for part in str(cell).split(";"):
        name = part.strip()
        if name.lower() not in _UNKNOWN and name not in out:
            out.append(name)
    return out


def _fold(word: str) -> str:
    s = unicodedata.normalize("NFKD", word.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def _latin(word: str) -> bool:
    """Latin letters, and Greek ones: in science they are symbols (δ13C,
    α-amylase), not another language."""
    return all(("LATIN" in n or "GREEK" in n) for n in (unicodedata.name(c, "") for c in word))


def _words(text) -> List[str]:
    return _WORD.findall(str(text or ""))


def english_vocabulary(texts: Iterable[str]) -> Set[str]:
    """The words of English text, folded; each distinct word is folded once."""
    words: Set[str] = set()
    for text in texts:
        words.update(_words(text))
    return {_fold(w) for w in words if _latin(w)}


def is_english(keyword: str, vocabulary: Set[str]) -> bool:
    """False only when the keyword is plainly in another language: a word in
    another script, or two words at least and none of them in the corpus's
    English text ("énergie solaire"). A rare word ("Paracetamol"), an acronym
    ("YOLACT") or a place ("Kuzbass") stays."""
    words = _words(keyword)
    if any(not _latin(w) for w in words):
        return False
    judged = [_fold(w) for w in words if len(w) >= 3 and not w.isupper()]
    if len(judged) < 2:
        return True
    return any(w in vocabulary for w in judged)


def _unknown(keyword: str, vocabulary: Set[str]) -> bool:
    """None of the keyword's words is in the corpus's English text."""
    judged = [_fold(w) for w in _words(keyword) if len(w) >= 3 and not w.isupper()]
    return bool(judged) and not any(w in vocabulary for w in judged)


def english_documents(documents: pd.DataFrame) -> Set[str]:
    """The documents written in English alone (or of unknown language)."""
    langs = documents.get("language", pd.Series(index=documents.index, dtype=object))
    return {e for e, cell in zip(documents["eid"], langs)
            if languages_of(cell) in ([], ["English"])}


def text_vocabulary(documents: pd.DataFrame, english: Set[str]) -> Set[str]:
    """The words of the titles and abstracts of the English documents."""
    rows = documents[documents["eid"].isin(english)]
    texts = list(rows["title"].fillna(""))
    if "abstract" in rows.columns:
        texts += list(rows["abstract"].fillna(""))
    return english_vocabulary(texts)


def english_only(tables: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """The tables an analysis reads: English titles, author keywords only,
    those in another language set aside (see the module). Done once: a
    corpus read back or filtered keeps what was decided on the whole."""
    docs = tables.get("documents")
    if docs is None or SET_ASIDE in docs.columns:
        return tables
    out = dict(tables)
    docs = docs.copy()

    # Titles: the English one is read, the original kept apart.
    split = docs["title"].map(split_title) if "title" in docs.columns else None
    if split is not None:
        docs["title"] = [t or None for t, _ in split]
        docs["title_original"] = [o or None for _, o in split]

    kw = tables.get("keywords")
    aside: Dict[str, List[str]] = {}
    if kw is not None and not kw.empty:
        # Index keywords: the database's, not the authors'.
        kw = kw[kw["kind"].map(str) == "author"].copy()
        langs = dict(zip(docs["eid"], docs.get("language", pd.Series(index=docs.index))
                         .map(languages_of)))
        english_doc = {e for e, ls in langs.items() if ls == ["English"] or not ls}
        if set(kw["eid"]) - english_doc:
            texts = list(docs.loc[docs["eid"].isin(english_doc), "title"].fillna(""))
            texts += list(docs.loc[docs["eid"].isin(english_doc), "abstract"].fillna("")
                          if "abstract" in docs.columns else [])
            texts += list(kw.loc[kw["eid"].isin(english_doc), "keyword"].fillna(""))
            vocabulary = english_vocabulary(texts)
            judged = ~kw["eid"].isin(english_doc)
            foreign = judged & ~kw["keyword"].fillna("").map(lambda k: is_english(k, vocabulary))
            # A document writing keywords in its own language writes its single unknown
            # words in it too; elsewhere a single unknown word ("Paracetamol") stays.
            writes_foreign = set(kw.loc[foreign, "eid"])
            foreign |= (judged & kw["eid"].isin(writes_foreign)
                        & kw["keyword"].fillna("").map(lambda k: _unknown(k, vocabulary)))
            for eid, word in zip(kw.loc[foreign, "eid"], kw.loc[foreign, "keyword"]):
                aside.setdefault(eid, []).append(str(word))
            kw = kw[~foreign]
        out["keywords"] = kw.reset_index(drop=True)
    docs[SET_ASIDE] = docs["eid"].map(lambda e: "; ".join(aside.get(e, [])) or None)
    out["documents"] = docs
    return out


def keyword_table(keywords: pd.DataFrame, kind: str = "author") -> pd.DataFrame:
    """The keywords an analysis reads for `kind`. Only the authors' keywords
    are read, so "author" and "all" are the same set; "index" is refused."""
    if kind == "index":
        raise ValueError(
            "Index keywords are not read: the database assigns them, the authors "
            "did not write them. Use kind='author'.")
    if kind not in ("author", "all"):
        raise ValueError("Unknown keyword kind %r: use 'author' or 'all' (the same "
                         "set: only author keywords are read)." % (kind,))
    return keywords[keywords["kind"].map(str) == "author"] if not keywords.empty else keywords


def language_breakdown(documents: pd.DataFrame) -> Dict[str, int]:
    """Documents per language, most frequent first; a document written in
    two languages counts in each."""
    counts: Dict[str, int] = {}
    for cell in documents.get("language", pd.Series(dtype=object)):
        for name in languages_of(cell):
            counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def documents_without_english_keywords(documents: pd.DataFrame,
                                       keywords: pd.DataFrame) -> pd.DataFrame:
    """The documents whose author keywords were all set aside for their
    language: the keyword analyses see none of them, though their English title
    and abstract still count."""
    cols = ["eid", "title", "language", "keywords_set_aside"]
    if SET_ASIDE not in documents.columns:
        return pd.DataFrame(columns=cols)
    kept = set(keywords["eid"]) if keywords is not None and not keywords.empty else set()
    lost = documents[documents[SET_ASIDE].notna() & ~documents["eid"].isin(kept)]
    return (lost.rename(columns={SET_ASIDE: "keywords_set_aside"})
                .reindex(columns=cols).reset_index(drop=True))


def set_aside_keywords(documents: pd.DataFrame) -> pd.DataFrame:
    """The keywords left out for their language: keyword, documents,
    languages of those documents."""
    cols = ["keyword", "documents", "languages"]
    if SET_ASIDE not in documents.columns:
        return pd.DataFrame(columns=cols)
    rows: Dict[str, Dict[str, object]] = {}
    for _, d in documents[documents[SET_ASIDE].notna()].iterrows():
        for word in str(d[SET_ASIDE]).split("; "):
            r = rows.setdefault(word, {"keyword": word, "documents": 0, "languages": set()})
            r["documents"] += 1
            r["languages"].update(languages_of(d.get("language")))
    out = [dict(r, languages=", ".join(sorted(r["languages"]))) for r in rows.values()]
    return (pd.DataFrame(out, columns=cols)
              .sort_values(["documents", "keyword"], ascending=[False, True], kind="stable")
              .reset_index(drop=True))
