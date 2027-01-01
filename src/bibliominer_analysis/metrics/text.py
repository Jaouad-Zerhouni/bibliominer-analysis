"""Text mining: the terms of titles and abstracts.

Keywords say what the authors declare they study; titles and abstracts say
what they write. Terms are n-grams of 1, 2 or 3 words:

- stop words are removed, the vocabulary of scientific writing included
  ("paper", "results", "proposed");
- an n-gram neither starts nor ends with a stop word ("of the model" is not
  a term).

`method` chooses how a document gives its terms:

- ``"ngram"``: every n-gram of ``ngram`` words;
- ``"rake"``: RAKE (Rose et al. 2010), the phrases between stop words and punctuation, each
  scored by the degree / frequency of its words in the document (a longer phrase gives its
  window of ``ngram`` words that recur most);
- ``"yake"``: YAKE (Campos et al. 2020), phrases scored by the case, position, frequency,
  context and spread of their words in the document (lower is better).

With RAKE and YAKE ``ngram`` is the longest phrase kept, and a document gives its
`PHRASES_PER_DOCUMENT` best phrases. Both are statistics on the document alone: no model,
no training.
"""

from __future__ import annotations

from .._stable import top_by_count

import math
import re
import statistics
import unicodedata
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pandas as pd

#: Words removed before counting terms: English function words and abstract-writing
#: words ("paper", "results"). Words a field can study ("performance", "model") are
#: kept. ``stopwords=STOPWORDS - {"study"}`` replaces the list, ``extra_stopwords``
#: adds to it.
STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because
been before being below between both but by can cannot could did do does doing
down during each few for from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me more most my
myself no nor not now of off on once only or other others ought our ours
ourselves out over own same she should so some such than that the their theirs
them themselves then there these they this those through to too under until up
very was we were what when where which while who whom why will with would you
your yours yourself yourselves may might must shall upon whereas whether
although though yet since via per within without among across along toward
towards around beyond hence thus therefore however moreover furthermore
additionally finally overall respectively etc

paper papers article articles study studies propose proposed proposes present
presented presents result results show shows showed shown using use used uses
based find finds found aim aims objective objectives introduction conclusion
conclusions provide provides provided consider considered considering
significant significantly different various several many much given due well
one two three
""".split())

_WORD = re.compile(r"[a-z][a-z0-9\-]+")

#: Usable text fields.
FIELDS = ("abstract", "title", "both")

#: How a document gives its terms.
METHODS = ("ngram", "rake", "yake")

#: Phrases a document gives with RAKE or YAKE.
PHRASES_PER_DOCUMENT = 10


def _normalise(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    s = unicodedata.normalize("NFKD", value)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.lower()


def _tokens(text: str) -> List[str]:
    return _WORD.findall(_normalise(text))


def _ngrams(tokens: Sequence[str], size: int, stop=STOPWORDS) -> List[str]:
    """n-grams whose first and last words are not stop words."""
    if size == 1:
        return [t for t in tokens if t not in stop and len(t) > 2]
    out = []
    for i in range(len(tokens) - size + 1):
        window = tokens[i:i + size]
        if window[0] in stop or window[-1] in stop:
            continue
        # At least two content words.
        if sum(1 for w in window if w not in stop) < 2:
            continue
        if any(len(w) < 3 for w in window):
            continue
        out.append(" ".join(window))
    return out


#: Copyright notice at the end of a Scopus abstract: the text is cut there, from a
#: "Copyright" before the symbol if any.
_COPYRIGHT = re.compile(r"(?:\bcopyright\s*)?[©ⓒ]", re.I)


def strip_copyright(text: Any) -> str:
    """Removes the publisher notice that ends most Scopus abstracts, so that
    "elsevier" or "rights reserved" are not terms. The text is cut at the
    symbol; no word is banned.
    """
    if not isinstance(text, str):
        return ""
    m = _COPYRIGHT.search(text)
    return text[:m.start()] if m else text


#: A web address in a title or abstract ("https://github.com/x/y", "www.x.org",
#: "github.com/x"): its pieces ("github", "com") are no terms.
_URL = re.compile(r"(?:https?://|www\.)\S+|\b[\w\-]+(?:\.[\w\-]+)*\.(?:com|org|net|io|edu|ai)\b(?:/\S*)?",
                  re.I)


def strip_urls(text: str) -> str:
    """The text without its web addresses."""
    return _URL.sub(" ", text)


_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_CHUNK = re.compile(r"[,;:()\[\]{}\"]")
_RAW_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*")


def _s12(x: float) -> float:
    """12 significant digits: two scores summed in another order compare equal."""
    return float(f"{x:.12g}")


def _sentences(text: str, stop, keep) -> List[List[Optional[tuple]]]:
    """The sentences of a text as tokens ``(word, raw)``; ``None`` marks a break (punctuation,
    a number, a short word or one `keep` refuses)."""
    s = unicodedata.normalize("NFKD", text if isinstance(text, str) else "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    out = []
    for sentence in _SENTENCE.split(s):
        tokens: List[Optional[tuple]] = []
        for chunk in _CHUNK.split(sentence):
            for raw in _RAW_TOKEN.findall(chunk):
                word = raw.lower()
                if word in stop:
                    tokens.append((word, raw))
                elif _WORD.fullmatch(word) and len(word) > 2 and keep(word):
                    tokens.append((word, raw))
                else:
                    tokens.append(None)
            tokens.append(None)
        if any(t is not None for t in tokens):
            out.append(tokens)
    return out


def _best(scores: Dict[str, float], reverse: bool) -> List[str]:
    ranked = sorted(scores.items(), key=lambda kv: ((-kv[1] if reverse else kv[1]), kv[0]))
    return [p for p, _ in ranked[:PHRASES_PER_DOCUMENT]]


def _rake(sentences, stop, max_len: int) -> List[str]:
    """RAKE: runs of content words between stop words and punctuation; a word scores its
    degree over its frequency in all the runs, a phrase the sum of its words. A run longer
    than `max_len` gives its window of `max_len` words whose words recur most in the document
    (the first one on a tie): the RAKE score alone would favour the one-off words of long
    runs."""
    runs = []
    for sentence in sentences:
        run: List[str] = []
        for tok in sentence + [None]:
            if tok is None or tok[0] in stop:
                if run:
                    runs.append(tuple(run))
                run = []
            else:
                run.append(tok[0])
    freq: Counter = Counter()
    degree: Counter = Counter()
    for p in runs:
        for w in p:
            freq[w] += 1
            degree[w] += len(p)
    ratio = {w: degree[w] / freq[w] for w in freq}

    def score(words) -> float:
        return _s12(sum(ratio[w] for w in words))

    scores = {}
    for p in runs:
        best = p
        if len(p) > max_len:
            best, best_freq = p[:max_len], sum(freq[w] for w in p[:max_len])
            for i in range(1, len(p) - max_len + 1):
                window = p[i:i + max_len]
                if sum(freq[w] for w in window) > best_freq:
                    best, best_freq = window, sum(freq[w] for w in window)
        scores[" ".join(best)] = score(best)
    return _best(scores, reverse=True)


def _yake(sentences, stop, max_len: int) -> List[str]:
    """YAKE: each content word scored by its case, position, frequency, context and spread;
    a phrase by the product of its words over its frequency. Stop words may sit inside a
    phrase, not at its ends."""
    n_sent = len(sentences)
    tf: Counter = Counter()
    upper: Counter = Counter()
    acronym: Counter = Counter()
    where: Dict[str, List[int]] = {}
    left: Dict[str, List[str]] = {}
    right: Dict[str, List[str]] = {}
    for si, sentence in enumerate(sentences):
        first = True
        for i, tok in enumerate(sentence):
            if tok is None:
                continue
            word, raw = tok
            if word not in stop:
                tf[word] += 1
                where.setdefault(word, []).append(si)
                if re.fullmatch(r"[A-Z][A-Z0-9\-]*", raw) and len(raw) > 1:
                    acronym[word] += 1
                elif raw[0].isupper() and not first:
                    upper[word] += 1
                lw = left.setdefault(word, [])
                rw = right.setdefault(word, [])
                if i > 0 and sentence[i - 1] is not None:
                    lw.append(sentence[i - 1][0])
                if i + 1 < len(sentence) and sentence[i + 1] is not None:
                    rw.append(sentence[i + 1][0])
            first = False
    if not tf:
        return []
    values = [tf[w] for w in tf]
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
    max_tf = max(values)
    weight: Dict[str, float] = {}
    for w in tf:
        t_case = max(upper[w], acronym[w]) / (1.0 + math.log(tf[w]))
        t_pos = math.log(math.log(3.0 + statistics.median(where[w])))
        t_freq = tf[w] / (mean + std)
        dl = len(set(left[w])) / len(left[w]) if left[w] else 0.0
        dr = len(set(right[w])) / len(right[w]) if right[w] else 0.0
        t_rel = 1.0 + (dl + dr) * tf[w] / max_tf
        t_diff = len(set(where[w])) / n_sent
        weight[w] = t_rel * t_pos / (t_case + t_freq / t_rel + t_diff / t_rel)
    found: Counter = Counter()
    for sentence in sentences:
        for i in range(len(sentence)):
            for size in range(1, max_len + 1):
                window = sentence[i:i + size]
                if len(window) < size or any(t is None for t in window):
                    break
                if window[0][0] in stop or window[-1][0] in stop:
                    continue
                found[" ".join(t[0] for t in window)] += 1
    scores = {}
    for phrase, count in found.items():
        content = [w for w in phrase.split(" ") if w not in stop]
        prod = 1.0
        for w in content:
            prod *= weight[w]
        scores[phrase] = _s12(prod / (count * (1.0 + sum(weight[w] for w in content))))
    return _best(scores, reverse=False)


def _text_series(corpus, field: str) -> pd.Series:
    docs = corpus.documents
    title = docs["title"].fillna("").map(str).map(strip_urls)
    abstract = docs["abstract"].fillna("").map(strip_copyright).map(strip_urls)
    if field == "title":
        raw = title
    elif field == "abstract":
        raw = abstract
    else:
        raw = title + ". " + abstract
    return pd.Series(raw.to_numpy(), index=docs["eid"].to_numpy())


def stop_list(stopwords: Optional[Iterable[str]] = None,
              extra_stopwords: Optional[Iterable[str]] = None) -> frozenset:
    """The stop words of an analysis: ``stopwords`` (the default `STOPWORDS`
    if None) plus ``extra_stopwords``."""
    def words(values):
        if isinstance(values, str):
            values = [values]
        return {str(w).strip().lower() for w in values if str(w).strip()}
    stop = words(stopwords) if stopwords is not None else set(STOPWORDS)
    if extra_stopwords:
        stop |= words(extra_stopwords)
    return frozenset(stop)


def _per_document(corpus, field: str, ngram: int,
                  extra_stopwords: Optional[Iterable[str]] = None,
                  stopwords: Optional[Iterable[str]] = None,
                  method: str = "ngram") -> Dict[str, set]:
    """The terms of each document; a term counts once per document."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}: use " + ", ".join(METHODS))
    stop = stop_list(stopwords, extra_stopwords)

    # A document not only in English: only the words the corpus's English text also
    # uses are read.
    from ..io.language import english_documents, text_vocabulary
    english = english_documents(corpus.documents)
    vocabulary = (text_vocabulary(corpus.documents, english)
                  if len(english) < len(corpus.documents) else set())

    out: Dict[str, set] = {}
    for eid, text in _text_series(corpus, field).items():
        if method != "ngram":
            filtered = str(eid) not in english and vocabulary

            def keep(t, filtered=filtered):
                return not filtered or all(
                    w in vocabulary for w in re.split(r"[-0-9]+", t) if w)
            sentences = _sentences(text, stop, keep)
            terms = (_rake if method == "rake" else _yake)(sentences, stop, max(1, ngram))
            if terms:
                out[str(eid)] = set(terms)
            continue
        toks = _tokens(text)
        if str(eid) not in english and vocabulary:
            toks = [t for t in toks if t in stop
                    or all(w in vocabulary for w in re.split(r"[-0-9]+", t) if w)]
        terms = _ngrams(toks, ngram, stop)
        if terms:
            out[str(eid)] = set(terms)
    return out


def top_terms(corpus, field: str = "abstract", ngram: int = 1,
              n: Optional[int] = 50, min_documents: int = 2,
              extra_stopwords: Optional[Iterable[str]] = None,
              stopwords: Optional[Iterable[str]] = None,
              method: str = "ngram") -> pd.DataFrame:
    """Most frequent terms of titles or abstracts.

    Columns: ``term``, ``documents`` (documents, not occurrences), ``share``.
    """
    per_doc = _per_document(corpus, field, ngram, extra_stopwords, stopwords, method)
    empty = pd.DataFrame(columns=["term", "documents", "share"])
    if not per_doc:
        return empty

    counts = Counter()
    for terms in per_doc.values():
        counts.update(terms)

    total = len(corpus.documents) or 1
    rows = [{"term": t, "documents": c, "share": round(100.0 * c / total, 1)}
            for t, c in counts.items() if c >= min_documents]
    if not rows:
        return empty

    out = pd.DataFrame(rows).sort_values(
        ["documents", "term"], ascending=[False, True], kind="stable").reset_index(drop=True)
    return out.head(n) if n else out


def text_co_occurrence(corpus, field: str = "abstract", ngram: int = 2,
                       top_n: int = 50, min_weight: int = 2,
                       min_documents: int = 2,
                       extra_stopwords: Optional[Iterable[str]] = None,
                       stopwords: Optional[Iterable[str]] = None,
                       method: str = "ngram") -> Dict[str, Any]:
    """Co-occurrence network of the text terms, in the structure of the other
    networks (see `networks.analysis`).
    """
    per_doc = _per_document(corpus, field, ngram, extra_stopwords, stopwords, method)
    if not per_doc:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    counts = Counter()
    for terms in per_doc.values():
        counts.update(terms)
    counts = Counter({t: c for t, c in counts.items() if c >= min_documents})
    if not counts:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    keep = {t for t, _ in top_by_count(counts, top_n)}
    pairs: Counter = Counter()
    for terms in per_doc.values():
        present = sorted(terms & keep)
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                pairs[(a, b)] += 1

    from ..networks.build import _to_graph

    return _to_graph(Counter({t: counts[t] for t in keep}), pairs,
                     {t: t for t in keep}, min_weight)


def text_trend(corpus, field: str = "abstract", ngram: int = 2,
               n: int = 20, min_documents: int = 2,
               extra_stopwords: Optional[Iterable[str]] = None,
               stopwords: Optional[Iterable[str]] = None,
               method: str = "ngram") -> pd.DataFrame:
    """Position in time of the text terms, as `trend_topics` does for the
    keywords.

    Columns: ``term``, ``documents``, ``year_q1``, ``year_median``,
    ``year_q3``. The terms are the most frequent of every median year
    (`themes.spread_over_years`).
    """
    import numpy as np

    per_doc = _per_document(corpus, field, ngram, extra_stopwords, stopwords, method)
    empty = pd.DataFrame(columns=["term", "documents", "year_q1",
                                  "year_median", "year_q3"])
    if not per_doc:
        return empty

    years = corpus.documents[["eid", "year"]].copy()
    years["year"] = pd.to_numeric(years["year"], errors="coerce")
    year_of = dict(zip(years["eid"].map(str), years["year"]))

    rows = []
    for eid, terms in per_doc.items():
        y = year_of.get(eid)
        if pd.isna(y):
            continue
        for t in terms:
            rows.append((t, float(y)))
    if not rows:
        return empty

    df = pd.DataFrame(rows, columns=["term", "year"])
    g = (df.groupby("term")
           .agg(documents=("year", "size"),
                year_q1=("year", lambda s: float(np.percentile(s, 25))),
                year_median=("year", "median"),
                year_q3=("year", lambda s: float(np.percentile(s, 75))))
           .reset_index())
    g = g[g["documents"] >= min_documents]
    if g.empty:
        return empty

    for c in ("year_q1", "year_median", "year_q3"):
        g[c] = g[c].round().astype("Int64")
    # The most frequent terms of every median year (`themes.spread_over_years`).
    from .themes import spread_over_years
    return spread_over_years(g, n, label="term")
