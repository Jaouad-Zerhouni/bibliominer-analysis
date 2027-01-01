"""One name per concept: the keyword thesaurus.

Authors write one concept several ways ("support vector machine",
"Support vector machines", "support-vector machine", "SVM"). Two sources of merges,
applied in this order:

1. The user's thesaurus: a dict, a two-column table, or a
   two-column file (``label`` / ``replace by``, tab, comma or semicolon
   separated). It is the only place for synonyms ("software
   cost estimation" and "effort estimation"). An empty replacement removes the keyword.
2. Rules read from the corpus itself, never from a word list:

   - ``spelling``: the same keyword up to case, accents, hyphens and
     punctuation;
   - ``plural``: the English plural of the last word, merged only when the
     singular is also a keyword of the corpus. An acronym in capitals
     only loses a lowercase "s" ("SVMs" -> "SVM", never "GIS" -> "GI");
   - ``acronym``: an acronym merged into its long form when the corpus
     defines it ("support vector machine (SVM)"), always the same way, at
     least twice, with three letters or more; a two-letter acronym ("AI")
     needs ten definitions, 95 % of them the same. An acronym defined two
     ways in one corpus stays.

`keyword_variants` lists every merge before it is applied; saved and
corrected by hand, it becomes the user's thesaurus. Only author keywords
are concerned; titles and abstracts are read as written.
"""

from __future__ import annotations

import csv
import io
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd

__all__ = ["RULES", "fold", "loose_key", "term_key", "read_thesaurus", "read_thesaurus_rows",
           "keyword_variants", "apply_thesaurus", "without_keywords",
           "keyword_matcher", "text_matcher"]

#: The automatic rules, in the order they are applied.
RULES = ("spelling", "plural", "acronym")

Source = Union[None, str, Path, Mapping[str, Any], pd.DataFrame]


# Keys

def fold(text: Any) -> str:
    """Lower case, no accents, single spaces."""
    s = unicodedata.normalize("NFKD", str(text))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"\s+", " ", s).strip()


def loose_key(text: Any) -> str:
    """The keyword up to case, accents, spaces, hyphens and punctuation:
    "Case-based reasoning" and "case based reasoning" share it. "+" and "#"
    stay: "C++" and "C#" are not "C"."""
    return "".join(c for c in fold(text) if c.isalnum() or c in "+#")


_LAST_WORD = re.compile(r"^(.*?)([^\W\d_]+)$")


def _singulars(word: str) -> List[str]:
    """The possible singulars of an English plural, the most specific first.
    A word in capitals is an acronym and only loses a lowercase "s" ("SVMs" ->
    "SVM"; "GIS" stays). Words ending in -ss, -us, -is are not plurals.
    """
    if len(word) > 2 and word.endswith("s") and word[:-1].isupper():
        return [word[:-1]]
    if word.isupper():
        return []
    w = word.lower()
    out = []
    if w.endswith("ies") and len(w) > 4:
        out.append(word[:-3] + "y")
    if len(w) > 4 and re.search(r"(s|x|z|ch|sh)es$", w):
        out.append(word[:-2])
    if w.endswith("s") and len(w) > 3 and not re.search(r"(ss|us|is)$", w):
        out.append(word[:-1])
    return out


def _singular_forms(term: str) -> List[str]:
    m = _LAST_WORD.match(str(term).strip())
    if not m:
        return []
    return [m.group(1) + s for s in _singulars(m.group(2))]


def term_key(term: Any) -> str:
    """The key a user's term is matched on: `loose_key` of its singular, so
    that "SVM" also finds "SVMs", and "support vector machine" finds
    "Support-vector machines"."""
    forms = _singular_forms(str(term))
    return loose_key(forms[0] if forms else term)


# The user's thesaurus

_HEADERS = {"label", "keyword", "term", "variant", "from", "word"}


def read_thesaurus_rows(source: Source) -> List[Tuple[str, str]]:
    """The (variant, replacement) pairs of a thesaurus, as written: a dict, a
    two-column table, or a file (see `read_thesaurus`)."""
    if source is None:
        return []
    if isinstance(source, pd.DataFrame):
        if source.shape[1] < 2:
            raise ValueError("A thesaurus table needs two columns: the variant and its "
                             "replacement.")
        pairs = list(zip(source.iloc[:, 0], source.iloc[:, 1]))
    elif isinstance(source, Mapping):
        pairs = list(source.items())
    else:
        path = Path(source)
        text = path.read_text(encoding="utf-8-sig")
        try:
            dialect = csv.Sniffer().sniff(text[:4096], delimiters="\t,;")
            delimiter = dialect.delimiter
        except csv.Error:
            delimiter = "\t"
        rows = [r for r in csv.reader(io.StringIO(text), delimiter=delimiter) if r]
        if rows and fold(rows[0][0]) in _HEADERS:
            rows = rows[1:]
        bad = [i for i, r in enumerate(rows, 1) if len(r) < 2]
        if bad:
            raise ValueError(f"{path.name}: line(s) {bad[:5]} have no replacement column "
                             "(expected: variant, replacement).")
        pairs = [(r[0], r[1]) for r in rows]
    out = []
    for variant, replacement in pairs:
        value = "" if replacement is None or (isinstance(replacement, float)
                                              and pd.isna(replacement)) else str(replacement)
        if str(variant).strip():
            out.append((str(variant).strip(), value.strip()))
    return out


def read_thesaurus(source: Source) -> Dict[str, str]:
    """{loose key of the variant -> replacement}, from a dict, a two-column
    table, or a file (``label`` and ``replace by``, separated by tab, comma or
    semicolon). An empty replacement removes the keyword; chains ("A" -> "B",
    "B" -> "C") are followed to their end.
    """
    out: Dict[str, str] = {}
    for variant, replacement in read_thesaurus_rows(source):
        key = loose_key(variant)
        if key:
            out[key] = replacement
    # Chains, at most as long as the thesaurus (a loop stops there).
    for key in list(out):
        seen, value = {key}, out[key]
        while value and loose_key(value) in out and loose_key(value) not in seen:
            seen.add(loose_key(value))
            value = out[loose_key(value)]
        out[key] = value
    return out


# Acronyms defined by the corpus

_PAREN = re.compile(r"\(\s*([A-Za-z][A-Za-z0-9&\-]{1,11})\s*\)")
_STOP_START = {"the", "a", "an", "of", "and", "or", "in", "on", "for", "to", "with", "by"}


def _acronym_core(text: str) -> Optional[str]:
    """The acronym without its plural "s", if ``text`` is one: two capitals at
    least, no space ("SVM", "SVMs", "LSTM", "BERT"... not "Gas", not "pH")."""
    t = text.strip()
    if not t or " " in t:
        return None
    core = t[:-1] if t.endswith("s") and t[:-1].isupper() else t
    if sum(c.isupper() for c in core) < 2 or not core[0].isalpha():
        return None
    if any(c.islower() for c in core):
        return None
    return core


def _long_form(before: str, core: str, single_word: bool = False) -> Optional[str]:
    """The long form of ``core`` at the end of ``before`` (Schwartz & Hearst,
    2003): the shortest run of words whose letters spell the acronym, in
    order, the first one at the start of a word."""
    letters = [c.lower() for c in core if c.isalnum()]
    if len(letters) < 2:
        return None
    words = before.split()
    limit = min(len(letters) + 5, 2 * len(letters))
    long = " ".join(words[-limit:])
    s, i = len(letters) - 1, len(long) - 1
    while s >= 0:
        c = letters[s]
        while i >= 0 and (long[i].lower() != c
                          or (s == 0 and i > 0 and long[i - 1].isalnum())):
            i -= 1
        if i < 0:
            return None
        i -= 1
        s -= 1
    start = long.rfind(" ", 0, i + 1) + 1
    found = long[start:].strip(" ,;:-")
    words = found.split()
    # Two words at least in running text; a keyword that defines its acronym
    # may give one ("Electrochromic (EC)", ``single_word``).
    if len(found) <= len(core) or len(re.split(r"[\s\-]+", found)) < (1 if single_word else 2):
        return None
    if words and words[0].lower() in _STOP_START:
        return None
    # About as many words as the acronym has letters.
    content = [w for w in re.split(r"[\s\-]+", found) if w.lower() not in _STOP_START]
    if len(words) > len(letters) + 2 or len(content) > len(letters) + 1:
        return None
    if loose_key(core) in {loose_key(w) for w in words}:
        return None
    return found


def _definitions(keywords: Sequence[str], texts: Iterable[str]) -> Dict[str, Counter]:
    """acronym -> Counter(long form), every place the corpus defines it."""
    defs: Dict[str, Counter] = defaultdict(Counter)

    def scan(text: str) -> None:
        for m in _PAREN.finditer(text):
            core = _acronym_core(m.group(1))
            if not core:
                continue
            long = _long_form(text[:m.start()], core)
            if long:
                defs[core][long] += 1

    for text in texts:
        if isinstance(text, str) and "(" in text:
            scan(text)
    for kw in keywords:
        m = re.match(r"^(.+?)\s*\(([^()]+)\)\s*$", str(kw))
        if not m:
            continue
        for side in (m.group(2), m.group(1)):
            core = _acronym_core(side.strip())
            own = _own_long_form(str(kw), core) if core else None
            if own:
                defs[core][own] += 1
                break
    return defs


#: An acronym is merged when this share of its definitions agrees.
ACRONYM_AGREEMENT = 0.8
#: ... when the corpus defines it at least this many times.
ACRONYM_MIN_DEFINITIONS = 2
#: ... and only with at least this many letters ("AI", "ML", "RF" are ambiguous).
#: A keyword defining its own acronym ("Random forest (RF)") still loses its brackets.
ACRONYM_MIN_LETTERS = 3
#: A two-letter acronym ("AI", "ML") is merged only on strong evidence: this many
#: definitions, agreeing at this share.
ACRONYM_SHORT_MIN_DEFINITIONS = 10
ACRONYM_SHORT_AGREEMENT = 0.95


def _dominant(longs: Counter) -> Optional[Tuple[str, int, int]]:
    """(long form, its definitions, all definitions) when the corpus agrees
    on one meaning (`ACRONYM_AGREEMENT`), None otherwise."""
    by_key: Counter = Counter()
    spelling: Dict[str, Counter] = defaultdict(Counter)
    for long, n in longs.items():
        lk = term_key(long)
        by_key[lk] += n
        spelling[lk][long] += n
    best, n_best = sorted(by_key.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    total = sum(by_key.values())
    if n_best / total < ACRONYM_AGREEMENT:
        return None
    long = sorted(spelling[best].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return long, n_best, total


# A keyword cut out of a list ("And Mean magnitude of relative error (MMRE)"): its leading
# connective is no part of the concept, and would name a merge after it.
LEADING_CONNECTIVE = re.compile(r"^(?:(?:and|or|of|the|with|for|in|on|by|to|&)\s+)+", re.I)


def _own_long_form(keyword: str, core: str, whole: bool = False) -> Optional[str]:
    """The long form a keyword gives its acronym: "Random forest (RF)" ->
    "Random forest", "SVM (support vector machine)" -> "support vector machine";
    None when the brackets do not define ``core`` ("Effort estimation (COCOMO)").
    ``whole``: the keyword without its acronym, words before the long form
    included ("Linear support vector machine (SVM)")."""
    m = re.match(r"^(.+?)\s*\(([^()]+)\)\s*$", str(keyword))
    if not m:
        return None
    outside, inside = m.group(1).strip(), m.group(2).strip()
    if _acronym_core(inside) == core:
        found = _long_form(outside, core, single_word=True)
        if found and whole:
            # A keyword class written before it ("A. Metal-matrix composites"), a connective
            # left by the list it was cut from ("And ...").
            return LEADING_CONNECTIVE.sub("", re.sub(r"^[A-Z]\.\s+", "", outside))
        return found
    if _acronym_core(outside) == core and _long_form(inside, core, single_word=True) == inside:
        return inside
    return None


_TRAILING_BRACKETS = re.compile(r"^(.+?)\s*\(([^()]+)\)\s*$")


def without_own_acronym(keyword: Any) -> Any:
    """A keyword without the acronym it defines in brackets: "machine
    unlearning (MU)" -> "machine unlearning", "SVM (support vector machine)"
    -> "support vector machine", "And Cross project defect prediction (CPDP)"
    -> "Cross project defect prediction"; the keyword unchanged when the
    brackets hold anything else ("Effort estimation (COCOMO)")."""
    if not isinstance(keyword, str):
        return keyword
    m = _TRAILING_BRACKETS.match(keyword.strip())
    if not m:
        return keyword
    for side in (m.group(2), m.group(1)):
        core = _acronym_core(side)
        if core:
            found = _own_long_form(keyword.strip(), core, whole=True)
            if found:
                return found
    return keyword


# The automatic merges

class _Groups:
    """Union-find over keyword keys, remembering which rule joined what."""

    def __init__(self):
        self.parent: Dict[str, str] = {}
        self.links: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)

    def find(self, k: str) -> str:
        self.parent.setdefault(k, k)
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def join(self, a: str, b: str, rule: str, evidence: str = "") -> None:
        self.links[a].append((b, rule, evidence))
        self.links[b].append((a, rule, evidence))
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def path(self, start: str, goal: str) -> List[Tuple[str, str]]:
        """(rule, evidence) of the links from ``start`` to ``goal``."""
        if start == goal:
            return []
        seen, queue = {start}, [(start, [])]
        while queue:
            node, trail = queue.pop(0)
            for nxt, rule, ev in sorted(self.links.get(node, [])):
                if nxt in seen:
                    continue
                if nxt == goal:
                    return trail + [(rule, ev)]
                seen.add(nxt)
                queue.append((nxt, trail + [(rule, ev)]))
        return []


def _keyword_frame(corpus) -> pd.DataFrame:
    k = corpus.keywords
    k = k[k["keyword"].notna() & (k["keyword"].map(str).str.strip() != "")].copy()
    k["keyword"] = k["keyword"].map(lambda s: re.sub(r"\s+", " ", str(s)).strip())
    k["key"] = k["keyword"].map(loose_key)
    return k[k["key"] != ""]


def _variant_table(corpus, rules: Sequence[str]) -> pd.DataFrame:
    """One row per written form that a rule merges into another one."""
    cols = ["keyword", "replace_by", "rule", "documents", "evidence"]
    unknown = set(rules) - set(RULES)
    if unknown:
        raise ValueError(f"unknown rule(s) {sorted(unknown)}; the rules are {', '.join(RULES)}")
    k = _keyword_frame(corpus)
    if k.empty or not rules:
        return pd.DataFrame(columns=cols)

    from .reader import most_used_by

    docs = k.drop_duplicates(["eid", "key"]).groupby("key")["eid"].nunique().to_dict()
    # Every written form with its documents, in one pass over the table.
    uniq = k.assign(form=k["keyword"].map(fold)).drop_duplicates(["eid", "form"])
    pair = uniq["key"] + "|" + uniq["form"]
    forms = uniq.groupby(["key", "form"])["eid"].nunique().reset_index(name="documents")
    forms["written"] = (forms["key"] + "|" + forms["form"]).map(most_used_by(pair, uniq["keyword"]))
    forms = forms.sort_values(["key", "documents", "written"], ascending=[True, False, True],
                              kind="stable")
    spelled: Dict[str, str] = forms.drop_duplicates("key").set_index("key")["written"].to_dict()
    written_of: Dict[str, List[str]] = {}
    forms_of: Dict[str, List[Tuple[str, int]]] = {}
    for key, written, n in zip(forms["key"], forms["written"], forms["documents"]):
        written_of.setdefault(key, []).append(written)
        forms_of.setdefault(key, []).append((written, int(n)))

    groups = _Groups()
    for key in docs:
        groups.find(key)
    virtual: Dict[str, str] = {}          # long forms that are not keywords

    if "plural" in rules:
        for key, written in sorted(spelled.items()):
            for single in _singular_forms(written):
                other = loose_key(single)
                if other in docs and other != key:
                    groups.join(key, other, "plural", f"{written} / {spelled[other]}")
                    break

    acronyms: Dict[str, str] = {}          # key of the acronym form -> long form
    if "acronym" in rules:
        texts = list(corpus.documents["title"].fillna(""))
        if "abstract" in corpus.documents.columns:
            texts += list(corpus.documents["abstract"].fillna(""))
        defs = _definitions(list(spelled.values()), texts)

        # Indexed once: the keys of every long form, the acronym forms and the
        # "long (ACR)" composites of every acronym.
        by_term: Dict[str, List[str]] = defaultdict(list)
        for key in docs:
            by_term[term_key(spelled[key])].append(key)
        bare_of: Dict[str, List[str]] = defaultdict(list)
        composite_of: Dict[str, List[str]] = defaultdict(list)
        for key in sorted(written_of):
            cores, inner = set(), set()
            for w in written_of[key]:
                core = _acronym_core(w)
                if core:
                    cores.add(core)
                m = re.match(r"^(.+?)\s*\(([^()]+)\)\s*$", w)
                if m:
                    inner |= {c for c in (_acronym_core(m.group(1).strip()),
                                          _acronym_core(m.group(2).strip())) if c}
            for core in cores:
                bare_of[core].append(key)
            for core in inner - cores:
                composite_of[core].append(key)

        def anchor_for(long_text: str, avoid: set) -> str:
            """The key of a long form: a keyword of the corpus if it is one (in
            any of its forms), otherwise the form the corpus defines."""
            want = term_key(long_text)
            found = next((key for key in by_term.get(want, []) if key not in avoid), None)
            if found is None:
                found = "long:" + want
                virtual.setdefault(found, long_text)
                groups.find(found)
            return found

        for core, longs in sorted(defs.items()):
            # A keyword defining the acronym itself ("Electrochromic (EC)") takes its own long
            # form; the bare acronym takes the corpus's definition, only when it is always the same.
            bare = bare_of.get(core, [])
            for key in composite_of.get(core, []):
                own = next((o for o in (_own_long_form(w, core, whole=True)
                                         for w in written_of[key]) if o), None)
                if own:
                    acronyms[key] = own
                    groups.join(key, anchor_for(own, {key}), "acronym",
                                f"{spelled[key]} defines {core} as \"{own}\"")
            dominant = _dominant(longs)
            if dominant is None or not bare:
                continue
            long, n_best, total = dominant
            letters = sum(c.isalnum() for c in core)
            short_ok = (letters == 2 and n_best >= ACRONYM_SHORT_MIN_DEFINITIONS
                        and n_best / total >= ACRONYM_SHORT_AGREEMENT)
            if n_best < ACRONYM_MIN_DEFINITIONS or (letters < ACRONYM_MIN_LETTERS
                                                    and not short_ok):
                continue
            evidence = f"{core} defined as \"{long}\" {n_best} time(s)"
            if n_best < total:
                evidence += f" out of {total}"
            anchor = anchor_for(long, set(bare))
            for key in bare:
                acronyms[key] = long
                groups.join(key, anchor, "acronym", evidence)

    members: Dict[str, List[str]] = defaultdict(list)
    for key in list(groups.parent):
        members[groups.find(key)].append(key)

    rows = []
    for root, keys in members.items():
        real = [key for key in keys if key in docs]
        if not real:
            continue
        # The name of the concept: the most used form that is not an acronym;
        # the long form the corpus defines when only acronyms are keywords.
        named = [key for key in real if key not in acronyms] or [key for key in keys
                                                               if key in virtual]
        if named and all(key in virtual for key in named):
            head_key, head = named[0], virtual[named[0]]
        else:
            head_key = sorted(named or real,
                              key=lambda key: (-docs.get(key, 0), len(spelled[key]),
                                               spelled[key]))[0]
            head = spelled[head_key]
        for key in sorted(real):
            for written, n in forms_of[key]:
                if written == head:
                    continue
                if key == head_key:
                    if "spelling" not in rules:
                        continue
                    rule, evidence = "spelling", ""
                else:
                    trail = groups.path(key, head_key)
                    rule = " + ".join(dict.fromkeys(r for r, _ in trail)) or "spelling"
                    evidence = "; ".join(dict.fromkeys(e for _, e in trail if e))
                rows.append({"keyword": written, "replace_by": head, "rule": rule,
                             "documents": n, "evidence": evidence})
    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(rows, columns=cols)
    return (out.sort_values(["replace_by", "documents", "keyword"],
                            ascending=[True, False, True], kind="stable")
               .drop_duplicates("keyword")
               .reset_index(drop=True))


def keyword_variants(corpus, rules: Sequence[str] = RULES) -> pd.DataFrame:
    """The merges the automatic rules propose: ``keyword`` (as written),
    ``replace_by``, ``rule``, ``documents`` (of the written form) and
    ``evidence`` (the two forms, or where the acronym is defined). Read it
    before `apply_thesaurus`; saved (``keyword_variants().to_csv(...)``) and
    corrected by hand, it becomes the user's thesaurus.
    """
    return _variant_table(corpus, tuple(rules))


# Applying

def _replace(tables: Dict[str, pd.DataFrame], mapping: Dict[str, str]) -> Dict[str, pd.DataFrame]:
    """The keywords table with every mapped keyword replaced (or removed),
    and a keyword written twice on one document kept once."""
    out = dict(tables)
    k = tables["keywords"]
    if k.empty or not mapping:
        return out
    k = k.copy()
    keys = k["keyword"].map(lambda s: loose_key(s) if isinstance(s, str) else "")
    hit = keys.isin(set(mapping))
    k.loc[hit, "keyword"] = keys[hit].map(mapping)
    k = k[~(hit & (k["keyword"].map(str).str.strip() == ""))]
    k = k.assign(_key=k["keyword"].map(lambda s: loose_key(s) if isinstance(s, str) else ""))
    k = k.drop_duplicates(["eid", "kind", "_key"]).drop(columns="_key")
    out["keywords"] = k.reset_index(drop=True)
    return out


def apply_thesaurus(corpus, thesaurus: Source = None,
                    rules: Sequence[str] = RULES) -> Dict[str, pd.DataFrame]:
    """The corpus's tables with one name per concept: the user's thesaurus
    first, then the automatic ``rules`` on the result."""
    tables = corpus.tables()
    tables = _replace(tables, read_thesaurus(thesaurus))
    if rules:
        from ..model.corpus import Corpus
        merged = _variant_table(Corpus(tables, _prepared=True), tuple(rules))
        tables = _replace(tables, {loose_key(a): b for a, b in
                                   zip(merged["keyword"], merged["replace_by"])})
    return tables


# Matching a user's terms

def _wildcard(term: str):
    """A term ending in "*" matches every keyword starting with it."""
    t = str(term).strip()
    return loose_key(t[:-1]) if t.endswith("*") and len(t) > 1 else None


def keyword_matcher(terms: Iterable[str]):
    """A test ``keyword -> bool``: the keyword is one of ``terms``, up to case,
    accents, punctuation and plural; "estimat*" matches every keyword starting
    with "estimat"."""
    if isinstance(terms, str):
        terms = [terms]
    terms = [t for t in (terms or []) if str(t).strip()]
    exact = {term_key(t) for t in terms if _wildcard(t) is None}
    prefixes = tuple(p for p in (_wildcard(t) for t in terms) if p)

    def match(keyword: Any) -> bool:
        if not isinstance(keyword, str):
            return False
        return term_key(keyword) in exact or (bool(prefixes)
                                              and loose_key(keyword).startswith(prefixes))
    return match


def without_keywords(corpus, terms: Iterable[str]) -> Dict[str, pd.DataFrame]:
    """The tables without the keywords ``terms`` (see `keyword_matcher`)."""
    if isinstance(terms, str):
        terms = [terms]
    tables = corpus.tables()
    k = tables["keywords"]
    if k.empty:
        return tables
    match = keyword_matcher(list(terms))
    tables["keywords"] = k[~k["keyword"].map(match)].reset_index(drop=True)
    return tables


def _pattern(term: str) -> str:
    """A term as a whole word or phrase: case, accents and the space/hyphen
    between words do not matter; a final "*" continues the last word."""
    t = fold(term)
    star = t.endswith("*")
    t = t.rstrip("*").strip()
    words = [re.escape(w) for w in re.split(r"[\s\-]+", t) if w]
    body = r"[\s\-]+".join(words)
    return r"(?<!\w)" + body + (r"\w*" if star else r"(?!\w)")


def text_matcher(terms: Iterable[str]):
    """A test ``text -> bool``: one of ``terms`` is written in the text, as a
    whole word or phrase (see `_pattern`)."""
    if isinstance(terms, str):
        terms = [terms]
    patterns = [_pattern(t) for t in terms if str(t).strip("* ")]
    if not patterns:
        return lambda text: False
    regex = re.compile("|".join(patterns))
    return lambda text: bool(regex.search(fold(text))) if isinstance(text, str) else False
