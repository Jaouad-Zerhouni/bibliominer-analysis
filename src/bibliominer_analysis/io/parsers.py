"""Parsers for the packed cells of the export.

Each function takes one cell and returns a list of dictionaries. They never
raise: an empty or malformed cell returns an empty list.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from . import schema as S

_INDEX_RE = re.compile(S.AUTHOR_INDEX_PATTERN)
_AWA_MULTI_RE = re.compile(S.AWA_MULTI_AFFILIATION_PATTERN)
#: "Varela, Ana (59990000001)" -> name + Scopus identifier
# "Varela, Ana (0000-0002-1825-0097)": the identifier in brackets after a full name, of any
# kind the cleaning writes there (Scopus, ORCID, ResearcherID, OpenAlex), never kept in
# the name.
_FULLNAME_RE = re.compile(r"^(.*?)\s*\((\d{5,}|\d{4}-\d{4}-\d{4}-\d{3}[\dX]"
                          r"|[A-Z]{1,4}-\d{4}-\d{4}|A\d{5,})\)\s*$")


def _cell(value: Any) -> str:
    """Normalises a cell: NaN, None and "nan" become an empty string."""
    if value is None:
        return ""
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return ""
    return s


def split_list(value: Any) -> List[str]:
    """Splits a Scopus list cell ("A; B; C") into non-empty items."""
    s = _cell(value)
    if not s:
        return []
    return [p.strip() for p in s.split(S.LIST_SEP) if p.strip()]


def strip_index(item: str) -> "tuple[Optional[int], str]":
    '''"3:Lindqvist A." -> (3, 'Lindqvist A.'). Without a prefix -> (None, item).'''
    m = _INDEX_RE.match(item or "")
    if not m:
        return None, (item or "").strip()
    return int(m.group(1)), item[m.end():].strip()


# Authors

def _by_index(items: List[str]) -> Optional[Dict[int, str]]:
    """{position -> value} when every entry carries its "n:" prefix."""
    out: Dict[int, str] = {}
    for raw in items:
        pos, value = strip_index(raw)
        if pos is None:
            return None
        out[pos] = value
    return out


def _surname_key(text: str) -> str:
    # The final dot of a lone initial ("A.") distinguishes nobody.
    return text.strip().rstrip(".").strip().lower()


def _surname_of_short(name: str) -> str:
    '''"El Tazari N." -> "el tazari": the short name without its initials.'''
    tokens = name.strip().split()
    while len(tokens) > 1 and "." in tokens[-1]:
        tokens.pop()
    return _surname_key(" ".join(tokens))


def _surname_of_full(full: str) -> str:
    """'El Tazari, Nora (59990000004)' -> 'el tazari'."""
    return _surname_key(full.split(",")[0])


def _align(names: List[tuple], items: List[str], by_surname) -> Dict[int, str]:
    """Author rank -> value of a parallel column, never guessed.

    1. Both columns indexed ("n:", cleaned file): matched by position.
    2. Same length: matched by rank.
    3. Different lengths: something is shifted, place unknown. Only what a
       surname attaches to a single author is matched (`by_surname`); nothing
       for a column without names.
    """
    if not items:
        return {}
    indexed_items = _by_index(items)
    if indexed_items is not None and all(pos is not None for pos, _ in names):
        return {rank: indexed_items[pos] for rank, (pos, _) in enumerate(names, 1)
                if pos in indexed_items}
    if len(items) == len(names):
        return {rank: strip_index(raw)[1] for rank, raw in enumerate(items, 1)}
    if by_surname is None:
        return {}
    wanted: Dict[str, List[int]] = {}
    for rank, (_, name) in enumerate(names, 1):
        wanted.setdefault(_surname_of_short(name), []).append(rank)
    out: Dict[int, str] = {}
    for raw in items:
        value = strip_index(raw)[1]
        ranks = wanted.get(by_surname(value), [])
        if len(ranks) == 1:
            out[ranks[0]] = value
    return out


def parse_authors(authors: Any, full_names: Any = None,
                  author_ids: Any = None) -> List[Dict[str, Any]]:
    """Merges the three author columns into an ordered list of ``position``,
    ``name``, ``full_name``, ``scopus_id``.

    The position is the "n:" prefix the cleaning writes, otherwise the rank in
    the list. The columns are matched by `_align`.
    """
    names = [strip_index(raw) for raw in split_list(authors)]
    fulls = _align(names, split_list(full_names), _surname_of_full)
    ids = _align(names, split_list(author_ids), None)

    out: List[Dict[str, Any]] = []
    for rank, (pos, name) in enumerate(names, start=1):
        full = fulls.get(rank, "")
        sid = ids.get(rank, "")

        # The identifier from the full name's brackets wins over the dedicated column:
        # it is attached to the name, while the column can be shifted.
        m = _FULLNAME_RE.match(full) if full else None
        if m:
            full, sid = m.group(1).strip(), m.group(2)

        out.append({
            "position": pos if pos is not None else rank,
            "name": name,
            "full_name": full or None,
            "scopus_id": sid or None,
        })
    # Scopus's placeholder for a document without authors is not an author.
    return [a for a in out if a["name"].strip().lower() != NO_AUTHOR]


#: What Scopus writes in place of the authors of a document without any.
NO_AUTHOR = "[no author name available]"


# Affiliations

def parse_affiliation(segment: str) -> Dict[str, Optional[str]]:
    """An affiliation -> its components.

    Bibliominer format (labelled): ``subparent: X, parent 1: Y, city: C,
    country: K``. Empty fields are omitted, so the labels are read, never the
    positions.

    Raw Scopus format: only the last segment (the country, if
    `io.countries.is_country` recognises it) and the one before it (the city)
    are read; the rest is ``None``.
    """
    rec: Dict[str, Optional[str]] = {c: None for c in S.AFF_COLUMNS}
    rec["raw"] = (segment or "").strip()
    seg = rec["raw"]
    if not seg:
        return rec

    parts = [p.strip() for p in seg.split(",") if p.strip()]
    labelled = 0
    current = None
    for part in parts:
        label, sep, value = part.partition(":")
        key = S.AFF_LABELS.get(label.strip().lower()) if sep else None
        if key:
            current = key
            if value.strip():
                rec[key] = value.strip()
                labelled += 1
        elif current is not None:
            # No label: the rest of a value that contained a comma ("country: Korea,
            # Republic of").
            rec[current] = (rec[current] + ", " + part) if rec[current] else part

    if labelled:
        rec["labelled"] = True
        return rec

    # Fallback: a raw Scopus export
    rec["labelled"] = False
    from .countries import is_country
    # "Korea, Republic of", "Iran, Islamic Republic of": a country written in two parts.
    if len(parts) >= 2 and not is_country(parts[-1]) \
            and is_country(parts[-2] + ", " + parts[-1]):
        parts = parts[:-2] + [parts[-2] + ", " + parts[-1]]
    if not is_country(parts[-1]):
        # Without a recognised country the geography stays empty; the rightmost
        # segment is then the parent organisation.
        rec["parent1"] = parts[-1]
        if len(parts) >= 2:
            rec["subparent"] = parts[-2]
        return rec
    rec["country"] = parts[-1]
    if len(parts) >= 2:
        rec["city"] = parts[-2]
    if len(parts) >= 3:
        # The rightmost segment before the geography is the parent organisation.
        rec["parent1"] = parts[-3]
    if len(parts) >= 4:
        rec["subparent"] = parts[-4]
    return rec


def parse_affiliations(cell: Any) -> List[Dict[str, Optional[str]]]:
    """All the affiliations of a document."""
    return [parse_affiliation(s) for s in split_list(cell)]


#: Writing order of the labels in a Bibliominer affiliation. A label that
#: comes back, or goes back up in this order, opens the next affiliation.
_AFF_ORDER = {key: rank for rank, key in enumerate(S.AFF_COLUMNS)}


def _aff_key(rec: Dict[str, Optional[str]]) -> tuple:
    return tuple((rec.get(c) or "").strip().lower() for c in S.AFF_COLUMNS)


def _labelled_blocks(parts: List[str]) -> "tuple[str, List[str]]":
    """Segments of a labelled AWA block -> (name, [text of each affiliation])."""
    name_parts: List[str] = []
    affs: List[List[str]] = []
    seen: Dict[str, int] = {}
    last_rank = -1
    for part in parts:
        label = part.partition(":")[0].strip().lower() if ":" in part else ""
        key = S.AFF_LABELS.get(label)
        if key is None:
            if affs:
                affs[-1].append(part)      # a value containing a comma
            else:
                name_parts.append(part)
            continue
        rank = _AFF_ORDER[key]
        if not affs or key in seen or rank <= last_rank:
            affs.append([])
            seen = {}
        affs[-1].append(part)
        seen[key] = rank
        last_rank = rank
    return ", ".join(name_parts), [", ".join(a) for a in affs]


def author_affiliation_positions(block: str,
                                 doc_affs: List[Dict[str, Optional[str]]]
                                 ) -> List["tuple[Optional[int], str]"]:
    """The affiliations of one author, read from their "Authors with
    affiliations" block: [(position in the Affiliations column, text)].

    An author can have several in one block (``Okafor M., subparent: Data Science Lab,
    ..., country: Morocco, subparent: School of Computing, ...``); each is matched to the
    identical affiliation of the document, never by rank. Raw Scopus export:
    the document's affiliations whose text appears in the block. Nothing found:
    one entry without a position, keeping the text.
    """
    _, text = strip_index(block)
    # "[2 affiliations] Okafor M., ...": the cleaning's mark for an author with
    # several affiliations, not part of the name.
    text = _AWA_MULTI_RE.sub("", text)
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        return []

    labelled = any(S.AFF_LABELS.get(p.partition(":")[0].strip().lower())
                   for p in parts if ":" in p)
    found = (_labelled_positions(parts, doc_affs) if labelled
             else _raw_positions(parts, doc_affs))
    return found or [(None, ", ".join(parts[1:]) or text)]


def _labelled_positions(parts: List[str], doc_affs) -> list:
    _, aff_texts = _labelled_blocks(parts)
    keys = [_aff_key(a) for a in doc_affs]
    out = []
    for aff_text in aff_texts:
        key = _aff_key(parse_affiliation(aff_text))
        out.append((keys.index(key) + 1 if key in keys else None, aff_text))
    return out


def _raw_positions(parts: List[str], doc_affs) -> list:
    """Raw export: the document's affiliations whose text appears in the
    author's block. The longest are kept first, and one that falls inside a kept
    match is left out ("School of Engineering, University of Lisbon" is the end of
    a longer affiliation).
    """
    tail = ", ".join(parts[1:]).lower()
    spans = []
    for pos, aff in enumerate(doc_affs, start=1):
        raw = (aff.get("raw") or "").strip().lower()
        at = tail.find(raw) if raw else -1
        if at >= 0:
            spans.append((at, at + len(raw), pos, aff.get("raw")))

    kept = []
    for start, end, pos, raw in sorted(spans, key=lambda s: -(s[1] - s[0])):
        if any(k[0] <= start and end <= k[1] for k in kept):
            continue
        kept.append((start, end, pos, raw))
    kept.sort()
    return [(pos, raw) for _, _, pos, raw in kept]


# Reconciled references

#: A reconciled reference starts with its "refN |" key.
_RECONCILED_REF = re.compile(r"^\s*ref\d+\s*\|")
_NEXT_RECONCILED = re.compile(r";\s*(?=ref\d+\s*\|)")
#: In raw Scopus text a reference ends with its year in brackets and the next starts
#: after the following ";" (a plain split on ";" would cut between its authors).
_RAW_REF_END = re.compile(r"(?<=\(\d{4}\))\s*;\s*")
_YEAR = re.compile(r"\((\d{4})\)")
_DOI = re.compile(r"10\.\d{4,9}/[^\s,;]+")
#: An author as a raw reference writes it: "Gonzalez A.J.", "Santos Jr. E.".
_REF_AUTHOR = re.compile(r"^[^\d,;()]+ [A-Z][a-z]?\.(?:[ -]?[A-Z][a-z]?\.)*$")


def _is_ref_author(piece: str) -> bool:
    """A name followed by its initials ("Raza M.A."), or "et al."."""
    piece = piece.strip()
    return bool(_REF_AUTHOR.match(piece)) or piece.lower() in ("et al.", "et al")


def _raw_items(s: str) -> List[str]:
    """The raw references of a cell. A reference without "(year)" ("Dinh H.,
    Consistency of test case..., Proceedings of ICTAI 2004") also ends at the
    next ";" when its last part holds the title (a comma) and what follows is
    an author's name: otherwise it would swallow the next reference."""
    chunks = _RAW_REF_END.split(s) if _YEAR.search(s) else s.split(S.LIST_SEP)
    out = []
    for chunk in chunks:
        parts = chunk.split(";")
        start = 0
        for k in range(len(parts) - 1):
            following = parts[k + 1].strip().split(", ")[0]
            if ", " in parts[k] and _REF_AUTHOR.match(following):
                out.append(";".join(parts[start:k + 1]))
                start = k + 1
        out.append(";".join(parts[start:]))
    return out


def _reconciled(item: str, i: int) -> Dict[str, Any]:
    fields = [f.strip() for f in item.split(S.REF_FIELD_SEP)]
    pos_raw, doi, year, authors, title = fields[0], fields[1], fields[2], fields[3], fields[4]
    m = re.search(r"(\d+)", pos_raw)
    return {
        "ref_pos": int(m.group(1)) if m else i,
        "ref_doi": (doi or None) or None,
        "ref_year": _to_int(year),
        "ref_authors": authors or None,
        "ref_title": title if re.search(r"\w", title) else None,
        "ref_raw": item,
    }


def _raw_scopus(item: str, i: int) -> Dict[str, Any]:
    '''"Ali A.; Brandt C., A systematic literature review..., Journal..., 31,
    (2019)" -> authors, title, year, DOI. Authors are separated by ";", the last
    one followed by the title after a comma; any other form stays whole as the
    title.
    '''
    years = _YEAR.findall(item)
    doi = _DOI.search(item)
    parts = [p.strip() for p in item.split(";")]
    # The authors end at the first part holding a comma; a ";" after it belongs
    # to the title ("Smith J., Trees; a guided tour, Journal, (2019)").
    k = next((i for i, p in enumerate(parts) if ", " in p), None)
    if k is None:
        authors, rest = [p for p in parts[:-1] if p], ""
    else:
        pieces = parts[k].split(", ")
        # Newer exports separate the authors by "," too ("Raza M.A., Karim A.,
        # Global progress..."): every leading piece shaped as a name is an author,
        # the first other piece starts the title. After authors written with ";",
        # the first piece is the last author whatever its shape.
        n = 1 if k else 0
        while n < len(pieces) - 1 and _is_ref_author(pieces[n]):
            n += 1
        authors = [p for p in parts[:k] if p] + pieces[:n]
        rest = "; ".join([", ".join(pieces[n:])] + parts[k + 1:])
    title = rest.split(", ")[0].strip() if rest else item
    return {
        "ref_pos": i,
        "ref_doi": doi.group(0).rstrip(".").lower() if doi else None,
        "ref_year": _to_int(years[-1]) if years else None,
        "ref_authors": ", ".join(authors) or None,
        "ref_title": title or None,
        "ref_raw": item,
    }


def parse_references(cell: Any) -> List[Dict[str, Any]]:
    """The references of a document, reconciled by the cleaning
    (``ref1 | 10.1007/... | 2016 | Lane, Moss | A guided tour of tree ensembles``)
    or raw as Scopus exports them (``Ali A.; Brandt C., A systematic literature
    review..., (2019); ...``). A reference that cannot be read keeps its whole
    text in ``ref_title``.
    """
    s = _cell(cell)
    if not s:
        return []
    if _RECONCILED_REF.match(s):
        out = []
        # A reference ends where the next "refN |" starts: a ";" inside a title
        # does not cut it.
        items = [x.strip() for x in _NEXT_RECONCILED.split(s) if x.strip()]
        for i, item in enumerate(items, start=1):
            if len(item.split(S.REF_FIELD_SEP)) >= 5:
                out.append(_reconciled(item, i))
            else:
                out.append({"ref_pos": i, "ref_doi": None, "ref_year": None,
                            "ref_authors": None, "ref_title": item, "ref_raw": item})
        return out
    return [_raw_scopus(item.strip(), i)
            for i, item in enumerate((x for x in _raw_items(s) if x.strip()), start=1)]


def _to_int(value: Any) -> Optional[int]:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


# Keywords

def parse_keywords(cell: Any) -> List[str]:
    """Keywords of a cell, deduplicated ignoring case but keeping the spelling."""
    seen, out = set(), []
    for kw in split_list(cell):
        k = kw.strip()
        low = k.lower()
        if k and low not in seen:
            seen.add(low)
            out.append(k)
    return out
