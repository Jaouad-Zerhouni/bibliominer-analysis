"""Bibliometric networks: co-citation, co-word, co-authorship, coupling.

Two entities are linked when they appear in the same document:

    document 1: [A, B, C]  ->  links A-B, A-C, B-C
    document 2: [A, B]     ->  link  A-B  (weight 2 in total)

Nodes are limited to the most frequent entities and weak links are
filtered. The functions return ``{"nodes": [...], "edges": [...]}``.
"""

from __future__ import annotations

from .._stable import top_by_count

import re
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from ..io.language import keyword_table


#: How a document's links are counted: "full", each pair of its items counts 1;
#: "fractional", a document with n items gives each pair 1/(n - 1), so every
#: document weighs 1 per item whatever its number of authors or keywords
#: (Perianes-Rodriguez, van Eck & Waltman, 2016).
COUNTING = ("full", "fractional")


def _check_counting(counting: str) -> None:
    if counting not in COUNTING:
        raise ValueError(f"counting must be one of {', '.join(COUNTING)}")


def _pairs_from_groups(groups: Dict[Any, List[str]],
                       keep: Optional[set] = None,
                       counting: str = "full"):
    """Co-occurrences: ``(weights, documents)``, two counters over the pairs.
    `keep` restricts to the retained entities; `documents`, given in
    fractional counting only (None otherwise), is the number of documents of
    each pair and `weights` the fractional weight. A document's n counts all its items, kept or
    not."""
    _check_counting(counting)
    pairs: Counter = Counter()
    docs: Counter = Counter()
    for items in groups.values():
        every = {i for i in items if i}
        uniq = sorted(i for i in every if keep is None or i in keep)
        if len(uniq) < 2:
            continue
        found = list(combinations(uniq, 2))
        docs.update(found)
        if counting == "fractional":
            share = 1.0 / (len(every) - 1)
            for pair in found:
                pairs[pair] += share
        else:
            pairs.update(found)
    return pairs, (docs if counting == "fractional" else None)


def _weight(w: float):
    """An integer stays one; a fractional weight keeps six significant digits."""
    return int(w) if float(w).is_integer() else float(f"{w:.6g}")


def _to_graph(counts: Counter, pairs: Counter,
              labels: Dict[str, str], min_weight: int,
              documents: Optional[Counter] = None) -> Dict[str, Any]:
    """Assembles nodes and links, and removes the nodes left without a link.
    `documents`: the documents of each pair; `min_weight` is then a number of
    documents and the link carries it beside its (fractional) weight."""
    if documents is None:
        edges = [{"source": a, "target": b, "weight": _weight(w)}
                 for (a, b), w in pairs.items() if w >= min_weight]
    else:
        edges = [{"source": a, "target": b, "weight": _weight(w),
                  "documents": int(documents[(a, b)])}
                 for (a, b), w in pairs.items() if documents[(a, b)] >= min_weight]

    linked = {e["source"] for e in edges} | {e["target"] for e in edges}
    # The degree adds the unrounded weights: adding rounded ones can land on a
    # rounding tie that the order of the additions then decides.
    degree: Counter = Counter()
    for e in edges:
        w = pairs[(e["source"], e["target"])]
        degree[e["source"]] += w
        degree[e["target"]] += w

    nodes = [{"id": k,
              "label": labels.get(k, k),
              "occurrences": int(counts[k]),
              "degree": _weight(degree[k])}
             for k in counts if k in linked]
    # Complete order, ties broken by id: it decides drawing and labels.
    nodes.sort(key=lambda n: (-n["occurrences"], str(n["id"])))
    edges.sort(key=lambda e: (-e["weight"], str(e["source"]), str(e["target"])))

    return {"nodes": nodes, "edges": edges,
            "n_nodes": len(nodes), "n_edges": len(edges)}


# Co-citation

def _ref_key(row) -> Optional[str]:
    """Identity of a cited reference: its DOI, otherwise its normalised title
    (case, punctuation, spaces). A reference with neither is left out.
    """
    doi = row.get("ref_doi")
    if isinstance(doi, str) and doi.strip():
        return "doi:" + doi.strip().lower()
    title = row.get("ref_title")
    if isinstance(title, str) and len(title.strip()) >= 12:
        norm = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
        if norm:
            return "t:" + norm
    return None


def ref_keys(refs: pd.DataFrame) -> pd.Series:
    """`_ref_key` of every reference at once."""
    if refs.empty:
        return pd.Series(dtype=object, index=refs.index)
    # Missing values read as "" so that no mask holds NA: pandas 3 refuses NA in `&`.
    doi = refs["ref_doi"].astype("string").fillna("").str.strip().str.lower()
    title = refs["ref_title"].astype("string").fillna("")
    norm = (title.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip())
    has_doi = (doi != "").to_numpy(dtype=bool)
    has_title = ((title.str.strip().str.len() >= 12).to_numpy(dtype=bool)
                 & (norm != "").to_numpy(dtype=bool))
    by_doi = ("doi:" + doi).where(has_doi)
    by_title = ("t:" + norm).where(has_title)
    key = by_doi.fillna(by_title)
    return key.astype(object).where(key.notna(), None)


def co_citation(corpus, top_n: int = 50, min_weight: int = 2,
                counting: str = "full") -> Dict[str, Any]:
    """Co-citation network: two references cited by the same documents."""
    refs = corpus.references
    if refs.empty:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    r = refs.copy()
    r["key"] = ref_keys(r)
    r = r[r["key"].notna()]
    if r.empty:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    counts = Counter(r.drop_duplicates(subset=["eid", "key"])["key"])
    keep = {k for k, _ in top_by_count(counts, top_n)}

    # The label is a reference's most frequent spelling, alphabetical on a tie.
    labels: Dict[str, str] = {}
    for key, g in r[r["key"].isin(keep)].groupby("key"):
        title = g["ref_title"].dropna().mode()
        year = g["ref_year"].dropna().mode()
        authors = g["ref_authors"].dropna().mode()
        name = title.iat[0] if not title.empty else key
        first = authors.iat[0].split(",")[0].strip() if not authors.empty else ""
        y = int(year.iat[0]) if not year.empty else None
        labels[key] = "%s%s · %s" % (first + " " if first else "",
                                     "(%d)" % y if y else "", name[:70])
    labels = _distinct_years(labels)

    groups = r.groupby("eid")["key"].apply(list).to_dict()
    pairs, docs = _pairs_from_groups(groups, keep, counting)
    return _to_graph(Counter({k: counts[k] for k in keep}), pairs, labels, min_weight, docs)


def _distinct_years(labels: Dict[str, str]) -> Dict[str, str]:
    """Two references of one author and year told apart on the map:
    "Batarseh (2023a)", "Batarseh (2023b)", in title order."""
    by_head: Dict[str, List[str]] = {}
    for key, label in labels.items():
        head, _, _ = label.partition(" · ")
        if re.search(r"\(\d{4}\)$", head):
            by_head.setdefault(head, []).append(key)
    out = dict(labels)
    for head, keys in by_head.items():
        if len(keys) < 2:
            continue
        for i, key in enumerate(sorted(keys, key=lambda k: (labels[k], k))):
            letter = chr(97 + min(i, 25))
            out[key] = head[:-1] + letter + ")" + labels[key][len(head):]
    return out


# Co-word

def co_word(corpus, top_n: int = 50, min_weight: int = 2,
            kind: str = "author", counting: str = "full") -> Dict[str, Any]:
    """Keyword co-occurrence network, the thematic structure."""
    k = keyword_table(corpus.keywords, kind)
    k = k[k["keyword"].notna()]
    if k.empty:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    k = k.copy()
    k["norm"] = k["keyword"].map(str).str.strip().str.lower()
    k = k.drop_duplicates(subset=["eid", "norm"])

    counts = Counter(k["norm"])
    keep = {w for w, _ in top_by_count(counts, top_n)}
    labels = (k[k["norm"].isin(keep)]
              .groupby("norm")["keyword"]
              .agg(lambda s: s.mode().iat[0]).to_dict())

    groups = k.groupby("eid")["norm"].apply(list).to_dict()
    pairs, docs = _pairs_from_groups(groups, keep, counting)
    return _to_graph(Counter({w: counts[w] for w in keep}), pairs, labels, min_weight, docs)


# Co-authorship

def co_authorship(corpus, top_n: int = 50, min_weight: int = 1,
                  counting: str = "full") -> Dict[str, Any]:
    """Collaboration network: two authors signing the same documents.
    `min_weight` is 1 by default: one co-signature is a collaboration.
    """
    a = corpus.authors
    a = a[a["name"].notna() & (a["name"].map(str).str.strip() != "")]
    if a.empty:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    from ..metrics.people import person_labels, person_rows
    a = person_rows(corpus)

    counts = Counter(a["key"])
    keep = {k for k, _ in top_by_count(counts, top_n)}
    # Namesakes told apart by their identifier.
    named = person_labels(a)
    labels = {k: named[k] for k in keep}

    groups = a.groupby("eid")["key"].apply(list).to_dict()
    pairs, docs = _pairs_from_groups(groups, keep, counting)
    return _to_graph(Counter({k: counts[k] for k in keep}), pairs, labels, min_weight, docs)


def co_institution(corpus, top_n: int = 50, min_weight: int = 1,
                   level: str = "parent", counting: str = "full") -> Dict[str, Any]:
    """Collaboration between organisations on the same document. `level`:
    "parent" (institutions) or "subparent" (internal units, which shows two teams
    of one university working together). "Independent researcher" is left out.
    """
    from ..metrics.production import _org_frame

    aff = _org_frame(corpus, level)
    if aff.empty:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    aff = aff.drop_duplicates(subset=["eid", "org"])
    counts = Counter(aff["org"])
    keep = {k for k, _ in top_by_count(counts, top_n)}
    labels = {k: k for k in keep}

    groups = aff.groupby("eid")["org"].apply(list).to_dict()
    pairs, docs = _pairs_from_groups(groups, keep, counting)
    return _to_graph(Counter({k: counts[k] for k in keep}), pairs, labels, min_weight, docs)


def co_country(corpus, top_n: int = 50, min_weight: int = 1,
               counting: str = "full") -> Dict[str, Any]:
    """Collaboration between countries signing the same document."""
    aff = corpus.affiliations
    aff = aff[aff["country"].notna() & (aff["country"].map(str).str.strip() != "")]
    if aff.empty:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    aff = aff.drop_duplicates(subset=["eid", "country"])
    counts = Counter(aff["country"])
    keep = {k for k, _ in top_by_count(counts, top_n)}
    labels = {k: k for k in keep}

    groups = aff.groupby("eid")["country"].apply(list).to_dict()
    pairs, docs = _pairs_from_groups(groups, keep, counting)
    return _to_graph(Counter({k: counts[k] for k in keep}), pairs, labels, min_weight, docs)


#: How the documents of a coupling network are chosen.
COUPLING_SELECTION = ("link_strength", "citations", "references")


def is_review(doc_types: pd.Series) -> pd.Series:
    """A literature review ("Review", "Conference Review", "Review; Early
    Access"), by its document type."""
    return doc_types.fillna("").map(str).str.lower().str.contains("review")


def bibliographic_coupling(corpus, top_n: int = 50, min_weight: int = 2,
                           select: str = "citations",
                           exclude_reviews: bool = False) -> Dict[str, Any]:
    """Bibliographic coupling: two documents sharing references; the weight of
    a link is the number of shared references.

    ``select``, which ``top_n`` documents:

    - ``citations`` (default): the most cited;
    - ``link_strength``: the strongest total coupling with the corpus (reviews,
      citing the most, tend to win);
    - ``references``: those with the most references (mostly reviews).

    Every node carries ``link_strength``, ``citations`` and ``references``;
    ``occurrences`` (its size on the map) is the selection value.
    ``exclude_reviews``: literature reviews (`is_review`) left out.
    """
    if select not in COUPLING_SELECTION:
        raise ValueError(f"select must be one of {', '.join(COUPLING_SELECTION)}")
    refs = corpus.references
    if refs.empty:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    if exclude_reviews:
        reviews = set(corpus.documents.loc[is_review(corpus.documents["doc_type"]), "eid"])
        refs = refs[~refs["eid"].isin(reviews)]
        if refs.empty:
            return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}
    r = refs[["eid"]].copy()
    r["key"] = ref_keys(refs)
    r = r[r["key"].notna()].drop_duplicates(subset=["eid", "key"])
    if r.empty:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    # Total link strength without building the pairs: a reference cited by k documents
    # gives each of them k - 1 shared references.
    cited_by = r.groupby("key")["eid"].transform("size")
    strength = (cited_by - 1).groupby(r["eid"]).sum()
    n_refs = r.groupby("eid").size()
    cites = pd.to_numeric(corpus.documents.set_index("eid")["cited_by"],
                          errors="coerce").fillna(0)
    score = {"link_strength": strength, "references": n_refs,
             "citations": cites.reindex(n_refs.index).fillna(0)}[select]
    ranked = sorted(((float(v), str(e)) for e, v in score.items()
                     if select != "link_strength" or v > 0),
                    key=lambda p: (-p[0], p[1]))
    keep = {e for _, e in ranked[:top_n]}
    per_doc = r[r["eid"].isin(keep)].groupby("eid")["key"].apply(set)

    pairs: Counter = Counter()
    docs = sorted(keep)
    for i, a in enumerate(docs):
        sa = per_doc[a]
        for b in docs[i + 1:]:
            shared = len(sa & per_doc[b])
            if shared >= min_weight:
                pairs[(a, b)] = shared

    titles = corpus.documents.set_index("eid")["title"].to_dict()
    years = corpus.documents.set_index("eid")["year"].to_dict()

    def label(eid: str) -> str:
        t = titles.get(eid) or eid
        y = years.get(eid)
        return "%s%s" % ("(%s) " % int(y) if pd.notna(y) else "", str(t)[:70])

    counts = Counter({eid: int(score.get(eid, 0)) for eid in keep})
    labels = {eid: label(eid) for eid in keep}
    graph = _to_graph(counts, pairs, labels, min_weight)
    for node in graph["nodes"]:
        e = node["id"]
        node["link_strength"] = int(strength.get(e, 0))
        node["references"] = int(n_refs.get(e, 0))
        node["citations"] = int(cites.get(e, 0))
    # Two documents share at most as many references as the shorter list holds:
    # the similarity measures divide by the references, never by the size
    # chosen in `select` (citations would give a Salton index above 1).
    graph["normalize_by"] = "references"
    return graph


def _first_cited_author(value: Any) -> Optional[str]:
    """First author of a cited reference, normalised. Author co-citation
    analysis uses the first cited author by convention.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    pieces = re.split(r"[;,]", value.strip())
    first = pieces[0].strip()
    # "Park, T." is "Park T.": initials after the comma belong to the surname,
    # with or without their dots ("Wang, C").
    if len(pieces) > 1 and (_INITIALS.fullmatch(pieces[1].strip())
                            or _BARE_INITIALS.fullmatch(pieces[1].strip())) \
            and not _INITIALS.search(first.split(" ")[-1] if " " in first else ""):
        first = first + " " + pieces[1].strip()
    first = re.sub(r"\s+", " ", first)
    # "Krizhevsky A" is "Krizhevsky A.", "Li XY" is "Li X.Y.".
    first = re.sub(r"(?<=\s)([A-Z]{1,3})$", lambda m: "".join(c + "." for c in m.group(1)), first)
    # "Park T. J." and "Park T.J." join.
    first = re.sub(r"(?<=\.)\s+(?=[A-Z][a-z]?\.)", "", first)
    return first.lower() if len(first) >= 2 else None


#: Initials as a reference writes them: "T.", "T.J.", "T. J.", "J.-P.".
_INITIALS = re.compile(r"(?:[A-Z][a-z]?\.[\s-]*)+")
#: Initials written without their dots: "A", "XY".
_BARE_INITIALS = re.compile(r"[A-Z]{1,3}")

#: A cited-author key written with initials: "aria m.", "van eck n.j.".
_INITIAL_KEY = re.compile(r"^(?P<surname>.+?)\s+(?P<initials>(?:[^\W\d_]{1,2}\.[\s-]*)+)$")
#: Words that belong to the surname when they precede it: "Nees Jan van Eck".
_SURNAME_PARTICLES = {"van", "von", "der", "den", "de", "del", "della", "di", "da",
                      "dos", "das", "du", "la", "le", "ter", "ten", "al", "el"}
#: An initial form joins a full name holding at least this share of the citations
#: of the full names it could be ("Chen C." -> "Chaomei Chen").
_FULL_NAME_SHARE = 0.8


def _plain(text: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", text)
                   if not unicodedata.combining(c))


def _name_parts(key: str) -> Optional[Tuple[bool, str, str]]:
    """(written with initials, surname, initials) of a cited-author key:
    "aria m." -> (True, "aria", "m"), "massimo aria" -> (False, "aria", "m"),
    "manuel j. cobo" -> (False, "cobo", "mj"). None for a single word."""
    m = _INITIAL_KEY.match(key)
    if m:
        letters = re.findall(r"([^\W\d_])[^\W\d_]?\.", m.group("initials"))
        return True, _plain(m.group("surname")), "".join(letters)
    words = key.split()
    if len(words) < 2:
        return None
    i = len(words) - 1
    while i > 1 and words[i - 1] in _SURNAME_PARTICLES:
        i -= 1
    initials = "".join(w[0] for w in words[:i] if w[0].isalpha())
    return (False, _plain(" ".join(words[i:])), initials) if initials else None


def _initial_forms_to_full_names(counts: Counter) -> Dict[str, str]:
    """Initial form -> full name of the same author: "aria m." -> "massimo aria".
    Same surname, initials compatible ("m" with "m", "m.j." with "manuel j."), and
    the full name the clear majority of the candidates; otherwise both stay."""
    full: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    initial = []
    for key in counts:
        parts = _name_parts(key)
        if parts is None:
            continue
        written_initials, surname, letters = parts
        if written_initials:
            initial.append((key, surname, letters))
        else:
            full[surname].append((key, letters))
    out: Dict[str, str] = {}
    for key, surname, letters in initial:
        cands = [k for k, ls in full.get(surname, ())
                 if letters and ls[0] == letters[0]
                 and all(a == b for a, b in zip(ls, letters))]
        if not cands:
            continue
        best = sorted(cands, key=lambda k: (-counts[k], k))[0]
        if counts[best] >= _FULL_NAME_SHARE * sum(counts[k] for k in cands):
            out[key] = best
    return out


def _surname_only_keys(counts: Counter) -> Dict[str, Optional[str]]:
    """Surname written alone -> the author it names: "krizhevsky" ->
    "krizhevsky a." when that author holds `_FULL_NAME_SHARE` of the
    citations of the authors of that surname; None (left out) when several
    share it ("wang", "chen"): one node would mix them. A single word that
    is no author's surname ("openai") stays."""
    by_surname: Dict[str, List[str]] = defaultdict(list)
    for key in counts:
        parts = _name_parts(key)
        if parts is not None:
            by_surname[parts[1]].append(key)
    out: Dict[str, Optional[str]] = {}
    for key in counts:
        if " " in key:
            continue
        cands = by_surname.get(_plain(key))
        if not cands:
            continue
        best = sorted(cands, key=lambda k: (-counts[k], k))[0]
        share = counts[best] >= _FULL_NAME_SHARE * sum(counts[k] for k in cands)
        out[key] = best if share else None
    return out


def co_citation_authors(corpus, top_n: int = 50,
                        min_weight: int = 2, counting: str = "full") -> Dict[str, Any]:
    """Author co-citation: two authors cited by the same documents."""
    refs = corpus.references
    if refs.empty:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    r = refs.copy()
    r["key"] = r["ref_authors"].map(_first_cited_author)
    r = r[r["key"].notna()]
    if r.empty:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    # "Aria M." and "Massimo Aria" are one author.
    to_full = _initial_forms_to_full_names(Counter(r["key"]))
    if to_full:
        r["key"] = r["key"].map(lambda k: to_full.get(k, k))
    # "Krizhevsky" alone is Krizhevsky A.; "Wang" alone is nobody in particular.
    lone = _surname_only_keys(Counter(r["key"]))
    if lone:
        r["key"] = r["key"].map(lambda k: lone.get(k, k) if k in lone else k)
        r = r[r["key"].notna()]
    r = r.drop_duplicates(subset=["eid", "key"])
    counts = Counter(r["key"])
    keep = {k for k, _ in top_by_count(counts, top_n)}

    # Label: the most frequent spelling among those met, a surname written alone
    # only when there is no other.
    labels: Dict[str, str] = {}
    for key, g in r[r["key"].isin(keep)].groupby("key"):
        raw = g["ref_authors"].dropna().map(
            lambda s: re.split(r"[;,]", s.strip())[0].strip())
        named = raw[raw.str.contains(" ", regex=False)]
        raw = named if not named.empty else raw
        labels[key] = raw.mode().iat[0] if not raw.empty else key

    groups = r.groupby("eid")["key"].apply(list).to_dict()
    pairs, docs = _pairs_from_groups(groups, keep, counting)
    return _to_graph(Counter({k: counts[k] for k in keep}), pairs, labels, min_weight, docs)


# Countries, for the map

def country_map(corpus) -> pd.DataFrame:
    """Production per country, with the international collaboration rate.

    ``sca`` (single country articles): all affiliations from one country;
    ``mca`` (multiple country): the others. ``map_name``: the country's name on
    the base map (world-atlas), empty if too small to appear; ``lon``/``lat``:
    where to place it (centre of the territory, or capital). Empty for a name
    that is not a recognised country.
    """
    aff = corpus.affiliations
    aff = aff[aff["country"].notna() & (aff["country"].map(str).str.strip() != "")]
    empty = pd.DataFrame(columns=["country", "documents", "citations",
                                  "sca", "mca", "mca_ratio", "map_name", "lon", "lat"])
    if aff.empty:
        return empty

    per_doc = aff.groupby("eid")["country"].nunique()
    multi = set(per_doc[per_doc > 1].index)

    pairs = aff[["eid", "country"]].drop_duplicates()
    cites = corpus.documents[["eid"]].copy()
    cites["citations"] = pd.to_numeric(corpus.documents["cited_by"],
                                       errors="coerce").fillna(0).astype(int)
    pairs = pairs.merge(cites, on="eid", how="left")
    pairs["is_multi"] = pairs["eid"].isin(multi)

    g = (pairs.groupby("country")
              .agg(documents=("eid", "nunique"),
                   citations=("citations", "sum"),
                   mca=("is_multi", "sum"))
              .reset_index())
    g["mca"] = g["mca"].astype(int)
    g["sca"] = g["documents"] - g["mca"]
    g["mca_ratio"] = (100 * g["mca"] / g["documents"]).round(1)
    from ..io.countries import atlas_name, position
    g["map_name"] = g["country"].map(atlas_name)
    where = g["country"].map(position)
    g["lon"] = where.map(lambda p: round(p[0], 4) if p else None)
    g["lat"] = where.map(lambda p: round(p[1], 4) if p else None)
    return g.sort_values("documents", ascending=False, kind="stable").reset_index(drop=True)


def co_city(corpus, top_n: int = 50, min_weight: int = 1,
            counting: str = "full") -> Dict[str, Any]:
    """Collaboration between cities on the same document. Each link carries a
    ``scope``: "national" when the two cities share the country,
    "international" otherwise.
    """
    aff = corpus.affiliations
    if aff.empty or "city" not in aff.columns:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    a = aff[["eid", "city", "country"]].copy()
    a["city"] = a["city"].map(str).str.strip()
    a = a[(a["city"] != "") & (~a["city"].str.lower().isin({"nan", "none"}))]
    if a.empty:
        return {"nodes": [], "edges": [], "n_nodes": 0, "n_edges": 0}

    a = a.drop_duplicates(subset=["eid", "city"])
    country_of = (a.dropna(subset=["country"])
                   .groupby("city")["country"]
                   .agg(lambda s: s.mode().iat[0]).to_dict())

    counts = Counter(a["city"])
    keep = {c for c, _ in top_by_count(counts, top_n)}
    labels = {c: c for c in keep}

    groups = a.groupby("eid")["city"].apply(list).to_dict()
    pairs, docs = _pairs_from_groups(groups, keep, counting)
    graph = _to_graph(Counter({c: counts[c] for c in keep}), pairs, labels, min_weight, docs)

    for edge in graph["edges"]:
        ca, cb = country_of.get(edge["source"]), country_of.get(edge["target"])
        edge["scope"] = ("national" if ca is not None and ca == cb
                         else "international")
    for node in graph["nodes"]:
        node["country"] = country_of.get(node["id"])
    return graph
