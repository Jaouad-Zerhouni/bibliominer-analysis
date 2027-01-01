"""`Corpus`, the entry point of the package: the six tidy tables and the
indicators computed from them.

>>> from bibliominer_analysis import Corpus
>>> c = Corpus.from_csv("corpus_cleaned.csv")
>>> c.production_by_year()
>>> c.top_institutions(n=20)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, Union
import warnings

import pandas as pd

from ..io import language as L
from ..io import reader as R
from ..metrics import access as acc
from ..metrics import aging as ag
from ..metrics import cities as cit
from ..metrics import funding as fund
from ..metrics import nmf_topics as nmf
from ..metrics import concentration as conc
from ..metrics import clustering as clus
from ..metrics import countries as ctry
from ..metrics import evolution as evo
from ..metrics import factorial as fac
from ..metrics import impact as imp
from ..metrics import laws as lw
from ..metrics import local as loc
from ..metrics import citation_structure as cstr
from ..metrics import quality as qual
from ..metrics import scimago as scim
from ..metrics import selfcitation as selfc
from ..metrics import sources as src
from ..metrics import spectroscopy as spec
from ..metrics import text as txt
from ..metrics import timeline as tl
from ..networks import analysis as netan
from ..metrics import collaboration as collab
from ..metrics import flows as fl
from ..metrics import comparison as cmp
from ..metrics import growth as gr
from ..metrics import overview as ov
from ..metrics import themes as th
from ..metrics import profiles as prof
from ..metrics import production as prod
from ..networks import build as nets
from .. import views as vw

PathLike = Union[str, Path]


def _values(value: Any) -> list:
    """A filter's values as a list: one value given alone (``"Germany"``,
    ``2020``) is a list of one."""
    if value is None:
        return []
    if isinstance(value, (str, bytes, int, float)):
        return [value]
    return list(value)


class Corpus:
    """A corpus loaded in memory, as six tables linked by `eid`.

    Attributes
    ----------
    documents : pandas.DataFrame
        One row per document: eid, title, year, source, doc_type, language,
        cited_by, databases (Scopus, Web of Science or both), doi, abstract…
    authors : pandas.DataFrame
        One row per signature: eid, position, name, full_name, scopus_id.
    affiliations : pandas.DataFrame
        One row per affiliation of a document, as cleaned: institution
        (parent1), unit (subparent), city, region, country.
    author_affiliations : pandas.DataFrame
        Which author of a document is attached to which of its affiliations.
    keywords : pandas.DataFrame
        One row per keyword of a document: eid, keyword, kind (author or index).
    references : pandas.DataFrame
        One row per cited reference: eid, ref_pos, ref_doi, ref_year,
        ref_authors, ref_title, ref_raw.
    source_path : str or None
        The file the corpus was read from, if any.

    Examples
    --------
    >>> from bibliominer_analysis import example_corpus
    >>> corpus = example_corpus()
    >>> corpus.year_range()
    (2014, 2025)
    """

    __slots__ = ("documents", "authors", "affiliations",
                 "author_affiliations", "keywords", "references", "source_path",
                 "_keywords_merged", "_unmerged_warned")

    def __init__(self, tables: Dict[str, pd.DataFrame],
                 source_path: Optional[PathLike] = None, _prepared: bool = False):
        # Before any analysis (and for corpora read back from Parquet): one spelling per author
        # and keyword, English titles and author keywords only. `_prepared` skips it for tables
        # taken from a prepared corpus (a filter, a keyword removed).
        if not _prepared:
            tables = R.unify_spellings(L.english_only(R.drop_duplicate_documents(tables)))
        for name in R.TABLE_NAMES:
            setattr(self, name, tables[name])
        self.source_path = str(source_path) if source_path else None
        # Whether a thesaurus was applied: the keyword analyses then stop warning
        # about variants left unmerged (`_warn_unmerged_keywords`).
        self._keywords_merged = False
        self._unmerged_warned = False

    def _derived(self, tables: Dict[str, pd.DataFrame], merged: Optional[bool] = None) -> "Corpus":
        """A corpus made from this one's prepared tables (a filter, a thesaurus)."""
        out = Corpus(tables, source_path=self.source_path, _prepared=True)
        out._keywords_merged = self._keywords_merged if merged is None else merged
        return out

    def _warn_unmerged_keywords(self, n: int, kind: str = "author") -> None:
        """Warns, once per corpus, when the `n` most frequent author keywords hold
        variants `apply_thesaurus` would merge ("bibliometric" / "Bibliometrics",
        "AI" / "Artificial intelligence"): one concept is then counted twice."""
        if kind != "author" or self._keywords_merged or self._unmerged_warned:
            return
        self._unmerged_warned = True
        top = prod.top_keywords(self, n, kind)
        if top.empty:
            return
        shown = {str(t).lower() for t in top["keyword"]}
        variants = self.keyword_variants()
        if variants.empty:
            return
        hit = variants[variants["keyword"].str.lower().isin(shown)
                       | variants["replace_by"].str.lower().isin(shown)]
        if hit.empty:
            return
        hit = hit.sort_values("documents", ascending=False, kind="mergesort")
        examples = "; ".join(f'"{k}" -> "{v}"' for k, v in
                             zip(hit["keyword"].head(3), hit["replace_by"].head(3)))
        warnings.warn(f"{len(hit)} variant(s) of the top {n} keywords are not merged "
                      f"({examples}): corpus.apply_thesaurus() merges them, "
                      "corpus.keyword_variants() lists them", UserWarning, stacklevel=3)

    # Construction

    @classmethod
    def from_csv(cls, path: PathLike) -> "Corpus":
        """Reads the CSV exported by the Bibliominer cleaning. An export that did
        not go through the cleaning is refused (`NotCleanedError`, see
        `reader.check_cleaned`).
        """
        df = R.read_csv(path)
        R.check_cleaned(df)
        return cls(R.build_tables(df), source_path=path)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "Corpus":
        """A corpus from a table built in memory, without the check of
        `from_csv` (tests and advanced uses). For a file, use `from_csv`."""
        return cls(R.build_tables(df))

    @classmethod
    def from_tables(cls, tables: Dict[str, pd.DataFrame]) -> "Corpus":
        """Rebuilds a corpus from its six tables already computed (Parquet), as a
        server does after the import."""
        return cls(tables)

    def tables(self) -> Dict[str, pd.DataFrame]:
        """The six tables by name (documents, authors, affiliations,
        author_affiliations, keywords, references)."""
        return {name: getattr(self, name) for name in R.TABLE_NAMES}

    # Description

    def __len__(self) -> int:
        return len(self.documents)

    def __repr__(self) -> str:
        y = self.year_range()
        span = "%s-%s" % y if y else "?"
        return "<Corpus %d documents, %s, %d authors, %d institutions>" % (
            len(self.documents), span, self.n_authors(), self.n_institutions(),
        )

    def n_institutions(self) -> int:
        """Distinct parent organisations, parent 1 and parent 2: a double
        affiliation names two institutions."""
        from ..metrics.production import institution_rows
        rows = institution_rows(self.affiliations)
        return int(rows["institution"].nunique()) if not rows.empty else 0

    def n_authors(self) -> int:
        """Distinct authors, with the key of `top_authors`: the Scopus identifier
        if it exists, otherwise the name."""
        a = self.authors
        if a.empty:
            return 0
        key = a["scopus_id"].fillna("name:" + a["name"].map(str))
        return int(key.nunique())

    def year_range(self) -> Optional[Tuple[int, int]]:
        """First and last publication year, or None when no year is known."""
        years = pd.to_numeric(self.documents["year"], errors="coerce").dropna()
        if years.empty:
            return None
        return int(years.min()), int(years.max())

    def summary(self) -> Dict[str, Any]:
        """Key figures, as on the application's home page."""
        y = self.year_range()
        return {
            "documents": len(self.documents),
            "year_min": y[0] if y else None,
            "year_max": y[1] if y else None,
            "authors": self.n_authors(),
            # Distinct affiliations as written: the standardisation work, not the institutions.
            "affiliations": int(self.affiliations["raw"].nunique(dropna=True)),
            "institutions": self.n_institutions(),
            "countries": int(self.affiliations["country"].nunique(dropna=True)),
            "sources": int(self.documents["source"].nunique(dropna=True)),
            "keywords": int(self.keywords.loc[
                self.keywords["kind"] == "author", "keyword"].nunique()),
            "references": int(len(self.references)),
            "citations": int(pd.to_numeric(
                self.documents["cited_by"], errors="coerce").fillna(0).sum()),
            "documents_without_references": int(
                len(set(self.documents["eid"]) - set(self.references["eid"]))),
        }

    # Filtering

    def filter(self, years: Optional[Sequence[int]] = None,
               doc_types: Optional[Iterable[str]] = None,
               countries: Optional[Iterable[str]] = None,
               sources: Optional[Iterable[str]] = None,
               keywords: Optional[Union[str, Iterable[str]]] = None,
               text: Optional[Union[str, Iterable[str]]] = None,
               text_fields: Sequence[str] = ("title", "abstract", "keywords"),
               authors: Optional[Union[str, Iterable[str]]] = None,
               institutions: Optional[Union[str, Iterable[str]]] = None,
               languages: Optional[Union[str, Iterable[str]]] = None,
               eids: Optional[Iterable[str]] = None,
               min_citations: Optional[int] = None,
               databases: Optional[Union[str, Iterable[str]]] = None,
               open_access: Optional[bool] = None,
               in_press: bool = True,
               quartiles: Optional[Union[str, Iterable[str]]] = None,
               scimago: Optional[Any] = None,
               exclude: Optional[Dict[str, Any]] = None,
               cities: Optional[Iterable[str]] = None,
               funded: Optional[bool] = None,
               collaboration: Optional[Union[str, Iterable[str]]] = None,
               actors_only: bool = False) -> "Corpus":
        """Returns a new restricted corpus; the original is not modified. The
        interface's filter bar calls it, and every indicator is then recomputed on
        the new corpus.

        `years`: a range as a tuple, ``(2015, 2020)`` for 2015 to 2020, an end
        left open with ``None`` (``(2020, None)``: 2020 onwards); a list, or one
        year, keeps those years only (``[2015, 2020]``: 2015 and 2020).

        A single value may be given as text instead of a list, for every filter
        (``countries="Germany"``).

        `keywords`: the documents carrying one of these author keywords (case,
        accents, punctuation and plural do not matter; ``"estimat*"`` for every
        keyword starting with "estimat").

        `text`: the documents in which one of these terms is written, as a whole
        word or phrase, in `text_fields` (title, abstract, author keywords);
        ``"classifier*"`` also finds "classifiers". Several terms: any of them; for all of
        them, chain the filters::

            >>> ai = corpus.filter(text=["artificial intelligence", "machine learning"])
            >>> ai.production_by_year()

        `authors`: the documents signed by one of these authors, by Scopus
        identifier ("57000000009", the safe way) or name ("Wenmormor F.", every
        namesake). `institutions`: the documents with one of these organisations,
        parent or unit (case, accents and punctuation do not matter).

        `languages`: the documents written in one of these languages ("English"),
        and those whose language the file does not state. `eids`: these documents
        only.

        `min_citations`: the documents cited at least that many times.
        `databases`: the documents found in one of these databases ("Scopus",
        "Web of Science"), in both ("Scopus and Web of Science") or in one only
        ("Scopus only"). `open_access`: True for the documents the export flags
        as open, False for the others. `in_press=False` leaves out the articles
        in press. `quartiles`: the documents whose journal is in one of these
        SCImago quartiles ("Q1"…"Q4", or "Not indexed"), read in the SCImago
        list installed (`install_scimago`) or the file `scimago`.

        `cities`: the documents with an affiliation in one of these cities
        (the city of the cleaned affiliation).

        `funded`: True for the documents with Funding Details or Funding Texts
        filled, False for those without; a file without these columns keeps no
        document either way. `collaboration`: one or more of "single" (one
        author), "national" (several authors, at most one country) and
        "international" (two countries or more), see
        `metrics.collaboration.collaboration_kinds`.

        `actors_only`: with `countries`, `cities` or `institutions`, the
        documents are kept as above, and in them only the affiliations matching
        these filters and the authors who sign from them. The rankings,
        profiles and networks of authors, institutions, cities and countries
        then show these actors alone ("the authors working in Spain"); team
        sizes and collaboration count them alone too. Without one of these three
        filters it changes nothing::

            >>> spain = corpus.filter(countries="Spain", actors_only=True)
            >>> spain.top_authors()

        `exclude`: the documents to leave out, with the same names and rules as
        above (``{"countries": ["China"], "keywords": ["review"]}``): a document
        matching any of them goes. For `languages`, only the documents that
        state the language go.

            >>> corpus.filter(min_citations=10, exclude={"doc_types": ["Review"]})
        """
        docs = self.documents
        if exclude:
            docs = docs[~docs["eid"].isin(self._excluded_eids(exclude, text_fields))]
        if min_citations:
            cites = pd.to_numeric(docs["cited_by"], errors="coerce").fillna(0)
            docs = docs[cites >= int(min_citations)]
        if databases:
            from ..metrics.overview import documents_in_databases
            docs = docs[documents_in_databases(docs, databases)]
        if open_access is not None:
            from ..metrics.access import routes_of
            is_open = docs["open_access"].map(lambda v: bool(routes_of(v)))                 if "open_access" in docs.columns else pd.Series(False, index=docs.index)
            docs = docs[is_open == bool(open_access)]
        if not in_press:
            from ..metrics.growth import is_in_press
            docs = docs[~is_in_press(docs)]
        if quartiles:
            from ..metrics.scimago import _bucket_per_document
            wanted = {str(q).strip() for q in ([quartiles] if isinstance(quartiles, str)
                                               else quartiles)}
            bucket = _bucket_per_document(self, scimago, None)
            keep_q = set(bucket.loc[bucket["quartile"].isin(wanted), "eid"])
            docs = docs[docs["eid"].isin(keep_q)]
        if eids is not None:
            keep_ids = {str(e) for e in ([eids] if isinstance(eids, str) else eids)}
            docs = docs[docs["eid"].map(str).isin(keep_ids)]
        if languages:
            wanted = {str(x).strip().lower() for x in
                      ([languages] if isinstance(languages, str) else languages)}
            cell = docs["language"] if "language" in docs.columns else pd.Series(
                None, index=docs.index)
            # A document whose language the file does not state is kept.
            docs = docs[cell.map(lambda c: not L.languages_of(c) or any(
                x.lower() in wanted for x in L.languages_of(c)))]
        if authors:
            from ..metrics.topics import documents_with_authors
            docs = docs[docs["eid"].isin(documents_with_authors(self, authors))]
        if institutions:
            from ..metrics.topics import documents_with_institutions
            docs = docs[docs["eid"].isin(documents_with_institutions(self, institutions))]
        if keywords:
            from ..metrics.topics import documents_with_keywords
            docs = docs[docs["eid"].isin(documents_with_keywords(self, keywords))]
        if text:
            from ..metrics.topics import documents_with_text
            docs = docs[docs["eid"].isin(documents_with_text(self, text, text_fields))]
        if years is not None:
            yr = pd.to_numeric(docs["year"], errors="coerce")
            if isinstance(years, tuple):
                if len(years) != 2:
                    raise ValueError("years: a range is a tuple (first, last), "
                                     "a list the years to keep")
                first, last = years
                inside = yr.notna()
                if first is not None:
                    inside &= yr >= int(first)
                if last is not None:
                    inside &= yr <= int(last)
                docs = docs[inside]
            elif _values(years):
                docs = docs[yr.isin([int(y) for y in _values(years)])]
        if doc_types:
            docs = docs[docs["doc_type"].isin(_values(doc_types))]
        if sources:
            docs = docs[docs["source"].isin(_values(sources))]
        if countries:
            keep = set(self.affiliations.loc[
                self.affiliations["country"].isin(_values(countries)), "eid"])
            docs = docs[docs["eid"].isin(keep)]

        if cities:
            keep = set(self.affiliations.loc[
                self.affiliations["city"].isin(_values(cities)), "eid"])
            docs = docs[docs["eid"].isin(keep)]
        if funded is not None:
            flag = docs["funded"] if "funded" in docs.columns else pd.Series(
                None, index=docs.index, dtype=object)
            docs = docs[flag.map(lambda v: v is not None and not pd.isna(v)
                                 and bool(v) == bool(funded))]
        if collaboration:
            from ..metrics.collaboration import COLLABORATION_KINDS, collaboration_kinds
            wanted = set(_values(collaboration))
            unknown = wanted - set(COLLABORATION_KINDS)
            if unknown:
                raise ValueError(f"collaboration: {sorted(unknown)} is not one of "
                                 f"{list(COLLABORATION_KINDS)}")
            kinds = collaboration_kinds(self)
            docs = docs[docs["eid"].map(kinds).isin(wanted)]

        eids = set(docs["eid"])
        tables = {"documents": docs.reset_index(drop=True)}
        for name in R.TABLE_NAMES[1:]:
            t = getattr(self, name)
            tables[name] = t[t["eid"].isin(eids)].reset_index(drop=True)
        if actors_only and (countries or cities or institutions):
            _keep_matching_actors(tables, countries, cities, institutions)
        # The spellings stay those of the whole corpus: unified once, at loading.
        return self._derived(tables)

    _EXCLUDABLE = ("doc_types", "countries", "cities", "sources", "keywords", "text",
                   "authors", "institutions", "languages", "databases")

    def _excluded_eids(self, exclude: Dict[str, Any], text_fields: Sequence[str]) -> set:
        """The documents matching any rule of `exclude` (see `filter`)."""
        unknown = set(exclude) - set(self._EXCLUDABLE)
        if unknown:
            raise ValueError(f"exclude: unknown filter(s) {sorted(unknown)}; "
                             f"expected among {list(self._EXCLUDABLE)}")
        out: set = set()
        for name, values in exclude.items():
            if not values:
                continue
            if name == "languages":
                wanted = {str(x).strip().lower() for x in
                          ([values] if isinstance(values, str) else values)}
                d = self.documents
                cell = d["language"] if "language" in d.columns else pd.Series(None, index=d.index)
                hit = cell.map(lambda c: any(x.lower() in wanted for x in L.languages_of(c)))
                out |= set(d.loc[hit, "eid"])
            else:
                kwargs = {name: values}
                if name == "text":
                    kwargs["text_fields"] = text_fields
                out |= set(self.filter(**kwargs).documents["eid"])
        return out

    # Keywords: one name per concept

    def keyword_variants(self, rules: Sequence[str] = ("spelling", "plural",
                                                       "acronym")) -> pd.DataFrame:
        """The merges the automatic thesaurus proposes, to read before
        `apply_thesaurus`: ``keyword`` (as written), ``replace_by``, ``rule``
        (spelling, plural, acronym), ``documents``, ``evidence``.

        Saved and corrected by hand, the table becomes your thesaurus::

            >>> corpus.keyword_variants().to_csv("thesaurus.csv", index=False)
            >>> corpus = corpus.apply_thesaurus("thesaurus.csv", rules=())
        """
        from ..io import thesaurus as thes
        return thes.keyword_variants(self, rules)

    def apply_thesaurus(self, thesaurus: Any = None,
                        rules: Sequence[str] = ("spelling", "plural",
                                                "acronym")) -> "Corpus":
        """A new corpus with one name per concept in the author keywords.

        ``thesaurus``: your merges, the only place for synonyms ("SDEE" ->
        "software development effort estimation"): a dict, a two-column table, or a two-column file
        (``label`` / ``replace by``, tab, comma or semicolon separated). An empty
        replacement removes the keyword.

        ``rules``: the automatic merges read from the corpus, applied after yours:
        ``spelling`` (case, accents, hyphens), ``plural`` (only when the singular is
        a keyword of the corpus too), ``acronym`` (only when the corpus defines it,
        always the same way: "support vector machine (SVM)"). ``rules=()``: your
        thesaurus alone.

        Every analysis of the new corpus reads the merged keywords::

            >>> merged = corpus.apply_thesaurus({"SVM": "support vector machines"})
            >>> merged.figure("co-word-network", path="co_word.png")
        """
        from ..io import thesaurus as thes
        tables = thes.apply_thesaurus(self, thesaurus, rules)
        # Authors and organisations are untouched: only the keywords take their most used
        # spelling again (a replacement may differ only in case).
        tables["keywords"] = R.unify_spellings({"keywords": tables["keywords"]})["keywords"]
        return self._derived(tables, merged=True)

    def without_keywords(self, terms: Union[str, Iterable[str]]) -> "Corpus":
        """A new corpus without these author keywords, the search query's terms
        above all (every document carries them). Case, accents, punctuation and
        plural do not matter ("SVM" also removes "SVMs"); ``"estimat*"`` removes
        every keyword starting with "estimat". The documents stay. Apply the
        thesaurus first to remove a concept in all its forms."""
        from ..io import thesaurus as thes
        return self._derived(thes.without_keywords(self, terms))

    def production_by_topic(self, topics: Any, by_year: bool = True,
                            fields: Sequence[str] = ("title", "abstract",
                                                     "keywords")) -> pd.DataFrame:
        """Documents per topic, a topic being a list of terms looked for in the
        title, abstract and author keywords (see `filter`, ``text=``)::

            >>> corpus.production_by_topic({
            ...     "AI": ["artificial intelligence", "machine learning", "deep learning"],
            ...     "Effort estimation": ["effort estimat*", "cost estimat*"]})

        ``by_year=True``: topic, year, documents, share of the year's
        documents (%); ``by_year=False``: topic, documents, share of the
        corpus. A document about two topics counts in each."""
        from ..metrics.topics import production_by_topic
        return production_by_topic(self, topics, by_year, fields)

    # Bursts and the PRISMA flow

    def bursts(self, field: str = "keywords", n: Optional[int] = 25,
               min_documents: int = 3, s: float = 2.0, gamma: float = 1.0,
               exclude: Optional[Iterable[str]] = None, ngram: int = 2) -> pd.DataFrame:
        """Kleinberg's bursts: the years a keyword (``field="keywords"``), a cited
        reference (``"references"``) or a term of the titles and abstracts
        (``"terms"``) was used far more than its usual rate. One row per burst, the
        strongest first: term, documents, start, end, strength, documents_in_burst.
        ``s``, ``gamma``: Kleinberg's parameters (higher: sharper bursts only)."""
        from ..metrics.bursts import bursts
        return bursts(self, field, n, min_documents, s, gamma, exclude, ngram)

    def prisma(self, steps: Sequence[Any] = (), records: Optional[Dict[str, int]] = None,
               duplicates: Optional[int] = None) -> Dict[str, Any]:
        """The PRISMA 2020 flow, from this corpus to the documents analysed.

        ``steps``: ``(reason, rule)`` or ``(reason, rule, "eligibility")``,
        applied in order; the rule is what `filter` takes, a function, or the
        EIDs excluded::

            >>> flow = corpus.prisma([
            ...     ("Published after 2025", {"years": (2006, 2025)}),
            ...     ("Not an article or review", {"doc_types": ["Article", "Review"]}),
            ...     ("Not in English", {"languages": ["English"]}),
            ...     ("Off-topic after reading", off_topic_eids, "eligibility")])
            >>> flow["corpus"].figure("prisma")   # or corpus.figure("prisma", steps=...)

        The identification is read in the corpus (databases, duplicates
        between them); ``records`` and ``duplicates`` give what happened
        before the cleaned file. ``flow["corpus"]`` is the corpus to analyse.
        """
        from ..metrics.prisma import prisma
        return prisma(self, steps, records, duplicates)

    # Indicators
    # Each delegates to `metrics/` and returns a DataFrame, never a figure.

    def production_by_year(self) -> pd.DataFrame:
        """Documents and citations per year: year, documents, citations,
        citations_per_doc, cumulative (documents up to that year)."""
        return prod.by_year(self)

    def production_by_country(self, n: Optional[int] = None,
                              counting: str = "full") -> pd.DataFrame:
        """Documents per country, full and fractional (``documents_fractional``);
        ``counting`` chooses which one ranks."""
        return prod.by_country(self, n, counting)

    def top_sources(self, n: int = 20) -> pd.DataFrame:
        """The `n` sources (journals, proceedings) with the most documents:
        source, documents, citations."""
        return prod.top_sources(self, n)

    def top_authors(self, n: int = 20, counting: str = "full") -> pd.DataFrame:
        """Authors by documents, full and fractional (``documents_fractional``);
        ``counting`` chooses which one ranks."""
        return prod.top_authors(self, n, counting)

    def top_institutions(self, n: int = 20, level: str = "parent",
                         counting: str = "full") -> pd.DataFrame:
        """Ranking of organisations. `level`: "parent" or "subparent";
        `counting`: "full" or "fractional" (``documents_fractional``)."""
        return prod.top_institutions(self, n, level, counting)

    def institutions_over_time(self, n: int = 10,
                               level: str = "parent") -> pd.DataFrame:
        """Yearly production of the top n organisations (long format)."""
        return prod.institutions_over_time(self, n, level=level)

    def institutions_by_country(self, n: int = 20,
                                level: str = "parent") -> pd.DataFrame:
        """Organisations grouped by country."""
        return prod.institutions_by_country(self, n, level)

    def three_fields(self, left: str = "authors", middle: str = "keywords",
                     right: str = "sources", n: int = 10,
                     min_weight: int = 1) -> pd.DataFrame:
        """Links of a three-field plot (Sankey)."""
        return fl.three_fields(self, left, middle, right, n, min_weight)

    def cross_table(self, rows: str = "countries", columns: str = "keywords",
                    n_rows: int = 10, n_columns: int = 10) -> pd.DataFrame:
        """Documents of each row value carrying each column value (countries by
        themes...), with the share of the row value's documents."""
        return cmp.cross_table(self, rows, columns, n_rows, n_columns)

    def specialization(self, rows: str = "countries", columns: str = "keywords",
                       n_rows: int = 10, n_columns: int = 10,
                       min_documents: int = 1) -> pd.DataFrame:
        """Activity index and relative specialisation index (RSI) of each
        country or institution in each theme: AI = 1 (RSI = 0) is the
        corpus's own weight. A row needs `min_documents` documents: with one or
        two, every theme it lacks reads -1."""
        return cmp.specialization(self, rows, columns, n_rows, n_columns, min_documents)

    def collaboration_matrix(self, unit: str = "countries", n: int = 15) -> pd.DataFrame:
        """Documents co-signed by two countries or institutions, grouped by community."""
        return cmp.collaboration_matrix(self, unit, n)

    def compare_periods(self, first, second, field: str = "keywords",
                        n: int = 20) -> pd.DataFrame:
        """The ranking of one field in two periods ``(first_year, last_year)``."""
        return cmp.compare_periods(self, first, second, field, n)

    def compare_groups(self, first: Dict[str, Any], second: Dict[str, Any],
                       field: str = "keywords", n: int = 20) -> pd.DataFrame:
        """The ranking of one field in two groups of documents, each given by the
        arguments of `filter` (``{"countries": ["Morocco"]}``)."""
        return cmp.compare_groups(self, first, second, field, n)

    def org_hierarchy(self, n: int = 20, min_documents: int = 1) -> pd.DataFrame:
        """Organisation -> internal units hierarchy, with the share of each."""
        return prod.org_hierarchy(self, n, min_documents)

    def top_keywords(self, n: int = 30, kind: str = "author") -> pd.DataFrame:
        """The `n` most frequent keywords: keyword, documents. `kind` is
        "author" (author keywords) or "index" (keywords added by the database)."""
        self._warn_unmerged_keywords(n, kind)
        return prod.top_keywords(self, n, kind)

    def language_breakdown(self) -> Dict[str, int]:
        """Documents per language of writing."""
        return L.language_breakdown(self.documents)

    def keywords_set_aside(self) -> pd.DataFrame:
        """The author keywords left out of the analyses: written in another
        language than English."""
        return L.set_aside_keywords(self.documents)

    def documents_without_english_keywords(self) -> pd.DataFrame:
        """The documents whose author keywords were all in another language:
        the keyword analyses see none of them."""
        return L.documents_without_english_keywords(self.documents, self.keywords)

    def document_types(self) -> pd.DataFrame:
        """Documents per type (Article, Review, Conference Paper…): doc_type,
        documents, share in percent."""
        return prod.document_types(self)

    def document_languages(self) -> pd.DataFrame:
        """Documents per language of writing (language, documents, share)."""
        return prod.document_languages(self)

    # Impact

    def impact(self) -> Dict[str, Any]:
        """Impact indices of the corpus: h, g, i10, mean citations."""
        return imp.corpus_impact(self)

    def authors_impact(self, n: Optional[int] = 20,
                       min_documents: int = 1) -> pd.DataFrame:
        """Authors ranked by h-index, with g-index and first authorships."""
        return imp.authors_impact(self, n, min_documents)

    def institutions_impact(self, n: Optional[int] = 20,
                            level: str = "parent") -> pd.DataFrame:
        """h and g indices per organisation. `level`: "parent"/"subparent"."""
        return imp.institutions_impact(self, n, level)

    def top_cited_share(self, unit: str = "countries", share: float = 0.10,
                        n: Optional[int] = 20, min_documents: int = 5) -> pd.DataFrame:
        """Share of each actor's documents among the 10 % (``share``) most
        cited of their year and type, ties at the threshold shared; and that
        share over the corpus's own. `unit`: "authors", "institutions",
        "countries" or "sources"."""
        return imp.top_cited_share(self, unit, share, n, min_documents)

    # Bibliometric laws
    # Each returns the observed distribution and the theoretical fit.

    def lotka(self, n_boot: int = 500, seed: int = 1) -> Dict[str, Any]:
        """Author productivity: how many authors published x times. ``n_boot``:
        samples of the parametric bootstrap that tests the fitted law (0: none)."""
        return lw.lotka(self, n_boot, seed)

    def bradford(self, zones: int = 3) -> Dict[str, Any]:
        """Which journals form the core of the field (Bradford's law).

        The sources are ranked by documents and cut into ``zones`` groups that each hold
        about the same number of documents: zone 1 is the few journals that publish a third
        of the corpus, zone 3 the many that publish one paper each. Returns
        ``{"table": one row per source with its zone, "zones": sources and documents per
        zone, "multiplier": float}``; under the law, each zone needs about ``multiplier``
        times the sources of the zone before it.

        >>> b = corpus.bradford()
        >>> b["zones"]                                   # the core: zone 1
        >>> b["table"].query("zone == 1")["source"]      # its journals
        """
        return lw.bradford(self, zones)

    def zipf(self, n: Optional[int] = 100, kind: str = "author") -> Dict[str, Any]:
        """Frequency of keywords as a function of their rank."""
        return lw.zipf(self, n, kind)

    # Networks
    # Return {"nodes": [...], "edges": [...]}.

    def co_citation(self, top_n: int = 50, min_weight: int = 2) -> Dict[str, Any]:
        """Intellectual foundations: references cited together."""
        return nets.co_citation(self, top_n, min_weight)

    def co_word(self, top_n: int = 50, min_weight: int = 2,
                kind: str = "author",
                exclude: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """Thematic structure: keywords appearing together. ``exclude``: the
        keywords left out (see `without_keywords`)."""
        self._warn_unmerged_keywords(top_n, kind)
        corpus = self.without_keywords(exclude) if exclude else self
        return nets.co_word(corpus, top_n, min_weight, kind)

    def co_citation_authors(self, top_n: int = 50,
                            min_weight: int = 2) -> Dict[str, Any]:
        """Author co-citation: the schools of thought drawn on."""
        return nets.co_citation_authors(self, top_n, min_weight)

    def co_authorship(self, top_n: int = 50, min_weight: int = 1) -> Dict[str, Any]:
        """Collaborations between authors."""
        return nets.co_authorship(self, top_n, min_weight)

    def co_institution(self, top_n: int = 50, min_weight: int = 1,
                       level: str = "parent") -> Dict[str, Any]:
        """Collaborations between organisations (parent or internal unit)."""
        return nets.co_institution(self, top_n, min_weight, level)

    def co_country(self, top_n: int = 50, min_weight: int = 1) -> Dict[str, Any]:
        """Collaborations between countries."""
        return nets.co_country(self, top_n, min_weight)

    def bibliographic_coupling(self, top_n: int = 50, min_weight: int = 2,
                               select: str = "citations",
                               exclude_reviews: bool = False) -> Dict[str, Any]:
        """Documents sharing references. ``select``: the most cited documents
        (default), by total link strength or by number of references;
        ``exclude_reviews``: literature reviews left out."""
        return nets.bibliographic_coupling(self, top_n, min_weight, select, exclude_reviews)

    # Main information and thematic analysis

    def main_information(self) -> Dict[str, Any]:
        """Main information about the corpus (growth, collaboration, age...)."""
        return ov.main_information(self)

    def source_coverage(self) -> Dict[str, Any]:
        """Documents and authors found in Scopus, in Web of Science, in both, in one only; empty
        for a corpus of one database."""
        return ov.source_coverage(self)

    def most_cited_documents(self, n: int = 20) -> pd.DataFrame:
        """Most cited documents, with citations relative to age."""
        return ov.most_cited_documents(self, n)

    def most_cited_references(self, n: int = 20) -> pd.DataFrame:
        """References most cited by the corpus (local impact)."""
        return ov.most_cited_references(self, n)

    def trend_topics(self, n: Optional[int] = 25, min_documents: int = 2,
                     kind: str = "author", per_year: Optional[int] = None,
                     exclude: Optional[Iterable[str]] = None) -> pd.DataFrame:
        """Topics and their position in time (median and quartiles).

        The terms shown are the most frequent of every median year: ``n`` in
        all, or ``per_year`` per year. ``exclude``: keywords left out."""
        return th.trend_topics(self, n, min_documents, kind, per_year, exclude)

    def thematic_map(self, top_n: int = 100, min_weight: int = 2,
                     kind: str = "author",
                     exclude: Optional[Iterable[str]] = None,
                     resolution: float = 1.0, algorithm: str = "louvain") -> Dict[str, Any]:
        """Callon's strategic map: centrality × density. ``exclude``: keywords
        left out before the clusters are formed (the query's terms). The
        themes are the communities of the co-word network (same detection,
        `resolution` and `algorithm` included)."""
        self._warn_unmerged_keywords(top_n, kind)
        return th.thematic_map(self, top_n, min_weight, kind=kind, exclude=exclude,
                               resolution=resolution, algorithm=algorithm)

    # Who works on what: the themes of the thematic map (same options) and the
    # keywords of each source, author, institution or country.

    def document_themes(self, top_n: int = 100, min_weight: int = 2, kind: str = "author",
                        exclude: Optional[Iterable[str]] = None,
                        resolution: float = 1.0, algorithm: str = "louvain") -> pd.DataFrame:
        """Each document's themes on the thematic map, with how many of its
        keywords fall in each."""
        return prof.document_themes(self, top_n, min_weight, kind, exclude, resolution,
                                     algorithm)

    def thematic_profile(self, unit: str = "sources", n: Optional[int] = 15,
                         top_n: int = 100, min_weight: int = 2, kind: str = "author",
                         exclude: Optional[Iterable[str]] = None,
                         resolution: float = 1.0, algorithm: str = "louvain") -> pd.DataFrame:
        """The themes of the ``n`` most productive sources, authors, institutions or
        countries (``unit``): the share of their documents in each theme of the
        thematic map, "no theme" included, adding up to 100."""
        return prof.thematic_profile(self, unit, n, top_n, min_weight, kind, exclude,
                                     resolution, algorithm)

    def theme_leaders(self, unit: str = "sources", per_theme: Optional[int] = 5,
                      top_n: int = 100, min_weight: int = 2, kind: str = "author",
                      exclude: Optional[Iterable[str]] = None,
                      resolution: float = 1.0, algorithm: str = "louvain") -> pd.DataFrame:
        """Who works on each theme of the thematic map: its ``per_theme`` sources,
        authors, institutions or countries with the most documents."""
        return prof.theme_leaders(self, unit, per_theme, top_n, min_weight, kind, exclude,
                                  resolution, algorithm)

    def theme_timeline(self, top_n: int = 100, min_weight: int = 2, kind: str = "author",
                       exclude: Optional[Iterable[str]] = None, resolution: float = 1.0,
                       algorithm: str = "louvain") -> pd.DataFrame:
        """Each theme of the thematic map, year by year: its documents, its
        share of the year, and its mean year."""
        return prof.theme_timeline(self, top_n, min_weight, kind, exclude, resolution,
                                   algorithm)

    def keyword_profile(self, unit: str = "sources", n: Optional[int] = 15,
                        per_unit: Optional[int] = 5, kind: str = "author",
                        exclude: Optional[Iterable[str]] = None) -> pd.DataFrame:
        """The most frequent author keywords of the ``n`` most productive sources,
        authors, institutions or countries (``unit``)."""
        return prof.keyword_profile(self, unit, n, per_unit, kind, exclude)

    # Growth

    # Growth figures leave articles in press out (dated to the next year);
    # ``in_press=True`` counts them.

    def cagr(self, in_press: bool = False, last_year: Optional[int] = None) -> Optional[float]:
        """Compound annual growth (%), articles in press left out, up to the last
        complete year (detected, or ``last_year``)."""
        return gr.cagr(self, in_press, last_year)

    def agr(self, in_press: bool = False, last_year: Optional[int] = None) -> pd.DataFrame:
        """Simple annual growth, year by year (%); no rate for the isolated
        first years and the unfinished last ones."""
        return gr.agr(self, in_press, last_year)

    def rgr_doubling_time(self, in_press: bool = False,
                          last_year: Optional[int] = None) -> pd.DataFrame:
        """Relative growth rate and doubling time, per year; none for the
        isolated first years and the unfinished last ones."""
        return gr.rgr_doubling_time(self, in_press, last_year)

    def growth_summary(self, in_press: bool = False,
                       last_year: Optional[int] = None) -> Dict[str, Any]:
        """CAGR, median and mean AGR, mean RGR, mean doubling time, up to the
        last complete year: detected (a last year under a quarter of the year
        before), or chosen with ``last_year``."""
        return gr.growth_summary(self, in_press, last_year)

    def trend_forecast(self, horizon: int = 5, model: str = "linear",
                       in_press: bool = False,
                       last_year: Optional[int] = None) -> Dict[str, Any]:
        """Least-squares trend and projection of the coming years; fitted up to
        ``last_year`` when it is given."""
        return gr.trend_forecast(self, horizon, model, in_press, last_year)

    def trend_test(self, in_press: bool = False,
                   last_year: Optional[int] = None) -> Dict[str, Any]:
        """Mann-Kendall test of a monotonic trend in the yearly production,
        and Sen's slope, over the complete years."""
        return gr.trend_test(self, in_press, last_year)

    def growth_models(self, in_press: bool = False,
                      last_year: Optional[int] = None) -> Dict[str, Any]:
        """Linear, exponential, logistic and Gompertz laws fitted to the
        cumulative production, compared by R² and AIC; ceiling and inflection
        year of the two saturating laws."""
        return gr.growth_models(self, in_press, last_year)

    def cochran_sample_size(self, confidence: float = 0.95,
                            margin: float = 0.05,
                            proportion: float = 0.5) -> Dict[str, Any]:
        """Representative sample size of the corpus (Cochran)."""
        return gr.cochran_sample_size(self, confidence, margin, proportion)

    # Collaboration

    def collaboration_indicators(self) -> Dict[str, Any]:
        """Degree of collaboration, CI, CC, MCC, AAPP."""
        return collab.collaboration_indicators(self)

    def collaboration_over_time(self) -> pd.DataFrame:
        """Per publication year: authors per document, degree of collaboration,
        collaboration coefficient, international documents and share."""
        return collab.collaboration_over_time(self)

    def funders(self, n: Optional[int] = 20) -> pd.DataFrame:
        """Funders named in Funding Details, by documents: share of the corpus,
        citations, citations per document, first and last year."""
        return fund.funders(self, n)

    def topic_model(self, k: int = 6, field: str = "both", n_terms: int = 10,
                    min_documents: int = 3, max_share: float = 50.0,
                    max_terms: int = 2000, iterations: int = 300,
                    extra_stopwords: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """Topics by non-negative matrix factorisation of titles and abstracts,
        deterministic: topics, their terms, their main documents, by year."""
        return nmf.topic_model(self, k, field, n_terms, min_documents, max_share,
                               max_terms, iterations, extra_stopwords)

    def funding_summary(self) -> Dict[str, Any]:
        """Funded documents and their share, distinct funders, citations per
        funded and unfunded document, funded share by year."""
        return fund.funding_summary(self)

    def affiliation_profile(self) -> Dict[str, Any]:
        """How many articles with a single affiliation, with two, with more; how
        many signed by a single author; how many authors with several
        affiliations."""
        from ..metrics import affiliation_profile as prof
        return prof.affiliation_profile(self)

    def documents_by_affiliation_count(self) -> pd.DataFrame:
        """Distribution of documents by number of distinct affiliations."""
        from ..metrics import affiliation_profile as prof
        return prof.documents_by_affiliation_count(self)

    def authors_by_affiliation_count(self, n: Optional[int] = 20) -> pd.DataFrame:
        """Authors affiliated with several institutions, and those carrying several
        on the same article (declared double affiliation)."""
        from ..metrics import affiliation_profile as prof
        return prof.authors_by_affiliation_count(self, n)

    def authorship_pattern(self) -> pd.DataFrame:
        """Distribution of documents by number of authors."""
        return collab.authorship_pattern(self)

    def cai(self, block_years: int = 5) -> pd.DataFrame:
        """Co-authorship index per period (100 = corpus average)."""
        return collab.cai(self, block_years)

    def authorship_groups(self) -> pd.DataFrame:
        """Documents by number of authors: 1, 2, 3, 4+."""
        return collab.authorship_groups(self)

    def price_law(self) -> Dict[str, Any]:
        """Price's law: does the core of authors produce half?"""
        return collab.price_law(self)

    def country_map(self) -> pd.DataFrame:
        """Production per country + international collaboration rate."""
        return nets.country_map(self)

    # Data quality

    def indicator_readiness(self) -> pd.DataFrame:
        """Which analysis is reliable on this corpus, and with what coverage."""
        return qual.indicator_readiness(self)

    def field_completeness(self) -> pd.DataFrame:
        """Fill rate of every field, and what it conditions."""
        return qual.field_completeness(self)

    def table_completeness(self) -> pd.DataFrame:
        """Fill rate of the linked tables: authors, affiliations, references."""
        return qual.table_completeness(self)

    def duplicates(self) -> pd.DataFrame:
        """Probable duplicates, by DOI then by normalised title."""
        return qual.duplicates(self)

    def anomalies(self) -> pd.DataFrame:
        """Inconsistencies that distort the indicators without raising an error."""
        return qual.anomalies(self)

    def quality_summary(self) -> Dict[str, Any]:
        """How many analyses are fully usable."""
        return qual.quality_summary(self)

    # Corpus profile

    def price_index(self, window: int = 5) -> Dict[str, Any]:
        """Price index: share of references less than five years old."""
        return ag.price_index(self, window)

    def price_index_by_year(self, window: int = 5) -> pd.DataFrame:
        """Price index year by year."""
        return ag.price_index_by_year(self, window)

    def reference_age_distribution(self, max_age: int = 40) -> pd.DataFrame:
        """Distribution of reference ages, with cumulative share."""
        return ag.reference_age_distribution(self, max_age)

    def concentration(self, unit: str = "authors") -> Dict[str, Any]:
        """Gini, CR4, CR10 and Lorenz curve for one dimension."""
        return conc.concentration(self, unit)

    def concentration_summary(self) -> pd.DataFrame:
        """Compared concentration of all the dimensions."""
        return conc.concentration_summary(self)

    def self_citation_summary(self) -> pd.DataFrame:
        """Self-citation rate at the three levels."""
        return selfc.self_citation_summary(self)

    def authors_self_citation(self, n: Optional[int] = 20) -> pd.DataFrame:
        """Self-citation per author."""
        return selfc.authors_self_citation(self, n)

    # Open access

    def access_status(self) -> pd.DataFrame:
        """Open / not reported documents, according to the imported file."""
        return acc.access_status(self)

    def access_routes(self) -> pd.DataFrame:
        """Open access routes: gold, hybrid, bronze, green."""
        return acc.access_routes(self)

    def access_over_time(self) -> pd.DataFrame:
        """Yearly evolution of the open access share."""
        return acc.access_over_time(self)

    def access_summary(self) -> Dict[str, Any]:
        """The two open access sources, and what separates them."""
        return acc.access_summary(self)

    # Interdisciplinarity

    def subject_areas(self) -> pd.DataFrame:
        """Subject areas of the corpus, according to the journals."""
        return scim.subject_areas(self)

    def subject_categories(self, n: Optional[int] = 25) -> pd.DataFrame:
        """Fine-grained categories, with their best quartile."""
        return scim.subject_categories(self, n)

    def interdisciplinarity(self) -> Dict[str, Any]:
        """Disciplinary diversity: Shannon, Simpson, evenness."""
        return scim.interdisciplinarity(self)

    def journal_open_access(self) -> pd.DataFrame:
        """Documents by the access of their journal (a property of the venue)."""
        return scim.journal_open_access(self)

    # SCImago

    def scimago_sources(self, path: Optional[Any] = None) -> pd.DataFrame:
        """Journals of the corpus enriched by SCImago (SJR, quartile, publisher...)."""
        return scim.enrich_sources(self, path)

    def quartile_distribution(self, path: Optional[Any] = None,
                              editions: Optional[Any] = None) -> pd.DataFrame:
        """Documents distributed by the SCImago quartile of their journal.
        ``editions`` (a folder of SCImago's yearly files, or {year: file}):
        the quartile of the year of publication instead of one edition for
        every year."""
        return scim.quartile_distribution(self, path, editions)

    def quartile_over_time(self, path: Optional[Any] = None,
                           editions: Optional[Any] = None) -> pd.DataFrame:
        """Yearly evolution of the publication profile by quartile; with
        ``editions``, each year read in its own SCImago edition."""
        return scim.quartile_over_time(self, path, editions)

    def document_quartiles(self, editions: Any) -> pd.DataFrame:
        """The quartile of each document's journal the year it was published,
        from SCImago's yearly files (a folder, or {year: file})."""
        return scim.document_quartiles(self, editions)

    def scimago_coverage(self, path: Optional[Any] = None) -> Dict[str, Any]:
        """Share of the corpus actually matched to the reference table."""
        return scim.scimago_coverage(self, path)

    # Cities

    def top_cities(self, n: Optional[int] = 20) -> pd.DataFrame:
        """Cities by number of documents."""
        return cit.top_cities(self, n)

    def cities_impact(self, n: Optional[int] = 20,
                      min_documents: int = 1) -> pd.DataFrame:
        """h, g, m indices per city."""
        return cit.cities_impact(self, n, min_documents)

    def collaboration_scale(self) -> pd.DataFrame:
        """Geographic scope: local, national, international."""
        return cit.collaboration_scale(self)

    def cities_over_time(self, n: int = 8) -> pd.DataFrame:
        """Yearly and cumulative production of the main cities."""
        return cit.cities_over_time(self, n)

    def city_hierarchy(self, n: Optional[int] = 40) -> pd.DataFrame:
        """Country → city → institutions."""
        return cit.city_hierarchy(self, n)

    def co_city(self, top_n: int = 50, min_weight: int = 1) -> Dict[str, Any]:
        """Collaboration between cities, each link marked national/international."""
        return nets.co_city(self, top_n, min_weight)

    def first_author_countries(self, n: Optional[int] = 20) -> pd.DataFrame:
        """Documents by country of the first author, with SCP / MCP."""
        return ctry.first_author_countries(self, n)

    def corresponding_author_countries(self, n: Optional[int] = 20) -> pd.DataFrame:
        """Documents by country of the corresponding author ("Correspondence
        Address"), with SCP / MCP; ``first_author_fallback`` counts the
        documents read by their first author, for want of an address."""
        return ctry.corresponding_author_countries(self, n)

    # Local citations

    def citation_pairs(self) -> pd.DataFrame:
        """Citation links internal to the corpus (citing -> cited)."""
        return loc.citation_pairs(self)

    def local_citations(self) -> pd.DataFrame:
        """Citations received from within the corpus, per document."""
        return loc.local_citations(self)

    def most_local_cited_documents(self, n: Optional[int] = 20) -> pd.DataFrame:
        """Documents most cited by the corpus itself."""
        return loc.most_local_cited_documents(self, n)

    def most_local_cited_authors(self, n: Optional[int] = 20) -> pd.DataFrame:
        """Authors most cited from within the corpus."""
        return loc.most_local_cited_authors(self, n)

    def most_local_cited_sources(self, n: Optional[int] = 20) -> pd.DataFrame:
        """Journals most cited from within the corpus."""
        return loc.most_local_cited_sources(self, n)

    def sleeping_beauties(self, n: Optional[int] = 20,
                          min_citations: int = 5) -> pd.DataFrame:
        """Documents recognised late within the corpus, by beauty coefficient,
        with their awakening and peak years (local citations)."""
        return cstr.sleeping_beauties(self, n, min_citations)

    def disruption(self, n: Optional[int] = 20, min_citations: int = 3) -> pd.DataFrame:
        """Disruption index (CD) of the documents, on the local citations:
        1 when the field cites them in place of their sources."""
        return cstr.disruption(self, n, min_citations)

    def main_path(self) -> Dict[str, Any]:
        """The main path of the local citation network, by search path count."""
        return cstr.main_path(self)

    def historiograph(self, n: int = 25) -> Dict[str, Any]:
        """Garfield's historiograph: the lineage of the key works."""
        return loc.historiograph(self, n)

    # Journals

    def sources_impact(self, n: Optional[int] = 20,
                       min_documents: int = 1) -> pd.DataFrame:
        """Ranking of journals: h, g, m, citations."""
        return src.sources_impact(self, n, min_documents)

    def sources_over_time(self, n: int = 8) -> pd.DataFrame:
        """Yearly and cumulative production of the main journals."""
        return src.sources_over_time(self, n)

    # Timelines

    def authors_over_time(self, n: int = 12) -> pd.DataFrame:
        """Yearly production of the main authors."""
        return tl.authors_over_time(self, n)

    def word_dynamics(self, n: int = 10, kind: str = "author") -> pd.DataFrame:
        """Cumulative occurrences of the main terms, year by year."""
        return tl.word_dynamics(self, n, kind)

    def average_citations_per_year(self) -> pd.DataFrame:
        """Mean citations per article by publication year."""
        return tl.average_citations_per_year(self)

    def reference_spectroscopy(self) -> pd.DataFrame:
        """RPYS: reference years and deviation from the rolling median."""
        return spec.reference_spectroscopy(self)

    # Conceptual structure

    def conceptual_structure(self, method: str = "CA", kind: str = "author",
                             top_n: int = 50, min_documents: int = 2,
                             n_clusters: Optional[int] = None) -> Dict[str, Any]:
        """Factorial map of the keywords (CA or MDS) with clustering."""
        return fac.conceptual_structure(self, method, kind, top_n,
                                        min_documents, n_clusters)

    def thematic_evolution(self, cuts: Optional[Sequence[int]] = None,
                           n_periods: int = 3, top_n: int = 60,
                           min_weight: int = 2,
                           kind: str = "author",
                           exclude: Optional[Iterable[str]] = None,
                           resolution: float = 1.0,
                           algorithm: str = "louvain") -> Dict[str, Any]:
        """Thematic flows between successive periods.

        ``cuts``: the last year of every period but the last one;
        ``cuts=(2012, 2019)`` on a 2006-2026 corpus gives 2006-2012,
        2013-2019, 2020-2026. Without it, ``n_periods`` periods of comparable
        size. ``exclude``: keywords left out (the query's terms)."""
        corpus = self.without_keywords(exclude) if exclude else self
        return evo.thematic_evolution(corpus, cuts, n_periods, top_n,
                                      min_weight, kind=kind, resolution=resolution,
                                      algorithm=algorithm)

    def clustering_by_coupling(self, top_n: int = 100, min_weight: int = 3,
                               impact: str = "local",
                               select: str = "citations",
                               exclude_reviews: bool = False) -> Dict[str, Any]:
        """Clusters of coupled documents: centrality × impact. `select`,
        `exclude_reviews`: which documents are coupled (see
        `bibliographic_coupling`)."""
        return clus.clustering_by_coupling(self, top_n, min_weight, impact=impact,
                                           select=select, exclude_reviews=exclude_reviews)

    # Network measures

    def network_metrics(self, graph: Dict[str, Any],
                        overlay_unit: Optional[str] = None,
                        level: str = "parent",
                        resolution: float = 1.0,
                        kind: str = "author",
                        algorithm: str = "louvain",
                        overlay_score: str = "year") -> Dict[str, Any]:
        """Centralities, communities and overlay of a network.

        `resolution` sets the granularity of Louvain and Leiden: above 1, more and smaller
        groups. `algorithm`: "louvain", "leiden", "walktrap" or "infomap". `overlay_score`:
        "year" (mean year), "citations" (mean citations per document) or
        "normalized_citations" (mean citations relative to their year), over the
        documents of each node of the `overlay_unit`.
        """
        overlay = (netan.overlay_values(self, overlay_unit, overlay_score, level, kind)
                   if overlay_unit else None)
        out = netan.annotate(graph, overlay=overlay, resolution=resolution,
                             algorithm=algorithm, overlay_score=overlay_score)
        netan.warn_single_community(out, algorithm)
        return out

    @staticmethod
    def network_summary(graph: Dict[str, Any]) -> Dict[str, Any]:
        """Density, transitivity, components, modularity of a network."""
        return netan.graph_summary(graph)

    @staticmethod
    def network_layout(graph: Dict[str, Any], method: str = "mds") -> Dict[str, list]:
        """Deterministic 2D coordinates of the nodes: ``"mds"`` (MDS on the shortest
        paths) or ``"vos"`` (VOS mapping, van Eck and Waltman 2007)."""
        return netan.layout(graph, method)

    @staticmethod
    def attach_layout(graph: Dict[str, Any], method: str = "mds") -> Dict[str, Any]:
        """The network with ``x``/``y`` on each node: the positions the interface
        draws, and those of `render_network`."""
        return netan.attach_layout(graph, method)

    @staticmethod
    def label_layout(graph: Dict[str, Any], coords: Optional[Dict[str, list]] = None,
                     limit: Optional[int] = None, chars: int = 28,
                     font_size: float = 11.0) -> Dict[str, Optional[str]]:
        """Where each node's name goes ("right", "left", "top", "bottom" or None) so that
        no name covers another name or another node (see `networks.analysis.label_layout`)."""
        return netan.label_layout(graph, coords, limit, chars, font_size)

    @staticmethod
    def attach_labels(graph: Dict[str, Any], limit: Optional[int] = None,
                      chars: int = 28) -> Dict[str, Any]:
        """The network whose nodes carry ``label_position`` (`label_layout`)."""
        return netan.attach_labels(graph, limit, chars)

    @staticmethod
    def network_density(graph: Dict[str, Any], size: int = 48,
                        layout: str = "mds") -> Dict[str, Any]:
        """Density map of the network, on its `layout` placement ("mds" or "vos")."""
        return netan.density_grid(graph, netan.layout(graph, layout), size=size)

    def citation_network(self, unit: str = "sources", top_n: int = 40,
                         min_weight: int = 1, level: str = "parent") -> Dict[str, Any]:
        """Direct citation network (directed), aggregated to the requested unit."""
        return loc.citation_network(self, unit, top_n, min_weight, level)

    # Text mining

    def top_terms(self, field: str = "abstract", ngram: int = 1,
                  n: Optional[int] = 50, min_documents: int = 2,
                  extra_stopwords: Optional[Iterable[str]] = None,
                  stopwords: Optional[Iterable[str]] = None,
                  method: str = "ngram") -> pd.DataFrame:
        """Most frequent terms of titles or abstracts. ``extra_stopwords`` adds
        to the stop list; ``stopwords`` replaces it (the default list is
        `bibliominer_analysis.metrics.text.STOPWORDS`). ``method`` is ``"ngram"``,
        ``"rake"`` or ``"yake"`` (`bibliominer_analysis.metrics.text`)."""
        return txt.top_terms(self, field, ngram, n, min_documents, extra_stopwords,
                             stopwords, method)

    def text_co_occurrence(self, field: str = "abstract", ngram: int = 2,
                           top_n: int = 50, min_weight: int = 2,
                           min_documents: int = 2,
                           extra_stopwords: Optional[Iterable[str]] = None,
                           stopwords: Optional[Iterable[str]] = None,
                           method: str = "ngram") -> Dict[str, Any]:
        """Co-occurrence network of the text terms (stop words and method: see
        `top_terms`)."""
        return txt.text_co_occurrence(self, field, ngram, top_n, min_weight,
                                      min_documents, extra_stopwords, stopwords, method)

    def text_trend(self, field: str = "abstract", ngram: int = 2, n: int = 20,
                   min_documents: int = 2,
                   extra_stopwords: Optional[Iterable[str]] = None,
                   stopwords: Optional[Iterable[str]] = None,
                   method: str = "ngram") -> pd.DataFrame:
        """Position in time of the text terms (stop words and method: see `top_terms`)."""
        return txt.text_trend(self, field, ngram, n, min_documents, extra_stopwords,
                              stopwords, method)

    def topic_dendrogram(self, kind: str = "author", top_n: int = 40,
                         min_documents: int = 2,
                         max_clusters: int = 6) -> Dict[str, Any]:
        """Hierarchical tree of the terms, cut into groups."""
        return fac.topic_dendrogram(self, kind, top_n, min_documents, max_clusters)

    # Additional impact

    def countries_impact(self, n: Optional[int] = 20,
                         min_documents: int = 1) -> pd.DataFrame:
        """h, g, m indices per country."""
        return ctry.countries_impact(self, n, min_documents)

    def normalized_citations(self) -> pd.DataFrame:
        """Citations relative to the mean of their publication year."""
        return imp.normalized_citations(self)

    # What the interface displays
    # Each method is what a card shows, for the same options (`views.py`).

    def document_list(self, n: Optional[int] = 100, sort: str = "citations") -> pd.DataFrame:
        """The documents: title, first author, year, source, type, global and local
        citations, DOI. `sort`: citations, year, title."""
        return vw.document_list(self, n, sort)

    def most_normalized_documents(self, n: Optional[int] = 25) -> pd.DataFrame:
        """Documents ranked by citations normalised by year."""
        return vw.most_normalized_documents(self, n)

    def network(self, unit: str = "authors", top_n: int = 50, min_weight: int = 1,
                normalization: str = "none", overlay: bool = False,
                kind: str = "author", level: str = "parent",
                resolution: float = 1.0,
                exclude: Optional[Iterable[str]] = None,
                select: str = "citations",
                exclude_reviews: bool = False,
                algorithm: str = "louvain",
                overlay_score: str = "year",
                counting: str = "full") -> Dict[str, Any]:
        """The "Network lab" network, measured: `unit` among authors, keywords,
        institutions, countries, references, cited-authors, coupling;
        `normalization` among none, association, jaccard, salton, inclusion,
        equivalence. `exclude`: keywords left out (see `without_keywords`);
        `select`, `exclude_reviews`: which documents a coupling network keeps
        (see `bibliographic_coupling`); `algorithm`: the community detection
        (see `network_metrics`); `counting`: "full" or "fractional" (a document
        with n items gives each pair 1/(n - 1)), not for coupling."""
        if unit == "keywords":
            self._warn_unmerged_keywords(top_n, kind)
        return vw.network(self, unit, top_n, min_weight, normalization, overlay,
                          kind, level, resolution, exclude, select, exclude_reviews,
                          algorithm, overlay_score, counting)

    def density_map(self, unit: str = "keywords", top_n: int = 50, min_weight: int = 1,
                    size: int = 48, kind: str = "author",
                    level: str = "parent",
                    exclude: Optional[Iterable[str]] = None,
                    layout: str = "mds", counting: str = "full") -> Dict[str, Any]:
        """The density map of a "Network lab" network, on its `layout` placement;
        `counting` as in `network`."""
        return vw.density_map(self, unit, top_n, min_weight, size, kind, level, exclude,
                              layout, counting)

    @staticmethod
    def write_network(graph: Dict[str, Any], path: Any, fmt: Optional[str] = None,
                      directed: Optional[bool] = None) -> bytes:
        """Writes a network as GraphML or GEXF (from the extension of ``path``,
        or ``fmt``). Every node keeps its label, weight, community, centralities and
        position on the package's map; every link its weight. Returns the bytes."""
        from ..networks.export import write_network
        return write_network(graph, path, fmt=fmt, directed=directed)

    def export_network(self, path: Any, unit: str = "keywords", top_n: int = 50,
                       min_weight: int = 1, normalization: str = "none",
                       kind: str = "author", level: str = "parent",
                       resolution: float = 1.0,
                       exclude: Optional[Iterable[str]] = None,
                       fmt: Optional[str] = None, counting: str = "full") -> bytes:
        """The "Network lab" network (same options as `network`) written as
        GraphML or GEXF, with the positions of the package's map::

            >>> corpus.export_network("co_word.gexf", "keywords", exclude=["machine learning"])
        """
        graph = self.network(unit, top_n, min_weight, normalization, kind=kind,
                             level=level, resolution=resolution, exclude=exclude,
                             counting=counting)
        return self.write_network(graph, path, fmt=fmt)

    def term_network(self, field: str = "abstract", ngram: int = 2, top_n: int = 40,
                     min_weight: int = 2, min_documents: int = 2,
                     normalization: str = "none",
                     stopwords: Optional[Iterable[str]] = None,
                     base_stopwords: Optional[Iterable[str]] = None,
                     method: str = "ngram",
                     algorithm: str = "louvain") -> Dict[str, Any]:
        """The network of the text terms, measured (Text mining page).
        `stopwords` adds to the stop list, `base_stopwords` replaces it; `method`: "ngram",
        "rake" or "yake"; `algorithm`: the community detection."""
        return vw.term_network(self, field, ngram, top_n, min_weight, min_documents,
                               normalization, stopwords, base_stopwords, method, algorithm)

    def citation_graph(self, unit: str = "sources", top_n: int = 40, min_weight: int = 1,
                       level: str = "parent") -> Dict[str, Any]:
        """The direct citation network, measured (Citation network page)."""
        return vw.citation_graph(self, unit, top_n, min_weight, level)

    def citation_balance(self, unit: str = "sources", top_n: int = 40,
                         min_weight: int = 1, level: str = "parent") -> pd.DataFrame:
        """Citations received minus given, per entity of the citation network."""
        return vw.citation_balance(self, unit, top_n, min_weight, level)

    # The interface's figures

    @staticmethod
    def figure_catalog() -> pd.DataFrame:
        """All the figures of the interface: name, title, page, section, options
        (with their on-screen value) and the method that carries the data."""
        from ..figures.catalog import catalog_table
        return catalog_table()

    def figure_spec(self, name: str, **options: Any):
        """The description (`FigureSpec`) of a simple figure of the interface (bars,
        lines, scatter), to be modified before `render_figure`."""
        from ..figures.catalog import figure_spec
        return figure_spec(self, name, **options)

    def figure(self, name: str, fmt: Optional[str] = None, path: Optional[Any] = None,
               dpi: int = 300, style: Optional[Dict[str, Any]] = None,
               width: Any = None, **options: Any) -> bytes:
        """A figure of the interface, as an image (PNG, SVG, PDF or JPG).

        ``name``: the one from `figure_catalog()` (``top-authors``,
        ``collaboration-map``...). The default options are those of the screen;
        ``n=10`` for a top 10, and `filter` for a period:

            >>> corpus.filter(years=(2023, 2025)).figure(
            ...     "top-authors", n=10, path="top_authors.svg")

        With ``path``, the image is also written; its extension chooses the
        format. PNG at 300 dpi by default, vector SVG. ``style`` dresses the
        figure like the interface's export dialog:

            >>> corpus.figure("documents-per-year", path="production.png",
            ...               style={"kind": "pie", "show_title": True,
            ...                      "subtitle": "Years 2010-2013"})

        ``width``: "single" (90 mm), "double" (190 mm) or millimetres, the
        journal's column. The figure is drawn at that width, its height in
        proportion; the fonts keep their size in points.
        """
        from ..figures.catalog import figure_bytes
        return figure_bytes(self, name, fmt=fmt, path=path, dpi=dpi, style=style,
                            width=width, **options)


def _keep_matching_actors(tables: Dict[str, pd.DataFrame], countries, cities,
                          institutions) -> None:
    """`filter(actors_only=True)`: in `tables`, only the affiliations matching every
    one of `countries`, `cities` and `institutions` given, the author links to them,
    and the authors who sign from at least one of them."""
    aff = tables["affiliations"]
    hit = pd.Series(True, index=aff.index)
    if countries:
        hit &= aff["country"].isin(_values(countries))
    if cities:
        hit &= aff["city"].isin(_values(cities))
    if institutions:
        from ..metrics.topics import institution_rows
        hit &= institution_rows(aff, institutions)
    kept = aff[hit].reset_index(drop=True)
    keys = kept[["eid", "aff_pos"]].drop_duplicates()
    links = tables["author_affiliations"].merge(keys, on=["eid", "aff_pos"], how="inner")
    signers = links[["eid", "position"]].drop_duplicates()
    tables["affiliations"] = kept
    tables["author_affiliations"] = links.reset_index(drop=True)
    tables["authors"] = tables["authors"].merge(signers, on=["eid", "position"],
                                                how="inner").reset_index(drop=True)
