# Changelog

## Unreleased

* `funders()`, `funding_summary()` and their figures no longer fail with pandas 3
  (a funder without acronym read as a missing value).

## 0.2.1 (2026-12-15)

* Two new filters in `Corpus.filter`: `funded` (documents with Funding Details or
  Funding Texts filled, or the others) and `collaboration` ("single",
  "national", "international").
* New indicators: `trend_test()` (Mann-Kendall with Sen's slope) and
  `growth_models()` (linear, exponential, logistic and Gompertz fits); the
  Herfindahl-Hirschman index and its equivalent number of entities in
  `concentration()`; hI, hm, hc, A, R and AR indices beside h, g and m;
  `specialization()` (revealed specialisation index, from -1 to 1);
  Rao-Stirling diversity in `interdisciplinarity()`; `top_cited_share()`;
  `collaboration_over_time()`; `theme_timeline()`.
* Citation structure: `sleeping_beauties()` (beauty coefficient and awakening
  year), `disruption()` (CD index) and `main_path()` (search path count).
* Funding: `funders()` and `funding_summary()` read the funding columns of a
  Scopus or Web of Science export.
* `topic_model()`: topics by non-negative matrix factorisation of titles,
  abstracts or both, with their top terms and documents.
* Figures: `width = "single"` (90 mm), `"double"` (190 mm) or a width in
  millimetres scales a figure to a journal column; long labels wrap or end in an
  ellipsis instead of overflowing (treemaps, box plots, bursts, heat maps,
  rankings); the outer columns of three-field and thematic-evolution plots are
  labelled outside, and a lone theme per period no longer fills the whole height.
* Bibliographic coupling: the similarity measures (Salton, inclusion, Jaccard,
  equivalence, association) divide by each document's references, not by its
  citations; Salton and inclusion stay within 1.
* Citation networks are directed (`directed` in the result, kept in GraphML and
  GEXF files); reciprocal citations add their weights instead of one replacing
  the other.
* GEXF export no longer fails on networks where some nodes have a clustering of 0.
* Documents without EID or DOI that share a title ("Preface") stay apart.
* A raw reference without "(year)" no longer swallows the next one.
* Homonymous cities in different countries stay apart ("Cambridge (United
  Kingdom)"); "C++" and "C#" are no longer merged with "C"; Scopus's
  "[No author name available]" is not counted as an author.
* Filters: a tuple of years is a range and either end can be left open, a list
  keeps those years only; a single value can be given as text
  (`countries="Germany"`); an institution qualified with its country is found by
  its plain name; a text filter on an empty corpus no longer fails.
* The mean doubling time is ln 2 over the mean RGR, so years without growth
  count; a Bradford zone filled by the journal before it is listed with no
  source instead of being left out.
* A document listed twice is counted once: same DOI (a chapter listed under two
  EIDs), or, without DOI, same title, year and authors. The most complete
  version stays; `duplicates()` says which was kept and which left out, and
  `main_information()` gives `duplicates_removed`.
* A file saved again by Excel is read: in Windows-1252 (with a warning) and
  with semicolons between columns.
* Figures: networks and density maps with nodes on a line are no longer a thin
  strip; density maps are smoothed and their labels outlined; rankings are at
  most 9 inches high; year axes keep every year; RPYS starts at the year by
  which 1 % of the references are published; at most eight lines per figure;
  legends below the plot no longer cover the axis title; SCP/MCP bars are
  stacked; the Lorenz curve is a line with its diagonal and Gini coefficient;
  quartile figures refuse to draw without a SCImago list; the country map is
  logarithmic by default; the historiograph is chronological, with arrows, and
  citation networks draw arrows; the documents citation network is drawn by
  default (threshold 1).

## 0.2.0

* First public release (0.1.0, an early preview, was withdrawn): production, impact, bibliometric laws, collaboration, local
  citations, co-citation, co-word and bibliographic coupling networks, thematic
  maps and evolution, three-field plots, documents and authors per database,
  PRISMA flow, publication-ready figures and a report, on a Scopus or Web of
  Science corpus cleaned with Bibliominer. The R package `bibliominerAnalysis`
  computes the same results, checked cell by cell against this one.
* SCImago's journal list is not shipped: its terms allow non-commercial use
  only. Download it from <https://www.scimagojr.com/journalrank.php> and run
  `install_scimago()` once.
* `Corpus.filter()` also restricts on citations (`min_citations`), the database
  a document comes from (`databases`), open access, articles in press and
  SCImago quartiles, and leaves out documents by any of its rules
  (`exclude={"countries": ["China"]}`).
* `compare_periods()` and `compare_groups()` rank one field in two periods or
  two groups of documents.
* `example_corpus()` reads the synthetic corpus shipped with the package.
* The functions that work on plain values are exported at the top level, as in
  the R package: `h_index()`, `g_index()`, `gini()`, `lorenz()`,
  `prisma_table()`, `read_thesaurus()` and the others listed in `__all__`.
