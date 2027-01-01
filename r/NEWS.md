# bibliominerAnalysis (development version)

* Every growth figure runs over the same years: the unfinished last year and
  the isolated first years (before two empty years or more, under 5 % of the
  documents) are left out of `cagr()`, the means, `trend_test()`,
  `growth_models()` and now `trend_forecast()`; `agr()` and
  `rgr_doubling_time()` give them no rate and take `last_year`. A fitted or
  projected count is never below zero.
* `normalized_citations()`: no value for an unfinished last year.
  `sleeping_beauties()`: only a positive B and an awakening three years after
  publication or later.
* Web addresses are removed from titles and abstracts before text mining; a
  keyword defining its acronym in brackets is read without it.
* Co-citation of authors: initials without dots are initials; a surname
  written alone joins the author of that surname the corpus mostly cites, or
  is left out when several share it.
* The average document age counts from the last complete year.

* Fractional counting in the co-occurrence networks, as in the Python package:
  `counting = "fractional"` in `network()`, `co_word()`, `co_citation()`,
  `co_authorship()`, `co_institution()`, `co_country()`, `co_city()` and
  `co_citation_authors()`. A document with n items gives each pair 1/(n - 1);
  `min_weight` then counts documents, kept in each link's `documents`.
* References in the newer Scopus format have their cited authors read apart
  from the title; co-citation of authors merges "Park, T." with "T. Park" and
  an initial form with the full name the corpus mostly writes (and is much
  faster on large corpora).
* `lotka()` gives a parametric bootstrap p-value (`p_value_bootstrap`,
  `n_boot`, `seed`), drawn exactly as in Python; `follows_lotka` reads it.
* `network_metrics()` warns when the algorithm finds a single community.
* Two-letter acronyms need ten agreeing definitions; `conceptual_structure()`
  refuses an unknown method; figure widths below 30 mm are refused;
  `growth_models()` returns a `message` on what it left out; the topic model
  uses the same stop words as Python.

* Units (`level = "subparent"`): one unit's name under two institutions now names two units,
  "Faculty of Sciences (University A)", in rankings, impact tables and networks; they were added
  up.
* Same results as the Python package where they had drifted apart: `concentration()` gives the
  distinct `documents` and the entity-document `assignments`; normalised network weights keep six
  significant digits (association strengths below 1e-6 no longer read 0) and fractional raw
  weights are no longer truncated; `specialization()` takes `min_documents`; the comparison
  figures name their bars after the periods or groups; a fitted growth curve below 0 is not drawn.
* Two new filters in `filter_corpus()`: `funded` (documents with Funding Details or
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
* Filters: `years = c(2020, NA)` leaves the range open, `list(2015, 2020)`
  keeps those years only; an institution qualified with its country is found by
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

# bibliominerAnalysis 0.1.0

* First release. The indicators of the Python package `bibliominer-analysis`,
  in R, checked cell by cell against the Python results: production, impact,
  bibliometric laws, collaboration, local citations, co-citation, co-word and
  bibliographic coupling networks, thematic maps and evolution, three-field
  plots, documents and authors per database (`source_coverage()`), PRISMA flow,
  publication-ready figures and a report.
* SCImago's journal list is not shipped: its terms allow non-commercial use
  only. Download it from <https://www.scimagojr.com/journalrank.php> and run
  `install_scimago()` once; the help pages' examples read a made-up table,
  `inst/extdata/scimago_example.csv`.
* `filter_corpus()` also restricts on citations (`min_citations`), the
  database a document comes from (`databases`), open access, articles in press
  and SCImago quartiles, and leaves out documents by any of its rules
  (`exclude = list(countries = "China")`).
* `compare_periods()` and `compare_groups()` rank one field in two periods or
  two groups of documents; `cross_table()` and `collaboration_matrix()` cross
  two fields or the units of a collaboration.
* `example_corpus()` reads the synthetic corpus shipped with the package; a
  "Getting started" vignette runs on it.
