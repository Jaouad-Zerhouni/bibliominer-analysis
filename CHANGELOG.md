# Changelog

## 0.2.4 (2027-01-01)

* Every growth figure runs over the same years: the unfinished last year and
  the isolated first years (cut from the rest by two empty years or more,
  under 5 % of the documents) are left out of the CAGR, the means, the trend
  test, the growth models and now the forecast; `agr()` and
  `rgr_doubling_time()` give them no rate and take `last_year`;
  `growth_summary()` lists `isolated_years`. A fitted or projected count is
  never below zero.
* `normalized_citations()`: no value for the documents of an unfinished last
  year, whose few citations ranked them first.
* `sleeping_beauties()`: only a positive B and an awakening three years after
  publication or later.
* Web addresses are removed from titles and abstracts before text mining
  ("github", "com" are no terms).
* A keyword defining its acronym in brackets is read without it ("machine
  unlearning (MU)" is "machine unlearning") in every analysis.
* Co-citation of authors: initials without dots are initials ("Krizhevsky A",
  "Wang, C"); a surname written alone joins the author of that surname the
  corpus mostly cites, and is left out when several share it ("Wang").
* The average document age counts from the last complete year, as growth;
  `most_cited_references()` gives the reference year as an integer.

* References in the newer Scopus format ("Surname, I., Surname, I., Title,
  Journal, ...") have their cited authors read apart from the title; an
  unstructured reference is kept whole in `ref_raw`, with no author invented.
* Co-citation of authors counts one person once: "Park, T." and "T. Park",
  and an initial form ("Smith J.") written for a full name the corpus uses in
  at least 80 % of its forms, are merged before counting.
* `lotka()` gives a parametric bootstrap p-value (`p_value_bootstrap`, 500
  draws by default, `n_boot` and `seed` to change them); `follows_lotka` now
  reads it, the asymptotic p-value being too lenient for a fitted exponent.
  The draws are the same in Python and R.
* A keyword that `keyword_variants()` would merge with another in the top list
  raises a warning once, pointing to `apply_thesaurus()` (`top_keywords`,
  `co_word`, `thematic_map`, keyword networks).
* `network_metrics()` warns when the algorithm finds a single community. The
  network summary follows the communities it annotates.
* GEXF and GraphML export: an attribute holding whole numbers on some nodes
  and fractions on others is written with one type.
* Two-letter acronyms are read from the corpus only when at least ten
  definitions agree at 95 %.
* Clearer errors: `conceptual_structure()` refuses an unknown method (CA, MCA
  or MDS), the language `kind` message names "author" and "all", and figure
  widths below 30 mm are refused. `growth_models()` returns a `message` naming
  the in-press articles and the partial years it left out.
* Faster: `most_cited_references()` aggregates only the references it keeps,
  and the topic model picks sparse products when the corpus is sparse. Results
  are unchanged.
* In fractional networks the degree adds the unrounded weights, so a node's
  degree no longer depends on the order of the additions.

## 0.2.3 (2026-12-31)

* With pandas 3, co-citation, bibliographic coupling and reference bursts no
  longer fail when a cited reference has no title.

## 0.2.2 (2026-12-24)

* Units (`level="subparent"`): one unit's name under two institutions now names
  two units, "Faculty of Sciences (University A)" and "Faculty of Sciences
  (University B)", in rankings, impact tables and networks; they were added up.
* `Corpus.filter(actors_only=True)`: with `countries`, `cities` or
  `institutions`, keeps the same documents but only the authors and
  affiliations of the places chosen, not every co-author of those documents.
* Funders: a programme name ending in digits ("H2020") is read as an acronym.
* Figures in a single journal column keep room for long institution names on
  horizontal bars; names in other scripts (Chinese, Japanese, Korean, Arabic,
  Devanagari, Thai) are drawn with an installed face instead of empty boxes.
* The density map uses one hue by default.
* Fractional counting (Perianes-Rodriguez, van Eck and Waltman, 2016) in every
  co-occurrence network: `counting="fractional"` in `network()`,
  `density_map()` and `export_network()`. A document with n items gives each
  pair 1/(n-1); `min_weight` still counts documents, and each edge keeps its
  `documents`. Coupling stays in full counting.
* `concentration()`: `documents` counts distinct documents; the new
  `assignments` field is the sum of the entities' counts.
* Affiliations: a country written in two parts ("Korea, Republic of", "Iran,
  Islamic Republic of") is read as one country.
* References: a ";" inside a title no longer splits it into a ghost reference,
  in raw Scopus strings and in reconciled `ref | ...` lists; a title with no
  letter is left empty.
* Co-citation: the cited-author key joins initials ("Park, T." and "Park T."),
  and two references of one author and year are told apart ("2021a", "2021b").
* GraphML and GEXF exports drop the control characters XML forbids.
* Normalised network weights keep six significant digits instead of rounding
  small association strengths to 0.
* `specialization()` gains `min_documents`; the specialisation figures refuse a
  corpus with a single country or institution instead of drawing zeros.
* `topic_model()` leaves out the words of a text's frame ("chapter",
  "discuss", "often", ...).
* Keyword variants: a connective left by a cut list ("And ...") no longer
  names the merge.
* Figures: sleeping beauties show coefficients above 0 only; fitted growth
  curves are not drawn below 0; period and group comparisons name their two
  bars; the top-cited share and two-bar comparisons label their axes; an empty
  column of a thematic evolution says why; reference bursts read at journal
  width; thematic-map labels avoid the other bubbles.
* `funders()`, `funding_summary()` and their figures no longer fail with pandas 3
  (a funder without acronym read as a missing value).
* Documentation: the README and the docstrings take their examples from the
  example corpus (machine learning in software engineering).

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
