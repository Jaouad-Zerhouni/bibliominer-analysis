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
