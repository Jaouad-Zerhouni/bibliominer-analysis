# Changelog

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
