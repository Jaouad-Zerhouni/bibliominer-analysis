# bibliominerAnalysis

Bibliometric analysis of a Scopus or Web of Science corpus cleaned with
Bibliominer, in R: the same indicators, tables and figures as the Python
package [`bibliominer-analysis`](https://pypi.org/project/bibliominer-analysis/),
from the same cleaned file.

```r
# from GitHub (the package sits in the r/ folder of the repository)
remotes::install_github("Jaouad-Zerhouni/bibliominer-analysis", subdir = "r")
```

It needs R 4.2 or later, and runs on Windows, macOS and Linux with the same
results. On a Mac without XQuartz, R draws PNG and JPG figures with Quartz;
SVG figures then need the `svglite` package (`install.packages("svglite")`).

## Quick start

```r
library(bibliominerAnalysis)

corpus <- read_corpus("corpus_cleaned.csv")
corpus                                         # <Corpus 126 documents, 2010-2026, ...>
summary(corpus)                                # documents, years, sources, authors...
top <- authors_impact(corpus, n = 10)          # a data frame
figure(corpus, "documents-per-year", path = "production.png")   # 300 dpi PNG

new_report() |>
  report_table("Actors", "Top 10 authors", top) |>
  report_corpus_figure(corpus, "top-authors", n = 10) |>
  report_save("report.zip")                    # figures, Excel tables, README
```

No cleaned file at hand yet? `example_corpus()` reads the small synthetic corpus
shipped with the package (invented documents, authors and institutions):

```r
corpus <- example_corpus()
```

Every function takes the corpus first, so an analysis reads as a pipeline:

```r
corpus |>
  filter_corpus(years = c(2023, 2025), doc_types = "Article") |>
  production_by_country(n = 5)
```

## What it takes as input

The CSV exported by the Bibliominer cleaning application, where every
correction (missing DOIs, source titles, affiliations down to the city,
reconciled references) was reviewed by its user. A raw Scopus or Web of
Science export is refused with an error of class `NotCleanedError`, which says
which line is not in the cleaned format: on a raw export the numbers would be
wrong without any warning.

## The same results as the Python package

The test suite compares every result of this package with the Python
package's on the same corpora, cell by cell (numbers to 1e-9): the synthetic
corpus shipped in `inst/extdata`, a corpus of edge cases (foreign-language
keywords, raw references and affiliations, documents without EID or DOI),
and real corpora kept out of the repository. Python's tie-breaking rules,
rounding, Unicode handling, random generators (the Mersenne Twister of
networkx's Louvain, numpy's PCG64 for the k-means centres) are reproduced, so
that the communities, thematic maps, clusters and rankings are the same.

```sh
sh tools/fixtures.sh /full/path/to/corpus.csv     # what Python computes
BIBLIOMINER_REAL_CSV=/full/path/to/corpus.csv Rscript -e 'devtools::test()'
```

Two results cannot be identical, and the tests say why:

- **Network maps.** Node positions start from an MDS whose axes have no
  defined sign: numpy and R's LAPACK each choose one. The R package fixes it
  (the largest coordinate of each axis is positive), so its map can differ
  from the Python one; started from the same MDS coordinates, it places every
  node at the same place. Its map does not move from one run to the next.
- **Correspondence analysis with equal leading singular values.** When the
  vocabulary falls into disjoint blocks, the first axes are any rotation of
  their plane, in both packages.

## What it computes

| | |
|---|---|
| **Production and impact** | documents per year, growth (CAGR, AGR, RGR, doubling time, trend), citations, h, g, m, e and i10 indices per author, institution, source, city and country, full and fractional counting |
| **Collaboration** | degree of collaboration, collaborative index and coefficients, CAI, Price's law, collaboration scale (local, national, international), SCP and MCP by first or corresponding author |
| **Laws** | Lotka (maximum likelihood, Kolmogorov-Smirnov test), Bradford zones, Zipf |
| **Networks** | co-citation, co-word, bibliographic coupling, author co-citation, collaboration, direct citation; normalisations; centralities, Louvain, Leiden, Walktrap and Infomap communities; GraphML and GEXF files |
| **Themes** | thesaurus (spelling, plural, acronym rules), thematic map, thematic evolution, conceptual structure (CA, MCA, MDS), dendrogram, trend topics, text mining (n-grams, RAKE, YAKE), Kleinberg bursts; the themes and keywords of each source, author, institution or country, and who works on each theme |
| **Corpus profile** | Price index and reference ages, concentration (Gini, Lorenz), self-citation, open access, SCImago quartiles and subject areas (with the SCImago table you install, see below), data quality, PRISMA 2020 flow |
| **Figures** | the 115 figures of the interface, in PNG, SVG, PDF or JPG, with ggplot2 |
| **Reports** | figures, tables and indicators in one ZIP, Excel workbooks written by the package |

## Interface page and R call

| Page | Tables | Figures (`figure(corpus, name)`) |
|---|---|---|
| Overview, Production | `summary()`, `main_information()`, `most_cited_documents()`, `document_types()`, `production_by_year()`, `production_by_country()` | `document-types`, `documents-per-year`, `citations-per-year`, `production-per-country` |
| Compare periods, Compare groups | `compare_periods()`, `compare_groups()` | `period-comparison`, `group-comparison` |
| PRISMA | `prisma()`, `prisma_table()` | `prisma` |
| Corpus profile, Quality | `price_index()`, `reference_age_distribution()`, `concentration()`, `self_citation_summary()`, `subject_areas()`, `access_status()`, `quality_summary()`, `indicator_readiness()`, `anomalies()`, `duplicates()` | `price-index`, `reference-ages`, `lorenz`, `self-citation-authors`, `subject-areas`, `open-access-over-time` |
| Authors, Institutions, Sources | `authors_impact()`, `top_authors()`, `institutions_impact()`, `org_hierarchy()`, `affiliation_profile()`, `scimago_sources()`, `quartile_distribution()`, `sources_impact()`, `thematic_profile(unit)`, `keyword_profile(unit)` | `top-authors`, `top-institutions`, `scimago-quartiles`, `source-impact`, ... |
| Cities, Countries | `top_cities()`, `collaboration_scale()`, `city_hierarchy()`, `country_map()`, `corresponding_author_countries()`, `thematic_profile(unit)`, `keyword_profile(unit)` | `cities`, `collaboration-scale`, `country-map`, `collaboration-map`, `scp-mcp` |
| Local impact, Indicators, Laws | `most_local_cited_documents()`, `historiograph()`, `reference_spectroscopy()`, `growth_summary()`, `trend_forecast()`, `collaboration_indicators()`, `lotka()`, `bradford()`, `zipf()` | `local-cited-documents`, `historiograph`, `rpys-counts`, `rgr`, `lotka`, `bradford`, `zipf`, ... |
| Themes, Text mining | `top_keywords()`, `word_dynamics()`, `keyword_variants()`, `top_terms()`, `text_trend()`, `bursts()` | `word-cloud`, `keyword-treemap`, `co-word-network`, `text-terms`, `keyword-bursts` |
| Keyword thesaurus | `keyword_variants()`, `apply_thesaurus()`, `without_keywords()` | n/a |
| Thematic map, evolution, structure | `thematic_map()`, `theme_leaders(unit)`, `document_themes()`, `trend_topics()`, `thematic_evolution()`, `conceptual_structure()`, `topic_dendrogram()`, `three_fields()` | `thematic-map`, `topics-over-time`, `thematic-evolution`, `conceptual-map`, `dendrogram`, `three-fields` |
| Networks | `network(unit, top_n, min_weight, normalization)`, `density_map()`, `citation_graph()`, `clustering_by_coupling()` | `network-<unit>`, `density-<unit>`, `citation-network-<unit>`, `coupling-map` |

`figure_catalog()` lists every figure with its options and the function that
carries its data; `figure_plot()` returns the same figure as a ggplot2 plot to
change before saving.

## SCImago's journal list

The quartiles, SJR and subject areas come from SCImago's journal list, which
is **not shipped** with the package: SCImago allows its data for
non-commercial use only, as long as it is cited, and the MIT licence cannot
pass that restriction on. Download the list from
<https://www.scimagojr.com/journalrank.php> ("Download data", any edition),
then install it once:

```r
install_scimago("scimagojr 2025.csv")
```

It is copied to your cache folder (`tools::R_user_dir()`), where every session
finds it; `BIBLIOMINER_SCIMAGO` can name another file. Without it, the SCImago
results are empty and a warning says how to get the list. Cite it as
*SCImago (n.d.). SJR - SCImago Journal & Country Rank [Portal]. Retrieved from
https://www.scimagojr.com*.

## Data shipped with the package

The world map (`inst/extdata/countries-110m.json`) is Mike Bostock's
world-atlas, drawn from Natural Earth, under the ISC licence, which travels
with it (`countries-110m.LICENSE`).

## Citation

An article describing Bibliominer is forthcoming; its reference will be
given here once it is published. Until then, please cite the package:

> Hosni, M., Zerhouni, J., Medarhri, I., Menaoui, R., & Carrillo de Gea, J. M.
> (2026). *bibliominerAnalysis* (Version 0.1.0) [Computer software].
> https://github.com/Jaouad-Zerhouni/bibliominer-analysis

## Licence

MIT. Authors: Mohamed Hosni, Jaouad Zerhouni, Ibtissam Medarhri, Rachid
Menaoui, Juan Manuel Carrillo de Gea.
