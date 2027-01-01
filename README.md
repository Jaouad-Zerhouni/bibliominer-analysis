# bibliominer-analysis

Bibliometric analysis of a Scopus or Web of Science corpus, as a library: notebook, script,
CI pipeline, no interface required.

It is the computation layer behind Bibliominer, a bibliometrics tool made of
two web applications: one cleans a Scopus or Web of Science export, the other analyses it. The
analysis application calls this package for every number and figure it shows,
so a script gets exactly what the screen shows.

```bash
pip install bibliominer-analysis
```

The same analyses exist in R: the `bibliominerAnalysis` package, in the
[`r/`](https://github.com/Jaouad-Zerhouni/bibliominer-analysis/tree/main/r) folder of this repository.

## Quick start

```python
from bibliominer_analysis import Corpus, Report

corpus = Corpus.from_csv("corpus_cleaned.csv")
print(corpus.summary())                            # documents, years, sources, authors…
top = corpus.authors_impact(n=10)                  # a pandas DataFrame
corpus.figure("documents-per-year", path="production.png")   # 300 dpi PNG

report = Report()
report.add_table("Actors", "Top 10 authors", top)
report.add_corpus_figure(corpus, "top-authors", n=10)
report.save("report.zip")                          # figures, Excel tables, README
```

No cleaned file at hand yet? `example_corpus()` reads the small synthetic corpus
shipped with the package (invented documents, authors and institutions):

```python
from bibliominer_analysis import example_corpus
corpus = example_corpus()
```

## What it takes as input

A cleaned Scopus or Web of Science export (CSV), or both combined. Cleaning means recovering missing DOIs,
naming empty source titles, resolving affiliations down to the city and
reconciling the references, and it is done in the Bibliominer cleaning
application, where every correction is reviewed by its user. This package
starts where cleaning stops.

A raw export is refused: `Corpus.from_csv` raises
`NotCleanedError` and says which line is not in the cleaned format. On a raw
export the numbers would be wrong without any warning (one author counted
under two spellings, no cities, co-citation on free text), so the package
does not compute them. The cleaned file is recognised by its numbered
authors (`1:…; 2:…; 3:…`), which only the cleaning export writes.

## What it computes

| | |
|---|---|
| **Production & impact** | documents per year, growth, citations, h-index, and the usual per-author / per-source / per-country breakdowns |
| **Networks** | co-citation (references *and* authors), co-word, bibliographic coupling, collaboration |
| **Network analysis** | degree, betweenness, closeness, PageRank, eigenvector, clustering, and community detection |
| **Who works on what** | the themes of the thematic map and the most frequent keywords of each source, author, institution or country, and who works on each theme |
| **Journals** | SCImago quartiles and categories, from the SCImago table you install once (see below) |
| **Figures** | every figure of the web interface, bars, lines, scatters, networks, world maps, treemap, word cloud, Sankey, dendrogram, density map, in PNG, SVG, PDF or JPG |
| **Reports** | figures, tables and indicators gathered in one ZIP: a folder per section, PNG at 300 dpi + SVG, Excel tables |

## Everything the interface shows, in Python

"The interface" below is the Bibliominer analysis web application. It calls
this package for every number it displays, so a notebook gets the same
tables, the same figures and the same options. You do not need the
application to use the package.

**Filters.** The filter bar of the interface is `Corpus.filter`, which returns
a new corpus, every method then works on it:

```python
corpus = Corpus.from_csv("corpus_cleaned.csv")        # say 2014-2025
recent = corpus.filter(years=(2023, 2025))              # only 2023-2025
articles = recent.filter(doc_types=["Article"], countries=["Morocco"])
```

A filter can also select by subject, author or organisation. A term is a
whole word or phrase, in the title, abstract or author keywords; case,
accents and hyphens do not matter, and `*` continues a word:

```python
ml = corpus.filter(text=["machine learning", "deep learning", "neural network*"])
ml.production_by_year()                                   # documents per year
corpus.filter(keywords=["effort estimation"])             # by author keyword
corpus.filter(authors=["57000000009"], institutions=["Royal University of Rabat"])
corpus.production_by_topic({"Effort estimation": ["effort estimation", "cost estimation"],
                            "Defect prediction": ["defect prediction", "fault prediction"]})
```

**One name per concept.** Authors write a concept in many ways ("Support
vector machines", "support-vector machine", "SVM", "SVMs"). The thesaurus
merges them, from rules read in the corpus itself (spelling, plural,
acronyms the corpus defines) and from your own file for synonyms (two columns, `label` and `replace by`, separated
by a tab, a comma or a semicolon; an empty replacement removes the keyword).
Read the proposed merges before applying them:

```python
# my_thesaurus.txt, one merge per line:   label<TAB>replace by
#   SVM            support vector machines
#   CBR            case-based reasoning
corpus.keyword_variants().to_csv("thesaurus.csv", index=False)   # read, correct
merged = corpus.apply_thesaurus("my_thesaurus.txt")              # yours, then the rules
merged = merged.without_keywords(["machine learning"])           # the query's terms
merged.figure("thematic-map", path="map.png")
```

**Counting.** Rankings of countries, organisations and authors carry both
counts: `documents` (full counting) and `documents_fractional` (a document
shared equally between its countries, organisations or authors);
`counting="fractional"` ranks by the second.

**Bursts.** The years a keyword, a cited reference or a term of the
abstracts was used far more than its usual rate (Kleinberg, 2003), with the
strength of each burst:

```python
merged.bursts("keywords")                 # term, start, end, strength, ...
merged.figure("reference-bursts", path="citation_bursts.png")
```

**PRISMA 2020 flow.** The records per database and the duplicates are read
in the cleaned file; every exclusion is computed by applying its rule:

```python
steps = [
    ("Published after 2025", {"years": (2014, 2025)}),
    ("Not an article or review", {"doc_types": ["Article", "Review"]}),
    ("Not in English", {"languages": ["English"]}),
    ("Off-topic after reading", ["2-s2.0-85000000001"], "eligibility")]   # EIDs set aside
flow = corpus.prisma(steps)
included = flow["corpus"]                                  # the corpus to analyse
corpus.figure("prisma", steps=steps, path="prisma.png")    # the diagram
```

**Network files.** Any network can be written as GraphML or GEXF for a
reviewer, with the positions and communities of the package's figure:

```python
corpus.export_network("keywords.gexf", "keywords", exclude=["machine learning"])   # or .graphml
corpus.figure("co-citation-references", path="cocitation.graphml")
```

**Top N.** Every ranking takes `n` (or `top_n` for networks): the default is
what the interface shows, any value works.

```python
recent.authors_impact(n=10)          # top 10 authors by h-index
recent.production_by_country(n=5)    # top 5 countries
```

**Figures.** Each figure of the interface has a name, the one its export
file carries in the interface, and the interface's settings as defaults:

```python
Corpus.figure_catalog()                                  # every figure, by page
recent.figure("top-authors", n=10, path="top_authors.svg")        # vector
recent.figure("collaboration-map", path="collaboration.png")      # 300 dpi
recent.figure("network-keywords", top_n=80, normalization="association",
              path="keywords.pdf")
spec = recent.figure_spec("documents-per-year")          # editable before drawing
```

The format follows the file extension (`png`, `svg`, `pdf`, `jpg`), or pass
`fmt=`. PNG is rendered at 300 dpi by default (`dpi=` to change it); SVG is
vector and stays sharp at any size. Network maps keep every disc apart and
lay the separate groups out in rows, so a map with twenty teams stays
readable.

`style` dresses a bar, line or scatter figure as the interface's export
dialog does: the form (`bar`, `lollipop`, `line`, `area`, `pie`, `donut`), a
title and subtitle written on the figure, the colours (`gradient` by value,
`category` for one colour per bar, `series`), and the values on the bars:

```python
recent.figure("top-authors", n=10, path="top_authors.png",
              style={"show_title": True, "subtitle": "Years 2023-2025",
                     "palette": "gradient", "value_labels": True})
recent.figure("document-types", path="types.svg", style={"kind": "donut"})
```

**Reports.** The interface's *Add to report* basket is `Report`:

```python
from bibliominer_analysis import Report

report = Report(filters={"years": "2023-2025"})
report.add_corpus_figure(recent, "top-authors", n=10,       # filed under Actors
                         period="2023-2025")                 # top-authors_2023-2025.png
report.add_table("Actors", "Top 10 authors", recent.authors_impact(10))
report.add_indicators("Impact", "Collaboration", recent.collaboration_indicators())
report.save("report.zip")
```

```
report.zip
  README.txt                   each file, its title, and the filters it was computed under
  all_tables.xlsx              every table, one sheet each
  1-corpus/figures/*.png|svg   2-actors/…   3-impact/…   4-concepts/…   5-networks/…
  1-corpus/corpus_tables.xlsx  the section's tables, one sheet each, after a Contents sheet
```

An entry computed over a period carries it in its file or sheet name
(`period=`), so the same figure over two periods gives two files. Excel files are written by
the package itself: no extra dependency.

### Interface page → Python call

| Page | Tables | Figures (`corpus.figure(name)`) |
|---|---|---|
| **Corpus** · Overview | `summary()`, `main_information()`, `most_cited_documents(10)`, `document_types()` | `document-types` |
| Production | `production_by_year()`, `production_by_country(15)` | `documents-per-year`, `citations-per-year`, `production-per-country` |
| Documents | `document_list(200, sort)`, `most_normalized_documents(20)` | n/a |
| Corpus profile | `price_index(window)`, `price_index_by_year()`, `reference_age_distribution()`, `concentration(unit)`, `concentration_summary()`, `self_citation_summary()`, `authors_self_citation(15)`, `interdisciplinarity()`, `subject_areas()`, `access_status()`, `access_routes()`, `access_over_time()` | `price-index`, `reference-ages`, `lorenz`, `self-citation-authors`, `subject-areas`, `open-access-over-time` |
| Compare periods | `compare_periods(first, second, field, n)` | `period-comparison` |
| Compare groups | `compare_groups(first, second, field, n)` | `group-comparison` |
| PRISMA | `prisma(steps, records, duplicates)`, `prisma_table(flow)` | `prisma` |
| Quality | `quality_summary()`, `indicator_readiness()`, `field_completeness()`, `table_completeness()`, `anomalies()`, `duplicates()` | n/a |
| **Actors** · Authors | `impact()`, `authors_impact(20)`, `thematic_profile('authors', 10)`, `keyword_profile('authors', 10)`, `authorship_groups()`, `authors_over_time(10)` | `top-authors`, `authorship-groups`, `authors-over-time` |
| Institutions | `institutions_impact(20, level)`, `institutions_over_time(8, level)`, `institutions_by_country(20, level)`, `org_hierarchy(40)`, `affiliation_profile()`, `documents_by_affiliation_count()`, `authors_by_affiliation_count(20)`, `thematic_profile('institutions', 10)`, `keyword_profile('institutions', 10)` | `top-institutions`, `top-units`, `institutions-over-time`, `units-over-time`, `documents-by-affiliation-count`, `collaboration-between-institutions`, `collaboration-between-units` |
| Sources | `scimago_coverage()`, `quartile_distribution()`, `quartile_over_time()`, `scimago_sources()`, `sources_impact(15)`, `thematic_profile('sources', 10)`, `keyword_profile('sources', 10)`, `sources_over_time(6)`, `most_local_cited_sources(15)` | `scimago-quartiles`, `quartiles-over-time`, `source-impact`, `sources-over-time`, `local-cited-sources` |
| Cities | `top_cities(15)`, `collaboration_scale()`, `cities_impact(20)`, `cities_over_time(6)`, `city_hierarchy(60)` | `cities`, `collaboration-scale`, `cities-over-time`, `city-network` |
| Countries | `country_map()`, `corresponding_author_countries(20)`, `countries_impact(20)`, `thematic_profile('countries', 10)`, `keyword_profile('countries', 10)` | `country-map`, `collaboration-map`, `scp-mcp` |
| **Impact** · Local impact | `most_local_cited_documents(20)`, `most_local_cited_authors(15)`, `historiograph(25)` | `local-cited-documents`, `local-cited-authors`, `historiograph` |
| Spectroscopy | `reference_spectroscopy()` | `rpys-counts`, `rpys-deviation` |
| Indicators | `growth_summary()`, `rgr_doubling_time()`, `trend_forecast(5, model)`, `collaboration_indicators()`, `authorship_pattern()`, `cai(5)`, `price_law()`, `cochran_sample_size()` | `rgr`, `doubling-time`, `trend-and-projection`, `authorship-pattern`, `cai-by-period` |
| Laws | `lotka()`, `bradford()`, `zipf(60)` | `lotka`, `bradford`, `bradford-zones`, `bradford-core-journals`, `zipf` |
| **Concepts** · Themes | `top_keywords(120, kind)`, `word_dynamics(8, kind)` | `word-cloud`, `keyword-treemap`, `word-dynamics`, `co-word-network` |
| Text mining | `top_terms(field, ngram, n, method="ngram" / "rake" / "yake")`, `text_trend(field, ngram)`, `term_network(...)` | `text-terms`, `text-trend`, `text-network` |
| Keyword thesaurus | `keyword_variants()`, `apply_thesaurus(path)`, `without_keywords(terms)` | n/a |
| Thematic map | `thematic_map(algorithm="louvain" / "leiden" / "walktrap" / "infomap")`, `theme_leaders(unit, 3)` for sources, authors and countries, `trend_topics(25)` | `thematic-map`, `topics-over-time` |
| Thematic evolution | `thematic_evolution(n_periods=3)` | `thematic-evolution` |
| Conceptual structure | `conceptual_structure(method="CA" / "MCA" / "MDS", kind)`, `topic_dendrogram(kind)` | `conceptual-map`, `dendrogram` |
| Three fields | `three_fields(left, middle, right, n)` | `three-fields` |
| **Networks** · Networks | `network(unit, top_n, min_weight)` | `collaboration-authors`, `collaboration-institutions`, `collaboration-countries`, `co-citation-references`, `co-citation-coupling`, `co-citation-cited-authors` |
| Network lab | `network(unit, top_n, min_weight, normalization, overlay, resolution=…)`, `density_map(unit)` | `network-<unit>`, `density-<unit>` |
| Citation network | `citation_graph(unit)`, `citation_balance(unit)` | `citation-network-<unit>` |
| Coupling clusters | `clustering_by_coupling(100, 3, impact)` | `coupling-map` |

## Drawing a network

Networks are built, annotated and drawn without a browser:

```python
from bibliominer_analysis import Corpus
from bibliominer_analysis.networks.build import co_word
from bibliominer_analysis.networks.analysis import annotate
from bibliominer_analysis.figures.network import render_network

corpus = Corpus.from_csv("corpus_cleaned.csv")

graph = co_word(corpus, top_n=60, min_weight=2)   # the thematic structure
graph = annotate(graph, communities=True)          # clusters + centralities

png = render_network(
    graph,
    title="Co-word network",
    size_by="pagerank",   # or "weight", "betweenness"…
    label_top=15,         # label only the biggest nodes
)
open("co_word.png", "wb").write(png)
```

`render_network` returns the image bytes, in `png`, `jpg`, `svg` or `pdf`.
Nothing is written to disk unless you write it.

### The map does not move

Two runs on the same data produce the same file, byte for byte. Node
positions come from a deterministic MDS on shortest paths, refined with a
fixed seed, not from a free force simulation. A force layout is stochastic,
and a figure published in an article cannot change between runs. The timestamp matplotlib normally writes
into the file is stripped for the same reason.

That also means you can commit a figure and let a diff tell you whether the
*data* changed.

### Drawing exactly what the screen showed

Pass the coordinates you already have, and the exported figure is the same map
the user was looking at:

```python
from bibliominer_analysis.networks.analysis import layout

coords = layout(graph)                       # compute once…
svg = render_network(graph, coords=coords, fmt="svg")   # …draw many times
```

## Reading the numbers

```python
from bibliominer_analysis.metrics.production import by_year

corpus = Corpus.from_csv("corpus_cleaned.csv")
print(by_year(corpus))
```

Every metric takes the same `Corpus` and returns plain Python / pandas
objects, nothing to unwrap, nothing to serialise.

A few readings need care:

* **The words of the search query.** Every document matches them, so they top
  the keyword rankings and tie every theme to every other. Leave them out with
  `corpus.without_keywords([...])`, or with `exclude=` in `co_word`,
  `thematic_map` and `network`.
* **Dense networks.** When most nodes are linked, community detection can find
  a single community (`network_metrics` then warns). Raise `min_weight`, lower
  `top_n`, normalise the weights (`normalization="association"`) or raise the
  `resolution`.
* **The thematic map's quadrants** are cut at the median centrality and the
  median density of the themes found. With a handful of themes, one theme more
  or less moves the medians: read a theme near a cut as borderline, not as
  belonging to one quadrant.
* **The average document age** (`main_information`) is counted from the
  corpus's most recent year, not from today, so it does not change with the
  day of the analysis: add the years since that last year to compare it with
  an age counted from the current year.

## Requirements

Python ≥ 3.9. Depends on pandas, numpy, networkx and matplotlib, all pure
Python or shipped as wheels, so there is nothing to compile.

## SCImago's journal list

The quartiles, SJR and categories come from SCImago's journal list, which is
**not shipped** with the package: SCImago allows its data for non-commercial
use only, as long as it is cited, and the MIT licence cannot pass that
restriction on. Download the list from
<https://www.scimagojr.com/journalrank.php> ("Download data", any edition),
then install it once:

```python
from bibliominer_analysis import install_scimago
install_scimago("scimagojr 2025.csv")
```

It is copied to your cache folder, where every session finds it;
`BIBLIOMINER_SCIMAGO` can name another file. Without it, the SCImago results
are empty and a warning says how to get the list. Cite it as *SCImago (n.d.).
SJR - SCImago Journal & Country Rank [Portal]. Retrieved from
https://www.scimagojr.com*.

## Citation

An article describing Bibliominer is forthcoming; its reference will be
given here once it is published. Until then, please cite the package:

> Hosni, M., Zerhouni, J., Medarhri, I., Menaoui, R., & Carrillo de Gea, J. M.
> (2026). *bibliominer-analysis* (Version 0.2.3) [Computer software].
> https://github.com/Jaouad-Zerhouni/bibliominer-analysis

## License

MIT, the `LICENSE` file ships with the package. The world map
(`data_ref/countries-110m.json`) is Mike Bostock's world-atlas, drawn from
Natural Earth, under its own ISC licence, which travels with it
(`data_ref/countries-110m.LICENSE`).
