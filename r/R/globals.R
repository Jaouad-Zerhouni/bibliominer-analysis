# Column names that data.table and ggplot2 evaluate inside their calls:
# declared so that R CMD check does not take them for undefined variables.
utils::globalVariables(c(
  ".rank", "N", "row", "column", "ink", "lx", "a", "aff_pos", "affiliations", "age", "alpha", "area", "author", "authors",
  "b", "bottom", "centrality", "citable_years", "citations", "citations_per_doc",
  "citations_per_document", "citations_per_year", "cited_by", "cities", "citing", "city",
  "cls", "cluster", "colour", "countries", "country", "cumulative", "density", "depth",
  "documents", "keywords", "part", "theme", "touched", "weight",
  "documents_fractional", "eid", "end", "ent", "fallback", "fill", "first_author", "form",
  "frequency", "global_citations", "group", "h", "hjust", "id", "institution",
  "institutions", "is_first", "is_mcp", "is_multi", "is_open", "issn", "item", "item.x",
  "item.y", "k", "key", "keyword", "label", "lat", "lc_gc_ratio",
  "local_citations_per_year", "lon", "lw", "ly", "map_name", "matched_by",
  "max_in_one_document", "mca", "mca_ratio", "mcp", "mcp_ratio", "mean_", "mean_citations",
  "mean_citations_per_year", "n", "n_authors", "name", "activity_index", "rsi", "note", "occurrences", "open_access", "org",
  "own", "parent", "parent1", "parent_documents", "person", "position", "predicted",
  "quartile", "r", "r.x", "r.y", "ref", "ref_authors", "ref_doi", "ref_title", "ref_year",
  "right", "sca", "scopus_id", "scp", "self", "self_rate", "series", "share", "size",
  "slice", "sources", "start", "strength", "target", "term", "text", "title",
  "title_original", "top", "total", "v", "v.x", "v.y", "value", "vjust", "w", "x", "xend",
  "xmax", "xmin", "y", "year", "year_mean_citations", "year_median", "year_q1", "year_q3",
  "yend", "ymax", "ymin"
))
