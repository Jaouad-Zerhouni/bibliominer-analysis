# What the interface's cards show, for the same options.

NETWORK_UNITS <- c("authors", "keywords", "institutions", "countries", "cities", "references",
                   "cited-authors", "coupling")
OVERLAY_UNITS <- c(authors = "authors", keywords = "keywords", institutions = "institutions",
                   countries = "countries", coupling = "documents")

first_authors <- function(corpus) {
  a <- corpus$authors
  first <- a[!is.na(a$position) & a$position == 1]
  first[!duplicated(first$eid)]
}

#' Documents of the corpus
#'
#' `document_list()`: title, first author, year, source, type, global and
#' local citations, DOI; `sort` by "citations" (descending), "year" (most
#' recent first) or "title". `most_normalized_documents()`: ranked by
#' citations over the mean of their year. Ties keep the order of the file.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param n How many documents; `NULL` for all.
#' @param sort "citations", "year" or "title".
#' @return A data frame.
#' @examples
#' corpus <- example_corpus()
#' document_list(corpus, n = 5)
#' most_normalized_documents(corpus, n = 5)
#' @export
document_list <- function(corpus, n = 100, sort = "citations") {
  check_corpus(corpus)
  if (!sort %in% c("citations", "year", "title")) {
    stop("sort must be 'citations', 'year' or 'title'", call. = FALSE)
  }
  d <- corpus$documents
  lc <- local_citations(corpus)
  fa <- first_authors(corpus)
  out <- data.frame(title = d$title, first_author = fa$name[match(d$eid, fa$eid)], year = d$year,
                    source = d$source, doc_type = d$doc_type, citations = citations_of(corpus),
                    local_citations = lc$local_citations[match(d$eid, lc$eid)], doi = d$doi,
                    stringsAsFactors = FALSE)
  out$local_citations[is.na(out$local_citations)] <- 0L
  key <- out[[sort]]
  o <- if (sort == "title") order(key, method = "radix", na.last = TRUE) else
    order(-xtfrm(key), method = "radix", na.last = TRUE)
  out <- out[o, ]
  rownames(out) <- NULL
  if (is.null(n)) out else utils::head(out, n)
}

#' @rdname document_list
#' @export
most_normalized_documents <- function(corpus, n = 25) {
  check_corpus(corpus)
  d <- corpus$documents
  nc <- normalized_citations(corpus)
  fa <- first_authors(corpus)
  m <- match(d$eid, nc$eid)
  out <- data.frame(title = d$title, first_author = fa$name[match(d$eid, fa$eid)], year = d$year,
                    source = d$source, citations = nc$citations[m],
                    year_mean_citations = nc$year_mean_citations[m],
                    normalized_citations = nc$normalized_citations[m], stringsAsFactors = FALSE)
  out <- out[py_order(-out$normalized_citations, na.last = TRUE), ]
  rownames(out) <- NULL
  if (is.null(n)) out else utils::head(out, n)
}

unit_graph <- function(corpus, unit, top_n, min_weight, kind, level, select = "citations",
                       exclude_reviews = FALSE, counting = "full") {
  check_counting(counting)
  if (unit == "coupling" && counting != "full") {
    stop("A coupling link counts shared references: counting='full' only", call. = FALSE)
  }
  switch(unit,
    authors = co_authorship(corpus, top_n, min_weight, counting = counting),
    keywords = co_word(corpus, top_n, min_weight, kind, counting = counting),
    institutions = co_institution(corpus, top_n, min_weight, level, counting = counting),
    countries = co_country(corpus, top_n, min_weight, counting = counting),
    cities = co_city(corpus, top_n, min_weight, counting = counting),
    references = co_citation(corpus, top_n, min_weight, counting = counting),
    "cited-authors" = co_citation_authors(corpus, top_n, min_weight, counting = counting),
    coupling = bibliographic_coupling(corpus, top_n, min_weight, select, exclude_reviews),
    stop("unit must be one of ", paste(NETWORK_UNITS, collapse = ", "), call. = FALSE))
}

#' Measured networks, as the interface shows them
#'
#' `network()`: the "Network lab" network of a unit (authors, keywords,
#' institutions, countries, cities, references, cited-authors, coupling),
#' normalised, with its communities, centralities, optional overlay by mean
#' year, and its summary. `network_metrics()`: centralities, communities and
#' overlay of any network. `density_map()`: the density grid and every node at
#' its position. `term_network()`: the co-occurrence network of the text
#' terms, measured. `citation_graph()`: the direct citation network, measured.
#' `citation_balance()`: citations received minus given, per entity.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param graph A network.
#' @param unit The unit of the network.
#' @param top_n,min_weight Nodes kept and smallest link weight.
#' @param normalization "none", "association", "jaccard", "salton",
#'   "inclusion" or "equivalence".
#' @param overlay Colour the nodes by a score of their documents.
#' @param overlay_score The score: "year" (mean publication year), "citations" or
#'   "normalized_citations".
#' @param overlay_unit The unit of the overlay years.
#' @param kind Keywords read: "author".
#' @param level "parent" or "subparent".
#' @param resolution Louvain and Leiden granularity.
#' @param algorithm Community detection: "louvain", "leiden", "walktrap" or "infomap".
#' @param exclude Keywords left out first.
#' @param select,exclude_reviews Which documents a coupling network keeps.
#' @param counting "full" or "fractional" (a document with n items gives each
#'   pair 1/(n - 1); `min_weight` then counts documents), not for coupling.
#' @param size Cells per side of the density grid.
#' @param layout The placement the density is drawn on: "mds" or "vos" (see
#'   [network_layout()]).
#' @param field,ngram,min_documents,method Text terms, see [top_terms()].
#' @param stopwords Words added to the stop list.
#' @param base_stopwords A stop list replacing the default one.
#' @return A network (with `summary`), or a data frame.
#' @examples
#' corpus <- example_corpus()
#' g <- network(corpus, unit = "keywords", top_n = 30)
#' network_metrics(corpus, g)
#' @export
network <- function(corpus, unit = "authors", top_n = 50, min_weight = 1, normalization = "none",
                    overlay = FALSE, kind = "author", level = "parent", resolution = 1,
                    exclude = NULL, select = "citations", exclude_reviews = FALSE,
                    algorithm = "louvain", overlay_score = "year", counting = "full") {
  check_corpus(corpus)
  if (length(exclude)) corpus <- without_keywords(corpus, exclude)
  graph <- normalize_network(unit_graph(corpus, unit, top_n, min_weight, kind, level, select,
                                        exclude_reviews, counting), normalization)
  ou <- if (overlay && unit %in% names(OVERLAY_UNITS)) OVERLAY_UNITS[[unit]] else NULL
  graph <- network_metrics(corpus, graph, overlay_unit = ou, level = level,
                           resolution = resolution, kind = kind, algorithm = algorithm,
                           overlay_score = overlay_score)
  graph$summary <- network_summary(graph)
  graph
}

#' @rdname network
#' @export
network_metrics <- function(corpus, graph, overlay_unit = NULL, level = "parent", resolution = 1,
                            kind = "author", algorithm = "louvain", overlay_score = "year") {
  overlay <- if (!is.null(overlay_unit)) overlay_values(corpus, overlay_unit, overlay_score, level, kind) else NULL
  if (!is.null(overlay) && !length(overlay)) overlay <- NULL
  out <- annotate(graph, overlay = overlay, resolution = resolution, algorithm = algorithm,
                  overlay_score = overlay_score)
  com <- out$nodes$community
  if (!is.null(com) && length(com) > 1L && NROW(graph$edges) && all(com == 1L)) {
    warning(algorithm, " found a single community: try another algorithm, ",
            "a higher resolution or a higher min_weight", call. = FALSE)
  }
  out
}

#' @rdname network
#' @export
density_map <- function(corpus, unit = "keywords", top_n = 50, min_weight = 1, size = 48,
                        kind = "author", level = "parent", exclude = NULL, layout = "mds") {
  check_corpus(corpus)
  if (length(exclude)) corpus <- without_keywords(corpus, exclude)
  graph <- unit_graph(corpus, unit, top_n, min_weight, kind, level)
  coords <- network_layout(graph, layout)
  nodes <- graph$nodes
  keep <- as.character(nodes$id) %in% names(coords)
  ids <- as.character(nodes$id)[keep]
  list(nodes = data.frame(id = ids, label = nodes$label[keep], occurrences = nodes$occurrences[keep],
                          x = vapply(ids, function(i) coords[[i]][1], numeric(1), USE.NAMES = FALSE),
                          y = vapply(ids, function(i) coords[[i]][2], numeric(1), USE.NAMES = FALSE),
                          stringsAsFactors = FALSE),
       grid = density_grid(graph, coords, size = size),
       n_nodes = graph$n_nodes, n_edges = graph$n_edges)
}

#' @rdname network
#' @export
term_network <- function(corpus, field = "abstract", ngram = 2, top_n = 40, min_weight = 2,
                         min_documents = 2, normalization = "none", stopwords = NULL,
                         base_stopwords = NULL, method = "ngram", algorithm = "louvain") {
  check_corpus(corpus)
  graph <- text_co_occurrence(corpus, field, ngram, top_n, min_weight, min_documents, stopwords,
                              base_stopwords, method)
  graph <- network_metrics(corpus, normalize_network(graph, normalization), algorithm = algorithm)
  graph$summary <- network_summary(graph)
  graph
}

#' @rdname network
#' @export
citation_graph <- function(corpus, unit = "sources", top_n = 40, min_weight = 1, level = "parent") {
  check_corpus(corpus)
  graph <- network_metrics(corpus, citation_network(corpus, unit, top_n, min_weight, level))
  graph$summary <- network_summary(graph)
  graph
}

#' @rdname network
#' @export
citation_balance <- function(corpus, unit = "sources", top_n = 40, min_weight = 1, level = "parent") {
  check_corpus(corpus)
  graph <- citation_network(corpus, unit, top_n, min_weight, level)
  nodes <- graph$nodes
  if (!nrow(nodes)) {
    return(data.frame(label = character(), received = integer(), emitted = integer(), balance = integer()))
  }
  e <- graph$edges
  ids <- as.character(nodes$id)
  received <- vapply(ids, function(i) sum(e$weight[e$target == i]), numeric(1))
  emitted <- vapply(ids, function(i) sum(e$weight[e$source == i]), numeric(1))
  out <- data.frame(label = nodes$label, received = as.integer(received), emitted = as.integer(emitted),
                    stringsAsFactors = FALSE)
  out$balance <- out$received - out$emitted
  out <- out[py_order(-out$balance), ]
  rownames(out) <- NULL
  out
}
