# Tables that set parts of a corpus side by side: two fields crossed
# (countries by themes), the collaboration matrix of countries or institutions,
# and the ranking of one field in two periods. The values of a field are those
# of the three-field plot (`values_by_doc`): a value counts once per document.

COMPARISON_UNITS <- c("countries", "institutions")

#' Comparison tables
#'
#' `cross_table()`: the documents of each row value that carry each column
#' value (countries by themes, institutions by themes), with `share`, the
#' percentage of the row value's documents. The `n_rows` and `n_columns` values
#' found in most documents are kept; every pair is listed, zeros included.
#'
#' `specialization()`: the activity index of each row value in each column
#' value, `AI = (D_rc / D_r) / (D_c / D)`, and the relative specialisation
#' index `RSI = (AI - 1) / (AI + 1)`, D counting the documents that have a
#' value of both fields (full counting). AI = 1 (RSI = 0): the same weight as
#' in the corpus; RSI runs from -1 (absent) to 1.
#'
#' `collaboration_matrix()`: the documents co-signed by two of the `n` most
#' productive countries or institutions, the units grouped by their Louvain
#' community in the collaboration network (largest first), then by documents.
#' Every ordered pair of two different units is listed, zeros included.
#'
#' `compare_periods()`: the ranking of one field in two periods, each
#' `c(first_year, last_year)`. The `n` first values of each period are kept; a
#' rank is `NA` when the value has no document in that period, and
#' `rank_change` counts the places gained from the first period to the second.
#' `compare_groups()`: the same, for two groups of documents, each a list of
#' arguments of [filter_corpus()] (`list(countries = "Morocco")`); a document
#' can belong to both.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param rows,columns,field Among "authors", "keywords", "sources",
#'   "countries", "institutions".
#' @param n_rows,n_columns,n How many values are kept.
#' @param min_documents For `specialization()`, the documents a row value needs to be kept.
#' @param unit "countries" or "institutions".
#' @param first,second Two periods, `c(first_year, last_year)`; for
#'   `compare_groups()`, two lists of arguments of [filter_corpus()].
#' @return A data frame.
#' @examples
#' corpus <- example_corpus()
#' cross_table(corpus, "countries", "keywords", 5, 5)
#' specialization(corpus, "countries", "keywords", 5, 5)
#' collaboration_matrix(corpus, "countries", 5)
#' compare_periods(corpus, c(2015, 2019), c(2020, 2024), "keywords", 10)
#' compare_groups(corpus, list(countries = "Morocco"), list(countries = "Spain"), "keywords", 10)
#' @name comparison
NULL

#' @rdname comparison
#' @export
cross_table <- function(corpus, rows = "countries", columns = "keywords", n_rows = 10,
                        n_columns = 10) {
  check_corpus(corpus)
  check_flow_field(rows)
  check_flow_field(columns)
  if (identical(rows, columns)) stop("rows and columns must be two different fields", call. = FALSE)
  empty <- data.frame(row = character(), column = character(), documents = integer(),
                      share = numeric())
  by_row <- values_by_doc(corpus, rows)
  by_col <- values_by_doc(corpus, columns)
  if (!nrow(by_row) || !nrow(by_col)) return(empty)
  top_rows <- top_values(by_row, n_rows)
  top_cols <- top_values(by_col, n_columns)
  totals <- by_row[, .N, by = "v"]
  m <- merge(by_row[v %in% top_rows], by_col[v %in% top_cols], by = "eid",
             allow.cartesian = TRUE, sort = FALSE)
  pairs <- m[, list(documents = .N), by = list(row = v.x, column = v.y)]
  g <- data.table::data.table(row = rep(top_rows, each = length(top_cols)),
                              column = rep(top_cols, times = length(top_rows)))
  g[, documents := pairs$documents[match(paste(row, column, sep = "\r"),
                                         paste(pairs$row, pairs$column, sep = "\r"))]]
  g[is.na(documents), documents := 0L]
  g[, documents := as.integer(documents)]
  g[, share := np_round(100 * documents / totals$N[match(row, totals$v)], 1)]
  as_result(g)
}

#' @rdname comparison
#' @export
specialization <- function(corpus, rows = "countries", columns = "keywords", n_rows = 10,
                           n_columns = 10, min_documents = 1) {
  check_corpus(corpus)
  check_flow_field(rows)
  check_flow_field(columns)
  if (identical(rows, columns)) stop("rows and columns must be two different fields", call. = FALSE)
  empty <- data.frame(row = character(), column = character(), documents = integer(),
                      activity_index = numeric(), rsi = numeric())
  by_row <- values_by_doc(corpus, rows)
  by_col <- values_by_doc(corpus, columns)
  both <- intersect(unique(by_row$eid), unique(by_col$eid))
  if (!length(both)) return(empty)
  by_row <- by_row[eid %in% both]
  by_col <- by_col[eid %in% both]
  total <- length(both)
  row_n <- by_row[, .N, by = "v"]
  col_n <- by_col[, .N, by = "v"]
  # A row value needs `min_documents` documents: with one or two, every theme it lacks reads -1.
  top_rows <- top_values(by_row[v %in% row_n$v[row_n$N >= min_documents]], n_rows)
  if (!length(top_rows)) return(empty)
  top_cols <- top_values(by_col, n_columns)
  m <- merge(by_row[v %in% top_rows], by_col[v %in% top_cols], by = "eid",
             allow.cartesian = TRUE, sort = FALSE)
  pairs <- m[, list(documents = .N), by = list(row = v.x, column = v.y)]
  g <- data.table::data.table(row = rep(top_rows, each = length(top_cols)),
                              column = rep(top_cols, times = length(top_rows)))
  g[, documents := pairs$documents[match(paste(row, column, sep = "\r"),
                                         paste(pairs$row, pairs$column, sep = "\r"))]]
  g[is.na(documents), documents := 0L]
  g[, documents := as.integer(documents)]
  ai <- (g$documents / row_n$N[match(g$row, row_n$v)]) / (col_n$N[match(g$column, col_n$v)] / total)
  g[, activity_index := py_round(ai, 2)]
  g[, rsi := py_round((ai - 1) / (ai + 1), 3)]
  as_result(g)
}

#' @rdname comparison
#' @export
collaboration_matrix <- function(corpus, unit = "countries", n = 15) {
  check_corpus(corpus)
  if (!unit %in% COMPARISON_UNITS) {
    stop(sprintf("unknown unit '%s' (expected: %s)", unit, paste(COMPARISON_UNITS, collapse = ", ")),
         call. = FALSE)
  }
  empty <- data.frame(row = character(), column = character(), documents = integer(),
                      community = integer())
  graph <- if (unit == "countries") co_country(corpus, n, 1) else co_institution(corpus, n, 1)
  if (is.null(graph$nodes) || !nrow(graph$nodes)) return(empty)
  graph <- annotate(graph)
  nd <- graph$nodes
  nd <- nd[py_order(as.integer(nd$community), -as.numeric(nd$occurrences), as.character(nd$label)), ]
  key <- function(a, b) paste(a, b, sep = "\r")
  e <- graph$edges
  w <- if (is.null(e) || !nrow(e)) integer() else
    c(stats::setNames(as.integer(e$weight), key(e$source, e$target)),
      stats::setNames(as.integer(e$weight), key(e$target, e$source)))
  ids <- as.character(nd$id)
  ii <- rep(seq_along(ids), each = length(ids))
  jj <- rep(seq_along(ids), times = length(ids))
  keep <- ii != jj
  ii <- ii[keep]
  jj <- jj[keep]
  docs <- unname(w[key(ids[ii], ids[jj])])
  docs[is.na(docs)] <- 0L
  as_result(data.frame(row = as.character(nd$label)[ii], column = as.character(nd$label)[jj],
                       documents = as.integer(docs), community = as.integer(nd$community)[ii],
                       stringsAsFactors = FALSE))
}

#' @rdname comparison
#' @export
compare_periods <- function(corpus, first, second, field = "keywords", n = 20) {
  check_corpus(corpus)
  d <- corpus$documents
  year <- suppressWarnings(as.numeric(d$year))
  in_period <- function(p) {
    p <- as.numeric(unlist(p))
    as.character(d$eid[!is.na(year) & year >= p[1] & year <= p[2]])
  }
  compare_sets(corpus, in_period(first), in_period(second), field, n)
}

#' @rdname comparison
#' @export
compare_groups <- function(corpus, first, second, field = "keywords", n = 20) {
  check_corpus(corpus)
  group <- function(g) as.character(do.call(filter_corpus, c(list(corpus), g))$documents$eid)
  compare_sets(corpus, group(first), group(second), field, n)
}

compare_sets <- function(corpus, first_eids, second_eids, field, n) {
  check_flow_field(field)
  empty <- data.frame(value = character(), documents_first = integer(),
                      documents_second = integer(), rank_first = integer(),
                      rank_second = integer(), rank_change = integer())
  by_doc <- values_by_doc(corpus, field)
  counts <- function(eids) {
    if (!nrow(by_doc)) return(data.table::data.table(v = character(), N = integer()))
    x <- by_doc[as.character(eid) %in% eids, .N, by = "v"]
    x[py_order(-x$N, x$v)]
  }
  c1 <- counts(first_eids)
  c2 <- counts(second_eids)
  kept <- unique(c(utils::head(c2$v, n), utils::head(c1$v, n)))
  if (!length(kept)) return(empty)
  r1 <- match(kept, c1$v)
  r2 <- match(kept, c2$v)
  d1 <- c1$N[r1]
  d1[is.na(d1)] <- 0L
  d2 <- c2$N[r2]
  d2[is.na(d2)] <- 0L
  change <- ifelse(is.na(r1) | is.na(r2), NA_integer_, r1 - r2)
  last <- length(kept) + max(nrow(c1), nrow(c2)) + 1
  o <- py_order(ifelse(is.na(r2), last, r2), ifelse(is.na(r1), last, r1), kept)
  as_result(data.frame(value = kept, documents_first = as.integer(d1),
                       documents_second = as.integer(d2), rank_first = as.integer(r1),
                       rank_second = as.integer(r2), rank_change = as.integer(change),
                       stringsAsFactors = FALSE)[o, ])
}
