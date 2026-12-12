# Journals: impact and production over time.

docs_with_citations <- function(corpus) {
  d <- corpus$documents
  out <- data.table::data.table(eid = d$eid, source = d$source, year = d$year,
                                citations = citations_of(corpus))
  out[nonblank(source)]
}

#' Journals
#'
#' `sources_impact()`: journals ranked by h-index, with g, m, citations and
#' their first and last years. `sources_over_time()`: yearly and cumulative
#' production of the top `n` journals, every year present.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param n How many journals; `NULL` for all.
#' @param min_documents The fewest documents shown.
#' @param cumulative Add the cumulative production.
#' @return A data frame.
#' @examples
#' corpus <- example_corpus()
#' sources_impact(corpus, n = 5)
#' @export
sources_impact <- function(corpus, n = 20, min_documents = 1) {
  check_corpus(corpus)
  d <- docs_with_citations(corpus)
  if (!nrow(d)) {
    return(data.frame(source = character(), documents = integer(), citations = integer(),
                      h_index = integer(), g_index = integer(), m_index = numeric(),
                      first_year = integer(), last_year = integer()))
  }
  corpus_last <- if (any(!is.na(d$year))) max(d$year, na.rm = TRUE) else NA
  out <- d[, {
    h <- h_index(citations)
    fy <- if (all(is.na(year))) NA_integer_ else min(year, na.rm = TRUE)
    ly <- if (all(is.na(year))) NA_integer_ else max(year, na.rm = TRUE)
    list(documents = data.table::uniqueN(eid), citations = as.integer(sum(citations)),
         h_index = h, g_index = g_index(citations), m_index = m_index(h, fy, corpus_last),
         first_year = as.integer(fy), last_year = as.integer(ly))
  }, by = "source"]
  out <- out[documents >= min_documents][py_order(-h_index, -citations, -documents)]
  as_result(head_n(out, if (!is.null(n) && n == 0) NULL else n))
}

#' @rdname sources_impact
#' @export
sources_over_time <- function(corpus, n = 8, cumulative = TRUE) {
  check_corpus(corpus)
  d <- docs_with_citations(corpus)[!is.na(year)]
  if (!nrow(d)) {
    return(data.frame(source = character(), year = integer(), documents = integer(),
                      cumulative = integer()))
  }
  per <- d[, list(n = data.table::uniqueN(eid)), keyby = "source"]
  top <- utils::head(per$source[py_order(-per$n)], n)
  d <- d[source %in% top]
  counts <- d[, list(documents = data.table::uniqueN(eid)), by = c("source", "year")]
  years <- seq(min(d$year), max(d$year))
  grid <- data.table::data.table(source = rep(top, each = length(years)),
                                 year = rep(years, times = length(top)))
  m <- match(paste(grid$source, grid$year), paste(counts$source, counts$year))
  grid[, documents := ifelse(is.na(m), 0L, counts$documents[m])]
  grid[, cumulative := cumsum(documents), by = "source"]
  if (!cumulative) grid[, cumulative := NULL]
  as_result(grid)
}
