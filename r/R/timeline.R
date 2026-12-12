# Timelines: authors, terms and mean citations year by year.

#' Timelines
#'
#' `authors_over_time()`: yearly production of the top `n` authors, only the
#' years they published (an interruption is information).
#' `word_dynamics()`: occurrences of the top `n` keywords, every year present.
#' `average_citations_per_year()`: mean citations per article by publication
#' year, and divided by the years the articles had to be cited.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param n How many authors or keywords.
#' @param kind Keywords read: "author".
#' @param cumulative Add the cumulative count.
#' @return A data frame.
#' @examples
#' corpus <- example_corpus()
#' authors_over_time(corpus, n = 5)
#' head(word_dynamics(corpus, n = 5))
#' @export
authors_over_time <- function(corpus, n = 12) {
  check_corpus(corpus)
  empty <- data.frame(author = character(), year = integer(), documents = integer(),
                      citations = integer(), citations_per_year = numeric(), cumulative = integer())
  a <- person_rows(corpus)
  if (!nrow(a)) return(empty)
  labels <- person_labels(a)
  d <- corpus$documents
  m <- match(a$eid, d$eid)
  a <- data.table::data.table(eid = a$eid, name = unname(labels[a$key]), year = d$year[m],
                              citations = citations_of(corpus)[m])
  a <- a[!is.na(year)]
  if (!nrow(a)) return(empty)
  per <- a[, list(n = data.table::uniqueN(eid)), keyby = "name"]
  top <- utils::head(per$name[py_order(-per$n)], n)
  a <- a[name %in% top]
  last_year <- max(d$year, na.rm = TRUE)
  out <- a[, list(documents = data.table::uniqueN(eid), citations = as.integer(sum(citations))),
           keyby = c("name", "year")]
  data.table::setnames(out, "name", "author")
  out[, citations_per_year := np_round(citations / pmax(last_year - year + 1, 1), 2)]
  out[, cumulative := cumsum(documents), by = "author"]
  out <- out[py_order(match(author, top), year)]
  as_result(out[, names(empty), with = FALSE])
}

#' @rdname authors_over_time
#' @export
word_dynamics <- function(corpus, n = 10, kind = "author", cumulative = TRUE) {
  check_corpus(corpus)
  empty <- data.frame(year = integer(), keyword = character(), occurrences = integer(),
                      cumulative = integer())
  k <- keyword_table(corpus$keywords, kind)
  k <- k[nonblank(k$keyword)]
  if (!nrow(k)) return(empty)
  d <- corpus$documents
  k <- data.table::data.table(eid = k$eid, keyword = k$keyword, year = d$year[match(k$eid, d$eid)])
  k <- k[!is.na(year)]
  k <- k[!duplicated(k[, c("eid", "keyword")])]
  if (!nrow(k)) return(empty)
  per <- k[, list(n = data.table::uniqueN(eid)), keyby = "keyword"]
  top <- utils::head(per$keyword[py_order(-per$n)], n)
  k <- k[keyword %in% top]
  counts <- k[, list(occurrences = data.table::uniqueN(eid)), by = c("keyword", "year")]
  years <- seq(min(k$year), max(k$year))
  grid <- data.table::data.table(keyword = rep(top, each = length(years)),
                                 year = rep(years, times = length(top)))
  m <- match(paste(grid$keyword, grid$year, sep = "\x1f"),
             paste(counts$keyword, counts$year, sep = "\x1f"))
  grid[, occurrences := ifelse(is.na(m), 0L, counts$occurrences[m])]
  grid[, cumulative := cumsum(occurrences), by = "keyword"]
  out <- grid[, c("year", "keyword", "occurrences", "cumulative")]
  if (!cumulative) out[, cumulative := NULL]
  as_result(out)
}

#' @rdname authors_over_time
#' @export
average_citations_per_year <- function(corpus) {
  check_corpus(corpus)
  d <- data.table::data.table(eid = corpus$documents$eid, year = corpus$documents$year,
                              citations = citations_of(corpus))[!is.na(year)]
  if (!nrow(d)) {
    return(data.frame(year = integer(), documents = integer(), mean_citations = numeric(),
                      mean_citations_per_year = numeric(), citable_years = integer()))
  }
  last_year <- max(d$year)
  out <- d[, list(documents = data.table::uniqueN(eid), mean_citations = mean(citations)),
           keyby = "year"]
  out[, citable_years := pmax(last_year - year + 1L, 1L)]
  out[, mean_citations_per_year := np_round(mean_citations / citable_years, 2)]
  out[, mean_citations := np_round(mean_citations, 2)]
  as_result(out)
}
