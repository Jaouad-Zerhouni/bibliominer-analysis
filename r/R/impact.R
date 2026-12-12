# Impact indices: h, g and derived ones.
#
#   h (Hirsch, 2005): the largest h such that h documents each have at least
#     h citations;
#   g (Egghe, 2006): the largest g such that the g most cited documents total
#     at least g^2 citations.
# Citations are the database's (`Cited by`), the article's global citations.

clean_counts <- function(citations) {
  x <- as.numeric(citations)
  sort(x[!is.na(x) & x >= 0], decreasing = TRUE)
}

#' Impact indices of a series of citation counts
#'
#' `h_index()` (Hirsch, 2005), `g_index()` (Egghe, 2006), `i10_index()` (the
#' documents cited at least ten times), `e_index()` (Zhang, 2009: the excess
#' citations of the h-core) and `m_index()` (h over the years of activity, up
#' to the last year of the corpus, never the current year).
#'
#' @param citations Citation counts.
#' @param h An h-index.
#' @param first_year,last_year First year of activity and last year of the
#'   corpus.
#' @return A number; `m_index()` returns `NA` without years.
#' @examples
#' citations <- c(40, 18, 9, 6, 5, 2, 0)
#' h_index(citations)
#' g_index(citations)
#' i10_index(citations)
#' m_index(h_index(citations), first_year = 2015, last_year = 2024)
#' @export
h_index <- function(citations) {
  c <- clean_counts(citations)
  if (!length(c)) return(0L)
  ranks <- seq_along(c)
  as.integer(max(ifelse(c >= ranks, ranks, 0)))
}

#' @rdname h_index
#' @export
g_index <- function(citations) {
  c <- clean_counts(citations)
  if (!length(c)) return(0L)
  ranks <- seq_along(c)
  as.integer(max(ifelse(cumsum(c) >= ranks^2, ranks, 0)))
}

#' @rdname h_index
#' @export
i10_index <- function(citations) {
  x <- as.numeric(citations)
  as.integer(sum(!is.na(x) & x >= 10))
}

#' @rdname h_index
#' @export
e_index <- function(citations) {
  c <- clean_counts(citations)
  if (!length(c)) return(0)
  h <- h_index(c)
  if (h == 0) return(0)
  py_round(sqrt(max(sum(c[seq_len(h)]) - h^2, 0)), 2)
}

#' @rdname h_index
#' @export
m_index <- function(h, first_year, last_year) {
  if (is.null(first_year) || is.null(last_year) || is.na(first_year) || is.na(last_year)) {
    return(NA_real_)
  }
  span <- as.integer(last_year) - as.integer(first_year) + 1L
  if (span <= 0) return(NA_real_)
  py_round(h / span, 2)
}

# What the citation counts of a corpus are made of: an unknown count is left
# out of the mean and of the uncited; `citation_sources` counts the documents
# of each database, which do not index the same citing documents.
citation_summary <- function(documents) {
  cites <- documents$cited_by
  cites[is.na(cites)] <- 0L
  known <- if ("cited_known" %in% names(documents)) {
    k <- documents$cited_known
    k[is.na(k)] <- TRUE
    as.logical(k)
  } else {
    rep(TRUE, nrow(documents))
  }
  src <- if ("cited_by_source" %in% names(documents)) documents$cited_by_source[known] else NULL
  n_known <- sum(known)
  list(
    citations = as.integer(sum(cites)),
    citations_known = n_known,
    citations_unknown = length(cites) - n_known,
    citations_per_doc = if (n_known) py_round(sum(cites[known]) / n_known, 2) else 0,
    uncited = sum(cites == 0 & known),
    citation_sources = value_counts(src)
  )
}

# Counts as a named list: most frequent first, ties in order of first
# appearance.
value_counts <- function(x) {
  x <- as.character(x[!is.na(x)])
  if (!length(x)) return(stats::setNames(list(), character()))
  u <- unique(x)
  n <- tabulate(match(x, u), length(u))
  o <- order(-n, method = "radix")
  stats::setNames(as.list(as.integer(n[o])), u[o])
}

#' Impact of the corpus and of its actors
#'
#' `impact()`: h, g, i10 and e indices of the whole corpus, mean citations.
#' `authors_impact()`: authors ranked by h-index, with their g, m, e and i10
#' indices and their authorship ranks (an author is their Scopus identifier if
#' it exists, otherwise their name), the institution they sign the most
#' documents with, its country, and all their institutions with their documents
#' (`affiliations`). `institutions_impact()`: the same per
#' organisation. `normalized_citations()`: citations over the mean of the
#' publication year (1 = the mean of its year).
#'
#' The indices are computed on the documents of the corpus: an h-index of 6
#' means "6 documents of this corpus, each cited at least 6 times".
#'
#' @param corpus A `bibliominer_corpus`.
#' @param n How many rows; `NULL` (or 0) for all.
#' @param min_documents The smallest number of documents shown.
#' @param level "parent" or "subparent".
#' @return A named list or a data frame.
#' @examples
#' corpus <- example_corpus()
#' impact(corpus)
#' authors_impact(corpus, n = 5)
#' @export
impact <- function(corpus) {
  check_corpus(corpus)
  cites <- citations_of(corpus)
  s <- citation_summary(corpus$documents)
  list(documents = length(cites), citations = s$citations,
       citations_per_doc = s$citations_per_doc, h_index = h_index(cites),
       g_index = g_index(cites), i10_index = i10_index(cites), e_index = e_index(cites),
       uncited = s$uncited, citations_unknown = s$citations_unknown,
       citation_sources = s$citation_sources)
}

IMPACT_INDICES <- c("documents", "citations", "h_index", "g_index", "m_index", "e_index",
                    "i10_index", "first_author", "second_author", "third_author",
                    "later_author", "first_year", "last_year")

AUTHOR_IMPACT_COLUMNS <- c("author", "scopus_id", "institution", "country", IMPACT_INDICES,
                           "affiliations")

#' @rdname impact
#' @export
authors_impact <- function(corpus, n = 20, min_documents = 1) {
  check_corpus(corpus)
  empty <- as_result(empty_table(c(author = "character", scopus_id = "character",
                                   institution = "character", country = "character",
                                   documents = "integer", citations = "integer",
                                   h_index = "integer", g_index = "integer",
                                   m_index = "numeric", e_index = "numeric",
                                   i10_index = "integer", first_author = "integer",
                                   second_author = "integer", third_author = "integer",
                                   later_author = "integer", first_year = "integer",
                                   last_year = "integer", affiliations = "character")))
  a <- corpus$authors
  a <- a[nonblank(a$name)]
  if (!nrow(a)) return(empty)
  d <- corpus$documents
  a <- data.table::copy(a)
  m <- match(a$eid, d$eid)
  a[, year := d$year[m]]
  a[, citations := citations_of(corpus)[m]]
  a[is.na(citations), citations := 0L]
  a[, key := person_key(a)]
  corpus_last <- if (any(!is.na(d$year))) max(d$year, na.rm = TRUE) else NA
  labels <- person_labels(a)
  per_doc <- a[!duplicated(a[, c("key", "eid")])]
  out <- per_doc[, {
    h <- h_index(citations)
    fy <- if (all(is.na(year))) NA_integer_ else min(year, na.rm = TRUE)
    ly <- if (all(is.na(year))) NA_integer_ else max(year, na.rm = TRUE)
    r1 <- sum(position == 1, na.rm = TRUE)
    r2 <- sum(position == 2, na.rm = TRUE)
    r3 <- sum(position == 3, na.rm = TRUE)
    list(documents = .N, citations = as.integer(sum(citations)), h_index = h,
         g_index = g_index(citations), m_index = m_index(h, fy, corpus_last),
         e_index = e_index(citations), i10_index = i10_index(citations),
         first_author = as.integer(r1), second_author = as.integer(r2),
         third_author = as.integer(r3), later_author = as.integer(.N - r1 - r2 - r3),
         first_year = as.integer(fy), last_year = as.integer(ly))
  }, by = "key"]
  ids <- a[, list(sid = scopus_id[!is.na(scopus_id)][1]), by = "key"]
  out[, author := unname(labels[key])]
  out[, scopus_id := ids$sid[match(key, ids$key)]]
  out <- out[documents >= min_documents]
  out <- out[py_order(-h_index, -citations, -documents),
             c("key", "author", "scopus_id", IMPACT_INDICES), with = FALSE]
  if (!nrow(out)) return(empty)
  out <- if (!is.null(n) && n != 0) utils::head(out, n) else out
  as_result(with_affiliations(out, corpus)[, AUTHOR_IMPACT_COLUMNS, with = FALSE])
}

#' @rdname impact
#' @export
institutions_impact <- function(corpus, n = 20, level = "parent") {
  check_corpus(corpus)
  aff <- org_frame(corpus, level)
  if (!nrow(aff)) {
    return(data.frame(institution = character(), documents = integer(), citations = integer(),
                      h_index = integer(), g_index = integer(), country = character()))
  }
  pairs <- aff[!duplicated(aff[, c("eid", "org")]), c("eid", "org", "country")]
  d <- corpus$documents
  m <- match(pairs$eid, d$eid)
  pairs[, citations := citations_of(corpus)[m]]
  pairs[is.na(citations), citations := 0L]
  pairs[, year := d$year[m]]
  corpus_last <- if (any(!is.na(d$year))) max(d$year, na.rm = TRUE) else NA
  out <- pairs[, {
    h <- h_index(citations)
    fy <- if (all(is.na(year))) NA_integer_ else min(year, na.rm = TRUE)
    list(documents = data.table::uniqueN(eid), citations = as.integer(sum(citations)),
         h_index = h, g_index = g_index(citations), m_index = m_index(h, fy, corpus_last),
         first_year = as.integer(fy), country = mode_first(country))
  }, by = "org"]
  data.table::setnames(out, "org", "institution")
  out <- out[py_order(-h_index, -citations, -documents)]
  as_result(if (!is.null(n) && n != 0) utils::head(out, n) else out)
}

#' @rdname impact
#' @export
normalized_citations <- function(corpus) {
  check_corpus(corpus)
  d <- data.table::data.table(eid = corpus$documents$eid, citations = citations_of(corpus),
                              year = corpus$documents$year)
  d[, mean_ := NA_real_]
  d[!is.na(year), mean_ := mean(citations), by = "year"]
  d[, year_mean_citations := np_round(mean_, 2)]
  d[, normalized_citations := ifelse(!is.na(mean_) & mean_ > 0,
                                     np_round(citations / mean_, 3), 0)]
  as_result(d[, c("eid", "citations", "year_mean_citations", "normalized_citations")])
}
