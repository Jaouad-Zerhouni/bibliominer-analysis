# Production and actor indicators. A document is never counted twice: an
# institution of three authors of one article counts one document.

# eid -> citations, an integer, never NA.
citations_of <- function(corpus) {
  x <- corpus$documents$cited_by
  x[is.na(x)] <- 0L
  as.integer(x)
}

doc_citations <- function(corpus) {
  data.table::data.table(eid = corpus$documents$eid, citations = citations_of(corpus))
}

# Left join: the left rows in their order, each with its first match.
left_join <- function(x, y, by) {
  m <- match(do.call(paste, c(unclass(x[, by, with = FALSE]), sep = "\x1f")),
             do.call(paste, c(unclass(y[, by, with = FALSE]), sep = "\x1f")))
  for (col in setdiff(names(y), by)) data.table::set(x, j = col, value = y[[col]][m])
  x
}

COUNTINGS <- c("full", "fractional")

# Weight of each (document, entity) row in fractional counting: 1 divided by
# the entities of that document, so that every document weighs 1 in all.
fractional_share <- function(pairs, entity) {
  n <- pairs[, list(n = data.table::uniqueN(get(entity))), by = "eid"]
  1 / n$n[match(pairs$eid, n$eid)]
}

check_counting <- function(counting) {
  if (!counting %in% COUNTINGS) {
    stop(sprintf("counting must be 'full' or 'fractional', not '%s'", counting), call. = FALSE)
  }
}

# Rounded, then ranked by the counting asked, citations next; ties keep the
# alphabetical order of the grouping.
ranked <- function(g, counting) {
  check_counting(counting)
  first <- if (counting == "full") "documents" else "documents_fractional"
  g[, documents_fractional := np_round(documents_fractional, 2)]
  g[py_order(-g[[first]], -g$citations)]
}

# The first n rows; every row for NULL.
head_n <- function(x, n) {
  if (is.null(n)) return(x)
  utils::head(x, n)
}

# The most frequent value, the smallest on a tie.
mode_first <- function(x) {
  x <- x[!is.na(x)]
  if (!length(x)) return(NA_character_)
  counts <- table(x)
  nm <- names(counts)
  nm[py_order(-as.integer(counts), nm)][1]
}

nonblank <- function(x) !is.na(x) & nzchar(py_strip(as.character(x)))

#' Production indicators
#'
#' Documents and citations per year, country, organisation, author, source,
#' keyword and document type. A document is never counted twice for the same
#' entity. `documents` is full counting (a Moroccan-Spanish document counts
#' once for each country); `documents_fractional` shares each document
#' equally between its countries, organisations or authors; `counting`
#' chooses which one ranks.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param n How many rows (the top `n`); `NULL` for all.
#' @param counting "full" or "fractional".
#' @param level "parent" (the institution: university, company, hospital) or
#'   "subparent" (the unit that produces: laboratory, department).
#' @param kind Keywords read: "author" (the only ones the analysis reads).
#' @param min_documents The smallest number of documents shown.
#' @param cumulative Add the cumulative production.
#' @return A data frame.
#' @examples
#' corpus <- example_corpus()
#' production_by_year(corpus)
#' production_by_country(corpus, n = 5)
#' top_institutions(corpus, n = 5)
#' top_authors(corpus, n = 5, counting = "fractional")
#' document_types(corpus)
#' document_languages(corpus)
#' @name production
NULL

#' @rdname production
#' @export
production_by_year <- function(corpus) {
  check_corpus(corpus)
  d <- data.table::data.table(eid = corpus$documents$eid, year = corpus$documents$year,
                              citations = citations_of(corpus))
  d <- d[!is.na(year)]
  if (!nrow(d)) {
    return(data.frame(year = integer(), documents = integer(), citations = integer(),
                      citations_per_doc = numeric(), cumulative = integer()))
  }
  g <- d[, list(documents = data.table::uniqueN(eid), citations = sum(citations)), keyby = "year"]
  full <- data.table::data.table(year = seq(min(g$year), max(g$year)))
  m <- match(full$year, g$year)
  full[, documents := ifelse(is.na(m), 0L, g$documents[m])]
  full[, citations := ifelse(is.na(m), 0L, g$citations[m])]
  # A year without documents has no mean: empty, not zero.
  full[, citations_per_doc := np_round(ifelse(documents > 0, citations / documents, NA_real_), 2)]
  full[, cumulative := cumsum(documents)]
  as_result(full)
}

#' @rdname production
#' @export
production_by_country <- function(corpus, n = NULL, counting = "full") {
  check_corpus(corpus)
  a <- corpus$affiliations
  a <- a[nonblank(a$country)]
  if (!nrow(a)) {
    return(data.frame(country = character(), documents = integer(),
                      documents_fractional = numeric(), citations = integer()))
  }
  pairs <- unique(a[, c("eid", "country")])
  pairs[, share := fractional_share(pairs, "country")]
  pairs <- left_join(pairs, doc_citations(corpus), "eid")
  g <- pairs[, list(documents = data.table::uniqueN(eid), documents_fractional = sum(share),
                    citations = sum(citations)), keyby = "country"]
  g <- ranked(g, counting)
  as_result(if (!is.null(n) && n != 0) utils::head(g, n) else g)
}

ORG_LEVELS <- c(parent = "parent1", subparent = "subparent")

org_column <- function(level = "parent") {
  if (!level %in% names(ORG_LEVELS)) {
    stop(sprintf("level must be 'parent' or 'subparent', not '%s'", level), call. = FALSE)
  }
  ORG_LEVELS[[level]]
}

PARENT_COLUMNS <- c("parent1", "parent2")

# One row per (affiliation, parent organisation), column `institution`: an
# affiliation with a double attachment counts for both organisations; a
# parent 2 identical to parent 1 counts only once.
institution_rows <- function(affiliations) {
  frames <- list()
  for (col in PARENT_COLUMNS) {
    if (!col %in% names(affiliations)) next
    v <- py_strip(as.character(affiliations[[col]]))
    keep <- !is.na(v) & nzchar(v)
    kept <- data.table::copy(affiliations[keep])
    kept[, institution := v[keep]]
    frames[[length(frames) + 1L]] <- kept
  }
  if (!length(frames)) {
    out <- data.table::copy(affiliations[0])
    out[, institution := character()]
    return(out)
  }
  out <- data.table::rbindlist(frames, use.names = TRUE)
  key <- c(intersect(c("eid", "aff_pos"), names(out)), "institution")
  out[!duplicated(out[, key, with = FALSE])]
}

# Usable affiliations for this level, column `org`; researchers without an
# affiliation ("Independent researcher") are not an organisation.
org_frame <- function(corpus, level = "parent") {
  col <- org_column(level)
  empty <- empty_table(c(eid = "character", org = "character", country = "character",
                         parent1 = "character"))
  if (level == "parent") {
    a <- institution_rows(corpus$affiliations)
    a <- a[institution != INDEPENDENT_LABEL]
    if (!nrow(a)) return(empty)
    return(data.table::data.table(eid = a$eid, org = a$institution, country = a$country,
                                  parent1 = a$institution))
  }
  a <- corpus$affiliations
  a <- a[nonblank(a[[col]])]
  a <- a[a[[col]] != INDEPENDENT_LABEL]
  if (!nrow(a)) return(empty)
  units_told_apart(data.table::data.table(eid = a$eid, org = a[[col]], country = a$country,
                                          parent1 = a$parent1))
}

# One unit's name under two institutions names two units (the "Faculty of Sciences" of each
# university): each takes its institution, "Faculty of Sciences (University A)", so no ranking
# or network adds them up. A unit found under one institution keeps its name.
units_told_apart <- function(out) {
  has <- nonblank(out$parent1)
  if (!any(has)) return(out)
  parents <- py_strip(as.character(out$parent1))
  per <- tapply(parents[has], out$org[has], function(x) length(unique(x)))
  shared <- names(per)[per >= 2]
  if (!length(shared)) return(out)
  hit <- has & out$org %in% shared
  out$org[hit] <- paste0(out$org[hit], " (", parents[hit], ")")
  out
}

#' @rdname production
#' @export
top_institutions <- function(corpus, n = 20, level = "parent", counting = "full") {
  check_corpus(corpus)
  a <- org_frame(corpus, level)
  if (!nrow(a)) {
    return(data.frame(institution = character(), documents = integer(),
                      documents_fractional = numeric(), citations = integer(),
                      country = character()))
  }
  pairs <- a[!duplicated(a[, c("eid", "org")]), c("eid", "org", "country")]
  pairs[, share := fractional_share(pairs, "org")]
  pairs <- left_join(pairs, doc_citations(corpus), "eid")
  g <- pairs[, list(documents = data.table::uniqueN(eid), documents_fractional = sum(share),
                    citations = sum(citations), country = mode_first(country)), keyby = "org"]
  data.table::setnames(g, "org", "institution")
  as_result(head_n(ranked(g, counting), n))
}

#' @rdname production
#' @export
institutions_over_time <- function(corpus, n = 10, level = "parent", cumulative = TRUE) {
  check_corpus(corpus)
  empty <- data.frame(institution = character(), year = integer(), documents = integer(),
                      cumulative = integer())
  aff <- org_frame(corpus, level)
  if (!nrow(aff)) return(empty)
  pairs <- unique(aff[, c("eid", "org")])
  pairs[, year := corpus$documents$year[match(eid, corpus$documents$eid)]]
  pairs <- pairs[!is.na(year)]
  if (!nrow(pairs)) return(empty)
  per <- pairs[, list(n = data.table::uniqueN(eid)), keyby = "org"]
  top <- head_n(per$org[py_order(-per$n)], n)
  pairs <- pairs[org %in% top]
  counts <- pairs[, list(documents = data.table::uniqueN(eid)), by = c("org", "year")]
  years <- seq(min(pairs$year), max(pairs$year))
  grid <- data.table::CJ(org = top, year = years, sorted = FALSE)
  grid <- grid[py_order(match(org, top), year)]
  m <- match(paste(grid$org, grid$year), paste(counts$org, counts$year))
  grid[, documents := ifelse(is.na(m), 0L, counts$documents[m])]
  grid[, cumulative := cumsum(documents), by = "org"]
  if (!cumulative) grid[, cumulative := NULL]
  data.table::setnames(grid, "org", "institution")
  as_result(grid)
}

#' @rdname production
#' @export
institutions_by_country <- function(corpus, n = 20, level = "parent") {
  check_corpus(corpus)
  aff <- org_frame(corpus, level)
  aff <- aff[!is.na(country)]
  if (!nrow(aff)) {
    return(data.frame(country = character(), institutions = integer(), documents = integer(),
                      top_institution = character()))
  }
  pairs <- unique(aff[, c("eid", "org", "country")])
  per <- pairs[, list(n = data.table::uniqueN(eid)), keyby = c("country", "org")]
  rows <- per[, list(institutions = .N, top_institution = org[py_order(-n)][1]), keyby = "country"]
  docs <- pairs[, list(documents = data.table::uniqueN(eid)), by = "country"]
  rows[, documents := docs$documents[match(country, docs$country)]]
  rows <- rows[py_order(-documents, -institutions), c("country", "institutions", "documents",
                                                       "top_institution")]
  as_result(head_n(rows, n))
}

#' @rdname production
#' @export
org_hierarchy <- function(corpus, n = 20, min_documents = 1) {
  check_corpus(corpus)
  empty <- data.frame(parent = character(), subparent = character(), documents = integer(),
                      citations = integer(), parent_documents = integer(), share = numeric())
  base <- institution_rows(corpus$affiliations)
  base <- base[institution != INDEPENDENT_LABEL]
  base[, parent1 := institution]
  a <- base[nonblank(base$subparent)]
  if (!nrow(a)) return(empty)
  pairs <- unique(a[, c("eid", "parent1", "subparent")])
  pairs <- left_join(pairs, doc_citations(corpus), "eid")
  g <- pairs[, list(documents = data.table::uniqueN(eid), citations = sum(citations)),
             keyby = c("parent1", "subparent")]
  data.table::setnames(g, "parent1", "parent")
  totals <- unique(base[, c("eid", "parent1")])[, list(parent_documents = data.table::uniqueN(eid)),
                                                  by = "parent1"]
  g[, parent_documents := totals$parent_documents[match(parent, totals$parent1)]]
  g[, share := np_round(100 * documents / parent_documents, 1)]
  g <- g[documents >= min_documents]
  g <- g[py_order(-parent_documents, parent, -documents)]
  as_result(head_n(g, n))
}

#' @rdname production
#' @export
top_authors <- function(corpus, n = 20, counting = "full") {
  check_corpus(corpus)
  a <- corpus$authors
  a <- a[nonblank(a$name)]
  if (!nrow(a)) {
    return(data.frame(author = character(), scopus_id = character(), institution = character(),
                      country = character(), documents = integer(),
                      documents_fractional = numeric(), citations = integer(),
                      first_author = integer(), affiliations = character()))
  }
  a <- left_join(data.table::copy(a), doc_citations(corpus), "eid")
  a[, is_first := !is.na(position) & position == 1]
  a[, key := person_key(a)]
  a <- a[!duplicated(a[, c("eid", "key")])]
  a[, share := fractional_share(a, "key")]
  labels <- person_labels(a)
  g <- a[, list(scopus_id = scopus_id[!is.na(scopus_id)][1],
                documents = data.table::uniqueN(eid), documents_fractional = sum(share),
                citations = sum(citations), first_author = as.integer(sum(is_first))),
         keyby = "key"]
  g[, author := unname(labels[key])]
  g <- g[, c("key", "author", "scopus_id", "documents", "documents_fractional", "citations",
             "first_author")]
  as_result(with_affiliations(head_n(ranked(g, counting), n), corpus))
}

#' @rdname production
#' @export
top_sources <- function(corpus, n = 20) {
  check_corpus(corpus)
  d <- data.table::data.table(eid = corpus$documents$eid, source = corpus$documents$source,
                              citations = citations_of(corpus))
  d <- d[nonblank(source)]
  if (!nrow(d)) return(data.frame(source = character(), documents = integer(), citations = integer()))
  g <- d[, list(documents = data.table::uniqueN(eid), citations = sum(citations)), keyby = "source"]
  as_result(head_n(g[py_order(-documents, -citations)], n))
}

#' @rdname production
#' @export
top_keywords <- function(corpus, n = 30, kind = "author") {
  check_corpus(corpus)
  k <- keyword_table(corpus$keywords, kind)
  k <- k[!is.na(k$keyword)]
  if (!nrow(k)) return(data.frame(keyword = character(), documents = integer()))
  k <- data.table::copy(k)
  k[, norm := py_lower(py_strip(keyword))]
  g <- k[, list(keyword = mode_first(keyword), documents = data.table::uniqueN(eid)), keyby = "norm"]
  g <- g[py_order(-documents), c("keyword", "documents")]
  as_result(head_n(g, n))
}

#' @rdname production
#' @export
document_types <- function(corpus) {
  check_corpus(corpus)
  d <- corpus$documents
  d <- d[nonblank(d$doc_type)]
  if (!nrow(d)) return(data.frame(doc_type = character(), documents = integer(), share = numeric()))
  g <- d[, list(documents = data.table::uniqueN(eid)), keyby = "doc_type"]
  g <- g[py_order(-documents)]
  total <- sum(g$documents)
  g[, share := if (total) np_round(100 * documents / total, 1) else 0]
  as_result(g)
}

#' @rdname production
#' @export
document_languages <- function(corpus) {
  counts <- language_breakdown(corpus)
  if (!length(counts)) {
    return(data.frame(language = character(), documents = integer(), share = numeric()))
  }
  g <- data.table::data.table(language = names(counts), documents = as.integer(counts))
  total <- sum(g$documents)
  g[, share := np_round(100 * documents / total, 1)]
  as_result(g)
}
