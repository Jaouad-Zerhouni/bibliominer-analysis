# Self-citations: a citation is a self-citation at
# a level when the citing and the cited document share an entity at that
# level (an author, an organisation, a country). Only the citations internal
# to the corpus are seen: the measured rate is a floor, never the real rate.

SELF_CITATION_LEVELS <- c("authors", "institutions", "countries")

# (eid, key) pairs of the documents' entities at a level.
level_members <- function(corpus, level) {
  if (level == "authors") {
    a <- corpus$authors
    a <- a[nonblank(a$name)]
    if (!nrow(a)) return(NULL)
    return(unique(data.table::data.table(eid = a$eid, ent = person_key(a))))
  }
  if (level == "institutions") {
    o <- org_frame(corpus, "parent")
    if (!nrow(o)) return(NULL)
    return(unique(data.table::data.table(eid = o$eid, ent = o$org)[!is.na(ent)]))
  }
  if (level == "countries") {
    f <- corpus$affiliations
    f <- f[nonblank(f$country)]
    if (!nrow(f)) return(NULL)
    return(unique(data.table::data.table(eid = f$eid, ent = f$country)))
  }
  NULL
}

self_citation_rate <- function(corpus, level = "authors", pairs = citation_pairs(corpus)) {
  base <- list(level = level, citations = 0L, self_citations = 0L, external = 0L,
               self_rate = NA_real_)
  if (!nrow(pairs)) return(base)
  members <- level_members(corpus, level)
  if (is.null(members)) return(base)
  p <- data.table::data.table(i = seq_len(nrow(pairs)), citing = pairs$citing, cited = pairs$cited)
  a <- merge(p, members, by.x = "citing", by.y = "eid", allow.cartesian = TRUE)
  b <- merge(a, members, by.x = c("cited", "ent"), by.y = c("eid", "ent"))
  total <- nrow(pairs)
  self <- data.table::uniqueN(b$i)
  list(level = level, citations = total, self_citations = self, external = total - self,
       self_rate = if (total) py_round(100 * self / total, 1) else NA_real_)
}

#' Self-citations
#'
#' `self_citation_summary()`: the self-citation rate at the author,
#' institution and country levels. `authors_self_citation()`: per author, the
#' citations received from within the corpus and how many came from documents
#' they signed themselves. Only citations internal to the corpus are seen: the
#' rate is a floor.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param n How many authors; `NULL` for all.
#' @param min_citations The fewest local citations shown.
#' @return A data frame.
#' @examples
#' corpus <- example_corpus()
#' self_citation_summary(corpus)
#' authors_self_citation(corpus, n = 5)
#' @export
self_citation_summary <- function(corpus) {
  check_corpus(corpus)
  pairs <- citation_pairs(corpus)
  rows <- lapply(SELF_CITATION_LEVELS, function(l) {
    as.data.frame(self_citation_rate(corpus, l, pairs), stringsAsFactors = FALSE)
  })
  as_result(do.call(rbind, rows))
}

#' @rdname self_citation_summary
#' @export
authors_self_citation <- function(corpus, n = 20, min_citations = 1) {
  check_corpus(corpus)
  empty <- data.frame(author = character(), documents = integer(), local_citations = integer(),
                      self_citations = integer(), external_citations = integer(),
                      self_rate = numeric())
  pairs <- citation_pairs(corpus)
  a <- corpus$authors
  a <- a[nonblank(a$name)]
  if (!nrow(pairs) || !nrow(a)) return(empty)
  a <- data.table::copy(a)
  a[, key := person_key(a)]
  members <- unique(a[, c("eid", "key")])
  order_keys <- unique(a$key)
  docs <- members[, list(documents = .N), by = "key"]
  names_ <- a[, list(name = mode_first(name)), by = "key"]
  p <- data.table::data.table(citing = pairs$citing, cited = pairs$cited)
  received <- merge(p, members, by.x = "cited", by.y = "eid", allow.cartesian = TRUE)
  received[, self := paste(citing, key) %in% paste(members$eid, members$key)]
  stats_ <- received[, list(total = .N, own = sum(self)), by = "key"]
  out <- data.table::data.table(person = order_keys)
  out[, total := stats_$total[match(person, stats_$key)]]
  out[, own := stats_$own[match(person, stats_$key)]]
  out[is.na(total), total := 0L]
  out[is.na(own), own := 0L]
  out <- out[total >= min_citations]
  if (!nrow(out)) return(empty)
  res <- data.table::data.table(
    author = names_$name[match(out$person, names_$key)],
    documents = docs$documents[match(out$person, docs$key)],
    local_citations = as.integer(out$total), self_citations = as.integer(out$own),
    external_citations = as.integer(out$total - out$own),
    self_rate = ifelse(out$total > 0, py_round(100 * out$own / out$total, 1), 0))
  res <- res[py_order(-local_citations, -self_rate)]
  as_result(head_n(res, if (!is.null(n) && n == 0) NULL else n))
}
