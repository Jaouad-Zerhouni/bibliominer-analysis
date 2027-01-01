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

# A, R, AR, hc, hI and hm on the h core (the h most cited documents, ties in
# the order given: identifier order). AR and hc divide by the age, the
# corpus's last year minus the document's year plus one; a document without
# a year is left out of both.
h_variants <- function(citations, years, authors = NULL, last_year = NA) {
  c <- as.numeric(citations)
  c[is.na(c) | c < 0] <- 0
  y <- suppressWarnings(as.numeric(years))
  a <- if (is.null(authors)) rep(1, length(c)) else as.numeric(authors)
  a[is.na(a) | a < 1] <- 1
  out <- list(hi_index = 0, hm_index = 0, hc_index = 0L, a_index = 0, r_index = 0,
              ar_index = 0)
  if (!length(c)) return(out)
  o <- order(-c, method = "radix")
  c <- c[o]
  y <- y[o]
  a <- a[o]
  h <- h_index(c)
  known <- !is.na(y)
  if (!is.na(last_year) && any(known)) {
    age <- ifelse(known, as.numeric(last_year) - y + 1, NA_real_)
    age <- ifelse(!is.na(age) & age < 1, 1, age)
    scores <- ifelse(known, 4 * c / age, -1)
    out$hc_index <- h_index(scores)
    if (h > 0) {
      core <- known[seq_len(h)]
      out$ar_index <- py_round(sqrt(sum((c[seq_len(h)] / age[seq_len(h)])[core])), 2)
    }
  }
  effective <- cumsum(1 / a)
  ok <- c >= effective
  out$hm_index <- if (any(ok)) py_round(max(effective[ok]), 2) else 0
  if (h > 0) {
    core <- seq_len(h)
    out$a_index <- py_round(sum(c[core]) / h, 2)
    out$r_index <- py_round(sqrt(sum(c[core])), 2)
    out$hi_index <- py_round(h * h / sum(a[core]), 2)
  }
  out
}

H_VARIANTS <- c("hi_index", "hm_index", "hc_index", "a_index", "r_index", "ar_index")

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
#' `impact()`: h, g, i10 and e indices of the whole corpus, mean citations,
#' and the variants of h computed on the h core (the h most cited documents,
#' ties in identifier order): A (Jin), the mean citations of the core; R, the
#' square root of its citations; AR, the same with each document's citations
#' divided by its age; hc (Sidiropoulos et al.), the h of the scores
#' `4 c / age`, which favours recent work. The age is the corpus's last year
#' minus the document's year, plus one.
#' `authors_impact()`: authors ranked by h-index, with their g, m, e and i10
#' indices, the same variants, hI (Batista et al., `h^2 / N_a`, N_a the
#' authors of the core documents) and hm (Schreiber, h with each document
#' counted for `1/authors` of a rank), and their authorship ranks (an author is their Scopus identifier if
#' it exists, otherwise their name), the institution they sign the most
#' documents with, its country, and all their institutions with their documents
#' (`affiliations`). `institutions_impact()`: the same per
#' organisation. `normalized_citations()`: citations over the mean of the
#' publication year (1 = the mean of its year; no value for an unfinished last
#' year).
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
  d <- corpus$documents
  o <- py_order(d$eid)
  years <- d$year[o]
  v <- h_variants(cites[o], years, NULL,
                  if (any(!is.na(years))) max(years, na.rm = TRUE) else NA)
  list(documents = length(cites), citations = s$citations,
       citations_per_doc = s$citations_per_doc, h_index = h_index(cites),
       g_index = g_index(cites), i10_index = i10_index(cites), e_index = e_index(cites),
       hc_index = v$hc_index, a_index = v$a_index, r_index = v$r_index,
       ar_index = v$ar_index,
       uncited = s$uncited, citations_unknown = s$citations_unknown,
       citation_sources = s$citation_sources)
}

IMPACT_INDICES <- c("documents", "citations", "h_index", "g_index", "m_index", "e_index",
                    "i10_index", H_VARIANTS, "first_author", "second_author", "third_author",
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
                                   i10_index = "integer", hi_index = "numeric",
                                   hm_index = "numeric", hc_index = "integer",
                                   a_index = "numeric", r_index = "numeric",
                                   ar_index = "numeric", first_author = "integer",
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
  # The variants of h read the documents in identifier order.
  n_authors <- authors_per_document(corpus)
  by_eid <- per_doc[py_order(per_doc$eid)]
  by_eid[, n_authors := unname(n_authors[eid])]
  variants <- by_eid[, h_variants(citations, year, n_authors, corpus_last), by = "key"]
  out <- cbind(out, variants[match(out$key, variants$key), H_VARIANTS, with = FALSE])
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
                      h_index = integer(), g_index = integer(), m_index = numeric(),
                      hc_index = integer(), a_index = numeric(), r_index = numeric(),
                      ar_index = numeric(), first_year = integer(), country = character()))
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
    o <- py_order(eid)
    v <- h_variants(citations[o], year[o], NULL, corpus_last)
    list(documents = data.table::uniqueN(eid), citations = as.integer(sum(citations)),
         h_index = h, g_index = g_index(citations), m_index = m_index(h, fy, corpus_last),
         hc_index = v$hc_index, a_index = v$a_index, r_index = v$r_index,
         ar_index = v$ar_index, first_year = as.integer(fy), country = mode_first(country))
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
  # No value for an unfinished last year: its documents have had no time to be
  # cited.
  unfinished <- partial_years(docs_per_year(corpus))
  d[!is.na(year) & year %in% unfinished, normalized_citations := NA_real_]
  as_result(d[, c("eid", "citations", "year_mean_citations", "normalized_citations")])
}

TOP_SHARE_UNITS <- c("authors", "institutions", "countries", "sources")

# Each document's part in the `share` most cited of its year and type
# (Waltman & Schreiber): a group of n documents holds share * n places,
# documents tied at the threshold sharing the places left; an uncited document
# is never in the top. A missing year or type is a group of its own.
top_cited_weights <- function(corpus, share = 0.10) {
  d <- corpus$documents
  out <- data.table::data.table(eid = d$eid, citations = as.numeric(citations_of(corpus)),
                                top = 0)
  key <- paste(ifelse(is.na(d$year), "", as.character(as.integer(d$year))),
               ifelse(is.na(d$doc_type), "", as.character(d$doc_type)), sep = "|")
  for (k in unique(key)) {
    idx <- which(key == k)
    c <- out$citations[idx]
    places <- share * length(c)
    w <- numeric(length(c))
    for (value in sort(unique(c), decreasing = TRUE)) {
      if (value <= 0) break
      above <- sum(c > value)
      tied <- c == value
      overlap <- max(0, min(above + sum(tied), places) - above)
      if (overlap <= 0) break
      w[tied] <- overlap / sum(tied)
    }
    out$top[idx] <- w
  }
  out
}

#' Share of the most cited documents
#'
#' The share of each actor's documents among the 10 % (`share`) most cited of
#' their year and type, PP(top 10 %), by full counting. In a group of n
#' documents the top holds `share * n` places; documents tied at the threshold
#' share the places left, so a group always gives exactly `share * n`; an
#' uncited document never belongs to the top. `relative` divides the share by
#' the corpus's own: above 1, more than its share of the most cited.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param unit "authors", "institutions", "countries" or "sources".
#' @param share The share of the most cited, 0.10 for the top 10 %.
#' @param n How many rows; `NULL` (or 0) for all.
#' @param min_documents Actors with fewer documents are left out.
#' @return A data frame: the actor, `documents`, `top_documents`, `pp_top` (%),
#'   `relative`.
#' @examples
#' top_cited_share(example_corpus(), "countries")
#' @export
top_cited_share <- function(corpus, unit = "countries", share = 0.10, n = 20,
                            min_documents = 5) {
  check_corpus(corpus)
  if (!unit %in% TOP_SHARE_UNITS) {
    stop("unit must be one of ", paste(TOP_SHARE_UNITS, collapse = ", "), call. = FALSE)
  }
  name <- c(authors = "author", institutions = "institution", countries = "country",
            sources = "source")[[unit]]
  empty <- stats::setNames(data.frame(character(), integer(), numeric(), numeric(), numeric(),
                                      stringsAsFactors = FALSE),
                           c(name, "documents", "top_documents", "pp_top", "relative"))
  w <- top_cited_weights(corpus, share)
  if (!nrow(w)) return(empty)
  corpus_share <- 100 * sum(w$top) / nrow(w)
  labels <- NULL
  pairs <- switch(unit,
    sources = data.table::data.table(eid = corpus$documents$eid, k = corpus$documents$source),
    countries = data.table::data.table(eid = corpus$affiliations$eid,
                                       k = corpus$affiliations$country),
    institutions = {
      f <- org_frame(corpus, "parent")
      data.table::data.table(eid = f$eid, k = f$org)
    },
    authors = {
      a <- corpus$authors
      a <- data.table::copy(a[nonblank(a$name)])
      a[, key := person_key(a)]
      labels <- person_labels(a)
      data.table::data.table(eid = a$eid, k = a$key)
    })
  pairs <- pairs[!is.na(eid) & !is.na(k) & nonblank(k)]
  pairs <- unique(pairs)
  if (!nrow(pairs)) return(empty)
  pairs[, top := w$top[match(eid, w$eid)]]
  pairs <- pairs[!is.na(top)]
  g <- pairs[, list(documents = .N, top_documents = sum(top)), by = "k"]
  g <- g[py_order(g$k)]
  g <- g[documents >= min_documents]
  if (!nrow(g)) return(empty)
  pp <- 100 * g$top_documents / g$documents
  out <- data.frame(name = if (is.null(labels)) g$k else unname(labels[g$k]),
                    documents = as.integer(g$documents),
                    top_documents = np_round(g$top_documents, 2),
                    pp_top = np_round(pp, 1),
                    relative = if (corpus_share > 0) np_round(pp / corpus_share, 2) else NA_real_,
                    stringsAsFactors = FALSE)
  names(out)[1] <- name
  out <- out[py_order(-out$pp_top, -out$documents), , drop = FALSE]
  rownames(out) <- NULL
  as_result(if (!is.null(n) && n != 0) utils::head(out, n) else out)
}
