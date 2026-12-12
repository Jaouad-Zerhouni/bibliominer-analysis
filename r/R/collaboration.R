# Collaboration and productivity indicators.
#
#   Degree of collaboration C = Nm / (Nm + Ns)              (Subramanyam, 1983)
#   Collaborative index CI = sum(j f_j) / N                 (Lawani, 1980)
#   Collaboration coefficient CC = 1 - sum(f_j / j) / N     (Ajiferuke et al., 1988)
#   Modified CC MCC = A / (A - 1) x CC                      (Savanur & Srikanth, 2010)
#   CAI = (N_ij / N_i0) / (N_0j / N_00) x 100               (Garg & Padhi, 2001)
#   AAPP = documents / distinct authors
#   Price's law: the square root of the authors produces half of the signatures.

# Distinct people per document, sorted by eid in code-point order.
sorted_authors_per_document <- function(corpus) {
  per_doc <- authors_per_document(corpus)
  per_doc[py_order(names(per_doc))]
}

#' Collaboration indicators
#'
#' `collaboration_indicators()`: degree of collaboration, collaborative index,
#' collaboration coefficient and its modified form, average author
#' productivity. `authorship_pattern()`: documents by number of authors.
#' `cai()`: co-authorship index per period (100 = the corpus average).
#' `authorship_groups()`: 1, 2, 3 and 4+ authors, always the four rows.
#' `price_law()`: does the square root of the authors produce half?
#'
#' @param corpus A `bibliominer_corpus`.
#' @param block_years Years per period of the CAI.
#' @return A named list or a data frame.
#' @examples
#' corpus <- example_corpus()
#' collaboration_indicators(corpus)
#' authorship_pattern(corpus)
#' @export
collaboration_indicators <- function(corpus) {
  check_corpus(corpus)
  per_doc <- authors_per_document(corpus)
  n <- length(per_doc)
  if (n == 0) {
    return(list(documents = 0L, single_authored = 0L, multi_authored = 0L,
                degree_of_collaboration = NULL, collaborative_index = NULL,
                collaborative_coefficient = NULL, modified_collaborative_coefficient = NULL,
                authors = 0L, aapp = NULL, max_authors = 0L))
  }
  single <- sum(per_doc == 1)
  multi <- n - single
  f <- table(per_doc)
  j <- as.numeric(names(f))
  fj <- as.numeric(f)
  ci <- sum(j * fj) / n
  cc <- 1 - sum(fj / j) / n
  na <- n_authors(corpus)
  mcc <- if (na > 1) cc * na / (na - 1) else 0
  list(documents = n, single_authored = single, multi_authored = multi,
       degree_of_collaboration = py_round(multi / n, 4),
       collaborative_index = py_round(ci, 4),
       collaborative_coefficient = py_round(cc, 4),
       modified_collaborative_coefficient = py_round(mcc, 4),
       authors = na, aapp = if (na) py_round(n / na, 4) else NULL,
       max_authors = as.integer(max(per_doc)))
}

#' @rdname collaboration_indicators
#' @export
authorship_pattern <- function(corpus) {
  check_corpus(corpus)
  per_doc <- authors_per_document(corpus)
  if (!length(per_doc)) return(data.frame(authors = integer(), documents = integer(), share = numeric()))
  f <- table(per_doc)
  docs <- as.integer(f)
  data.frame(authors = as.integer(names(f)), documents = docs,
             share = np_round(100 * docs / sum(docs), 2))
}

CAI_BINS <- c(single = 1, two = 2, three = 3, multi = 4)

#' @rdname collaboration_indicators
#' @export
cai <- function(corpus, block_years = 5) {
  check_corpus(corpus)
  empty <- data.frame(period = character(), documents = integer(), single = integer(),
                      two = integer(), three = integer(), multi = integer(),
                      cai_single = numeric(), cai_two = numeric(), cai_three = numeric(),
                      cai_multi = numeric())
  per_doc <- sorted_authors_per_document(corpus)
  if (!length(per_doc)) return(empty)
  d <- corpus$documents
  year <- d$year[match(names(per_doc), d$eid)]
  keep <- !is.na(year)
  per_doc <- per_doc[keep]
  year <- year[keep]
  if (!length(year)) return(empty)
  y0 <- min(year)
  block <- (year - y0) %/% block_years
  band <- ifelse(per_doc >= 4, "multi", names(CAI_BINS)[pmin(per_doc, 4)])
  n00 <- length(band)
  rows <- lapply(sort(unique(block)), function(b) {
    g <- band[block == b]
    ni0 <- length(g)
    start <- y0 + b * block_years
    end <- min(start + block_years - 1, max(year))
    row <- list(period = if (end > start) sprintf("%d-%d", start, end) else as.character(start),
                documents = ni0)
    for (name in names(CAI_BINS)) {
      nij <- sum(g == name)
      total_j <- sum(band == name)
      row[[name]] <- nij
      row[[paste0("cai_", name)]] <- if (ni0 && total_j) {
        py_round(((nij / ni0) / (total_j / n00)) * 100, 1)
      } else {
        NA_real_
      }
    }
    row
  })
  as_result(data.table::rbindlist(rows))
}

#' @rdname collaboration_indicators
#' @export
price_law <- function(corpus) {
  check_corpus(corpus)
  a <- corpus$authors
  a <- a[nonblank(a$name)]
  if (!nrow(a)) {
    return(list(authors = 0L, expected_core = 0L, observed_share = NULL,
                half_reached_with = NULL))
  }
  a <- data.table::copy(a)
  a[, key := person_key(a)]
  a <- a[!duplicated(a[, c("key", "eid")])]
  per <- a[, .N, keyby = "key"]
  counts <- per$N[py_order(-per$N)]
  na <- length(counts)
  total <- sum(counts)
  core <- as.integer(round(sqrt(na)))
  observed <- if (core) sum(utils::head(counts, core)) else 0
  reached <- if (total) sum(cumsum(counts) < total / 2) + 1L else 0L
  list(authors = na, signatures = total, expected_core = core,
       observed_share = if (total) py_round(100 * observed / total, 1) else NULL,
       half_reached_with = as.integer(reached))
}

#' @rdname collaboration_indicators
#' @export
authorship_groups <- function(corpus) {
  check_corpus(corpus)
  labels <- c("1 author", "2 authors", "3 authors", "4+ authors")
  a <- corpus$authors
  a <- a[nonblank(a$name)]
  d <- corpus$documents
  if (!nrow(a) || !nrow(d)) {
    return(data.frame(group = labels, min_authors = 1:4, documents = 0L, share = 0,
                      citations = 0L, citations_per_document = 0, stringsAsFactors = FALSE))
  }
  per_doc <- authors_per_document(corpus)
  n_auth <- unname(per_doc[d$eid])
  n_auth[is.na(n_auth)] <- 0L
  cites <- citations_of(corpus)
  keep <- n_auth > 0
  n_auth <- n_auth[keep]
  cites <- cites[keep]
  total <- length(n_auth)
  rows <- lapply(1:4, function(k) {
    sel <- if (k < 4) n_auth == k else n_auth >= 4
    n <- sum(sel)
    cs <- sum(cites[sel])
    data.frame(group = labels[k], min_authors = k, documents = n,
               share = if (total) py_round(100 * n / total, 1) else 0,
               citations = as.integer(cs),
               citations_per_document = if (n) py_round(cs / n, 2) else 0,
               stringsAsFactors = FALSE)
  })
  as_result(do.call(rbind, rows))
}
