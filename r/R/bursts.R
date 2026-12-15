# Bursts (Kleinberg, 2003, "Bursty and hierarchical structure in streams",
# Data Mining and Knowledge Discovery 7, 373-397).
#
# Two states per year: the usual rate p0 = R / D and a burst rate p1 = s p0;
# the cost of a state is the binomial log-likelihood of the year's count,
# entering a burst costs gamma ln(n); the cheapest sequence (Viterbi) gives
# the burst years, and a burst's strength is the cost it saves.

BURST_FIELDS <- c("keywords", "references", "terms")

# Kleinberg's two-state automaton: the state of each year and the cost saved
# by the burst state each year.
burst_states <- function(r, d, s = 2, gamma = 1) {
  r <- as.numeric(r)
  d <- as.numeric(d)
  n <- length(r)
  total_r <- sum(r)
  total_d <- sum(d)
  none <- list(states = rep(0L, n), weight = rep(0, n))
  if (n < 2 || total_d <= 0 || total_r <= 0 || total_r >= total_d) return(none)
  p0 <- total_r / total_d
  p1 <- min(s * p0, 0.9999)
  if (p1 <= p0) return(none)
  cost <- function(p) -(r * log(p) + (d - r) * log(1 - p))
  c0 <- cost(p0)
  c1 <- cost(p1)
  up <- gamma * log(n)
  best <- c(c0[1], c1[1] + up)
  back <- matrix(0L, nrow = n, ncol = 2)
  for (t in 2:n) {
    to0 <- if (best[1] <= best[2]) c(0, best[1]) else c(1, best[2])
    to1 <- if (best[1] + up < best[2]) c(0, best[1] + up) else c(1, best[2])
    back[t, ] <- c(to0[1], to1[1])
    best <- c(to0[2] + c0[t], to1[2] + c1[t])
  }
  state <- if (best[1] <= best[2]) 0L else 1L
  states <- integer(n)
  states[n] <- state
  for (t in n:2) {
    state <- back[t, state + 1L]
    states[t - 1] <- state
  }
  list(states = as.integer(states), weight = c0 - c1)
}

burst_runs <- function(states) {
  s <- c(states, 0L)
  starts <- which(s == 1L & c(0L, s[-length(s)]) != 1L)
  ends <- which(s == 1L & c(s[-1], 0L) != 1L)
  cbind(starts, ends)
}

#' Bursts
#'
#' The years a keyword, a cited reference or a term of the titles and
#' abstracts was used far more than its usual rate (Kleinberg, 2003), the
#' strongest first: term, documents, start, end, strength, documents_in_burst.
#' A term can burst twice.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param field "keywords", "references" or "terms".
#' @param n How many bursts; `NULL` for all.
#' @param min_documents A term used by fewer documents is not judged.
#' @param s,gamma Kleinberg's parameters: raise them for sharper bursts only.
#' @param exclude Keywords left out (the query's).
#' @param ngram Words per term, for `field = "terms"`.
#' @return A data frame.
#' @examples
#' corpus <- example_corpus()
#' bursts(corpus, n = 10)
#' @export
bursts <- function(corpus, field = "keywords", n = 25, min_documents = 3, s = 2, gamma = 1,
                   exclude = NULL, ngram = 2) {
  check_corpus(corpus)
  empty <- data.frame(term = character(), documents = integer(), start = integer(),
                      end = integer(), strength = numeric(), documents_in_burst = integer())
  if (!field %in% BURST_FIELDS) {
    stop("field must be one of ", paste(BURST_FIELDS, collapse = ", "), call. = FALSE)
  }
  if (field == "keywords") {
    if (length(exclude)) corpus <- without_keywords(corpus, exclude)
    k <- keyword_table(corpus$keywords, "author")
    k <- k[!is.na(k$keyword)]
    norm <- py_lower(py_strip(k$keyword))
    labels <- most_used_by(norm, as.character(k$keyword))
    items <- unique(data.table::data.table(eid = k$eid, item = norm))
  } else if (field == "references") {
    refs <- corpus$references
    if (!nrow(refs)) return(empty)
    r <- data.table::data.table(eid = refs$eid, item = ref_keys(refs), authors = refs$ref_authors,
                                year = refs$ref_year, title = refs$ref_title)
    r <- r[!is.na(item)]
    r <- r[!duplicated(r[, c("eid", "item")])]
    first <- py_strip(vapply(strsplit(ifelse(is.na(r$authors), "", r$authors), ",", fixed = TRUE),
                             function(p) if (length(p)) p[1] else "", character(1)))
    text <- paste0(first, " (", ifelse(is.na(r$year), "?", sprintf("%d", r$year)), ") \u00b7 ",
                   short_title(ifelse(is.na(r$title), "", r$title), 90))
    labels <- most_used_by(r$item, text)
    items <- r[, c("eid", "item")]
  } else {
    per_doc <- terms_per_document(corpus, "both", ngram)
    items <- data.table::data.table(eid = rep(names(per_doc), lengths(per_doc)),
                                    item = unlist(per_doc, use.names = FALSE))
    labels <- stats::setNames(unique(items$item), unique(items$item))
  }
  d <- corpus$documents
  items[, year := d$year[match(eid, d$eid)]]
  able_years <- items[!duplicated(items$eid)]$year
  items <- items[!is.na(year)]
  if (!nrow(items)) return(empty)
  able_years <- able_years[!is.na(able_years)]
  span <- seq(min(able_years), max(able_years))
  per_year <- tabulate(match(able_years, span), length(span))
  totals <- items[, list(n = data.table::uniqueN(eid)), keyby = "item"]
  judged <- totals$item[totals$n >= min_documents]
  counts <- items[item %in% judged, list(n = data.table::uniqueN(eid)), keyby = c("item", "year")]
  rows <- list()
  for (it in judged) {
    sub <- counts[counts$item == it]
    r <- numeric(length(span))
    r[match(sub$year, span)] <- sub$n
    b <- burst_states(r, per_year, s, gamma)
    runs <- burst_runs(b$states)
    for (k in seq_len(nrow(runs))) {
      a <- runs[k, 1]
      z <- runs[k, 2]
      lab <- unname(labels[it])
      rows[[length(rows) + 1L]] <- list(term = if (is.na(lab)) it else lab,
                                        documents = totals$n[totals$item == it],
                                        start = span[a], end = span[z],
                                        strength = py_round(sum(b$weight[a:z]), 2),
                                        documents_in_burst = as.integer(sum(r[a:z])))
    }
  }
  if (!length(rows)) return(empty)
  out <- data.table::rbindlist(rows)
  out <- out[py_order(-strength, start, term)]
  as_result(head_n(out, if (!is.null(n) && n == 0) NULL else n))
}

# A title cut at `limit` characters, the cut marked with an ellipsis.
short_title <- function(x, limit) {
  long <- nchar(x) > limit
  x[long] <- paste0(sub("\\s+$", "", substr(x[long], 1, limit - 1)), "\u2026")
  x
}
