# Open access: the export's status per article (Gold, Green, Bronze, Hybrid)
# and SCImago's per journal. A missing status is not a closed one: Scopus
# only flags open articles.

ACCESS_ROUTES <- c("Gold", "Hybrid", "Bronze", "Green")

# The open access routes declared for each document ("Unspecified" when the
# export says open without a route).
routes_of <- function(value) {
  lapply(as.character(value), function(v) {
    if (is.na(v) || !nzchar(py_strip(v))) return(character())
    found <- ACCESS_ROUTES[vapply(ACCESS_ROUTES, function(r) {
      stringi::stri_detect_regex(v, paste0("\\b", py_lower(r), "\\b"), case_insensitive = TRUE)
    }, logical(1))]
    if (!length(found) && stringi::stri_detect_regex(v, "\\bopen\\s*access\\b", case_insensitive = TRUE)) {
      return("Unspecified")
    }
    found
  })
}

document_access <- function(corpus) {
  d <- corpus$documents
  routes <- routes_of(d$open_access)
  data.table::data.table(eid = d$eid, raw = d$open_access, is_open = lengths(routes) > 0,
                         routes = routes, citations = citations_of(corpus), year = d$year)
}

#' Open access
#'
#' `access_status()`: open documents and the others ("Not flagged": closed and
#' unknown cannot be told apart, Scopus never writes "closed").
#' `access_routes()`: Gold, Hybrid, Bronze, Green and Unspecified, an article
#' counting for each of its routes. `access_over_time()`: the open share per
#' year, over all the documents of the year. `access_summary()`: the export
#' and SCImago side by side, `disagreement` counting the open documents of
#' journals that are not open (hybrids and archive deposits).
#'
#' @param corpus A `bibliominer_corpus`.
#' @param path Another SCImago file.
#' @return A data frame or a named list.
#' @examples
#' corpus <- example_corpus()
#' access_summary(corpus)
#' head(access_status(corpus))
#' access_over_time(corpus)
#' @export
access_status <- function(corpus) {
  check_corpus(corpus)
  d <- document_access(corpus)
  order_ <- c("Open access", "Not flagged")
  status <- ifelse(d$is_open, order_[1], order_[2])
  total <- nrow(d)
  rows <- lapply(order_, function(s) {
    sel <- status == s
    n <- sum(sel)
    cites <- as.integer(sum(d$citations[sel]))
    data.frame(status = s, documents = n, share = if (total) py_round(100 * n / total, 1) else 0,
               citations = cites, citations_per_document = if (n) py_round(cites / n, 2) else 0,
               stringsAsFactors = FALSE)
  })
  as_result(do.call(rbind, rows))
}

#' @rdname access_status
#' @export
access_routes <- function(corpus) {
  check_corpus(corpus)
  d <- document_access(corpus)
  open_docs <- sum(d$is_open)
  rows <- lapply(c(ACCESS_ROUTES, "Unspecified"), function(route) {
    sel <- vapply(d$routes, function(r) route %in% r, logical(1))
    n <- sum(sel)
    cites <- as.integer(sum(d$citations[sel]))
    data.frame(route = route, documents = n,
               share_of_open = if (open_docs) py_round(100 * n / open_docs, 1) else 0,
               citations = cites, citations_per_document = if (n) py_round(cites / n, 2) else 0,
               stringsAsFactors = FALSE)
  })
  as_result(do.call(rbind, rows))
}

#' @rdname access_status
#' @export
access_over_time <- function(corpus) {
  check_corpus(corpus)
  d <- document_access(corpus)[!is.na(year)]
  if (!nrow(d)) {
    return(data.frame(year = integer(), documents = integer(), open_access = integer(),
                      share = numeric()))
  }
  out <- d[, list(documents = data.table::uniqueN(eid), open_access = as.integer(sum(is_open))),
           keyby = "year"]
  out[, share := np_round(100 * open_access / documents, 1)]
  as_result(out)
}

#' @rdname access_status
#' @export
access_summary <- function(corpus, path = NULL) {
  check_corpus(corpus)
  d <- document_access(corpus)
  base <- list(documents = nrow(d), reported = 0L, open_documents = 0L,
               open_share_of_reported = NULL, journal_open_documents = 0L, disagreement = 0L)
  if (!nrow(d)) return(base)
  # Every flagged document is open: the export never writes "closed".
  reported <- sum(d$is_open)
  open_docs <- sum(d$is_open)
  base$reported <- reported
  base$open_documents <- open_docs
  base$open_share_of_reported <- if (reported) py_round(100 * open_docs / reported, 1) else NULL
  e <- scimago_sources(corpus, path)
  if (!nrow(e)) return(base)
  journal_open <- e$source[!is.na(e$open_access) & e$open_access]
  src <- py_strip(ifelse(is.na(corpus$documents$source), "nan", corpus$documents$source))
  in_open <- unique(corpus$documents$eid[src %in% journal_open])
  base$journal_open_documents <- length(in_open)
  base$disagreement <- sum(d$is_open & !d$eid %in% in_open)
  base
}
