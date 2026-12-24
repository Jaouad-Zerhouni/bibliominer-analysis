FUNDER_COLUMNS <- c("funder", "acronym", "documents", "share", "citations",
                    "citations_per_document", "first_year", "last_year")
FUNDING_YEAR_COLUMNS <- c("year", "documents", "funded", "funded_share")
NO_FUNDING <- paste0("The file has no Funding Details or Funding Texts column, or the ",
                     "corpus was imported before they were read.")

# "Name, ACRONYM (grant); Other: 123" -> data.frame(name, acronym). Grant numbers
# go; a funder named twice in one document counts once.
parse_funders <- function(cell) {
  names_ <- character()
  acronyms <- character()
  seen <- character()
  for (part in split_list(cell)) {
    prev <- NULL
    while (!identical(prev, part)) {
      prev <- part
      part <- stringi::stri_replace_first_regex(part, "\\s*\\([^()]*\\)\\s*$", "")
      part <- py_strip(stringi::stri_replace_first_regex(part, "\\s*:[^:]*\\d[^:]*$", ""))
    }
    acronym <- NA_character_
    at <- stringi::stri_locate_last_fixed(part, ",")[1, 1]
    if (!is.na(at)) {
      head <- py_strip(substr(part, 1L, at - 1L))
      tail <- py_strip(substr(part, at + 1L, nchar(part)))
      if (nzchar(head) && grepl("^[A-Z][A-Za-z0-9&.\\-]{1,14}$", tail, perl = TRUE) &&
          stringi::stri_count_regex(tail, "[A-Z0-9]") >= 2) {   # "H2020"
        part <- head
        acronym <- tail
      }
    }
    part <- stringi::stri_replace_all_regex(part, "\\s+", " ")
    part <- stringi::stri_replace_all_regex(py_strip(part), "^[ ,.]+|[ ,.]+$", "")
    if (!nzchar(part) || stringi::stri_detect_regex(part, "^\\p{Nd}+$")) next
    key <- py_lower(part)
    if (key %in% seen) next
    seen <- c(seen, key)
    names_ <- c(names_, part)
    acronyms <- c(acronyms, acronym)
  }
  data.frame(name = names_, acronym = acronyms, stringsAsFactors = FALSE)
}

#' Funding
#'
#' `funders()`: the funders named in the Funding Details column, by documents,
#' with their share of the corpus, citations, citations per document, first and
#' last year. Spellings that differ only in case are one funder, shown under its
#' most used spelling; grant numbers are dropped. `funding_summary()`: funded
#' documents, their share, distinct funders, citations per funded and per
#' unfunded document, and the funded share year by year. A document counts as
#' funded when Funding Details or Funding Texts is filled. A file without either
#' column gives no answer (`known = FALSE`) rather than zero.
#'
#' @param corpus A corpus from [read_corpus()].
#' @param n Number of rows, `NULL` for all.
#' @return A data frame (`funders()`) or a list (`funding_summary()`).
#' @examples
#' corpus <- example_corpus()
#' funders(corpus, 5)
#' funding_summary(corpus)$funded_share
#' @export
funders <- function(corpus, n = 20) {
  check_corpus(corpus)
  docs <- corpus$documents
  total <- nrow(docs)
  empty <- data.frame(funder = character(), acronym = character(), documents = integer(),
                      share = numeric(), citations = integer(),
                      citations_per_document = numeric(), first_year = integer(),
                      last_year = integer(), stringsAsFactors = FALSE)
  if (!"funding" %in% names(docs) || !total) return(as_result(empty))
  parts <- lapply(seq_len(total), function(i) {
    f <- parse_funders(docs$funding[i])
    if (!nrow(f)) return(NULL)
    data.frame(key = py_lower(f$name), name = f$name, acronym = f$acronym, eid = docs$eid[i],
               year = docs$year[i], cited = if (is.na(docs$cited_by[i])) 0L else as.integer(docs$cited_by[i]),
               stringsAsFactors = FALSE)
  })
  t <- do.call(rbind, parts)
  if (is.null(t) || !nrow(t)) return(as_result(empty))
  # "AFRI" alone is the funder named elsewhere "Agriculture and Food Research
  # Initiative, AFRI", when that acronym points to a single funder.
  has <- !is.na(t$acronym)
  pairs <- unique(data.frame(a = py_lower(t$acronym[has]), k = t$key[has], stringsAsFactors = FALSE))
  single <- pairs[!pairs$a %in% pairs$a[duplicated(pairs$a)], , drop = FALSE]
  alias <- stats::setNames(single$k, single$a)
  target <- unname(alias[t$key])
  moved <- !has & !is.na(target) & target != t$key
  t$key[moved] <- target[moved]
  names_ <- most_used_by(t$key[!moved], t$name[!moved])
  acr <- t[!is.na(t$acronym), , drop = FALSE]
  acronyms <- if (nrow(acr)) most_used_by(acr$key, acr$acronym) else character()
  # A document naming the funder twice, in full and by its acronym, counts once.
  t <- t[!duplicated(t[c("key", "eid")]), , drop = FALSE]
  keys <- py_sort(unique(t$key))
  out <- do.call(rbind, lapply(keys, function(k) {
    g <- t[t$key == k, , drop = FALSE]
    years <- g$year[!is.na(g$year)]
    docs_n <- nrow(g)
    cites <- sum(g$cited)
    data.frame(funder = unname(names_[k]),
               acronym = if (k %in% names(acronyms)) unname(acronyms[k]) else NA_character_,
               documents = docs_n, share = py_round(100 * docs_n / total, 1),
               citations = as.integer(cites),
               citations_per_document = py_round(cites / docs_n, 2),
               first_year = if (length(years)) as.integer(min(years)) else NA_integer_,
               last_year = if (length(years)) as.integer(max(years)) else NA_integer_,
               stringsAsFactors = FALSE)
  }))
  out <- out[py_order(-out$documents, -out$citations), FUNDER_COLUMNS]
  rownames(out) <- NULL
  as_result(head_n(out, n))
}

#' @rdname funders
#' @export
funding_summary <- function(corpus) {
  check_corpus(corpus)
  docs <- corpus$documents
  known <- if ("funded" %in% names(docs)) !is.na(docs$funded) else rep(FALSE, nrow(docs))
  empty <- data.frame(year = integer(), documents = integer(), funded = integer(),
                      funded_share = numeric())
  if (!nrow(docs) || !any(known)) {
    return(list(known = FALSE, documents = nrow(docs), funded_documents = NULL,
                funded_share = NULL, funders = NULL, citations_per_funded = NULL,
                citations_per_unfunded = NULL, table = as_result(empty), message = NO_FUNDING))
  }
  d <- docs[known]
  funded <- as.logical(d$funded)
  cited <- ifelse(is.na(d$cited_by), 0L, as.integer(d$cited_by))
  n_funded <- sum(funded)
  n_un <- sum(!funded)
  years <- d$year[!is.na(d$year)]
  table <- if (length(years)) {
    do.call(rbind, lapply(seq(min(years), max(years)), function(y) {
      m <- !is.na(d$year) & d$year == y
      k <- sum(m)
      f <- sum(funded & m)
      data.frame(year = as.integer(y), documents = k, funded = f,
                 funded_share = if (k) py_round(100 * f / k, 1) else NA_real_)
    }))
  } else empty
  list(known = TRUE, documents = nrow(d), funded_documents = n_funded,
       funded_share = py_round(100 * n_funded / nrow(d), 1),
       funders = nrow(funders(corpus, NULL)),
       citations_per_funded = if (n_funded) py_round(sum(cited[funded]) / n_funded, 2) else NULL,
       citations_per_unfunded = if (n_un) py_round(sum(cited[!funded]) / n_un, 2) else NULL,
       table = as_result(table), message = NULL)
}
