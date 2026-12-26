# Documents selected by what they are about.
#
# A term is a whole word or phrase; case and accents do not matter, nor the
# space or hyphen between words ("case based" finds "Case-based"); a final
# `*` continues the word ("classifier*" finds "classifiers"); several terms: a
# document written with any of them.

TEXT_FIELDS <- c("title", "abstract", "keywords")

documents_with_keywords <- function(corpus, terms) {
  k <- corpus$keywords
  if (!nrow(k)) return(character())
  unique(k$eid[keyword_match(k$keyword, terms)])
}

documents_with_authors <- function(corpus, authors) {
  wanted <- fold_text(as.character(authors))
  a <- corpus$authors
  if (!nrow(a)) return(character())
  sid <- a$scopus_id
  sid[is.na(sid)] <- ""
  nm <- a$name
  nm[is.na(nm)] <- ""
  hit <- py_strip(sid) %in% wanted | fold_text(nm) %in% wanted
  unique(a$eid[hit])
}

# A name the cleaning qualified with its country, "Deloitte (United States)",
# is also found by its plain name, "Deloitte".
documents_with_institutions <- function(corpus, institutions) {
  f <- corpus$affiliations
  if (!nrow(f)) return(character())
  unique(f$eid[institution_match(f, institutions)])
}

# For each affiliation row, whether it names one of `institutions`, as parent (1 or 2)
# or unit; a name qualified with its country is also found by its plain name.
institution_match <- function(f, institutions) {
  wanted <- loose_key(as.character(institutions))
  hit <- rep(FALSE, nrow(f))
  for (col in c("parent1", "parent2", "subparent")) {
    if (col %in% names(f)) {
      v <- f[[col]]
      v[is.na(v)] <- ""
      hit <- hit | loose_key(v) %in% wanted |
        loose_key(stringi::stri_replace_first_regex(v, "\\s*\\([^()]*\\)\\s*$", "")) %in% wanted
    }
  }
  hit
}

# eid -> the text searched: the requested fields one after the other, the
# author keywords last.
searched_texts <- function(corpus, fields) {
  unknown <- setdiff(fields, TEXT_FIELDS)
  if (length(unknown)) {
    stop("unknown field(s) ", paste(py_sort(unknown), collapse = ", "),
         "; the fields are ", paste(TEXT_FIELDS, collapse = ", "), call. = FALSE)
  }
  d <- corpus$documents
  parts <- list()
  for (f in fields) {
    if (f != "keywords" && f %in% names(d)) {
      v <- as.character(d[[f]])
      v[is.na(v)] <- ""
      parts[[length(parts) + 1L]] <- v
    }
  }
  k <- corpus$keywords
  if ("keywords" %in% fields && nrow(k)) {
    k <- k[!is.na(k$keyword)]
    joined <- k[, list(text = paste(keyword, collapse = " ; ")), by = "eid"]
    v <- joined$text[match(d$eid, joined$eid)]
    v[is.na(v)] <- ""
    parts[[length(parts) + 1L]] <- v
  }
  text <- if (length(parts)) Reduce(function(a, b) paste0(a, " \n ", b), parts) else rep("", nrow(d))
  stats::setNames(text, d$eid)
}

documents_with_text <- function(corpus, terms, fields = TEXT_FIELDS) {
  texts <- searched_texts(corpus, fields)
  unique(names(texts)[text_match(texts, terms)])
}

topic_terms <- function(topics) {
  if (is.list(topics) && !is.null(names(topics))) {
    out <- lapply(topics, as.character)
  } else {
    topics <- as.character(unlist(topics))
    out <- stats::setNames(as.list(topics), topics)
  }
  if (!length(out)) {
    stop("no topic given: pass a vector of terms, or list(topic name = terms)", call. = FALSE)
  }
  out
}

#' Documents per topic
#'
#' A topic is a set of terms looked for in the title, abstract and author
#' keywords (see [filter_corpus()], `text =`).
#'
#' @param corpus A `bibliominer_corpus`.
#' @param topics A named list (`list(AI = c("artificial intelligence",
#'   "machine learning"))`) or a vector of terms, each its own topic.
#' @param by_year `TRUE`: topic, year, documents, share of the year's documents
#'   (%), every year of the corpus present; `FALSE`: topic, documents, share of
#'   the corpus. A document about two topics counts in each.
#' @param fields Where the terms are looked for.
#' @return A data frame.
#' @examples
#' corpus <- example_corpus()
#' production_by_topic(corpus, list(
#'   "Deep learning" = c("deep learning", "neural network*"),
#'   "Optimisation" = c("genetic algorithm*", "particle swarm")))
#' @export
production_by_topic <- function(corpus, topics, by_year = TRUE, fields = TEXT_FIELDS) {
  wanted <- topic_terms(topics)
  texts <- searched_texts(corpus, fields)
  d <- corpus$documents
  matched <- lapply(wanted, function(terms) unique(names(texts)[text_match(texts, terms)]))
  if (!by_year) {
    total <- nrow(d)
    if (!total) total <- 1
    n <- vapply(matched, length, integer(1))
    return(data.frame(topic = names(wanted), documents = n,
                      share = py_round(100 * n / total, 1), stringsAsFactors = FALSE,
                      row.names = NULL))
  }
  years <- d$year
  known <- !is.na(years)
  if (!any(known)) {
    return(data.frame(topic = character(), year = integer(), documents = integer(),
                      share = numeric()))
  }
  span <- seq(min(years[known]), max(years[known]))
  per_year <- tabulate(match(years[known], span), length(span))
  rows <- lapply(names(wanted), function(name) {
    sel <- known & d$eid %in% matched[[name]]
    counts <- tabulate(match(years[sel], span), length(span))
    share <- ifelse(per_year > 0, py_round(100 * counts / per_year, 1), 0)
    data.frame(topic = name, year = span, documents = counts, share = share,
               stringsAsFactors = FALSE)
  })
  as_result(do.call(rbind, rows))
}
