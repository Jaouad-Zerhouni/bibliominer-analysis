# Main information about the corpus: the summary table of a bibliometric
# article, each value with its definition.

#' Main information about a corpus
#'
#' `main_information()`: the descriptive indicators placed at the top of a
#' bibliometric article. The annual growth rate is the compound rate up to the
#' last complete year; the average document age is counted from the most
#' recent year of the corpus, not from today; international collaboration is
#' the share of documents signed by at least two countries.
#' `most_cited_documents()`: with citations per year of age.
#' `most_cited_references()`: how many documents of the corpus cite each work
#' (a DOI, otherwise the normalised title).
#'
#' @param corpus A `bibliominer_corpus`.
#' @param n How many rows.
#' @return A named list or a data frame.
#' @examples
#' corpus <- example_corpus()
#' info <- main_information(corpus)
#' info$documents
#' @export
main_information <- function(corpus) {
  check_corpus(corpus)
  docs <- corpus$documents
  years <- docs$year[!is.na(docs$year)]
  citations <- citation_summary(docs)
  y_min <- if (length(years)) min(years) else NULL
  y_max <- if (length(years)) max(years) else NULL
  growth <- if (!is.null(y_min) && y_max > y_min) cagr(corpus) else NULL
  # Counted from the last complete year, that of the growth figures; a later
  # document (unfinished year, article in press) counts as 0.
  complete <- complete_years(corpus)
  ref <- if (length(complete)) max(as.integer(names(complete))) else y_max
  age <- if (length(years)) py_round(mean(pmax(ref - years, 0)), 2) else NULL

  per_doc <- authors_per_document(corpus)
  single <- sum(per_doc == 1)
  authors_per_doc <- if (length(per_doc)) py_round(mean(per_doc), 2) else 0
  multi <- per_doc[per_doc > 1]
  collab_index <- if (length(multi)) py_round(mean(multi), 2) else 0

  aff <- corpus$affiliations
  aff <- aff[nonblank(aff$country)]
  cpd <- aff[, list(n = data.table::uniqueN(country)), by = "eid"]
  intl <- sum(cpd$n > 1)
  with_country <- nrow(cpd)

  kw <- corpus$keywords
  n_kw <- length(unique(py_lower(as.character(kw$keyword[kw$kind == "author"]))))
  languages <- language_breakdown(corpus)
  aside <- keywords_set_aside(corpus)
  lost <- documents_without_english_keywords(corpus)
  refs <- corpus$references
  refs_per_doc <- if (nrow(refs)) py_round(mean(refs[, .N, by = "eid"]$N), 1) else 0
  lost10 <- utils::head(lost, 10)

  # Versions of a document listed twice, left out of every count.
  left <- if ("duplicates_removed" %in% names(docs)) docs$duplicates_removed[!is.na(docs$duplicates_removed)] else character()
  list(
    documents = nrow(docs),
    duplicates_removed = as.integer(sum(lengths(strsplit(as.character(left), "; ", fixed = TRUE)))),
    year_min = y_min,
    year_max = y_max,
    timespan = if (!is.null(y_min)) sprintf("%d-%d", y_min, y_max) else NULL,
    annual_growth_rate = growth,
    document_average_age = age,
    sources = n_distinct(docs$source),
    document_types = n_distinct(docs$doc_type),
    total_citations = citations$citations,
    citations_per_document = citations$citations_per_doc,
    citations_unknown = citations$citations_unknown,
    citation_sources = citations$citation_sources,
    database_coverage = if ("databases" %in% names(docs)) value_counts(docs$databases) else list(),
    # Documents and authors found in each database, in both, in one only.
    source_coverage = source_coverage(corpus),
    references = nrow(refs),
    references_per_document = refs_per_doc,
    keywords_author = n_kw,
    keywords_set_aside = nrow(aside),
    documents_without_english_keywords = nrow(lost),
    documents_without_english_keywords_list = lapply(seq_len(nrow(lost10)), function(i) {
      list(title = lost10$title[i], language = lost10$language[i])
    }),
    languages = length(languages),
    language_breakdown = as.list(languages),
    authors = n_authors(corpus),
    authors_per_document = authors_per_doc,
    single_authored_documents = single,
    # Elango & Rajendran's (2012) Collaboration Index, co-authored documents only.
    collaboration_index = collab_index,
    in_press_documents = in_press_count(corpus),
    countries = if (nrow(aff)) n_distinct(aff$country) else 0L,
    international_documents = intl,
    international_share = if (with_country) py_round(100 * intl / with_country, 1) else 0
  )
}

# Each "Databases" cell ("Scopus; Web of Science") as the vector of its databases.
# TRUE for the documents found in one of `databases`: a name ("Scopus"), two
# joined by " and " (in both), or a name followed by " only" (in that one alone).
documents_in_databases <- function(docs, databases) {
  if (is.null(docs$databases)) return(rep(FALSE, nrow(docs)))
  wanted <- py_strip(as.character(databases))
  vapply(database_sets(docs$databases), function(s) {
    for (v in wanted) {
      if (endsWith(v, " only")) {
        if (setequal(s, py_strip(substr(v, 1, nchar(v) - 5))) && length(s) == 1) return(TRUE)
      } else if (grepl(" and ", v, fixed = TRUE)) {
        if (all(py_strip(strsplit(v, " and ", fixed = TRUE)[[1]]) %in% s)) return(TRUE)
      } else if (v %in% s) {
        return(TRUE)
      }
    }
    FALSE
  }, logical(1))
}

database_sets <- function(cells) {
  lapply(as.character(cells), function(cell) {
    if (is.na(cell)) return(character())
    parts <- trimws(strsplit(cell, ";", fixed = TRUE)[[1]])
    unique(parts[nzchar(parts)])
  })
}

# In each database, in all of them, in one only; then those without one.
coverage_counts <- function(sets, databases) {
  has <- function(test) sum(vapply(sets, test, logical(1)))
  out <- list()
  for (name in databases) out[[name]] <- has(function(s) name %in% s)
  out[[paste(databases, collapse = " and ")]] <- has(function(s) all(databases %in% s))
  for (name in databases) {
    out[[paste0(name, " only")]] <- has(function(s) length(s) == 1L && s == name)
  }
  unknown <- sum(lengths(sets) == 0L)
  if (unknown) out[["Database not stated"]] <- unknown
  out
}

#' Documents and authors by database
#'
#' For a corpus combining Scopus and Web of Science: the documents and the
#' authors found in each database, in both, in one only. An author is in a
#' database when they sign at least one document it indexes; authors are told
#' apart as in `n_authors()`, by their Scopus identifier, otherwise by their
#' name. Part of `main_information()`.
#'
#' @param corpus A `bibliominer_corpus`.
#' @return An empty list for a corpus of one database, otherwise
#'   `list(databases, documents, authors)`.
#' @examples
#' corpus <- example_corpus()
#' source_coverage(corpus)
#' @export
source_coverage <- function(corpus) {
  check_corpus(corpus)
  docs <- corpus$documents
  if (!("databases" %in% names(docs)) || !nrow(docs)) return(list())
  sets <- database_sets(docs$databases)
  databases <- py_sort(unique(unlist(sets, use.names = FALSE)))
  if (length(databases) < 2L) return(list())
  by_doc <- stats::setNames(sets, as.character(docs$eid))
  a <- corpus$authors
  author_sets <- list()
  if (nrow(a)) {
    key <- ifelse(is.na(a$scopus_id), paste0("name:", a$name), a$scopus_id)
    eids <- as.character(a$eid)
    author_sets <- lapply(split(seq_along(key), key), function(i) {
      unique(unlist(by_doc[eids[i]], use.names = FALSE))
    })
  }
  list(databases = databases,
       documents = coverage_counts(sets, databases),
       authors = coverage_counts(author_sets, databases))
}

#' @rdname main_information
#' @export
most_cited_documents <- function(corpus, n = 20) {
  check_corpus(corpus)
  d <- data.table::copy(corpus$documents)
  d[, citations := citations_of(corpus)]
  if (any(!is.na(d$year))) {
    latest <- max(d$year, na.rm = TRUE)
    # +1: an article of the most recent year has already "lived" one year.
    d[, citations_per_year := np_round(citations / (latest - year + 1), 2)]
  } else {
    d[, citations_per_year := NA_real_]
  }
  a <- corpus$authors
  first <- a[!is.na(a$position) & a$position == 1]
  first <- first[!duplicated(first$eid)]
  d[, first_author := first$name[match(eid, first$eid)]]
  cols <- c("title", "first_author", "year", "source", "doc_type", "citations",
            "citations_per_year", "doi")
  d <- d[py_order(-citations)]
  as_result(utils::head(d, n)[, cols, with = FALSE])
}

# Identity of a cited reference: DOI if present, otherwise the normalised
# title, the same rule as the co-citation network.
reference_key <- function(refs) {
  doi <- refs$ref_doi
  doi[is.na(doi)] <- ""
  title <- refs$ref_title
  title[is.na(title)] <- ""
  key <- ifelse(nzchar(py_strip(doi)), doi, paste0("t:", py_strip(py_lower(title))))
  py_strip(py_lower(key))
}

#' @rdname main_information
#' @export
most_cited_references <- function(corpus, n = 20) {
  check_corpus(corpus)
  empty <- data.frame(reference = character(), ref_year = integer(), ref_doi = character(),
                      local_citations = integer())
  refs <- corpus$references
  if (!nrow(refs)) return(empty)
  r <- data.table::copy(refs)
  r[, key := reference_key(r)]
  r <- r[key != ""]
  if (!nrow(r)) return(empty)
  r <- r[!duplicated(r[, c("eid", "key")])]
  g <- r[, list(reference = mode_first(ref_title), ref_year = ref_year[!is.na(ref_year)][1],
                ref_doi = ref_doi[!is.na(ref_doi)][1],
                local_citations = data.table::uniqueN(eid)), keyby = "key"]
  g <- g[py_order(-local_citations), c("reference", "ref_year", "ref_doi", "local_citations")]
  as_result(head_n(g, n))
}
