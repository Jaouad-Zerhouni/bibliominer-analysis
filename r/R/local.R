# Local citations: the citations received within the corpus.
#
# A reference is matched to a document of the corpus by DOI, otherwise by its
# normalised title (25 characters at least: generic titles would create false
# matches, and a false citation is worse than a missing one).

MIN_TITLE_LEN <- 25

norm_doi <- function(value) {
  s <- py_lower(py_strip(as.character(value)))
  s[!is.na(s) & s == "nan"] <- NA_character_
  m <- stringi::stri_extract_first_regex(s, "10\\.\\d{4,9}/\\S+")
  stringi::stri_replace_first_regex(m, "[.,;)]+$", "")
}

norm_title <- function(value) {
  s <- as.character(value)
  ok <- !is.na(s)
  out <- rep(NA_character_, length(s))
  t <- py_lower(strip_combining(stringi::stri_trans_nfkd(s[ok])))
  t <- stringi::stri_replace_all_regex(t, "[^a-z0-9 ]+", " ")
  t <- py_strip(stringi::stri_replace_all_regex(t, "\\s+", " "))
  out[ok] <- empty_na(t)
  out
}

#' Local citations
#'
#' `citation_pairs()`: the citation links internal to the corpus (citing,
#' cited, and `via` "doi" or "title"). `local_citations()`: per document.
#' `most_local_cited_documents()`, `most_local_cited_authors()`,
#' `most_local_cited_sources()`: the rankings by citations received from
#' within the corpus. `historiograph()`: Garfield's direct citation graph
#' between the most locally cited documents. `citation_network()`: the direct
#' (directed) citation network aggregated to documents, authors, sources,
#' countries or institutions.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param n How many rows or nodes.
#' @param unit Aggregation unit of the citation network.
#' @param top_n Nodes kept.
#' @param min_weight Smallest link weight.
#' @param level "parent" or "subparent", for institutions.
#' @return A data frame or a network.
#' @examples
#' corpus <- example_corpus()
#' head(citation_pairs(corpus))
#' most_local_cited_documents(corpus, n = 5)
#' @export
citation_pairs <- function(corpus) {
  check_corpus(corpus)
  empty <- data.frame(citing = character(), cited = character(), via = character())
  docs <- corpus$documents
  refs <- corpus$references
  if (!nrow(docs) || !nrow(refs)) return(empty)
  ddoi <- norm_doi(docs$doi)
  dtitle <- norm_title(docs$title)
  ok_doi <- !is.na(ddoi) & nzchar(ddoi)
  by_doi <- docs$eid[ok_doi][!duplicated(ddoi[ok_doi])]
  names(by_doi) <- ddoi[ok_doi][!duplicated(ddoi[ok_doi])]
  ok_t <- !is.na(dtitle) & nchar(dtitle) >= MIN_TITLE_LEN
  by_title <- docs$eid[ok_t][!duplicated(dtitle[ok_t])]
  names(by_title) <- dtitle[ok_t][!duplicated(dtitle[ok_t])]
  if (!length(by_doi) && !length(by_title)) return(empty)
  rdoi <- norm_doi(refs$ref_doi)
  cited <- unname(by_doi[rdoi])
  via <- ifelse(!is.na(rdoi), "doi", NA_character_)
  todo <- is.na(cited)
  rt <- norm_title(refs$ref_title[todo])
  ok <- !is.na(rt) & nchar(rt) >= MIN_TITLE_LEN
  ct <- rep(NA_character_, length(rt))
  ct[ok] <- unname(by_title[rt[ok]])
  vt <- via[todo]
  vt[ok] <- "title"
  cited[todo] <- ct
  via[todo] <- vt
  keep <- !is.na(cited) & cited != refs$eid
  if (!any(keep)) return(empty)
  out <- data.table::data.table(citing = refs$eid[keep], cited = cited[keep], via = via[keep])
  # The DOI takes precedence over the title when both exist for the same pair.
  out <- out[py_order(out$via == "title")]
  as_result(out[!duplicated(out[, c("citing", "cited")])])
}

#' @rdname citation_pairs
#' @export
local_citations <- function(corpus) {
  pairs <- citation_pairs(corpus)
  eid <- corpus$documents$eid
  if (!nrow(pairs)) return(data.frame(eid = eid, local_citations = 0L, stringsAsFactors = FALSE))
  counts <- table(pairs$cited)
  lc <- as.integer(counts[eid])
  lc[is.na(lc)] <- 0L
  data.frame(eid = eid, local_citations = lc, stringsAsFactors = FALSE)
}

doc_frame <- function(corpus) {
  d <- corpus$documents
  out <- data.table::data.table(eid = d$eid, title = d$title, year = d$year, source = d$source,
                                doi = d$doi, global_citations = citations_of(corpus))
  a <- corpus$authors
  first <- a[!is.na(a$position) & a$position == 1]
  first <- first[!duplicated(first$eid)]
  out[, first_author := first$name[match(eid, first$eid)]]
  out
}

# "OKAFOR M., 2019", the usual short label; the same author and year get
# suffixes -b, -c... in title order.
short_labels <- function(d) {
  author <- d$first_author
  author[is.na(author)] <- "ANONYMOUS"
  author <- stringi::stri_trans_toupper(author, "en")
  year <- ifelse(is.na(d$year), "n.d.", as.character(d$year))
  base <- paste0(author, ", ", year)
  dup <- duplicated(base) | duplicated(base, fromLast = TRUE)
  if (any(dup)) {
    title <- d$title
    title[is.na(title)] <- ""
    o <- py_order(base, title, d$eid)
    rank <- integer(length(base))
    rank[o] <- stats::ave(seq_along(o), base[o], FUN = seq_along) - 1L
    suffix <- ifelse(rank == 0, "", paste0("-", letters[pmin(rank, 25) + 1]))
    base <- paste0(base, ifelse(dup, suffix, ""))
  }
  base
}

with_local <- function(corpus) {
  d <- doc_frame(corpus)
  lc <- local_citations(corpus)
  d[, local_citations := lc$local_citations[match(eid, lc$eid)]]
  d[is.na(local_citations), local_citations := 0L]
  d
}

#' @rdname citation_pairs
#' @export
most_local_cited_documents <- function(corpus, n = 20) {
  check_corpus(corpus)
  cols <- c("label", "title", "first_author", "year", "source", "local_citations",
            "global_citations", "lc_gc_ratio", "local_citations_per_year")
  d <- with_local(corpus)
  d <- d[local_citations > 0]
  if (!nrow(d)) {
    return(data.frame(label = character(), title = character(), first_author = character(),
                      year = integer(), source = character(), local_citations = integer(),
                      global_citations = integer(), lc_gc_ratio = numeric(),
                      local_citations_per_year = numeric()))
  }
  years <- corpus$documents$year
  last_year <- if (any(!is.na(years))) max(years, na.rm = TRUE) else NA
  age <- pmax(last_year - d$year + 1, 1)
  d[, local_citations_per_year := np_round(local_citations / age, 2)]
  d[, lc_gc_ratio := ifelse(global_citations > 0,
                            np_round(100 * local_citations / global_citations, 1), 0)]
  d[, label := short_labels(d)]
  d <- d[py_order(-local_citations, -global_citations, title, eid)]
  as_result(head_n(d[, cols, with = FALSE], if (!is.null(n) && n == 0) NULL else n))
}

#' @rdname citation_pairs
#' @export
most_local_cited_authors <- function(corpus, n = 20) {
  check_corpus(corpus)
  a <- person_rows(corpus)
  if (!nrow(a)) {
    return(data.frame(author = character(), scopus_id = character(), institution = character(),
                      country = character(), local_citations = integer(),
                      documents = integer(), affiliations = character()))
  }
  labels <- person_labels(a)
  lc <- local_citations(corpus)
  a <- data.table::copy(a)
  a[, lc := lc$local_citations[match(eid, lc$eid)]]
  a[is.na(lc), lc := 0L]
  out <- a[, list(local_citations = as.integer(sum(lc)), documents = data.table::uniqueN(eid),
                  scopus_id = scopus_id[!is.na(scopus_id)][1]), keyby = "key"]
  out[, author := unname(labels[key])]
  out <- out[local_citations > 0, c("key", "author", "scopus_id", "local_citations", "documents")]
  out <- out[py_order(-local_citations, -documents)]
  out <- head_n(out, if (!is.null(n) && n == 0) NULL else n)
  as_result(with_affiliations(out, corpus))
}

#' @rdname citation_pairs
#' @export
most_local_cited_sources <- function(corpus, n = 20) {
  check_corpus(corpus)
  d <- corpus$documents
  d <- data.table::data.table(eid = d$eid, source = d$source)[nonblank(source)]
  if (!nrow(d)) return(data.frame(source = character(), local_citations = integer(), documents = integer()))
  lc <- local_citations(corpus)
  d[, lc := lc$local_citations[match(eid, lc$eid)]]
  d[is.na(lc), lc := 0L]
  out <- d[, list(local_citations = as.integer(sum(lc)), documents = data.table::uniqueN(eid)),
           keyby = "source"]
  out <- out[local_citations > 0][py_order(-local_citations, -documents)]
  as_result(head_n(out, if (!is.null(n) && n == 0) NULL else n))
}

#' @rdname citation_pairs
#' @export
historiograph <- function(corpus, n = 25) {
  check_corpus(corpus)
  pairs <- citation_pairs(corpus)
  d <- with_local(corpus)
  keep <- d[local_citations > 0]
  keep <- utils::head(keep[py_order(-local_citations, -global_citations, eid)], n)
  if (!nrow(keep)) {
    return(list(nodes = data.frame(), edges = data.frame(), n_nodes = 0L, n_edges = 0L,
                directed = TRUE))
  }
  keep[, label := short_labels(keep)]
  edges <- pairs[pairs$citing %in% keep$eid & pairs$cited %in% keep$eid, ]
  nodes <- data.frame(id = keep$eid, label = keep$label, year = keep$year,
                      local_citations = keep$local_citations,
                      global_citations = keep$global_citations, title = keep$title,
                      stringsAsFactors = FALSE)
  list(nodes = nodes,
       edges = data.frame(source = edges$citing, target = edges$cited, stringsAsFactors = FALSE),
       n_nodes = nrow(nodes), n_edges = nrow(edges), directed = TRUE)
}

CITATION_UNITS <- c("documents", "authors", "sources", "countries", "institutions")

# eid -> entities of the document, for the aggregation unit (eid, v pairs).
unit_members <- function(corpus, unit, level = "parent") {
  frame <- switch(unit,
    documents = data.table::data.table(eid = corpus$documents$eid, v = corpus$documents$eid),
    authors = {
      a <- person_rows(corpus)
      data.table::data.table(eid = a$eid, v = unname(person_labels(a)[a$key]))
    },
    sources = {
      d <- corpus$documents
      data.table::data.table(eid = d$eid, v = d$source)[!is.na(eid) & nonblank(v)]
    },
    countries = {
      f <- corpus$affiliations
      data.table::data.table(eid = f$eid, v = f$country)[!is.na(eid) & nonblank(v)]
    },
    institutions = {
      f <- org_frame(corpus, level)
      data.table::data.table(eid = f$eid, v = f$org)[!is.na(eid) & !is.na(v)]
    },
    NULL)
  if (is.null(frame)) return(NULL)
  unique(frame)
}

#' @rdname citation_pairs
#' @export
citation_network <- function(corpus, unit = "sources", top_n = 40, min_weight = 1,
                             level = "parent") {
  check_corpus(corpus)
  pairs <- data.table::as.data.table(citation_pairs(corpus))
  if (!nrow(pairs)) return(c(empty_graph(), list(directed = TRUE)))
  members <- unit_members(corpus, unit, level)
  if (is.null(members) || !nrow(members)) return(c(empty_graph(), list(directed = TRUE)))
  f <- merge(pairs[, c("citing", "cited")], members, by.x = "citing", by.y = "eid",
             allow.cartesian = TRUE)
  f <- merge(f, members, by.x = "cited", by.y = "eid", allow.cartesian = TRUE)
  f <- f[v.x != v.y]
  if (!nrow(f)) return(c(empty_graph(), list(directed = TRUE)))
  flows <- f[, list(w = .N), by = list(a = v.x, b = v.y)]
  weight_of <- tapply(c(flows$w, flows$w), c(flows$a, flows$b), sum)
  keep <- top_keys(weight_of, top_n)
  edges <- flows[w >= min_weight & a %in% keep & b %in% keep]
  if (!nrow(edges)) return(c(empty_graph(), list(directed = TRUE)))
  linked <- unique(c(edges$a, edges$b))
  linked <- linked[py_order(-as.numeric(weight_of[linked]), linked)]
  labels <- linked
  if (unit == "documents") {
    d <- corpus$documents
    m <- match(linked, d$eid)
    t <- ifelse(is.na(d$title[m]) | !nzchar(d$title[m]), linked, d$title[m])
    labels <- paste0(ifelse(is.na(d$year[m]), "", sprintf("(%d) ", d$year[m])), substr(t, 1, 70))
  }
  deg <- tapply(c(edges$w, edges$w), c(edges$a, edges$b), sum)
  nodes <- data.frame(id = linked, label = labels, occurrences = as.integer(weight_of[linked]),
                      degree = as.integer(deg[linked]), stringsAsFactors = FALSE)
  e <- data.frame(source = edges$a, target = edges$b, weight = as.integer(edges$w),
                  stringsAsFactors = FALSE)
  e <- e[py_order(-e$weight, e$source, e$target), ]
  rownames(e) <- NULL
  list(nodes = nodes, edges = e, n_nodes = nrow(nodes), n_edges = nrow(e), directed = TRUE)
}
