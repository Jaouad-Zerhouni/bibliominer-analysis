# The affiliation profile: institutions per article, and the authors with
# several. An author with two institutions counts for each.

# (document, author, affiliation): one row per declared affiliation.
affiliation_links <- function(corpus) {
  link <- corpus$author_affiliations
  empty <- data.table::data.table(eid = character(), position = integer(), aff_pos = integer(),
                                  person = character(), name = character(), institution = character(),
                                  city = character(), country = character())
  if (!nrow(link) || !nrow(corpus$authors)) return(empty)
  a <- corpus$authors
  au <- data.table::data.table(eid = a$eid, position = a$position, person = person_key(a), name = a$name)
  out <- merge(data.table::data.table(eid = link$eid, position = link$position, aff_pos = link$aff_pos,
                                      .row = seq_len(nrow(link))),
               au, by = c("eid", "position"), sort = FALSE)
  out <- out[py_order(out$.row)]
  out[, .row := NULL]
  aff <- corpus$affiliations
  m <- match(paste(out$eid, out$aff_pos, sep = "\x1f"), paste(aff$eid, aff$aff_pos, sep = "\x1f"))
  m[is.na(out$aff_pos)] <- NA
  out[, institution := aff$parent1[m]]
  out[, city := aff$city[m]]
  out[, country := aff$country[m]]
  # An affiliation without a named institution is kept under its rank; the
  # ranks are written as decimals ("2.0") when some are missing.
  rank <- if (anyNA(link$aff_pos)) sprintf("%.1f", out$aff_pos) else as.character(out$aff_pos)
  rank[is.na(out$aff_pos)] <- "?"
  out[is.na(institution), institution := paste0("aff#", rank[is.na(institution)])]
  out
}

#' Affiliation profile
#'
#' `documents_by_affiliation_count()`: documents by number of distinct
#' affiliations, a document without one counting as zero.
#' `authors_by_affiliation_count()`: the authors attached to several
#' institutions, `max_in_one_document` being a declared double affiliation.
#' `affiliation_profile()`: the key figures, independent researchers
#' included.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param n How many authors; `NULL` for all.
#' @return A data frame or a named list.
#' @examples
#' corpus <- example_corpus()
#' documents_by_affiliation_count(corpus)
#' authors_by_affiliation_count(corpus, n = 5)
#' @export
documents_by_affiliation_count <- function(corpus) {
  check_corpus(corpus)
  empty <- data.frame(affiliations = integer(), documents = integer(), share = numeric())
  aff <- corpus$affiliations
  if (!nrow(aff)) return(empty)
  key <- if ("parent1" %in% names(aff)) "parent1" else "raw"
  named <- aff[nonblank(aff[[key]])]
  per <- named[, list(n = data.table::uniqueN(get(key))), by = "eid"]
  counts <- c(per$n, rep(0L, length(setdiff(unique(corpus$documents$eid), per$eid))))
  if (!length(counts)) return(empty)
  t <- table(counts)
  docs <- as.integer(t)
  data.frame(affiliations = as.integer(names(t)), documents = docs,
             share = np_round(100 * docs / sum(docs), 2))
}

#' @rdname documents_by_affiliation_count
#' @export
authors_by_affiliation_count <- function(corpus, n = 20) {
  check_corpus(corpus)
  cols <- c("author", "scopus_id", "documents", "institutions", "max_in_one_document",
            "affiliations")
  empty <- data.frame(author = character(), scopus_id = character(), documents = integer(),
                      institutions = integer(), max_in_one_document = integer(),
                      affiliations = character())
  links <- affiliation_links(corpus)
  if (!nrow(links)) return(empty)
  out <- links[, {
    inst <- py_sort(unique(as.character(institution[!is.na(institution)])))
    if (length(inst) < 2) NULL else {
      per <- tapply(institution, eid, function(x) length(unique(x[!is.na(x)])))
      list(author = if (all(is.na(name))) person[1] else mode_first(name),
           scopus_id = if (startsWith(person[1], "name:")) "" else person[1],
           documents = data.table::uniqueN(eid), institutions = length(inst),
           max_in_one_document = as.integer(max(per)),
           affiliations = paste(utils::head(inst, 6), collapse = "; "))
    }
  }, by = "person"]
  if (!nrow(out)) return(empty)
  out <- out[py_order(-max_in_one_document, -institutions, -documents, author), cols, with = FALSE]
  as_result(head_n(out, if (!is.null(n) && n == 0) NULL else n))
}

# (documents, authors) with an "Independent researcher" affiliation.
independent_counts <- function(corpus) {
  aff <- corpus$affiliations
  if (!nrow(aff) || !"parent1" %in% names(aff)) return(c(0L, 0L))
  ind <- aff[!is.na(aff$parent1) & aff$parent1 == INDEPENDENT_LABEL]
  if (!nrow(ind)) return(c(0L, 0L))
  links <- affiliation_links(corpus)
  authors <- if (nrow(links)) data.table::uniqueN(links$person[links$institution == INDEPENDENT_LABEL]) else 0L
  c(data.table::uniqueN(ind$eid), authors)
}

#' @rdname documents_by_affiliation_count
#' @export
affiliation_profile <- function(corpus) {
  check_corpus(corpus)
  documents <- nrow(corpus$documents)
  per_doc <- authors_per_document(corpus)
  single_author <- sum(per_doc == 1)
  by_count <- documents_by_affiliation_count(corpus)
  where <- function(sel) as.integer(sum(by_count$documents[sel]))
  one <- where(by_count$affiliations == 1)
  two <- where(by_count$affiliations == 2)
  many <- where(by_count$affiliations >= 3)
  multi <- authors_by_affiliation_count(corpus, n = NULL)
  double <- sum(multi$max_in_one_document >= 2)
  share <- function(v) if (documents) py_round(100 * v / documents, 2) else 0
  ind <- independent_counts(corpus)
  list(documents = documents, single_author_documents = single_author,
       single_author_share = share(single_author),
       single_affiliation_documents = one, single_affiliation_share = share(one),
       two_affiliation_documents = two, two_affiliation_share = share(two),
       many_affiliation_documents = many, many_affiliation_share = share(many),
       authors = n_authors(corpus), authors_with_several_affiliations = nrow(multi),
       authors_with_double_affiliation = double,
       independent_documents = ind[1], independent_share = share(ind[1]),
       independent_authors = ind[2])
}
