# Bibliometric networks: co-citation, co-word, co-authorship, coupling.
#
# Two entities are linked when they appear together in the same document.
# Nodes are limited first to the most frequent entities, and weak links are
# filtered. A network is a list: `nodes` (a data frame with id, label,
# occurrences, degree...), `edges` (source, target, weight), `n_nodes` and
# `n_edges`.

empty_graph <- function() {
  list(nodes = data.frame(id = character(), label = character(), occurrences = integer(),
                          degree = integer(), stringsAsFactors = FALSE),
       edges = data.frame(source = character(), target = character(), weight = integer(),
                          stringsAsFactors = FALSE),
       n_nodes = 0L, n_edges = 0L)
}

# The `n` most frequent entities, ties in code-point order.
top_keys <- function(counts, n) {
  if (!length(counts)) return(character())
  nm <- names(counts)
  utils::head(nm[py_order(-as.numeric(counts), nm)], n)
}

# Counts of each entity: named integer vector.
count_of <- function(x) {
  t <- table(x)
  stats::setNames(as.integer(t), names(t))
}

# Co-occurrences inside each document: every pair once per document, the
# first of the pair before the second in code-point order.
pair_counts <- function(eid, item, keep = NULL) {
  d <- unique(data.table::data.table(eid = eid, item = item))
  d <- d[!is.na(item) & nzchar(item)]
  if (!is.null(keep)) d <- d[item %in% keep]
  if (!nrow(d)) return(data.table::data.table(a = character(), b = character(), w = integer()))
  levels_ <- py_sort(unique(d$item))
  d[, r := match(item, levels_)]
  p <- merge(d, d, by = "eid", allow.cartesian = TRUE, sort = FALSE)
  p <- p[r.x < r.y]
  if (!nrow(p)) return(data.table::data.table(a = character(), b = character(), w = integer()))
  p[, list(w = .N), by = list(a = item.x, b = item.y)]
}

# Nodes and links, the nodes left isolated by the filter removed.
to_graph <- function(counts, pairs, labels, min_weight) {
  edges <- pairs[pairs$w >= min_weight]
  if (!nrow(edges)) return(empty_graph())
  deg <- tapply(c(edges$w, edges$w), c(edges$a, edges$b), sum)
  linked <- names(counts)[names(counts) %in% names(deg)]
  lab <- unname(labels[linked])
  lab[is.na(lab)] <- linked[is.na(lab)]
  nodes <- data.frame(id = linked, label = lab, occurrences = as.integer(counts[linked]),
                      degree = as.integer(deg[linked]), stringsAsFactors = FALSE)
  nodes <- nodes[py_order(-nodes$occurrences, nodes$id), ]
  rownames(nodes) <- NULL
  e <- data.frame(source = edges$a, target = edges$b, weight = as.integer(edges$w),
                  stringsAsFactors = FALSE)
  e <- e[py_order(-e$weight, e$source, e$target), ]
  rownames(e) <- NULL
  list(nodes = nodes, edges = e, n_nodes = nrow(nodes), n_edges = nrow(e))
}

# Identity of a cited reference: its DOI, otherwise its normalised title (12
# characters at least); a reference with neither is left out.
ref_keys <- function(refs) {
  if (!nrow(refs)) return(character())
  doi <- py_lower(py_strip(refs$ref_doi))
  title <- refs$ref_title
  norm <- py_strip(stringi::stri_replace_all_regex(py_lower(title), "[^a-z0-9]+", " "))
  by_doi <- ifelse(!is.na(doi) & nzchar(doi), paste0("doi:", doi), NA_character_)
  ok_title <- !is.na(title) & nchar(py_strip(title)) >= 12 & !is.na(norm) & nzchar(norm)
  by_title <- ifelse(ok_title, paste0("t:", norm), NA_character_)
  ifelse(is.na(by_doi), by_title, by_doi)
}

# The most frequent value of any type, the smallest on a tie.
mode_any <- function(x) {
  x <- x[!is.na(x)]
  if (!length(x)) return(x[0][NA])
  u <- py_sort(unique(x))
  n <- tabulate(match(x, u), length(u))
  u[which.max(n)]
}

#' Bibliometric networks
#'
#' `co_citation()`: references cited together (the intellectual foundations).
#' `co_word()`: author keywords appearing together (the thematic structure).
#' `co_citation_authors()`: first cited authors cited together (schools of
#' thought). `co_authorship()`, `co_institution()`, `co_country()`,
#' `co_city()`: collaborations. `bibliographic_coupling()`: documents sharing
#' references; `select` chooses which documents (the most cited, the total
#' link strength, or the number of references).
#'
#' @param corpus A `bibliominer_corpus`.
#' @param top_n Most frequent entities kept as nodes.
#' @param min_weight Smallest link weight.
#' @param kind Keywords read: "author".
#' @param exclude Keywords left out first (see [without_keywords()]).
#' @param level "parent" or "subparent".
#' @param select "citations", "link_strength" or "references".
#' @param exclude_reviews Leave the literature reviews out.
#' @return A network: `nodes`, `edges`, `n_nodes`, `n_edges`.
#' @examples
#' corpus <- example_corpus()
#' g <- co_word(corpus, top_n = 30)
#' network_summary(g)
#' co_country(corpus, top_n = 20)
#' @export
co_citation <- function(corpus, top_n = 50, min_weight = 2) {
  check_corpus(corpus)
  refs <- corpus$references
  if (!nrow(refs)) return(empty_graph())
  r <- data.table::copy(refs)
  r[, key := ref_keys(r)]
  r <- r[!is.na(key)]
  if (!nrow(r)) return(empty_graph())
  counts <- count_of(r[!duplicated(r[, c("eid", "key")])]$key)
  keep <- top_keys(counts, top_n)
  rk <- r[key %in% keep]
  lab <- rk[, {
    title <- mode_any(ref_title)
    year <- mode_any(ref_year)
    authors <- mode_any(ref_authors)
    name <- if (is.na(title)) key[1] else title
    first <- if (is.na(authors)) "" else py_strip(strsplit(authors, ",", fixed = TRUE)[[1]][1])
    if (is.na(first)) first <- ""
    y <- if (is.na(year) || year == 0) "" else sprintf("(%d)", as.integer(year))
    list(label = sprintf("%s%s \u00b7 %s", if (nzchar(first)) paste0(first, " ") else "", y,
                         substr(name, 1, 70)))
  }, by = "key"]
  labels <- stats::setNames(lab$label, lab$key)
  pairs <- pair_counts(rk$eid, rk$key, keep)
  to_graph(counts[keep], pairs, labels, min_weight)
}

#' @rdname co_citation
#' @export
co_word <- function(corpus, top_n = 50, min_weight = 2, kind = "author", exclude = NULL) {
  check_corpus(corpus)
  if (length(exclude)) corpus <- without_keywords(corpus, exclude)
  k <- keyword_table(corpus$keywords, kind)
  k <- k[!is.na(k$keyword)]
  if (!nrow(k)) return(empty_graph())
  k <- data.table::copy(k)
  k[, norm := py_lower(py_strip(keyword))]
  k <- k[!duplicated(k[, c("eid", "norm")])]
  counts <- count_of(k$norm)
  keep <- top_keys(counts, top_n)
  kk <- k[norm %in% keep]
  lab <- kk[, list(label = mode_first(keyword)), by = "norm"]
  pairs <- pair_counts(kk$eid, kk$norm, keep)
  to_graph(counts[keep], pairs, stats::setNames(lab$label, lab$norm), min_weight)
}

#' @rdname co_citation
#' @export
co_authorship <- function(corpus, top_n = 50, min_weight = 1) {
  check_corpus(corpus)
  a <- person_rows(corpus)
  if (!nrow(a)) return(empty_graph())
  counts <- count_of(a$key)
  keep <- top_keys(counts, top_n)
  labels <- person_labels(a)[keep]
  ak <- a[key %in% keep]
  to_graph(counts[keep], pair_counts(ak$eid, ak$key, keep), labels, min_weight)
}

#' @rdname co_citation
#' @export
co_institution <- function(corpus, top_n = 50, min_weight = 1, level = "parent") {
  check_corpus(corpus)
  aff <- org_frame(corpus, level)
  if (!nrow(aff)) return(empty_graph())
  aff <- aff[!duplicated(aff[, c("eid", "org")])]
  counts <- count_of(aff$org)
  keep <- top_keys(counts, top_n)
  ak <- aff[org %in% keep]
  to_graph(counts[keep], pair_counts(ak$eid, ak$org, keep), stats::setNames(keep, keep), min_weight)
}

#' @rdname co_citation
#' @export
co_country <- function(corpus, top_n = 50, min_weight = 1) {
  check_corpus(corpus)
  aff <- corpus$affiliations
  aff <- aff[nonblank(aff$country)]
  if (!nrow(aff)) return(empty_graph())
  aff <- aff[!duplicated(aff[, c("eid", "country")])]
  counts <- count_of(aff$country)
  keep <- top_keys(counts, top_n)
  ak <- aff[country %in% keep]
  to_graph(counts[keep], pair_counts(ak$eid, ak$country, keep), stats::setNames(keep, keep),
           min_weight)
}

COUPLING_SELECTION <- c("link_strength", "citations", "references")

is_review <- function(doc_types) {
  x <- doc_types
  x[is.na(x)] <- ""
  grepl("review", py_lower(x), fixed = TRUE)
}

#' @rdname co_citation
#' @export
bibliographic_coupling <- function(corpus, top_n = 50, min_weight = 2, select = "citations",
                                   exclude_reviews = FALSE) {
  check_corpus(corpus)
  if (!select %in% COUPLING_SELECTION) {
    stop("select must be one of ", paste(COUPLING_SELECTION, collapse = ", "), call. = FALSE)
  }
  refs <- corpus$references
  if (!nrow(refs)) return(empty_graph())
  d <- corpus$documents
  if (exclude_reviews) {
    refs <- refs[!refs$eid %in% d$eid[is_review(d$doc_type)]]
    if (!nrow(refs)) return(empty_graph())
  }
  r <- data.table::data.table(eid = refs$eid, ref = ref_keys(refs))
  r <- r[!is.na(ref)]
  r <- r[!duplicated(r)]
  if (!nrow(r)) return(empty_graph())
  # A reference cited by k documents gives each of them k - 1 shared references.
  r[, cited_by := .N, by = "ref"]
  per <- r[, list(strength = sum(cited_by - 1L), n_refs = .N), keyby = "eid"]
  cites <- d$cited_by[match(per$eid, d$eid)]
  cites[is.na(cites)] <- 0L
  per[, citations := cites]
  score <- switch(select, link_strength = per$strength, references = per$n_refs,
                  citations = per$citations)
  ok <- if (select == "link_strength") score > 0 else rep(TRUE, length(score))
  o <- py_order(-as.numeric(score[ok]), per$eid[ok])
  keep <- utils::head(per$eid[ok][o], top_n)
  docs <- py_sort(keep)
  sets <- split(r$ref[r$eid %in% keep], r$eid[r$eid %in% keep])
  pairs <- list()
  for (i in seq_along(docs)) {
    sa <- sets[[docs[i]]]
    for (j in seq_along(docs)[-seq_len(i)]) {
      shared <- length(intersect(sa, sets[[docs[j]]]))
      if (shared >= min_weight) pairs[[length(pairs) + 1L]] <- list(a = docs[i], b = docs[j], w = shared)
    }
  }
  pairs <- if (length(pairs)) data.table::rbindlist(pairs) else
    data.table::data.table(a = character(), b = character(), w = integer())
  title <- d$title[match(keep, d$eid)]
  year <- d$year[match(keep, d$eid)]
  t <- ifelse(is.na(title) | !nzchar(title), keep, title)
  labels <- stats::setNames(paste0(ifelse(is.na(year), "", sprintf("(%d) ", year)), substr(t, 1, 70)),
                            keep)
  counts <- stats::setNames(as.integer(trunc(score[match(keep, per$eid)])), keep)
  graph <- to_graph(counts, pairs, labels, min_weight)
  if (graph$n_nodes) {
    m <- match(graph$nodes$id, per$eid)
    graph$nodes$link_strength <- as.integer(per$strength[m])
    graph$nodes$references <- as.integer(per$n_refs[m])
    graph$nodes$citations <- as.integer(per$citations[m])
  }
  # Two documents share at most as many references as the shorter list holds:
  # the similarity measures divide by the references, never by the size
  # chosen in `select` (citations would give a Salton index above 1).
  graph$normalize_by <- "references"
  graph
}

# First author of a cited reference, normalised: the convention of author
# co-citation analysis.
first_cited_author <- function(value) {
  v <- py_strip(value)
  first <- py_strip(stringi::stri_replace_first_regex(v, "[;,].*$", ""))
  first <- stringi::stri_replace_all_regex(first, "\\s+", " ")
  ifelse(!is.na(v) & nzchar(v) & nchar(first) >= 2, py_lower(first), NA_character_)
}

#' @rdname co_citation
#' @export
co_citation_authors <- function(corpus, top_n = 50, min_weight = 2) {
  check_corpus(corpus)
  refs <- corpus$references
  if (!nrow(refs)) return(empty_graph())
  r <- data.table::copy(refs)
  r[, key := first_cited_author(ref_authors)]
  r <- r[!is.na(key)]
  if (!nrow(r)) return(empty_graph())
  r <- r[!duplicated(r[, c("eid", "key")])]
  counts <- count_of(r$key)
  keep <- top_keys(counts, top_n)
  rk <- r[key %in% keep]
  lab <- rk[, {
    raw <- ref_authors[!is.na(ref_authors)]
    raw <- py_strip(stringi::stri_replace_first_regex(py_strip(raw), "[;,].*$", ""))
    list(label = if (length(raw)) mode_first(raw) else key[1])
  }, by = "key"]
  to_graph(counts[keep], pair_counts(rk$eid, rk$key, keep), stats::setNames(lab$label, lab$key),
           min_weight)
}

#' Production per country, for the map
#'
#' Documents, citations, single-country (`sca`) and multiple-country (`mca`)
#' documents, the share of the latter, and where to place each country: its
#' name on the base map (`map_name`, empty when too small to appear) and
#' `lon` / `lat` (centre of the territory, or capital of a small country).
#'
#' @param corpus A `bibliominer_corpus`.
#' @return A data frame.
#' @examples
#' corpus <- example_corpus()
#' head(country_map(corpus))
#' @export
country_map <- function(corpus) {
  check_corpus(corpus)
  aff <- corpus$affiliations
  aff <- aff[nonblank(aff$country)]
  if (!nrow(aff)) {
    return(data.frame(country = character(), documents = integer(), citations = integer(),
                      sca = integer(), mca = integer(), mca_ratio = numeric(),
                      map_name = character(), lon = numeric(), lat = numeric()))
  }
  per_doc <- aff[, list(n = data.table::uniqueN(country)), by = "eid"]
  multi <- per_doc$eid[per_doc$n > 1]
  pairs <- unique(aff[, c("eid", "country")])
  pairs <- left_join(pairs, doc_citations(corpus), "eid")
  pairs[, is_multi := eid %in% multi]
  g <- pairs[, list(documents = data.table::uniqueN(eid), citations = sum(citations),
                    mca = as.integer(sum(is_multi))), keyby = "country"]
  g[, sca := documents - mca]
  g[, mca_ratio := np_round(100 * mca / documents, 1)]
  g[, map_name := atlas_name(country)]
  where <- lapply(g$country, country_position)
  g[, lon := vapply(where, function(p) if (is.null(p)) NA_real_ else py_round(p[1], 4), numeric(1))]
  g[, lat := vapply(where, function(p) if (is.null(p)) NA_real_ else py_round(p[2], 4), numeric(1))]
  g <- g[py_order(-documents), c("country", "documents", "citations", "mca", "sca", "mca_ratio",
                                 "map_name", "lon", "lat")]
  as_result(g)
}

#' @rdname co_citation
#' @export
co_city <- function(corpus, top_n = 50, min_weight = 1) {
  check_corpus(corpus)
  aff <- corpus$affiliations
  if (!nrow(aff) || !"city" %in% names(aff)) return(empty_graph())
  a <- data.table::data.table(eid = aff$eid, city = aff$city, country = aff$country)
  a[, city := py_strip(ifelse(is.na(city), "nan", city))]
  a <- a[nzchar(city) & !py_lower(city) %in% c("nan", "none")]
  if (!nrow(a)) return(empty_graph())
  a <- a[!duplicated(a[, c("eid", "city")])]
  co <- a[!is.na(country), list(country = mode_first(country)), by = "city"]
  country_of <- stats::setNames(co$country, co$city)
  counts <- count_of(a$city)
  keep <- top_keys(counts, top_n)
  ak <- a[city %in% keep]
  graph <- to_graph(counts[keep], pair_counts(ak$eid, ak$city, keep), stats::setNames(keep, keep),
                    min_weight)
  if (graph$n_edges) {
    ca <- unname(country_of[graph$edges$source])
    cb <- unname(country_of[graph$edges$target])
    graph$edges$scope <- ifelse(!is.na(ca) & !is.na(cb) & ca == cb, "national", "international")
    graph$nodes$country <- unname(country_of[graph$nodes$id])
  }
  graph
}
