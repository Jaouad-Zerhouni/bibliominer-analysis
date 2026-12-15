# Who works on what: the themes and the keywords of each source, author,
# institution or country.
#
# The themes are those of the thematic map: the clusters of the co-word network,
# each named after its most frequent keyword. A document belongs to the themes
# its author keywords belong to, and counts once in all: divided between them in
# proportion to its keywords in each. A document without any keyword of the map
# counts under "no theme", so the shares of a unit add up to 100.
#
#   share(e, t) = 100 / D_e x sum over the documents d of e of k(d, t) / k(d)

PROFILE_UNITS <- c(sources = "source", authors = "author", institutions = "institution",
                   countries = "country")

profile_column <- function(unit) {
  if (length(unit) != 1L || !unit %in% names(PROFILE_UNITS)) {
    stop(sprintf("unknown unit '%s' (expected: %s)", paste(unit, collapse = ", "),
                 paste(names(PROFILE_UNITS), collapse = ", ")), call. = FALSE)
  }
  unname(PROFILE_UNITS[[unit]])
}

# (eid, norm, keyword): each author keyword of each document once, `norm` as the co-word
# network writes it (lower case).
keywords_by_doc <- function(corpus, kind) {
  k <- keyword_table(corpus$keywords, kind)
  k <- k[!is.na(k$keyword)]
  if (!nrow(k)) return(data.table::data.table(eid = character(), norm = character(),
                                              keyword = character()))
  k <- data.table::data.table(eid = k$eid, keyword = as.character(k$keyword))
  k[, norm := py_lower(py_strip(keyword))]
  k[!duplicated(k[, c("eid", "norm")]), c("eid", "norm", "keyword")]
}

# (eid, value) of a unit, each value once per document, empty values left out.
unit_documents <- function(corpus, unit) {
  d <- values_by_doc(corpus, unit)
  if (!nrow(d)) return(d)
  d[nzchar(v)]
}

# `document_themes()`, and the clusters in the map's order (most occurrences first).
document_themes_ordered <- function(corpus, top_n, min_weight, kind, resolution, algorithm = "louvain") {
  empty <- data.frame(eid = character(), cluster = integer(), theme = character(),
                      keywords = integer(), stringsAsFactors = FALSE)
  tc <- theme_clusters(corpus, top_n, min_weight, kind = kind, resolution = resolution,
                       algorithm = algorithm)
  clusters <- tc$result$clusters
  map_order <- as.integer(clusters$cluster)
  if (!nrow(clusters) || !length(tc$membership)) return(list(themes = empty, order = map_order))
  k <- keywords_by_doc(corpus, kind)
  k <- k[norm %in% names(tc$membership)]
  if (!nrow(k)) return(list(themes = empty, order = map_order))
  k[, cluster := unname(tc$membership[norm])]
  out <- k[, list(keywords = .N), by = c("eid", "cluster")]
  out[, theme := clusters$label[match(out$cluster, clusters$cluster)]]
  out <- out[py_order(out$eid, match(out$cluster, map_order))]
  list(themes = as_result(out[, c("eid", "cluster", "theme", "keywords")]), order = map_order)
}

#' Who works on what
#'
#' The themes and keywords of each source, author, institution or country.
#' The themes are those of [thematic_map()], with the same options.
#'
#' `document_themes()`: each document's themes, with how many of its keywords
#' fall in each. `thematic_profile()`: for the `n` most productive units, the
#' share of their documents in each theme; a document counts once, divided
#' between its themes by its keywords, and the row without a cluster ("no
#' theme") holds the documents without any keyword of the map, so the shares
#' of a unit add up to 100. `theme_leaders()`: for each theme, the `per_theme`
#' units with the most documents in it, and their share of the theme's
#' documents. `keyword_profile()`: the `per_unit` author keywords found in the
#' most documents of each of the `n` most productive units.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param unit "sources", "authors", "institutions" or "countries".
#' @param n Units kept, the most productive (`NULL`: all).
#' @param per_theme Units kept per theme (`NULL`: all).
#' @param per_unit Keywords kept per unit (`NULL`: all).
#' @param top_n,min_weight,kind,exclude,resolution,algorithm As in [thematic_map()].
#' @return A data frame.
#' @examples
#' corpus <- example_corpus()
#' themes <- document_themes(corpus, top_n = 40)
#' head(themes)
#' keyword_profile(corpus, unit = "countries", n = 5)
#' @export
document_themes <- function(corpus, top_n = 100, min_weight = 2, kind = "author", exclude = NULL,
                            resolution = 1, algorithm = "louvain") {
  check_corpus(corpus)
  if (length(exclude)) corpus <- without_keywords(corpus, exclude)
  document_themes_ordered(corpus, top_n, min_weight, kind, resolution, algorithm)$themes
}

#' @rdname document_themes
#' @export
thematic_profile <- function(corpus, unit = "sources", n = 15, top_n = 100, min_weight = 2,
                             kind = "author", exclude = NULL, resolution = 1,
                             algorithm = "louvain") {
  check_corpus(corpus)
  col <- profile_column(unit)
  empty <- stats::setNames(data.frame(character(), integer(), integer(), character(), integer(),
                                      numeric(), stringsAsFactors = FALSE),
                           c(col, "documents", "cluster", "theme", "theme_documents", "share"))
  if (length(exclude)) corpus <- without_keywords(corpus, exclude)
  by_doc <- unit_documents(corpus, unit)
  if (!nrow(by_doc)) return(empty)
  themes <- data.table::as.data.table(
    document_themes_ordered(corpus, top_n, min_weight, kind, resolution, algorithm)$themes)
  if (nrow(themes)) themes[, part := keywords / sum(keywords), by = "eid"]
  counts <- by_doc[, .N, by = "v"]
  counts <- counts[py_order(-N, v)]
  if (!is.null(n)) counts <- utils::head(counts, n)
  rows <- list()
  for (i in seq_len(nrow(counts))) {
    value <- counts$v[i]
    total <- counts$N[i]
    # In code-point order, as Python sums them: a sum of fractions depends on the order.
    docs <- py_sort(unique(by_doc[v == value]$eid))
    mine <- if (nrow(themes)) themes[eid %in% docs] else themes
    none <- sum(!docs %in% mine$eid)
    if (nrow(mine)) {
      mine <- mine[py_order(match(eid, docs))]
      per <- mine[, list(weight = seq_sum(part), touched = .N, theme = theme[1]), by = "cluster"]
      per <- per[py_order(-weight, py_lower(theme), cluster)]
      rows[[length(rows) + 1L]] <- data.frame(
        value = value, documents = total, cluster = as.integer(per$cluster), theme = per$theme,
        theme_documents = per$touched, share = py_round(100 * per$weight / total, 1),
        stringsAsFactors = FALSE)
    }
    if (none) {
      rows[[length(rows) + 1L]] <- data.frame(
        value = value, documents = total, cluster = NA_integer_, theme = NA_character_,
        theme_documents = none, share = py_round(100 * none / total, 1), stringsAsFactors = FALSE)
    }
  }
  if (!length(rows)) return(empty)
  out <- do.call(rbind, rows)
  names(out)[1] <- col
  out$documents <- as.integer(out$documents)
  out$theme_documents <- as.integer(out$theme_documents)
  as_result(out)
}

#' @rdname document_themes
#' @export
theme_leaders <- function(corpus, unit = "sources", per_theme = 5, top_n = 100, min_weight = 2,
                          kind = "author", exclude = NULL, resolution = 1,
                          algorithm = "louvain") {
  check_corpus(corpus)
  col <- profile_column(unit)
  empty <- stats::setNames(data.frame(integer(), character(), character(), integer(), numeric(),
                                      stringsAsFactors = FALSE),
                           c("cluster", "theme", col, "documents", "share"))
  if (length(exclude)) corpus <- without_keywords(corpus, exclude)
  dt <- document_themes_ordered(corpus, top_n, min_weight, kind, resolution, algorithm)
  themes <- data.table::as.data.table(dt$themes)
  by_doc <- unit_documents(corpus, unit)
  if (!nrow(themes) || !nrow(by_doc)) return(empty)
  rows <- list()
  for (cl in dt$order) {
    group <- themes[cluster == cl]
    if (!nrow(group)) next
    docs <- unique(group$eid)
    counts <- by_doc[eid %in% docs, .N, by = "v"]
    if (!nrow(counts)) next
    counts <- counts[py_order(-N, v)]
    if (!is.null(per_theme)) counts <- utils::head(counts, per_theme)
    rows[[length(rows) + 1L]] <- data.frame(
      cluster = as.integer(cl), theme = group$theme[1], value = counts$v,
      documents = as.integer(counts$N), share = py_round(100 * counts$N / length(docs), 1),
      stringsAsFactors = FALSE)
  }
  if (!length(rows)) return(empty)
  out <- do.call(rbind, rows)
  names(out)[3] <- col
  as_result(out)
}

#' @rdname document_themes
#' @export
keyword_profile <- function(corpus, unit = "sources", n = 15, per_unit = 5, kind = "author",
                            exclude = NULL) {
  check_corpus(corpus)
  col <- profile_column(unit)
  empty <- stats::setNames(data.frame(character(), integer(), character(), integer(),
                                      stringsAsFactors = FALSE),
                           c(col, "documents", "keyword", "keyword_documents"))
  if (length(exclude)) corpus <- without_keywords(corpus, exclude)
  by_doc <- unit_documents(corpus, unit)
  k <- keywords_by_doc(corpus, kind)
  if (!nrow(by_doc) || !nrow(k)) return(empty)
  labels <- k[, list(label = mode_first(keyword)), by = "norm"]
  label_of <- stats::setNames(labels$label, labels$norm)
  counts <- by_doc[, .N, by = "v"]
  counts <- counts[py_order(-N, v)]
  if (!is.null(n)) counts <- utils::head(counts, n)
  rows <- list()
  for (i in seq_len(nrow(counts))) {
    docs <- unique(by_doc[v == counts$v[i]]$eid)
    words <- k[eid %in% docs, .N, by = "norm"]
    if (!nrow(words)) next
    words[, label := unname(label_of[norm])]
    words <- words[py_order(-N, py_lower(label), norm)]
    if (!is.null(per_unit)) words <- utils::head(words, per_unit)
    rows[[length(rows) + 1L]] <- data.frame(
      value = counts$v[i], documents = as.integer(counts$N[i]), keyword = words$label,
      keyword_documents = as.integer(words$N), stringsAsFactors = FALSE)
  }
  if (!length(rows)) return(empty)
  out <- do.call(rbind, rows)
  names(out)[1] <- col
  as_result(out)
}

#' Themes over time
#'
#' Each theme of [thematic_map()] (same options), year by year: when a cluster
#' of the field appears, grows and fades. A document counts once, divided
#' between its themes by its keywords (as in [thematic_profile()]); a document
#' without a year is left out. `share` is the percentage of the year's
#' documents that have a theme; `mean_year` the theme's mean year, its
#' documents weighted (an early theme has a low one). Every year between the
#' first and the last; the themes in the map's order.
#'
#' @inheritParams document_themes
#' @return A data frame: `cluster`, `theme`, `year`, `documents`, `share`,
#'   `mean_year`.
#' @examples
#' head(theme_timeline(example_corpus(), top_n = 40))
#' @export
theme_timeline <- function(corpus, top_n = 100, min_weight = 2, kind = "author", exclude = NULL,
                           resolution = 1, algorithm = "louvain") {
  check_corpus(corpus)
  empty <- data.frame(cluster = integer(), theme = character(), year = integer(),
                      documents = numeric(), share = numeric(), mean_year = numeric(),
                      stringsAsFactors = FALSE)
  if (length(exclude)) corpus <- without_keywords(corpus, exclude)
  r <- document_themes_ordered(corpus, top_n, min_weight, kind, resolution, algorithm)
  themes <- data.table::as.data.table(r$themes)
  if (!nrow(themes)) return(empty)
  themes[, w := keywords / sum(keywords), by = "eid"]
  d <- corpus$documents
  themes[, year := d$year[match(eid, d$eid)]]
  themes <- themes[!is.na(year)]
  if (!nrow(themes)) return(empty)
  themes <- themes[py_order(themes$eid)]
  year_total <- themes[!duplicated(eid), .N, by = "year"]
  per <- themes[, list(documents = sum(w)), by = c("cluster", "year")]
  names_ <- stats::setNames(themes$theme, themes$cluster)
  span <- seq(min(year_total$year), max(year_total$year))
  totals <- year_total$N[match(span, year_total$year)]
  totals[is.na(totals)] <- 0L
  rows <- lapply(r$order[r$order %in% themes$cluster], function(cl) {
    d_ <- per$documents[per$cluster == cl][match(span, per$year[per$cluster == cl])]
    d_[is.na(d_)] <- 0
    total <- sum(d_)
    mean_year <- if (total) sum(span * d_) / total else NA_real_
    data.frame(cluster = as.integer(cl), theme = unname(names_[as.character(cl)]),
               year = as.integer(span), documents = py_round(d_, 2),
               share = ifelse(totals > 0, py_round(100 * d_ / pmax(totals, 1), 1), NA_real_),
               mean_year = py_round(mean_year, 2), stringsAsFactors = FALSE)
  })
  as_result(do.call(rbind, rows))
}
