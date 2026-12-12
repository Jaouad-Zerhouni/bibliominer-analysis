# Thematic analysis: Callon's strategic map and topics over time.
#
#   centrality = 10 x sum of the equivalence index of the links leaving a cluster
#   density    = 100 x sum of the equivalence index of its internal links / terms
# The clusters are the Louvain communities of the co-word network normalised
# by association strength: a theme of the map is a community of the network.

#' Themes
#'
#' `thematic_map()`: Callon's strategic map, the clusters of the co-word
#' network placed by centrality and density, in four quadrants cut at the
#' medians (motor, basic, niche, emerging or declining). `trend_topics()`:
#' each keyword's median year and quartiles, the most frequent of every median
#' year shown.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param top_n Most frequent keywords kept.
#' @param min_weight Smallest co-occurrence that detects the clusters.
#' @param min_cluster_size The fewest terms a theme needs.
#' @param kind Keywords read: "author".
#' @param exclude Keywords left out first, the query's terms above all.
#' @param resolution Louvain and Leiden granularity: above 1, more and smaller themes.
#' @param algorithm Community detection: "louvain", "leiden", "walktrap" or "infomap".
#' @param n How many terms in all; `per_year`: how many per median year.
#' @param per_year At most this many terms per median year.
#' @param min_documents The fewest documents a term needs.
#' @return A named list, or a data frame.
#' @examples
#' corpus <- example_corpus()
#' tm <- thematic_map(corpus, top_n = 60)
#' str(tm, max.level = 1)
#' @export
thematic_map <- function(corpus, top_n = 100, min_weight = 2, min_cluster_size = 2,
                         kind = "author", exclude = NULL, resolution = 1, algorithm = "louvain") {
  theme_clusters(corpus, top_n, min_weight, min_cluster_size, kind, exclude, resolution,
                 algorithm)$result
}

# `thematic_map()`, and the theme of each keyword: list(result, membership), `membership` naming
# each keyword as the co-word network does (lower case) with its cluster. Only the clusters the
# map keeps carry keywords.
theme_clusters <- function(corpus, top_n = 100, min_weight = 2, min_cluster_size = 2,
                           kind = "author", exclude = NULL, resolution = 1,
                           algorithm = "louvain") {
  check_corpus(corpus)
  empty <- list(result = list(
    clusters = data.frame(cluster = integer(), label = character(), terms = character(),
                          n_terms = integer(), occurrences = integer(),
                          centrality = numeric(), density = numeric(),
                          quadrant = character()),
    medians = list(centrality = 0, density = 0)), membership = integer())
  if (length(exclude)) corpus <- without_keywords(corpus, exclude)
  graph <- normalize_network(co_word(corpus, top_n = top_n, min_weight = min_weight, kind = kind),
                             "association")
  if (graph$n_nodes == 0) return(empty)
  g <- ordered_graph(graph)
  groups <- communities_of(g, resolution, algorithm)
  full <- normalize_network(co_word(corpus, top_n = top_n, min_weight = 1, kind = kind),
                            "equivalence")
  fe <- full$edges
  kept <- g$ids
  inside <- fe$source %in% kept & fe$target %in% kept
  fe <- fe[inside, ]
  occ_of <- stats::setNames(as.numeric(graph$nodes$occurrences), as.character(graph$nodes$id))
  label_of <- stats::setNames(as.character(graph$nodes$label), as.character(graph$nodes$id))
  rows <- list()
  membership <- integer()
  for (i in seq_along(groups)) {
    members <- g$ids[groups[[i]]]
    if (length(members) < min_cluster_size) next
    membership[as.character(members)] <- i
    u_in <- fe$source %in% members
    v_in <- fe$target %in% members
    internal <- seq_sum(fe$weight[u_in & v_in])
    external <- seq_sum(fe$weight[xor(u_in, v_in)])
    occ <- unname(occ_of[members])
    ordered <- members[py_order(-occ, py_lower(label_of[members]), members)]
    labels <- unname(label_of[ordered])
    rows[[length(rows) + 1L]] <- data.frame(
      cluster = i, label = labels[1], terms = paste(utils::head(labels, 8), collapse = ", "),
      n_terms = length(members), occurrences = as.integer(sum(occ)),
      centrality = py_round(10 * external, 2), density = py_round(100 * internal / length(members), 2),
      stringsAsFactors = FALSE)
  }
  if (!length(rows)) return(empty)
  df <- do.call(rbind, rows)
  med_c <- stats::median(df$centrality)
  med_d <- stats::median(df$density)
  high_c <- df$centrality >= med_c
  high_d <- df$density >= med_d
  df$quadrant <- ifelse(high_c & high_d, "motor", ifelse(high_c, "basic",
                        ifelse(high_d, "niche", "emerging_declining")))
  df <- df[py_order(-df$occurrences), ]
  rownames(df) <- NULL
  list(result = list(clusters = df, medians = list(centrality = py_round(med_c, 2),
                                                   density = py_round(med_d, 2))),
       membership = membership)
}

#' @rdname thematic_map
#' @export
trend_topics <- function(corpus, n = 25, min_documents = 2, kind = "author", per_year = NULL,
                         exclude = NULL) {
  check_corpus(corpus)
  empty <- data.frame(keyword = character(), documents = integer(), year_q1 = integer(),
                      year_median = integer(), year_q3 = integer())
  if (length(exclude)) corpus <- without_keywords(corpus, exclude)
  k <- keyword_table(corpus$keywords, kind)
  k <- k[!is.na(k$keyword)]
  if (!nrow(k)) return(empty)
  d <- corpus$documents
  k <- data.table::data.table(eid = k$eid, keyword = k$keyword, year = d$year[match(k$eid, d$eid)])
  k <- k[!is.na(year)]
  if (!nrow(k)) return(empty)
  k[, norm := py_lower(py_strip(keyword))]
  k <- k[!duplicated(k[, c("eid", "norm")])]
  g <- k[, {
    q <- year_quartiles(as.numeric(year))
    list(keyword = mode_first(keyword), documents = data.table::uniqueN(eid),
         year_q1 = q[1], year_median = q[2], year_q3 = q[3])
  }, keyby = "norm"]
  g <- g[documents >= min_documents, c("keyword", "documents", "year_q1", "year_median", "year_q3")]
  spread_over_years(g, n, per_year)
}
