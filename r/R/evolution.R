# Thematic evolution: co-word clusters per period and the flows between
# successive periods. A flow's inclusion index is
# the shared occurrences over the smaller cluster's.

period_clusters <- function(sub, top_n, min_weight, min_cluster_size, kind, resolution = 1,
                            algorithm = "louvain") {
  graph <- normalize_network(co_word(sub, top_n = top_n, min_weight = min_weight, kind = kind),
                             "association")
  if (graph$n_nodes == 0) return(list())
  g <- ordered_graph(graph)
  occ_of <- stats::setNames(as.integer(graph$nodes$occurrences), as.character(graph$nodes$id))
  label_of <- stats::setNames(as.character(graph$nodes$label), as.character(graph$nodes$id))
  out <- list()
  for (members in communities_of(g, resolution, algorithm)) {
    ids <- g$ids[members]
    if (length(ids) < min_cluster_size) next
    occ <- stats::setNames(unname(occ_of[ids]), unname(label_of[ids]))
    occ <- occ[!duplicated(names(occ), fromLast = TRUE)]
    ordered <- names(occ)[py_order(-occ, py_lower(names(occ)), names(occ))]
    out[[length(out) + 1L]] <- list(label = ordered[1], terms = occ, n_terms = length(occ),
                                    occurrences = as.integer(sum(occ)),
                                    top_terms = paste(utils::head(ordered, 8), collapse = ", "))
  }
  if (!length(out)) return(out)
  occ <- vapply(out, `[[`, integer(1), "occurrences")
  lab <- vapply(out, `[[`, character(1), "label")
  out[py_order(-occ, lab)]
}

slice_bounds <- function(corpus, cuts, n_periods) {
  years <- corpus$documents$year
  years <- years[!is.na(years)]
  if (!length(years)) return(list())
  lo <- min(years)
  hi <- max(years)
  if (length(cuts)) {
    cuts <- as.integer(cuts)
    pts <- sort(unique(cuts[lo <= cuts & cuts < hi]))
  } else {
    if (n_periods < 2) return(list(c(lo, hi)))
    qs <- stats::quantile(years, seq_len(n_periods - 1) / n_periods, names = FALSE, type = 7)
    q <- as.integer(round(qs))
    pts <- sort(unique(q[lo <= q & q < hi]))
  }
  bounds <- list()
  start <- lo
  for (p in pts) {
    bounds[[length(bounds) + 1L]] <- c(start, p)
    start <- p + 1L
  }
  bounds[[length(bounds) + 1L]] <- c(start, hi)
  Filter(function(b) b[1] <= b[2], bounds)
}

#' Thematic evolution
#'
#' The co-word clusters of every period (the same detection as the thematic
#' map) and the flows between successive periods, for a Sankey diagram.
#' `cuts` gives the last year of every period but the last; without it,
#' `n_periods` periods of comparable size.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param cuts Last year of each period but the last.
#' @param n_periods Periods when `cuts` is not given.
#' @param top_n,min_weight,min_cluster_size,kind,resolution,algorithm As for
#'   [thematic_map()].
#' @param min_inclusion Weakest flow kept.
#' @param exclude Keywords left out first.
#' @return A named list: periods, nodes, flows.
#' @examples
#' corpus <- example_corpus()
#' evolution <- thematic_evolution(corpus, cuts = 2019, top_n = 60)
#' str(evolution, max.level = 1)
#' @export
thematic_evolution <- function(corpus, cuts = NULL, n_periods = 3, top_n = 60, min_weight = 2,
                               min_cluster_size = 2, kind = "author", min_inclusion = 0.05,
                               resolution = 1, exclude = NULL, algorithm = "louvain") {
  check_corpus(corpus)
  if (length(exclude)) corpus <- without_keywords(corpus, exclude)
  bounds <- slice_bounds(corpus, cuts, n_periods)
  empty <- list(periods = list(), nodes = list(), flows = list())
  if (length(bounds) < 2) return(empty)
  periods <- list()
  nodes <- list()
  per_period <- list()
  for (b in bounds) {
    sub <- filter_corpus(corpus, years = b)
    clusters <- period_clusters(sub, top_n, min_weight, min_cluster_size, kind, resolution,
                                algorithm)
    label <- if (b[1] != b[2]) sprintf("%d-%d", b[1], b[2]) else as.character(b[1])
    periods[[length(periods) + 1L]] <- list(label = label, year_min = b[1], year_max = b[2],
                                            documents = n_documents(sub), clusters = length(clusters))
    for (cl in clusters) {
      name <- paste0(label, ": ", cl$label)
      nodes[[length(nodes) + 1L]] <- list(name = name, period = label, label = cl$label,
                                          occurrences = cl$occurrences, n_terms = cl$n_terms,
                                          terms = cl$top_terms)
      per_period[[length(per_period) + 1L]] <- list(period = label, name = name, terms = cl$terms)
    }
  }
  flows <- list()
  for (i in seq_len(length(bounds) - 1)) {
    left <- Filter(function(x) x$period == periods[[i]]$label, per_period)
    right <- Filter(function(x) x$period == periods[[i + 1]]$label, per_period)
    for (a in left) for (b in right) {
      shared <- intersect(names(a$terms), names(b$terms))
      if (!length(shared)) next
      num <- sum(pmin(a$terms[shared], b$terms[shared]))
      den <- min(sum(a$terms), sum(b$terms))
      inc <- if (den) num / den else 0
      if (inc < min_inclusion) next
      flows[[length(flows) + 1L]] <- list(source = a$name, target = b$name, value = as.integer(num),
                                          inclusion = py_round(inc, 3),
                                          shared_terms = paste(utils::head(py_sort(shared), 6),
                                                               collapse = ", "))
    }
  }
  if (length(flows)) {
    v <- vapply(flows, `[[`, integer(1), "value")
    flows <- flows[py_order(-v)]
  }
  linked <- unique(c(vapply(flows, `[[`, character(1), "source"),
                     vapply(flows, `[[`, character(1), "target")))
  nodes <- Filter(function(n) n$name %in% linked, nodes)
  list(periods = periods, nodes = nodes, flows = flows)
}
