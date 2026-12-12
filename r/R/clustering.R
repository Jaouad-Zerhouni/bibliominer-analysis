# Clusters of coupled documents, with centrality and impact: the Louvain
# communities of the bibliographic coupling network normalised by
# association strength.

#' Coupling clusters
#'
#' The communities of the bibliographic coupling network, each placed by its
#' centrality (links leaving it) and its impact (mean local or global
#' citations), in four quadrants cut at the medians.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param top_n Documents coupled.
#' @param min_weight Fewest shared references for a link.
#' @param min_cluster_size Fewest documents a cluster needs.
#' @param impact "local" (citations received within the corpus) or "global".
#' @param select,exclude_reviews Which documents are coupled (see
#'   [bibliographic_coupling()]).
#' @return A named list: clusters, medians, n_documents.
#' @examples
#' corpus <- example_corpus()
#' clusters <- clustering_by_coupling(corpus, top_n = 100)
#' str(clusters, max.level = 1)
#' @export
clustering_by_coupling <- function(corpus, top_n = 100, min_weight = 3, min_cluster_size = 3,
                                   impact = "local", select = "citations", exclude_reviews = FALSE) {
  check_corpus(corpus)
  cols <- c("cluster", "label", "terms", "documents", "centrality", "impact", "mean_year",
            "top_document", "quadrant")
  empty <- stats::setNames(data.frame(matrix(nrow = 0, ncol = length(cols))), cols)
  graph <- normalize_network(bibliographic_coupling(corpus, top_n = top_n, min_weight = min_weight,
                                                    select = select, exclude_reviews = exclude_reviews),
                             "association")
  if (graph$n_nodes == 0 || graph$n_edges == 0) {
    return(list(clusters = empty, medians = list(centrality = 0, impact = 0), n_documents = 0L))
  }
  g <- ordered_graph(graph)
  groups <- communities_of(g)
  e <- nx_edges(g)
  d <- corpus$documents
  lc <- local_citations(corpus)
  docs <- data.frame(eid = d$eid, title = d$title, year = d$year, global = citations_of(corpus),
                     local = lc$local_citations[match(d$eid, lc$eid)], stringsAsFactors = FALSE)
  docs$local[is.na(docs$local)] <- 0L
  kw <- corpus$keywords[!is.na(corpus$keywords$keyword)]
  norm <- py_lower(py_strip(kw$keyword))
  measure_col <- if (impact %in% c("local", "global")) impact else "local"
  rows <- list()
  for (i in seq_along(groups)) {
    members <- g$ids[groups[[i]]]
    if (length(members) < min_cluster_size) next
    u_in <- g$ids[e$u] %in% members
    v_in <- g$ids[e$v] %in% members
    external <- seq_sum(e$w[u_in != v_in])
    present <- py_sort(members[members %in% docs$eid])
    sub <- docs[match(present, docs$eid), , drop = FALSE]
    terms <- count_of(norm[kw$eid %in% members])
    top <- top_keys(terms, 8)
    best <- NA_character_
    if (nrow(sub) && max(sub[[impact]]) > 0) {
      best <- sub$eid[py_order(-sub[[impact]])[1]]
    }
    years <- sub$year[!is.na(sub$year)]
    title <- if (is.na(best)) NA_character_ else docs$title[match(best, docs$eid)]
    rows[[length(rows) + 1L]] <- data.frame(
      cluster = i, label = if (length(top)) top[1] else sprintf("cluster %d", i),
      terms = paste(top, collapse = ", "), documents = length(members),
      centrality = py_round(100 * external, 3),
      impact = if (nrow(sub)) py_round(mean(sub[[measure_col]]), 2) else 0,
      mean_year = if (length(years)) as.integer(round(mean(years))) else NA_integer_,
      top_document = if (is.na(best)) NA_character_ else substr(ifelse(is.na(title), "None", title), 1, 90),
      stringsAsFactors = FALSE)
  }
  if (!length(rows)) {
    return(list(clusters = empty, medians = list(centrality = 0, impact = 0),
                n_documents = graph$n_nodes))
  }
  df <- do.call(rbind, rows)
  med_c <- stats::median(df$centrality)
  med_i <- stats::median(df$impact)
  high_c <- df$centrality >= med_c
  high_i <- df$impact >= med_i
  df$quadrant <- ifelse(high_c & high_i, "motor", ifelse(high_c, "basic",
                        ifelse(high_i, "niche", "emerging_declining")))
  df <- df[py_order(-df$documents), cols]
  rownames(df) <- NULL
  list(clusters = df, medians = list(centrality = py_round(med_c, 3), impact = py_round(med_i, 2)),
       n_documents = graph$n_nodes)
}
