# Network measures: centralities, communities, normalisations.
#
# Nodes and links are visited in insertion order: Louvain's result depends
# on that order and on its seeded generator (`rng_python.R`).

LOUVAIN_SEED <- 20240101
NORMALIZATIONS <- c("none", "association", "jaccard", "salton", "inclusion", "equivalence")

# An undirected graph: nodes 1..n, and for each node its neighbours and
# weights in the order the links were added.
nx_graph <- function(ids) {
  g <- new.env(parent = emptyenv())
  g$ids <- ids
  g$nbr <- rep(list(integer()), length(ids))
  g$w <- rep(list(numeric()), length(ids))
  g
}

nx_add_edge <- function(g, u, v, w) {
  k <- match(v, g$nbr[[u]])
  if (is.na(k)) {
    g$nbr[[u]] <- c(g$nbr[[u]], v)
    g$w[[u]] <- c(g$w[[u]], w)
  } else {
    g$w[[u]][k] <- w
  }
  if (u != v) {
    k <- match(u, g$nbr[[v]])
    if (is.na(k)) {
      g$nbr[[v]] <- c(g$nbr[[v]], u)
      g$w[[v]] <- c(g$w[[v]], w)
    } else {
      g$w[[v]][k] <- w
    }
  }
}

nx_weight <- function(g, u, v) {
  k <- match(v, g$nbr[[u]])
  if (is.na(k)) NA_real_ else g$w[[u]][k]
}

# Each link once: each node in order, its neighbours not yet visited.
nx_edges <- function(g) {
  n <- length(g$ids)
  u <- rep(seq_len(n), lengths(g$nbr))
  v <- unlist(g$nbr, use.names = FALSE)
  w <- unlist(g$w, use.names = FALSE)
  keep <- v >= u
  list(u = u[keep], v = v[keep], w = w[keep])
}

# Sum left to right in double precision: R's `sum()` uses extended
# precision, and Louvain compares gains computed from these sums.
seq_sum <- function(x) {
  s <- 0
  for (v in x) s <- s + v
  s
}

# Weighted degree: the neighbours in order, then the self-loop once more.
nx_degrees <- function(g) {
  vapply(seq_along(g$ids), function(i) {
    w <- g$w[[i]]
    s <- seq_sum(w)
    self <- match(i, g$nbr[[i]])
    if (!is.na(self)) s <- s + w[self]
    s
  }, numeric(1))
}

# Nodes sorted by id, links added sorted by their ends.
ordered_graph <- function(graph) {
  nodes <- graph$nodes
  ids <- if (is.null(nodes) || !nrow(nodes)) character() else py_sort(as.character(nodes$id))
  g <- nx_graph(ids)
  e <- graph$edges
  if (!is.null(e) && nrow(e)) {
    src <- as.character(e$source)
    tgt <- as.character(e$target)
    w <- if ("weight" %in% names(e)) as.numeric(e$weight) else rep(1, nrow(e))
    w[is.na(w)] <- 1
    o <- py_order(src, tgt)
    for (k in o) {
      u <- match(src[k], g$ids)
      if (is.na(u)) {
        g$ids <- c(g$ids, src[k]); g$nbr <- c(g$nbr, list(integer())); g$w <- c(g$w, list(numeric()))
        u <- length(g$ids)
      }
      v <- match(tgt[k], g$ids)
      if (is.na(v)) {
        g$ids <- c(g$ids, tgt[k]); g$nbr <- c(g$nbr, list(integer())); g$w <- c(g$w, list(numeric()))
        v <- length(g$ids)
      }
      # A directed network (A cites B, B cites A) gives two links for one
      # pair: their weights add up instead of the second replacing the first.
      known <- nx_weight(g, u, v)
      nx_add_edge(g, u, v, if (is.na(known)) w[k] else known + w[k])
    }
  }
  g
}

n_edges <- function(g) length(nx_edges(g)$u)

# Modularity of a partition (lists of node indices).
nx_modularity <- function(g, groups, resolution = 1) {
  deg <- nx_degrees(g)
  deg_sum <- seq_sum(deg)
  if (deg_sum == 0) return(0)
  m <- deg_sum / 2
  norm <- 1 / deg_sum^2
  e <- nx_edges(g)
  com <- integer(length(g$ids))
  for (k in seq_along(groups)) com[groups[[k]]] <- k
  total <- 0
  for (k in seq_along(groups)) {
    inside <- com[e$u] == k & com[e$v] == k
    lc <- sum(e$w[inside])
    s <- sum(deg[groups[[k]]])
    total <- total + (lc / m - resolution * s * s * norm)
  }
  total
}

# One level of Louvain: every node moved to the neighbouring
# community of best gain, in the shuffled order, until none moves.
louvain_level <- function(g, m, partition, resolution, rng) {
  n <- length(g$ids)
  node2com <- seq_len(n)
  inner <- as.list(seq_len(n))
  degrees <- nx_degrees(g)
  stot <- degrees
  nbrs <- lapply(seq_len(n), function(u) {
    keep <- g$nbr[[u]] != u
    list(v = g$nbr[[u]][keep], w = g$w[[u]][keep])
  })
  rand_nodes <- py_shuffle(rng, seq_len(n))
  two_m2 <- 2 * m^2
  improvement <- FALSE
  nb_moves <- 1
  while (nb_moves > 0) {
    nb_moves <- 0
    for (u in rand_nodes) {
      best_mod <- 0
      best_com <- node2com[u]
      # Weights towards each neighbouring community, in the order they are met.
      coms <- integer()
      wts <- numeric()
      nb <- nbrs[[u]]
      for (k in seq_along(nb$v)) {
        cc <- node2com[nb$v[k]]
        pos <- match(cc, coms)
        if (is.na(pos)) {
          coms <- c(coms, cc)
          wts <- c(wts, 0 + nb$w[k])
        } else {
          wts[pos] <- wts[pos] + nb$w[k]
        }
      }
      degree <- degrees[u]
      stot[best_com] <- stot[best_com] - degree
      own <- match(best_com, coms)
      if (is.na(own)) {
        coms <- c(coms, best_com)
        wts <- c(wts, 0)
        own <- length(coms)
      }
      remove_cost <- -wts[own] / m + resolution * (stot[best_com] * degree) / two_m2
      for (k in seq_along(coms)) {
        gain <- remove_cost + wts[k] / m - resolution * (stot[coms[k]] * degree) / two_m2
        if (gain > best_mod) {
          best_mod <- gain
          best_com <- coms[k]
        }
      }
      stot[best_com] <- stot[best_com] + degree
      if (best_com != node2com[u]) {
        old <- node2com[u]
        moved <- g$members[[u]]
        partition[[old]] <- setdiff(partition[[old]], moved)
        inner[[old]] <- setdiff(inner[[old]], u)
        partition[[best_com]] <- c(partition[[best_com]], moved)
        inner[[best_com]] <- c(inner[[best_com]], u)
        improvement <- TRUE
        nb_moves <- nb_moves + 1
        node2com[u] <- best_com
      }
    }
  }
  keep <- lengths(partition) > 0
  list(partition = partition[keep], inner = inner[lengths(inner) > 0], improvement = improvement)
}

# The graph of the communities of a level: one node per community, the links
# between them summed.
louvain_aggregate <- function(g, inner) {
  h <- nx_graph(as.character(seq_along(inner) - 1L))
  node2com <- integer(length(g$ids))
  for (i in seq_along(inner)) node2com[inner[[i]]] <- i
  h$members <- lapply(inner, function(part) unlist(g$members[part], use.names = FALSE))
  e <- nx_edges(g)
  for (k in seq_along(e$u)) {
    a <- node2com[e$u[k]]
    b <- node2com[e$v[k]]
    temp <- nx_weight(h, a, b)
    nx_add_edge(h, a, b, e$w[k] + (if (is.na(temp)) 0 else temp))
  }
  h
}

# Louvain communities, weighted and seeded.
louvain <- function(g, resolution = 1, seed = LOUVAIN_SEED, threshold = 1e-7) {
  n <- length(g$ids)
  partition <- as.list(seq_len(n))
  if (!n_edges(g)) return(partition)
  mod <- nx_modularity(g, partition, resolution)
  graph <- nx_graph(g$ids)
  e <- nx_edges(g)
  for (k in seq_along(e$u)) nx_add_edge(graph, e$u[k], e$v[k], e$w[k])
  graph$members <- as.list(seq_len(n))
  m <- seq_sum(nx_degrees(graph)) / 2
  rng <- py_random(seed)
  level <- louvain_level(graph, m, partition, resolution, rng)
  repeat {
    result <- level$partition
    new_mod <- nx_modularity(graph, level$inner, resolution)
    if (new_mod - mod <= threshold) break
    mod <- new_mod
    graph <- louvain_aggregate(graph, level$inner)
    level <- louvain_level(graph, m, level$partition, resolution, rng)
    if (!level$improvement) {
      result <- level$partition
      break
    }
  }
  result
}

# The largest community first; at equal size, by its members.
ordered_communities <- function(groups, ids) {
  members <- lapply(groups, function(gr) py_sort(ids[gr]))
  key <- vapply(members, paste, character(1), collapse = "\x01")
  groups[py_order(-lengths(groups), key)]
}

communities_of <- function(g, resolution = 1, algorithm = "louvain") {
  ordered_communities(community_groups(g, algorithm, resolution), g$ids)
}

#' Network measures
#'
#' `normalize_network()`: the links reweighted by a similarity measure
#' (association strength c / (s_i s_j), Jaccard, Salton, inclusion,
#' equivalence), the raw weight kept in `raw_weight`. `annotate()`: degree,
#' betweenness, closeness, PageRank, eigenvector, clustering and the Louvain
#' community of every node (seeded: the same communities on every run).
#' `network_summary()`: density, transitivity, components, mean path length
#' and diameter of the largest component, modularity. `overlay_values()`: a score of every node over its documents (mean year, citations per document or normalised citations); `overlay_years()`: the
#' mean publication year of every node.
#'
#' @param graph A network (see [co_word()]).
#' @param method A normalisation.
#' @param communities Detect the communities.
#' @param overlay A named vector: node id -> its score (mean year by default).
#' @param overlay_score What `overlay` holds, and the node field it fills: "year"
#'   (`overlay_year`), "citations" (mean citations per document) or
#'   "normalized_citations" (mean citations relative to their year's mean).
#' @param score As `overlay_score`, for `overlay_values()`.
#' @param resolution Louvain and Leiden granularity: above 1, more and smaller groups.
#' @param algorithm Community detection: "louvain", "leiden", "walktrap" or "infomap".
#' @param corpus A `bibliominer_corpus`.
#' @param unit "keywords", "authors", "countries", "institutions" or "documents".
#' @param level "parent" or "subparent".
#' @param kind Keywords read: "author".
#' @return A network, a named list or a named vector.
#' @examples
#' corpus <- example_corpus()
#' g <- co_word(corpus, top_n = 30)
#' g <- annotate(normalize_network(g, "association"))
#' network_summary(g)
#' @export
normalize_network <- function(graph, method = "association") {
  if (identical(method, "none") || is.null(graph$edges) || !nrow(graph$edges)) return(graph)
  if (!method %in% NORMALIZATIONS) {
    stop(sprintf("unknown normalization '%s': use %s", method, paste(NORMALIZATIONS, collapse = ", ")),
         call. = FALSE)
  }
  nodes <- graph$nodes
  e <- graph$edges
  # The total of a node: its occurrences, or the field the graph names in
  # `normalize_by` (the references of a document in bibliographic coupling).
  field <- if (is.null(graph$normalize_by)) "occurrences" else graph$normalize_by
  totals <- stats::setNames(node_occurrences(nodes, field), as.character(nodes$id))
  c_ <- as.numeric(e$weight)
  strength <- tapply(c(c_, c_), c(as.character(e$source), as.character(e$target)), sum)
  low <- totals <= 0
  totals[low] <- ifelse(is.na(strength[names(totals)[low]]), 0, strength[names(totals)[low]])
  si <- unname(totals[as.character(e$source)])
  sj <- unname(totals[as.character(e$target)])
  si[is.na(si)] <- 0
  sj[is.na(sj)] <- 0
  value <- switch(method,
    association = c_ / (si * sj),
    jaccard = ifelse(si + sj - c_ > 0, c_ / (si + sj - c_), 0),
    salton = c_ / sqrt(si * sj),
    inclusion = c_ / pmin(si, sj),
    equivalence = (c_ * c_) / (si * sj))
  value[si <= 0 | sj <= 0] <- 0
  e$raw_weight <- if (all(c_ == trunc(c_))) as.integer(c_) else c_
  # Six significant digits, as Python: association strengths are often below 1e-6, which six
  # decimals would turn into 0.
  e$weight <- as.numeric(sprintf("%.6g", value))
  e <- e[py_order(-e$weight), ]
  rownames(e) <- NULL
  graph$edges <- e
  graph$normalization <- method
  graph
}

# Weighted clustering: geometric mean of the
# normalised weights of each triangle.
nx_clustering <- function(g) {
  n <- length(g$ids)
  e <- nx_edges(g)
  max_w <- if (length(e$w)) max(e$w) else 1
  vapply(seq_len(n), function(i) {
    inb <- setdiff(g$nbr[[i]], i)
    d <- length(inb)
    if (d < 2) return(0)
    tri <- 0
    seen <- integer()
    for (j in inb) {
      seen <- c(seen, j)
      ks <- intersect(inb, setdiff(g$nbr[[j]], seen))
      if (!length(ks)) next
      wij <- nx_weight(g, i, j) / max_w
      wjk <- vapply(ks, function(k) nx_weight(g, j, k), numeric(1)) / max_w
      wki <- vapply(ks, function(k) nx_weight(g, k, i), numeric(1)) / max_w
      tri <- tri + sum((wij * wjk * wki)^(1 / 3))
    }
    if (tri == 0) 0 else 2 * tri / (d * (d - 1))
  }, numeric(1))
}

# Dense matrix of the link distances (1 / weight), Inf without a link.
distance_matrix <- function(g) {
  n <- length(g$ids)
  D <- matrix(Inf, n, n)
  for (i in seq_len(n)) {
    v <- g$nbr[[i]]
    w <- g$w[[i]]
    w[w == 0] <- 1e-9
    D[i, v] <- 1 / w
  }
  D
}

# Dijkstra from one node: distances, and the predecessors on every shortest
# path (exact equality of the summed distances).
dijkstra_dag <- function(D, s) {
  n <- nrow(D)
  dist <- rep(Inf, n)
  dist[s] <- 0
  done <- rep(FALSE, n)
  order_ <- integer()
  repeat {
    cand <- which(!done & is.finite(dist))
    if (!length(cand)) break
    v <- cand[which.min(dist[cand])]
    done[v] <- TRUE
    order_ <- c(order_, v)
    nb <- which(is.finite(D[v, ]) & seq_len(n) != v)
    alt <- dist[v] + D[v, nb]
    better <- !done[nb] & alt < dist[nb]
    dist[nb[better]] <- alt[better]
  }
  list(dist = dist, order = order_)
}

nx_betweenness_closeness <- function(g) {
  n <- length(g$ids)
  D <- distance_matrix(g)
  bc <- numeric(n)
  closeness <- numeric(n)
  for (s in seq_len(n)) {
    dj <- dijkstra_dag(D, s)
    dist <- dj$dist
    S <- dj$order
    reach <- dist[S]
    tot <- sum(reach)
    if (tot > 0 && n > 1) closeness[s] <- (length(S) - 1) / tot * ((length(S) - 1) / (n - 1))
    sigma <- numeric(n)
    sigma[s] <- 1
    preds <- vector("list", n)
    for (w in S[-1]) {
      p <- which(is.finite(D[, w]) & is.finite(dist) & dist + D[, w] == dist[w] & seq_len(n) != w)
      preds[[w]] <- p
      sigma[w] <- sum(sigma[p])
    }
    delta <- numeric(n)
    for (w in rev(S)) {
      coeff <- (1 + delta[w]) / sigma[w]
      for (v in preds[[w]]) delta[v] <- delta[v] + sigma[v] * coeff
      if (w != s) bc[w] <- bc[w] + delta[w]
    }
  }
  if (n > 2) bc <- bc / ((n - 1) * (n - 2))
  list(betweenness = bc, closeness = closeness)
}

adjacency_matrix <- function(g) {
  n <- length(g$ids)
  A <- matrix(0, n, n)
  e <- nx_edges(g)
  A[cbind(e$u, e$v)] <- e$w
  A[cbind(e$v, e$u)] <- e$w
  A
}

pagerank_power <- function(A, alpha = 0.85, iters = 200, tol = 1e-10) {
  n <- nrow(A)
  if (!n) return(numeric())
  out <- rowSums(A)
  dangling <- out == 0
  M <- A
  M[!dangling, ] <- A[!dangling, , drop = FALSE] / out[!dangling]
  M[dangling, ] <- 0
  r <- rep(1 / n, n)
  teleport <- rep(1 / n, n)
  for (i in seq_len(iters)) {
    new <- alpha * (as.vector(crossprod(M, r)) + sum(r[dangling]) * teleport) + (1 - alpha) * teleport
    if (sum(abs(new - r)) < tol) {
      r <- new
      break
    }
    r <- new
  }
  total <- sum(r)
  if (total) r / total else r
}

eigenvector_power <- function(A, iters = 2000, tol = 1e-12) {
  n <- nrow(A)
  if (!n || !any(A != 0)) return(numeric(n))
  shifted <- A + diag(n)
  x <- rep(1 / sqrt(n), n)
  for (i in seq_len(iters)) {
    y <- as.vector(shifted %*% x)
    nrm <- sqrt(sum(y^2))
    if (nrm == 0) return(numeric(n))
    y <- y / nrm
    if (sum(abs(y - x)) < tol) {
      x <- y
      break
    }
    x <- y
  }
  abs(x)
}

#' @rdname normalize_network
#' @export
annotate <- function(graph, communities = TRUE, overlay = NULL, resolution = 1,
                     algorithm = "louvain", overlay_score = "year") {
  nodes <- graph$nodes
  if (is.null(nodes) || !nrow(nodes)) return(graph)
  g <- ordered_graph(graph)
  n <- length(g$ids)
  deg <- lengths(g$nbr) + vapply(seq_len(n), function(i) sum(g$nbr[[i]] == i), integer(1))
  degree_c <- if (n <= 1) rep(1, n) else deg / (n - 1)
  clustering <- nx_clustering(g)
  bcc <- nx_betweenness_closeness(g)
  A <- adjacency_matrix(g)
  pagerank <- pagerank_power(A)
  eigen_c <- eigenvector_power(A)
  ids <- as.character(nodes$id)
  at <- match(ids, g$ids)
  nodes$degree_centrality <- py_round(degree_c[at], 4)
  nodes$betweenness <- py_round(bcc$betweenness[at], 4)
  nodes$closeness <- py_round(bcc$closeness[at], 4)
  nodes$pagerank <- np_round(pagerank[at], 5)
  nodes$eigenvector <- py_round(eigen_c[at], 4)
  nodes$clustering <- py_round(clustering[at], 4)
  if (communities) {
    membership <- integer(n)
    names_ <- character()
    if (n_edges(g)) {
      weight_of <- stats::setNames(node_occurrences(nodes), ids)
      label_of <- stats::setNames(as.character(if ("label" %in% names(nodes)) nodes$label else ids), ids)
      groups <- communities_of(g, resolution, algorithm)
      for (k in seq_along(groups)) {
        membership[groups[[k]]] <- k
        mem <- g$ids[groups[[k]]]
        w <- unname(weight_of[mem])
        w[is.na(w)] <- 0
        lab <- unname(label_of[mem])
        lab[is.na(lab)] <- ""
        head <- mem[py_order(-w, py_lower(lab), mem)[1]]
        names_[k] <- if (is.na(label_of[head])) head else unname(label_of[head])
      }
    }
    com <- membership[at]
    nodes$community <- as.integer(com)
    nodes$community_label <- ifelse(com > 0, names_[pmax(com, 1)], "")
  }
  if (!is.null(overlay)) nodes[[OVERLAY_FIELDS[[overlay_score]]]] <- unname(overlay[ids])
  graph$nodes <- nodes
  graph
}

connected_components <- function(g) {
  n <- length(g$ids)
  seen <- rep(FALSE, n)
  comps <- list()
  for (s in seq_len(n)) {
    if (seen[s]) next
    comp <- s
    seen[s] <- TRUE
    frontier <- s
    while (length(frontier)) {
      nxt <- unique(unlist(g$nbr[frontier], use.names = FALSE))
      nxt <- nxt[!seen[nxt]]
      seen[nxt] <- TRUE
      comp <- c(comp, nxt)
      frontier <- nxt
    }
    comps[[length(comps) + 1L]] <- comp
  }
  comps
}

# Hop distances inside a set of nodes (breadth first from each).
hop_distances <- function(g, nodes) {
  k <- length(nodes)
  out <- matrix(Inf, k, k)
  local <- match(seq_along(g$ids), nodes)
  for (a in seq_len(k)) {
    d <- rep(Inf, k)
    d[a] <- 0
    frontier <- nodes[a]
    step <- 0
    while (length(frontier)) {
      step <- step + 1
      nxt <- unique(unlist(g$nbr[frontier], use.names = FALSE))
      nxt <- nxt[!is.na(local[nxt])]
      nxt <- nxt[is.infinite(d[local[nxt]])]
      d[local[nxt]] <- step
      frontier <- nxt
    }
    out[a, ] <- d
  }
  out
}

#' @rdname normalize_network
#' @export
network_summary <- function(graph) {
  nodes <- graph$nodes
  if (is.null(nodes) || !nrow(nodes)) {
    return(list(nodes = 0L, edges = 0L, density = 0, transitivity = 0, components = 0L,
                mean_degree = 0, mean_path_length = NULL, diameter = NULL, modularity = NULL))
  }
  g <- ordered_graph(graph)
  n <- length(g$ids)
  ne <- n_edges(g)
  comps <- connected_components(g)
  deg <- lengths(g$nbr) + vapply(seq_len(n), function(i) sum(g$nbr[[i]] == i), integer(1))
  mean_path <- NULL
  diameter <- NULL
  if (length(comps)) {
    largest <- comps[[which.max(lengths(comps))]]
    if (length(largest) > 1) {
      hops <- hop_distances(g, largest)
      off <- hops[row(hops) != col(hops)]
      mean_path <- py_round(sum(off) / (length(largest) * (length(largest) - 1)), 3)
      diameter <- as.integer(max(off))
    }
  }
  modularity <- NULL
  if (ne) {
    groups <- NULL
    if ("community" %in% names(nodes) && !anyNA(nodes$community)) {
      by <- split(match(as.character(nodes$id), g$ids), nodes$community)
      groups <- unname(by[order(match(names(by), as.character(unique(nodes$community))))])
    }
    if (is.null(groups)) groups <- communities_of(g)
    covered <- sort(unlist(groups, use.names = FALSE))
    if (length(covered) == n && all(covered == seq_len(n))) {
      modularity <- py_round(nx_modularity(g, groups), 3)
    } else {
      warning("modularity not computed: the communities do not cover the graph", call. = FALSE)
    }
  }
  # Transitivity: three times the triangles over the connected triples.
  tri <- 0
  triads <- 0
  for (v in seq_len(n)) {
    vs <- setdiff(g$nbr[[v]], v)
    d <- length(vs)
    triads <- triads + d * (d - 1)
    for (w in vs) tri <- tri + length(intersect(vs, setdiff(g$nbr[[w]], w)))
  }
  list(nodes = n, edges = ne, density = py_round(if (n > 1) 2 * ne / (n * (n - 1)) else 0, 4),
       transitivity = py_round(if (tri == 0) 0 else tri / triads, 4), components = length(comps),
       mean_degree = if (n) py_round(sum(deg) / n, 2) else 0, mean_path_length = mean_path,
       diameter = diameter, modularity = modularity)
}

#' @rdname normalize_network
#' @export
overlay_years <- function(corpus, unit, level = "parent", kind = "author") {
  overlay_values(corpus, unit, "year", level, kind)
}

OVERLAY_FIELDS <- c(year = "overlay_year", citations = "overlay_citations",
                    normalized_citations = "overlay_normalized_citations")

#' @rdname normalize_network
#' @export
overlay_values <- function(corpus, unit, score = "year", level = "parent", kind = "author") {
  check_corpus(corpus)
  if (!score %in% names(OVERLAY_FIELDS)) {
    stop("unknown overlay '", score, "': use ", paste(names(OVERLAY_FIELDS), collapse = ", "),
         call. = FALSE)
  }
  d <- if (score == "year") {
    data.table::data.table(eid = corpus$documents$eid, year = corpus$documents$year)
  } else if (score == "citations") {
    data.table::data.table(eid = corpus$documents$eid, year = as.numeric(citations_of(corpus)))
  } else {
    nc <- normalized_citations(corpus)
    data.table::data.table(eid = nc$eid, year = as.numeric(nc$normalized_citations))
  }
  d <- d[!is.na(d$year)]
  digits <- if (score == "year") 1 else 2
  if (!nrow(d)) return(stats::setNames(numeric(), character()))
  t <- switch(unit,
    keywords = {
      k <- keyword_table(corpus$keywords, kind)
      k <- k[!is.na(k$keyword)]
      data.table::data.table(eid = k$eid, id = py_lower(py_strip(k$keyword)))
    },
    authors = {
      a <- corpus$authors[nonblank(corpus$authors$name)]
      data.table::data.table(eid = a$eid, id = person_key(a))
    },
    countries = {
      f <- corpus$affiliations[nonblank(corpus$affiliations$country)]
      data.table::data.table(eid = f$eid, id = f$country)
    },
    institutions = {
      f <- org_frame(corpus, level)
      data.table::data.table(eid = f$eid, id = f$org)
    },
    documents = data.table::data.table(eid = d$eid, id = d$eid),
    NULL)
  if (is.null(t)) return(stats::setNames(numeric(), character()))
  t <- unique(t)
  t[, year := d$year[match(eid, d$eid)]]
  t <- t[!is.na(year)]
  if (!nrow(t)) return(stats::setNames(numeric(), character()))
  m <- t[, list(y = mean(year)), keyby = "id"]
  stats::setNames(py_round(m$y, digits), m$id)
}
