# Community detection beside Louvain: Leiden, Walktrap and Infomap.
#
# A step-for-step port of `bibliominer_analysis.networks.community`: the graph
# read in insertion order, the random choices from Python's Mersenne Twister
# (`rng_python.R`), sums taken left to right (`seq_sum`), and every comparison
# of two gains made on values rounded to 10 significant digits, so that both
# packages find the same groups.

COMMUNITY_ALGORITHMS <- c("louvain", "leiden", "walktrap", "infomap")

r10 <- function(x) signif(x, 10)

# Neighbours of each node (self-loops left out) and weighted degrees.
cm_adjacency <- function(g) {
  adj <- lapply(seq_along(g$ids), function(u) {
    keep <- g$nbr[[u]] != u
    list(v = g$nbr[[u]][keep], w = as.numeric(g$w[[u]][keep]))
  })
  list(adj = adj, degree = vapply(adj, function(a) seq_sum(a$w), numeric(1)))
}

# Labels renumbered 1, 2, ... in order of first appearance.
cm_relabel <- function(label) match(label, unique(label))

cm_modularity <- function(adj, degree, label, resolution = 1) {
  two_m <- seq_sum(degree)
  if (two_m == 0) return(0)
  inside <- 0
  for (i in seq_along(adj)) {
    a <- adj[[i]]
    for (k in seq_along(a$v)) if (label[i] == label[a$v[k]]) inside <- inside + a$w[k]
  }
  labs <- unique(label)
  pos <- match(label, labs)
  tot <- numeric(length(labs))
  for (i in seq_along(degree)) tot[pos[i]] <- tot[pos[i]] + degree[i]
  spread <- 0
  for (t in tot) spread <- spread + t * t
  inside / two_m - resolution * spread / (two_m * two_m)
}

# Weights from a node to each neighbouring group, in the order they are met.
cm_group_weights <- function(nb, group_of, keep = NULL) {
  coms <- integer()
  wts <- numeric()
  for (k in seq_along(nb$v)) {
    j <- nb$v[k]
    if (!is.null(keep) && !keep(j)) next
    cc <- group_of[j]
    p <- match(cc, coms)
    if (is.na(p)) {
      coms <- c(coms, cc)
      wts <- c(wts, 0 + nb$w[k])
    } else {
      wts[p] <- wts[p] + nb$w[k]
    }
  }
  list(coms = coms, wts = wts)
}

# Nodes merged into their groups: members, summed values and links between groups.
cm_aggregate <- function(adj, group, members, values) {
  k <- max(group)
  new_members <- rep(list(integer()), k)
  new_values <- numeric(k)
  for (v in seq_along(adj)) {
    new_members[[group[v]]] <- c(new_members[[group[v]]], members[[v]])
    new_values[group[v]] <- new_values[group[v]] + values[v]
  }
  wb <- rep(list(integer()), k)
  ww <- rep(list(numeric()), k)
  for (v in seq_along(adj)) {
    a <- group[v]
    nb <- adj[[v]]
    for (kk in seq_along(nb$v)) {
      b <- group[nb$v[kk]]
      if (a != b) {
        p <- match(b, wb[[a]])
        if (is.na(p)) {
          wb[[a]] <- c(wb[[a]], b)
          ww[[a]] <- c(ww[[a]], 0 + nb$w[kk])
        } else {
          ww[[a]][p] <- ww[[a]][p] + nb$w[kk]
        }
      }
    }
  }
  list(adj = lapply(seq_len(k), function(a) list(v = wb[[a]], w = ww[[a]])),
       members = new_members, values = new_values)
}

# Leiden

leiden_move <- function(order, adj, K, comm, stot, m, gamma) {
  queue <- order
  at <- 1L
  queued <- rep(TRUE, length(adj))
  next_id <- if (length(comm)) max(comm) + 1L else 1L
  while (at <= length(queue)) {
    v <- queue[at]
    at <- at + 1L
    queued[v] <- FALSE
    own <- comm[v]
    gw <- cm_group_weights(adj[[v]], comm)
    stot[own] <- stot[own] - K[v]
    p <- match(own, gw$coms)
    w_own <- if (is.na(p)) 0 else gw$wts[p]
    best <- own
    best_gain <- r10(w_own / m - gamma * stot[own] * K[v] / (2 * m * m))
    for (k in seq_along(gw$coms)) {
      cc <- gw$coms[k]
      gain <- r10(gw$wts[k] / m - gamma * stot[cc] * K[v] / (2 * m * m))
      if (gain > best_gain) {
        best <- cc
        best_gain <- gain
      }
    }
    if (best_gain < 0) {
      best <- next_id
      next_id <- next_id + 1L
      stot[best] <- 0
    }
    stot[best] <- stot[best] + K[v]
    if (best != own) {
      comm[v] <- best
      for (j in adj[[v]]$v) {
        if (comm[j] != best && !queued[j]) {
          queue <- c(queue, j)
          queued[j] <- TRUE
        }
      }
    }
  }
  comm
}

leiden_refine <- function(order, adj, K, comm, m, gamma) {
  n <- length(adj)
  ref <- seq_len(n)
  size <- rep(1L, n)
  tot <- K
  stot_c <- numeric(max(comm))
  for (v in seq_len(n)) stot_c[comm[v]] <- stot_c[comm[v]] + K[v]
  extern <- numeric(n)
  for (v in seq_len(n)) {
    nb <- adj[[v]]
    s <- 0
    for (k in seq_along(nb$v)) if (comm[nb$v[k]] == comm[v]) s <- s + nb$w[k]
    extern[v] <- s
  }
  for (v in order) {
    if (size[ref[v]] > 1) next
    C <- comm[v]
    if (r10(extern[v]) < r10(gamma * K[v] * (stot_c[C] - K[v]) / (2 * m))) next
    gw <- cm_group_weights(adj[[v]], ref, function(j) comm[j] == C && ref[j] != ref[v])
    best <- -1L
    best_gain <- 0
    for (k in seq_along(gw$coms)) {
      t <- gw$coms[k]
      if (r10(extern[t]) < r10(gamma * tot[t] * (stot_c[C] - tot[t]) / (2 * m))) next
      gain <- r10(gw$wts[k] / m - gamma * K[v] * tot[t] / (2 * m * m))
      if (gain > best_gain || (best < 0 && gain >= 0)) {
        best <- t
        best_gain <- gain
      }
    }
    if (best < 0) next
    old <- ref[v]
    extern[best] <- extern[best] + extern[old] - 2 * gw$wts[match(best, gw$coms)]
    tot[best] <- tot[best] + tot[old]
    size[best] <- size[best] + size[old]
    size[old] <- 0L
    ref[v] <- best
  }
  ref
}

leiden_labels <- function(adj, degree, resolution = 1, seed = LOUVAIN_SEED, max_levels = 50) {
  n <- length(adj)
  m <- seq_sum(degree) / 2
  if (n == 0 || m == 0) return(seq_len(n))
  rng <- py_random(seed)
  members <- as.list(seq_len(n))
  K <- degree
  comm <- seq_len(n)
  for (level in seq_len(max_levels)) {
    order <- py_shuffle(rng, seq_along(adj))
    stot <- numeric(max(comm))
    for (v in seq_along(comm)) stot[comm[v]] <- stot[comm[v]] + K[v]
    comm <- cm_relabel(leiden_move(order, adj, K, comm, stot, m, resolution))
    if (max(comm) == length(adj)) break
    ref <- cm_relabel(leiden_refine(order, adj, K, comm, m, resolution))
    new_comm <- integer(max(ref))
    new_comm[ref] <- comm
    agg <- cm_aggregate(adj, ref, members, K)
    adj <- agg$adj
    members <- agg$members
    K <- agg$values
    comm <- new_comm
  }
  label <- integer(n)
  for (v in seq_along(members)) label[members[[v]]] <- comm[v]
  cm_relabel(label)
}

# Walktrap

# numpy's `matrix_power`: the same products in the same order.
np_matrix_power <- function(a, k) {
  z <- NULL
  result <- NULL
  while (k > 0) {
    z <- if (is.null(z)) a else z %*% z
    bit <- k %% 2
    k <- k %/% 2
    if (bit) result <- if (is.null(result)) z else result %*% z
  }
  result
}

walktrap_labels <- function(adj, degree, steps = 4) {
  n <- length(adj)
  if (!n) return(integer())
  W <- matrix(0, n, n)
  for (i in seq_len(n)) W[i, adj[[i]]$v] <- adj[[i]]$w
  alive <- degree > 0
  P <- matrix(0, n, n)
  P[alive, ] <- W[alive, , drop = FALSE] / degree[alive]
  Pt <- np_matrix_power(P, steps)
  inv_d <- ifelse(alive, 1 / ifelse(alive, degree, 1), 0)
  vec <- vector("list", 2 * n)
  for (i in seq_len(n)) vec[[i]] <- Pt[i, ]
  size <- integer(2 * n)
  size[seq_len(n)] <- 1L
  label <- seq_len(n)
  neigh <- vector("list", 2 * n)
  for (i in seq_len(n)) neigh[[i]] <- unique(adj[[i]]$v[adj[[i]]$v != i])
  delta <- function(a, b) {
    diff <- vec[[a]] - vec[[b]]
    r2 <- sum(diff * diff * inv_d)
    r10(size[a] * size[b] / (size[a] + size[b]) * r2 / n)
  }
  pa <- integer()
  pb <- integer()
  pv <- numeric()
  for (a in seq_len(n)) {
    for (b in neigh[[a]]) {
      if (a < b) {
        pa <- c(pa, a)
        pb <- c(pb, b)
        pv <- c(pv, delta(a, b))
      }
    }
  }
  best_label <- label
  best_q <- r10(cm_modularity(adj, degree, label))
  next_id <- n + 1L
  while (length(pv)) {
    cand <- which(pv == min(pv))
    cand <- cand[order(pa[cand], pb[cand])][1]
    a <- pa[cand]
    b <- pb[cand]
    cc <- next_id
    next_id <- next_id + 1L
    vec[[cc]] <- (size[a] * vec[[a]] + size[b] * vec[[b]]) / (size[a] + size[b])
    size[cc] <- size[a] + size[b]
    neigh[[cc]] <- setdiff(union(neigh[[a]], neigh[[b]]), c(a, b))
    drop <- rep(FALSE, length(pv))
    for (x in c(a, b)) {
      for (y in neigh[[x]]) {
        if (!(y %in% c(a, b))) {
          neigh[[y]] <- union(setdiff(neigh[[y]], x), cc)
        }
        drop <- drop | (pa == min(x, y) & pb == max(x, y))
      }
      neigh[x] <- list(NULL)
      vec[x] <- list(NULL)
    }
    pa <- pa[!drop]
    pb <- pb[!drop]
    pv <- pv[!drop]
    for (y in sort(neigh[[cc]])) {
      pa <- c(pa, y)
      pb <- c(pb, cc)
      pv <- c(pv, delta(y, cc))
    }
    label[label == a | label == b] <- cc
    q <- r10(cm_modularity(adj, degree, label))
    if (q > best_q) {
      best_label <- label
      best_q <- q
    }
  }
  cm_relabel(best_label)
}

# Infomap

plogp <- function(p) if (p > 0) p * log2(p) else 0

cm_codelength <- function(links, p_node, label) {
  k <- max(label)
  p <- numeric(k)
  q <- numeric(k)
  for (v in seq_along(links)) {
    p[label[v]] <- p[label[v]] + p_node[v]
    nb <- links[[v]]
    for (i in seq_along(nb$v)) {
      if (label[nb$v[i]] != label[v]) q[label[v]] <- q[label[v]] + nb$w[i]
    }
  }
  plogp(seq_sum(q)) - 2 * seq_sum(vapply(q, plogp, numeric(1))) +
    seq_sum(vapply(seq_len(k), function(i) plogp(q[i] + p[i]), numeric(1)))
}

infomap_moves <- function(links, p_node, out_node, comm, rng) {
  size <- length(links)
  k <- if (size) max(comm) else 0L
  p_mod <- numeric(max(k, size))
  q_mod <- numeric(max(k, size))
  for (v in seq_len(size)) {
    p_mod[comm[v]] <- p_mod[comm[v]] + p_node[v]
    nb <- links[[v]]
    for (i in seq_along(nb$v)) {
      if (comm[nb$v[i]] != comm[v]) q_mod[comm[v]] <- q_mod[comm[v]] + nb$w[i]
    }
  }
  sum_q <- seq_sum(q_mod)
  order <- py_shuffle(rng, seq_len(size))
  moved_any <- FALSE
  moved <- TRUE
  while (moved) {
    moved <- FALSE
    for (v in order) {
      own <- comm[v]
      gw <- cm_group_weights(links[[v]], comm)
      p <- match(own, gw$coms)
      w_own <- if (is.na(p)) 0 else gw$wts[p]
      q_own_out <- q_mod[own] - out_node[v] + 2 * w_own
      p_own_out <- p_mod[own] - p_node[v]
      base <- (-2 * plogp(q_own_out) + 2 * plogp(q_mod[own]) +
                 plogp(q_own_out + p_own_out) - plogp(q_mod[own] + p_mod[own]))
      best <- own
      best_delta <- 0
      for (i in seq_along(gw$coms)) {
        cc <- gw$coms[i]
        if (cc == own) next
        q_c_in <- q_mod[cc] + out_node[v] - 2 * gw$wts[i]
        new_sum <- sum_q - q_mod[own] + q_own_out - q_mod[cc] + q_c_in
        d <- (plogp(new_sum) - plogp(sum_q) + base -
                2 * plogp(q_c_in) + 2 * plogp(q_mod[cc]) +
                plogp(q_c_in + p_mod[cc] + p_node[v]) -
                plogp(q_mod[cc] + p_mod[cc]))
        d <- r10(d)
        if (d < best_delta && d < -1e-10) {
          best <- cc
          best_delta <- d
        }
      }
      if (best != own) {
        q_c_in <- q_mod[best] + out_node[v] - 2 * gw$wts[match(best, gw$coms)]
        sum_q <- sum_q - q_mod[own] + q_own_out - q_mod[best] + q_c_in
        q_mod[own] <- q_own_out
        p_mod[own] <- p_own_out
        p_mod[best] <- p_mod[best] + p_node[v]
        q_mod[best] <- q_c_in
        comm[v] <- best
        moved <- TRUE
        moved_any <- TRUE
      }
    }
  }
  list(comm = comm, moved = moved_any)
}

infomap_levels <- function(links0, p0, start, rng, max_levels) {
  n <- length(links0)
  members <- as.list(seq_len(n))
  links <- links0
  p_node <- p0
  comm <- start
  for (level in seq_len(max_levels)) {
    size <- length(links)
    out_node <- vapply(links, function(l) seq_sum(l$w), numeric(1))
    mv <- infomap_moves(links, p_node, out_node, comm, rng)
    comm <- mv$comm
    if (!mv$moved && size < n) break
    comm <- cm_relabel(comm)
    k <- max(comm)
    if (k == size) break
    agg <- cm_aggregate(links, comm, members, p_node)
    links <- agg$adj
    members <- agg$members
    p_node <- agg$values
    comm <- seq_len(k)
    if (k == 1) break
  }
  label <- integer(n)
  for (v in seq_along(members)) label[members[[v]]] <- v
  cm_relabel(label)
}

infomap_labels <- function(adj, degree, seed = LOUVAIN_SEED, trials = 5, max_levels = 50) {
  n <- length(adj)
  two_m <- seq_sum(degree)
  if (n == 0 || two_m == 0) return(seq_len(n))
  rng <- py_random(seed)
  p_node <- degree / two_m
  links <- lapply(adj, function(a) list(v = a$v, w = a$w / two_m))
  best_label <- integer()
  best_len <- Inf
  for (t in seq_len(trials)) {
    label <- infomap_levels(links, p_node, seq_len(n), rng, max_levels)
    len <- r10(cm_codelength(links, p_node, label))
    repeat {
      tuned <- infomap_levels(links, p_node, label, rng, max_levels)
      tuned_len <- r10(cm_codelength(links, p_node, tuned))
      if (!(tuned_len < len - 1e-10)) break
      label <- tuned
      len <- tuned_len
    }
    if (len < best_len - 1e-10) {
      best_label <- label
      best_len <- len
    }
  }
  best_label
}

# The groups (node indices) of a graph by a community algorithm.
community_groups <- function(g, algorithm = "louvain", resolution = 1, seed = LOUVAIN_SEED) {
  if (identical(algorithm, "louvain")) return(louvain(g, resolution, seed))
  a <- cm_adjacency(g)
  label <- switch(algorithm,
                  leiden = leiden_labels(a$adj, a$degree, resolution, seed),
                  walktrap = walktrap_labels(a$adj, a$degree),
                  infomap = infomap_labels(a$adj, a$degree, seed),
                  stop("unknown community algorithm '", algorithm, "': use ",
                       paste(COMMUNITY_ALGORITHMS, collapse = ", "), call. = FALSE))
  unname(split(seq_along(label), factor(label, levels = unique(label))))
}
