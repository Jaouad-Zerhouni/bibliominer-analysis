# Conceptual structure: factorial map of the keywords (CA or MDS) with
# k-means groups, and the dendrogram of the themes.
#
# The decomposition does not fix the sign of an axis: it is set here so that
# the largest coordinate of each axis is positive. A map can therefore be
# mirrored; distances, groups and explained inertias do not change.

FACTORIAL_SEED <- 20240101

# Each column turned so that its largest coordinate is positive.
fix_signs <- function(v) {
  for (k in seq_len(ncol(v))) {
    i <- which.max(abs(v[, k]))
    if (length(i) && v[i, k] < 0) v[, k] <- -v[, k]
  }
  v
}

# Binary documents x terms table of the most frequent keywords.
keyword_incidence <- function(corpus, kind = "author", top_n = 50, min_documents = 2) {
  k <- keyword_table(corpus$keywords, kind)
  k <- k[nonblank(k$keyword)]
  if (!nrow(k)) return(NULL)
  k <- data.table::data.table(eid = k$eid, keyword = k$keyword, norm = py_lower(py_strip(k$keyword)))
  k <- k[!duplicated(k[, c("eid", "norm")])]
  counts <- k[, list(n = data.table::uniqueN(eid)), keyby = "norm"]
  counts <- counts[n >= min_documents]
  counts <- utils::head(counts[py_order(-n)], top_n)
  if (!nrow(counts)) return(NULL)
  k <- k[norm %in% counts$norm]
  lab <- k[, list(label = mode_first(keyword)), by = "norm"]
  eids <- py_sort(unique(k$eid))
  matrix_ <- matrix(0, length(eids), nrow(counts), dimnames = list(eids, counts$norm))
  matrix_[cbind(match(k$eid, eids), match(k$norm, counts$norm))] <- 1
  matrix_ <- matrix_[rowSums(matrix_) > 0, , drop = FALSE]
  if (!nrow(matrix_) || ncol(matrix_) < 3) return(NULL)
  list(matrix = matrix_, labels = stats::setNames(lab$label, lab$norm)[counts$norm],
       counts = stats::setNames(counts$n, counts$norm))
}

# 1 - Salton index between terms, from their co-occurrences.
salton_dissimilarity <- function(X) {
  co <- crossprod(X)
  diag_ <- diag(co)
  denom <- sqrt(outer(diag_, diag_))
  s <- ifelse(denom > 0, co / denom, 0)
  diag(s) <- 1
  pmax(1 - s, 0)
}

# Correspondence analysis by SVD: principal coordinates of the columns.
correspondence <- function(N, n_dims = 2) {
  total <- sum(N)
  if (total <= 0) return(NULL)
  P <- N / total
  r <- rowSums(P)
  c <- colSums(P)
  ok_c <- c > 0
  P <- P[r > 0, ok_c, drop = FALSE]
  r <- r[r > 0]
  c <- c[ok_c]
  S <- (P - outer(r, c)) / sqrt(outer(r, c))
  s <- svd(S)
  inertia <- s$d^2
  total_inertia <- sum(inertia)
  if (total_inertia <= 0) return(NULL)
  explained <- 100 * inertia / total_inertia
  k <- min(n_dims, length(s$d))
  V <- fix_signs(s$v[, seq_len(k), drop = FALSE])
  coords <- sweep(V, 2, s$d[seq_len(k)], `*`) / sqrt(c)
  full <- matrix(NA_real_, ncol(N), k)
  full[which(ok_c), ] <- coords
  list(coords = full, explained = explained[seq_len(k)])
}

# MCA: CA of the complete disjunctive table, one "present" and one "absent"
# column per term; the "present" columns are plotted. Explained inertias with
# Benzecri's correction: only the eigenvalues above 1/Q (Q terms) describe
# more than the coding.
multiple_correspondence <- function(X, n_dims = 2) {
  q <- ncol(X)
  if (q < 2) return(NULL)
  Z <- cbind(X, 1 - X)
  P <- Z / sum(Z)
  r <- rowSums(P)
  c <- colSums(P)
  ok_c <- c > 0
  P <- P[, ok_c, drop = FALSE]
  c <- c[ok_c]
  S <- (P - outer(r, c)) / sqrt(outer(r, c))
  s <- svd(S)
  lam <- s$d^2
  adjusted <- ifelse(lam > 1 / q, (q / (q - 1) * (lam - 1 / q))^2, 0)
  if (sum(adjusted) <= 0) return(NULL)
  explained <- 100 * adjusted / sum(adjusted)
  k <- min(n_dims, length(s$d))
  V <- fix_signs(s$v[, seq_len(k), drop = FALSE])
  coords <- sweep(V, 2, s$d[seq_len(k)], `*`) / sqrt(c)
  full <- matrix(NA_real_, 2 * q, k)
  full[which(ok_c), ] <- coords
  list(coords = full[seq_len(q), , drop = FALSE], explained = explained[seq_len(k)])
}

sq_dist <- function(X, C) {
  outer(X[, 1], C[, 1], `-`)^2 + outer(X[, 2], C[, 2], `-`)^2
}

# k-means with seeded k-means++ centres (`rng_numpy.R`).
kmeans_seeded <- function(X, k, seed = FACTORIAL_SEED, iters = 100) {
  n <- nrow(X)
  if (k >= n) return(seq_len(n) - 1L)
  g <- np_default_rng(seed)
  centers <- X[np_integers(g, n) + 1, , drop = FALSE]
  for (i in seq_len(k - 1)) {
    d2 <- apply(sq_dist(X, centers), 1, min)
    total <- sum(d2)
    probs <- if (total > 0) d2 / total else rep(1 / n, n)
    centers <- rbind(centers, X[np_choice(g, probs) + 1, , drop = FALSE])
  }
  labels <- integer(n)
  for (it in seq_len(iters)) {
    new <- max.col(-sq_dist(X, centers), ties.method = "first") - 1L
    if (identical(new, labels)) break
    labels <- new
    for (j in seq_len(k)) {
      members <- X[labels == j - 1L, , drop = FALSE]
      if (nrow(members)) centers[j, ] <- colMeans(members)
    }
  }
  labels
}

silhouette_mean <- function(X, labels) {
  u <- sort(unique(labels))
  if (length(u) < 2 || length(u) >= nrow(X)) return(-1)
  D <- sqrt(sq_dist(X, X))
  scores <- numeric()
  for (i in seq_len(nrow(X))) {
    same <- labels == labels[i]
    same[i] <- FALSE
    if (!any(same)) next
    a <- mean(D[i, same])
    b <- min(vapply(setdiff(u, labels[i]), function(o) mean(D[i, labels == o]), numeric(1)))
    denom <- max(a, b)
    if (denom > 0) scores <- c(scores, (b - a) / denom)
  }
  if (length(scores)) mean(scores) else -1
}

choose_k <- function(X, k_max = 8) {
  best_k <- 2
  best <- -2
  for (k in 2:max(2, min(k_max, nrow(X) - 1))) {
    if (k > nrow(X) - 1) break
    score <- silhouette_mean(X, kmeans_seeded(X, k))
    if (score > best) {
      best_k <- k
      best <- score
    }
  }
  best_k
}

#' Conceptual structure and dendrogram of the themes
#'
#' `conceptual_structure()`: the factorial map of the most frequent author
#' keywords, by correspondence analysis ("CA"), multiple correspondence analysis ("MCA") or classical MDS on the Salton
#' dissimilarity, cut into groups by k-means (the silhouette chooses their
#' number unless `n_clusters` is given). `topic_dendrogram()`: the
#' average-linkage tree of the terms, cut into `max_clusters` groups.
#'
#' The sign of each axis is set so that its largest coordinate is positive.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param method "CA" (correspondence analysis), "MCA" (multiple correspondence analysis:
#'   each term a variable present or absent) or "MDS".
#' @param kind Keywords read: "author".
#' @param top_n Most frequent terms kept.
#' @param min_documents The fewest documents a term needs.
#' @param n_clusters Number of groups; `NULL` lets the silhouette choose.
#' @param max_clusters Groups of the cut tree.
#' @return A named list.
#' @examples
#' corpus <- example_corpus()
#' cs <- conceptual_structure(corpus, top_n = 30)
#' str(cs, max.level = 1)
#' @export
conceptual_structure <- function(corpus, method = "CA", kind = "author", top_n = 50,
                                 min_documents = 2, n_clusters = NULL) {
  check_corpus(corpus)
  if (!toupper(method) %in% c("CA", "MCA", "MDS")) {
    stop(sprintf("unknown method '%s': use 'CA', 'MCA' or 'MDS'", method), call. = FALSE)
  }
  empty <- list(method = method,
                terms = data.frame(keyword = character(), dim1 = numeric(), dim2 = numeric(),
                                   occurrences = integer(), cluster = integer()),
                explained = list(), clusters = list())
  inc <- keyword_incidence(corpus, kind, top_n, min_documents)
  if (is.null(inc)) return(empty)
  method <- toupper(method)
  if (method == "MDS") {
    m <- classical_mds(salton_dissimilarity(inc$matrix), 2)
    m$coords <- fix_signs(m$coords)
  } else if (method == "MCA") {
    m <- multiple_correspondence(inc$matrix, 2)
    if (is.null(m)) return(empty)
  } else {
    m <- correspondence(inc$matrix, 2)
    if (is.null(m)) return(empty)
  }
  keep <- !apply(is.na(m$coords), 1, any)
  coords <- m$coords[keep, , drop = FALSE]
  terms <- colnames(inc$matrix)[keep]
  if (nrow(coords) < 3) return(empty)
  k <- if (!is.null(n_clusters) && n_clusters >= 2) n_clusters else choose_k(coords)
  assign <- kmeans_seeded(coords, k)
  lab <- unname(inc$labels[terms])
  lab[is.na(lab)] <- terms[is.na(lab)]
  df <- data.frame(keyword = lab, dim1 = np_round(coords[, 1], 4), dim2 = np_round(coords[, 2], 4),
                   occurrences = as.integer(inc$counts[terms]), cluster = as.integer(assign + 1L),
                   stringsAsFactors = FALSE)
  df <- df[py_order(df$cluster, -df$occurrences), ]
  rownames(df) <- NULL
  groups <- lapply(split(df, df$cluster), function(g) {
    list(cluster = g$cluster[1], label = g$keyword[1],
         terms = paste(utils::head(g$keyword, 8), collapse = ", "), size = nrow(g),
         occurrences = as.integer(sum(g$occurrences)))
  })
  groups <- unname(groups[order(match(names(groups), as.character(sort(unique(df$cluster)))))])
  occ <- vapply(groups, `[[`, integer(1), "occurrences")
  list(method = method, terms = df,
       explained = as.list(py_round(utils::head(m$explained, 2), 1)),
       clusters = groups[py_order(-occ)])
}

# Average linkage (UPGMA): the merges (a, b, distance, size) in order.
average_linkage <- function(D) {
  n <- nrow(D)
  active <- as.list(seq_len(n))
  names(active) <- seq_len(n)
  dist <- D
  diag(dist) <- Inf
  ids <- seq_len(n) - 1L
  next_id <- n
  merges <- list()
  alive <- rep(TRUE, n)
  while (sum(alive) > 1) {
    keys <- which(alive)
    sub <- dist[keys, keys, drop = FALSE]
    # The first minimum, searched row by row.
    flat <- which.min(t(sub))
    i <- (flat - 1) %/% length(keys) + 1
    j <- (flat - 1) %% length(keys) + 1
    a <- keys[i]
    b <- keys[j]
    d <- sub[i, j]
    members <- c(active[[a]], active[[b]])
    merges[[length(merges) + 1L]] <- list(a = ids[a], b = ids[b], d = d, size = length(members))
    na <- length(active[[a]])
    nb <- length(active[[b]])
    for (k in keys) {
      if (k == a || k == b) next
      new <- (na * dist[a, k] + nb * dist[b, k]) / (na + nb)
      dist[a, k] <- new
      dist[k, a] <- new
    }
    alive[b] <- FALSE
    active[[a]] <- members
    ids[a] <- next_id
    next_id <- next_id + 1L
    dist[b, ] <- Inf
    dist[, b] <- Inf
  }
  merges
}

tree_leaves <- function(node) {
  if (is.null(node$children)) return(list(list(name = node$name, value = node$value)))
  out <- unlist(lapply(node$children, tree_leaves), recursive = FALSE)
  v <- vapply(out, function(x) as.numeric(x$value), numeric(1))
  out[py_order(-v)]
}

#' @rdname conceptual_structure
#' @export
topic_dendrogram <- function(corpus, kind = "author", top_n = 40, min_documents = 2,
                             max_clusters = 6) {
  check_corpus(corpus)
  empty <- list(tree = NULL, clusters = list(), n_terms = 0L)
  inc <- keyword_incidence(corpus, kind, top_n, min_documents)
  if (is.null(inc)) return(empty)
  terms <- colnames(inc$matrix)
  if (length(terms) < 3) return(empty)
  merges <- average_linkage(salton_dissimilarity(inc$matrix))
  nodes <- lapply(seq_along(terms), function(i) {
    t <- terms[i]
    list(name = if (is.na(inc$labels[t])) t else unname(inc$labels[t]),
         value = as.integer(inc$counts[t]), size = 1L, height = 0)
  })
  for (m in merges) {
    a <- nodes[[m$a + 1]]
    b <- nodes[[m$b + 1]]
    nodes[[length(nodes) + 1L]] <- list(name = "", height = py_round(m$d, 4),
                                        size = a$size + b$size, value = a$value + b$value,
                                        children = list(a, b))
  }
  root <- nodes[[length(nodes)]]
  frontier <- list(root)
  while (length(frontier) < max_clusters) {
    open <- which(vapply(frontier, function(x) !is.null(x$children), logical(1)))
    if (!length(open)) break
    h <- vapply(frontier[open], `[[`, numeric(1), "height")
    target <- open[which.max(h)]
    kids <- frontier[[target]]$children
    frontier <- c(frontier[-target], kids)
  }
  sizes <- vapply(frontier, function(x) as.numeric(x$size), numeric(1))
  frontier <- frontier[py_order(-sizes)]
  groups <- lapply(seq_along(frontier), function(i) {
    leaves <- tree_leaves(frontier[[i]])
    nm <- vapply(leaves, `[[`, character(1), "name")
    v <- vapply(leaves, function(x) as.numeric(x$value), numeric(1))
    list(cluster = i, label = if (length(nm)) nm[1] else "",
         terms = paste(utils::head(nm, 8), collapse = ", "), size = length(leaves),
         occurrences = as.integer(sum(v)))
  })
  list(tree = root, clusters = groups, n_terms = length(terms))
}
