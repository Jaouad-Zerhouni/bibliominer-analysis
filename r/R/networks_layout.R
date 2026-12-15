# Node positions and density map.
#
# Deterministic, so that a published map does not move between runs: each
# connected component is placed by classical MDS on its shortest paths,
# loosened by a spring layout started from the MDS, spread so that no disc
# covers another, then the components are packed in rows in the shape of the
# map (`LAYOUT_WIDTH` x `LAYOUT_HEIGHT` pixels).

LAYOUT_WIDTH <- 860
LAYOUT_HEIGHT <- 480
GOLDEN_ANGLE <- 2.399963

# Classical (Torgerson) MDS: double centring, then the eigenvectors of the
# largest eigenvalues.
classical_mds <- function(dissimilarity, n_dims = 2) {
  D2 <- dissimilarity^2
  n <- nrow(D2)
  J <- diag(n) - matrix(1 / n, n, n)
  B <- -0.5 * J %*% D2 %*% J
  # Only the lower triangle is read.
  B[upper.tri(B)] <- t(B)[upper.tri(B)]
  e <- eigen(B, symmetric = TRUE)
  values <- e$values
  vectors <- e$vectors
  positive <- pmax(values[seq_len(n_dims)], 0)
  coords <- sweep(vectors[, seq_len(n_dims), drop = FALSE], 2, sqrt_cr(positive), `*`)
  total <- sum(pmax(values, 0))
  explained <- if (total > 0) 100 * positive / total else rep(0, n_dims)
  list(coords = coords, explained = explained)
}

# All shortest paths of a component (Floyd-Warshall on the link distances).
component_paths <- function(g, nodes) {
  D <- distance_matrix(g)[nodes, nodes, drop = FALSE]
  diag(D) <- 0
  for (k in seq_along(nodes)) D <- pmin(D, outer(D[, k], D[k, ], `+`))
  (D + t(D)) / 2
}

# Row sums term after term in double precision: `rowSums` and `colMeans` use
# extended precision, and the spring layout amplifies the last bits.
row_sums_seq <- function(m) {
  acc <- numeric(nrow(m))
  for (j in seq_len(ncol(m))) acc <- acc + m[, j]
  acc
}

col_means_seq <- function(m) {
  vapply(seq_len(ncol(m)), function(k) seq_sum(m[, k]) / nrow(m), numeric(1))
}

# Fruchterman-Reingold from given positions, then rescaled to [-1, 1].
spring_layout <- function(A, pos, iterations = 150, threshold = 1e-4) {
  n <- nrow(pos)
  k <- sqrt_cr(1 / n)
  t <- max(diff(range(pos[, 1])), diff(range(pos[, 2]))) * 0.1
  dt <- t / (iterations + 1)
  for (it in seq_len(iterations)) {
    dx <- outer(pos[, 1], pos[, 1], `-`)
    dy <- outer(pos[, 2], pos[, 2], `-`)
    distance <- pmax(sqrt_cr(dx * dx + dy * dy), 0.01)
    f <- k * k / distance^2 - A * distance / k
    disp <- cbind(row_sums_seq(dx * f), row_sums_seq(dy * f))
    len <- sqrt_cr(disp[, 1]^2 + disp[, 2]^2)
    len[len < 0.01] <- 0.1
    delta <- disp * (t / len)
    pos <- pos + delta
    t <- t - dt
    if (sqrt(sum(delta^2)) / n < threshold) break
  }
  pos <- sweep(pos, 2, col_means_seq(pos))
  lim <- max(abs(pos))
  if (lim > 0) pos <- pos / lim
  pos
}

# Pushes apart the points that are too close, the rest untouched; two
# coincident points move apart along a direction fixed by their rank.
spread_points <- function(xy, passes = 80) {
  n <- nrow(xy)
  span <- max(apply(xy, 2, function(v) diff(range(v))))
  if (span == 0) span <- 1
  xy <- sweep(xy, 2, col_means_seq(xy)) / span * 2
  min_d <- 1.6 / sqrt_cr(n)
  angles <- (seq_len(n) - 1) * GOLDEN_ANGLE
  fb <- cbind(cos(angles), sin(angles))
  for (p in seq_len(passes)) {
    dx <- outer(xy[, 1], xy[, 1], `-`)
    dy <- outer(xy[, 2], xy[, 2], `-`)
    dist <- sqrt_cr(dx^2 + dy^2)
    diag(dist) <- Inf
    close <- dist < min_d
    if (!any(close)) break
    safe <- ifelse(dist == 0, 1, dist)
    ux <- dx / safe
    uy <- dy / safe
    same <- dist == 0
    if (any(same)) {
      fx <- outer(fb[, 1], fb[, 1], `-`)
      fy <- outer(fb[, 2], fb[, 2], `-`)
      ux[same] <- fx[same]
      uy[same] <- fy[same]
    }
    push <- ifelse(close, (min_d - ifelse(is.infinite(dist), min_d, dist)) / 2, 0)
    xy <- xy + cbind(row_sums_seq(ux * push), row_sums_seq(uy * push))
  }
  xy
}

# The `index`-th term of Halton's sequence: evenly spread points from divisions
# alone, the same bits as in Python (sine and cosine differ in their last bit).
halton <- function(index, base) {
  f <- 1
  r <- 0
  while (index > 0) {
    f <- f / base
    r <- r + f * (index %% base)
    index <- index %/% base
  }
  r
}

# VOS mapping of one connected component (van Eck and Waltman 2007),
# as `analysis._vos_component` does it: association strengths from the raw
# co-occurrences, positions minimising sum s_ij d_ij^2 / 2 - sum d_ij by
# gradient steps from Halton points, qualities compared on 10
# significant digits, sums taken term after term.
vos_component <- function(C, ids, max_iterations = 1000) {
  n <- length(ids)
  if (n == 1) return(stats::setNames(list(c(0, 0)), ids))
  if (n == 2) return(stats::setNames(list(c(-0.5, 0), c(0.5, 0)), ids))
  k <- row_sums_seq(C)
  total <- seq_sum(k)
  kk <- outer(k, k)
  S <- ifelse(kk > 0, C * total / ifelse(kk > 0, kk, 1), 0)
  X <- cbind(vapply(seq_len(n), halton, numeric(1), base = 2) - 0.5,
             vapply(seq_len(n), halton, numeric(1), base = 3) - 0.5)
  quality <- function(X) {
    dx <- outer(X[, 1], X[, 1], `-`)
    dy <- outer(X[, 2], X[, 2], `-`)
    d <- sqrt_cr(dx * dx + dy * dy)
    r10(seq_sum(row_sums_seq(S * d * d / 2 - d)) / 2)
  }
  step <- 1
  accepted <- 0
  q <- quality(X)
  for (it in seq_len(max_iterations)) {
    dx <- outer(X[, 1], X[, 1], `-`)
    dy <- outer(X[, 2], X[, 2], `-`)
    d <- sqrt_cr(dx * dx + dy * dy)
    inv <- ifelse(d > 0, 1 / ifelse(d > 0, d, 1), 0)
    gx <- row_sums_seq(S * dx - dx * inv)
    gy <- row_sums_seq(S * dy - dy * inv)
    norm <- sqrt_cr(gx * gx + gy * gy)
    safe <- ifelse(norm > 0, norm, 1)
    moved <- cbind(X[, 1] - ifelse(norm > 0, step * (gx / safe), 0),
                   X[, 2] - ifelse(norm > 0, step * (gy / safe), 0))
    q_moved <- quality(moved)
    if (q_moved < q) {
      X <- moved
      q <- q_moved
      accepted <- accepted + 1
      if (accepted >= 5) {
        step <- step / 0.75
        accepted <- 0
      }
    } else {
      step <- step * 0.75
      accepted <- 0
    }
    if (step < 0.001) break
  }
  stats::setNames(lapply(seq_len(n), function(i) X[i, ]), ids)
}

# Raw link weights between `ids` (`raw_weight` when the links were normalised).
co_occurrence_matrix <- function(graph, ids) {
  C <- matrix(0, length(ids), length(ids))
  e <- graph$edges
  if (is.null(e) || !nrow(e)) return(C)
  e <- e[py_order(as.character(e$source), as.character(e$target)), , drop = FALSE]
  w <- if ("raw_weight" %in% names(e)) e$raw_weight else if ("weight" %in% names(e)) e$weight else rep(1, nrow(e))
  i <- match(as.character(e$source), ids)
  j <- match(as.character(e$target), ids)
  for (r in seq_len(nrow(e))) {
    if (is.na(i[r]) || is.na(j[r]) || i[r] == j[r]) next
    v <- as.numeric(w[r])
    if (is.na(v)) v <- 0
    C[i[r], j[r]] <- v
    C[j[r], i[r]] <- v
  }
  C
}

# One connected component placed by MDS, then made readable.
# `start`: a function giving the MDS coordinates of the component's nodes in
# place of the package's own (used by the tests).
mds_component <- function(g, nodes, start = NULL) {
  ids <- g$ids[nodes]
  if (length(nodes) == 1) return(stats::setNames(list(c(0, 0)), ids))
  if (length(nodes) == 2) return(stats::setNames(list(c(-0.5, 0), c(0.5, 0)), ids))
  start <- if (is.null(start)) {
    # The sign of each axis fixed by the package (see `fix_signs`).
    fix_signs(classical_mds(component_paths(g, nodes), 2)$coords)
  } else {
    start(ids)
  }
  A <- adjacency_matrix(g)[nodes, nodes, drop = FALSE]
  pos <- spring_layout(A, start)
  xy <- spread_points(pos)
  o <- py_order(ids)
  stats::setNames(lapply(o, function(i) xy[i, ]), ids[o])
}

# The components in rows, from the largest, in the shape of the map.
pack_components <- function(blocks, gap = 0.6) {
  boxes <- lapply(blocks, function(block) {
    ids <- names(block)
    xy <- do.call(rbind, block)
    span <- max(diff(range(xy[, 1])), diff(range(xy[, 2])), 1e-9)
    scale <- if (length(ids) > 1) sqrt_cr(length(ids)) / span else 1
    xy <- sweep(xy, 2, apply(xy, 2, min)) * scale
    list(ids = ids, xy = xy, width = max(max(xy[, 1]), 0.4), height = max(max(xy[, 2]), 0.4))
  })
  aspect <- LAYOUT_WIDTH / LAYOUT_HEIGHT
  area <- seq_sum(vapply(boxes, function(b) (b$width + gap) * (b$height + gap), numeric(1)))
  row_width <- max(max(vapply(boxes, `[[`, numeric(1), "width")), sqrt_cr(area * aspect))
  rows <- list()
  row <- list()
  used <- 0
  for (b in boxes) {
    if (length(row) && used + b$width > row_width) {
      rows[[length(rows) + 1L]] <- row
      row <- list()
      used <- 0
    }
    row[[length(row) + 1L]] <- b
    used <- used + b$width + gap
  }
  rows[[length(rows) + 1L]] <- row
  placed <- list()
  top <- 0
  for (row in rows) {
    height <- max(vapply(row, `[[`, numeric(1), "height"))
    total <- seq_sum(vapply(row, `[[`, numeric(1), "width")) + gap * (length(row) - 1)
    x <- (row_width - total) / 2
    for (b in row) {
      offset <- top - (height - b$height) / 2 - b$height
      for (k in seq_along(b$ids)) placed[[b$ids[k]]] <- c(x + b$xy[k, 1], offset + b$xy[k, 2])
      x <- x + b$width + gap
    }
    top <- top - (height + gap)
  }
  placed
}

# No disc on another at the size the map is drawn: each node gets the radius
# the interface gives it, and pairs too close are pushed apart.
declutter <- function(graph, coords, rounds = 4, passes = 150, gap = 4) {
  ids <- py_sort(names(coords))
  if (length(ids) < 2) return(coords)
  xy <- do.call(rbind, coords[ids])
  nodes <- graph$nodes
  occ <- stats::setNames(node_occurrences(nodes), as.character(nodes$id))
  occ[occ == 0] <- 1
  top <- if (length(occ)) max(occ) else 1
  if (top == 0) top <- 1
  o <- unname(occ[ids])
  o[is.na(o)] <- 1
  radius <- (10 + 26 * sqrt_cr(o / top)) / 2
  need <- outer(radius, radius, `+`) + gap
  n <- length(ids)
  upper <- upper.tri(matrix(TRUE, n, n))
  angles <- (seq_len(n) - 1) * GOLDEN_ANGLE
  fb <- cbind(cos(angles), sin(angles))
  for (r in seq_len(rounds)) {
    span <- apply(xy, 2, function(v) diff(range(v)))
    span[span == 0] <- 1
    xy <- sweep(xy, 2, apply(xy, 2, min)) * min(LAYOUT_WIDTH / span[1], LAYOUT_HEIGHT / span[2])
    moved <- FALSE
    for (p in seq_len(passes)) {
      dx <- outer(xy[, 1], xy[, 1], `-`)
      dy <- outer(xy[, 2], xy[, 2], `-`)
      dist2 <- dx^2 + dy^2
      hit <- which(upper & dist2 < need^2, arr.ind = TRUE)
      if (!nrow(hit)) break
      # Overlaps in row order.
      hit <- hit[order(hit[, 1], hit[, 2]), , drop = FALSE]
      moved <- TRUE
      i <- hit[, 1]
      j <- hit[, 2]
      dist <- sqrt_cr(dist2[hit])
      den <- ifelse(dist == 0, 1, dist)
      ux <- dx[hit] / den
      uy <- dy[hit] / den
      same <- dist == 0
      ux[same] <- (fb[i, 1] - fb[j, 1])[same]
      uy[same] <- (fb[i, 2] - fb[j, 2])[same]
      amount <- (need[hit] - dist) / 2
      px <- ux * amount
      py <- uy * amount
      # Accumulated pair after pair: the first ends, then the second.
      for (k in seq_along(i)) xy[i[k], ] <- xy[i[k], ] + c(px[k], py[k])
      for (k in seq_along(j)) xy[j[k], ] <- xy[j[k], ] - c(px[k], py[k])
    }
    if (!moved) break
  }
  stats::setNames(lapply(seq_len(n), function(k) py_round(xy[k, ], 2)), ids)
}

#' Node positions of a network
#'
#' `network_layout()`: deterministic coordinates, in pixels of an 860 x 480
#' map, the same from one run to the next: each connected component is placed
#' by classical MDS on its shortest paths and loosened by a spring layout,
#' then the components are packed in rows and no disc covers another.
#' `attach_layout()`: the network with `x` and `y` on every node (`y` goes up).
#' `network_density()`: a density surface (Gaussian kernel weighted by
#' occurrences) for a heat map; `i` and `j` index the grid from 0.
#'
#' @param graph A network.
#' @param method "mds" (classical MDS on the shortest paths, loosened by a spring
#'   layout) or "vos" (VOS mapping of van Eck and Waltman 2007:
#'   linked nodes attract by association strength, every pair repels).
#' @param size Cells per side of the density grid.
#' @param bandwidth Kernel width; by default the median distance to the
#'   nearest neighbour.
#' @param coords Positions, as `network_layout()` returns them.
#' @param layout For `network_density()`: the placement, as `method`.
#' @return A named list of `c(x, y)`, a network, or the density grid.
#' @examples
#' corpus <- example_corpus()
#' g <- network(corpus, unit = "keywords", top_n = 30)
#' coords <- network_layout(g)
#' head(coords)
#' @export
network_layout <- function(graph, method = "mds") {
  if (!method %in% LAYOUTS) {
    stop("unknown layout '", method, "': use ", paste(LAYOUTS, collapse = ", "), call. = FALSE)
  }
  if (is.null(graph$nodes) || !nrow(graph$nodes)) return(list())
  declutter(graph, packed_layout(graph, method = method))
}

LAYOUTS <- c("mds", "vos")

# Every component placed and packed, before the discs are pulled apart.
packed_layout <- function(graph, start = NULL, method = "mds") {
  if (is.null(graph$nodes) || !nrow(graph$nodes)) return(list())
  g <- ordered_graph(graph)
  comps <- lapply(connected_components(g), function(c) c[py_order(g$ids[c])])
  first <- vapply(comps, function(c) g$ids[c[1]], character(1))
  comps <- comps[py_order(-lengths(comps), first)]
  if (method == "vos") {
    return(pack_components(lapply(comps, function(c) {
      ids <- g$ids[c]
      vos_component(co_occurrence_matrix(graph, ids), ids)
    })))
  }
  pack_components(lapply(comps, function(c) mds_component(g, c, start)))
}

#' @rdname network_layout
#' @export
attach_layout <- function(graph, method = "mds") {
  if (is.null(graph$nodes) || !nrow(graph$nodes)) return(graph)
  coords <- network_layout(graph, method)
  ids <- as.character(graph$nodes$id)
  graph$nodes$x <- vapply(ids, function(i) if (is.null(coords[[i]])) 0 else coords[[i]][1], numeric(1),
                          USE.NAMES = FALSE)
  graph$nodes$y <- vapply(ids, function(i) if (is.null(coords[[i]])) 0 else coords[[i]][2], numeric(1),
                          USE.NAMES = FALSE)
  graph
}

#' @rdname network_layout
#' @export
density_grid <- function(graph, coords, size = 48, bandwidth = NULL) {
  nodes <- graph$nodes
  keep <- as.character(nodes$id) %in% names(coords)
  if (!any(keep)) return(list(x = numeric(), y = numeric(), cells = data.frame(), max = 0))
  ids <- as.character(nodes$id)[keep]
  P <- do.call(rbind, coords[ids])
  w <- node_occurrences(nodes)[keep]
  w[w == 0] <- 1
  lo <- apply(P, 2, min)
  hi <- apply(P, 2, max)
  span <- pmax(hi - lo, 1e-9)
  # Nodes on a line (three countries in a star) would give a strip: each side
  # spans at least 60 % of the other.
  centre <- (lo + hi) / 2
  span <- pmax(span, 0.6 * max(span))
  lo <- centre - span / 2
  hi <- centre + span / 2
  lo <- lo - 0.08 * span
  hi <- hi + 0.08 * span
  xs <- seq(lo[1], hi[1], length.out = size)
  ys <- seq(lo[2], hi[2], length.out = size)
  if (is.null(bandwidth)) {
    if (nrow(P) > 1) {
      d <- sqrt(outer(P[, 1], P[, 1], `-`)^2 + outer(P[, 2], P[, 2], `-`)^2)
      diag(d) <- Inf
      bandwidth <- stats::median(apply(d, 1, min))
    } else {
      bandwidth <- max(hi - lo) / 8
    }
  }
  bandwidth <- max(bandwidth, 1e-6)
  field <- matrix(0, size, size)
  for (k in seq_len(nrow(P))) {
    d2 <- outer((xs - P[k, 1])^2, (ys - P[k, 2])^2, `+`)
    field <- field + w[k] * exp(-d2 / (2 * bandwidth^2))
  }
  peak <- max(field)
  if (peak == 0) peak <- 1
  grid <- expand.grid(j = seq_len(size) - 1L, i = seq_len(size) - 1L)
  list(x = py_round(xs, 4), y = py_round(ys, 4),
       cells = data.frame(i = grid$i, j = grid$j,
                          value = py_round(field[cbind(grid$i + 1L, grid$j + 1L)] / peak, 4)),
       max = py_round(peak, 3))
}

#' @rdname network_layout
#' @export
network_density <- function(graph, size = 48, layout = "mds") {
  density_grid(graph, network_layout(graph, layout), size)
}

LABEL_POSITIONS <- c("right", "left", "top", "bottom")

# The side of each node where its name goes, or NA: the nodes in `order`, each
# trying right, left, top, bottom and keeping the first side whose text box
# touches neither a name already placed nor another node's disc.
label_sides <- function(x, y, radius, width, height, gap, order) {
  out <- rep(NA_character_, length(x))
  placed <- matrix(numeric(), 0, 4)
  for (i in order) {
    for (side in LABEL_POSITIONS) {
      b <- switch(side,
                  right = c(x[i] + radius[i] + gap, y[i] - height / 2,
                            x[i] + radius[i] + gap + width[i], y[i] + height / 2),
                  left = c(x[i] - radius[i] - gap - width[i], y[i] - height / 2,
                           x[i] - radius[i] - gap, y[i] + height / 2),
                  top = c(x[i] - width[i] / 2, y[i] + radius[i] + gap,
                          x[i] + width[i] / 2, y[i] + radius[i] + gap + height),
                  bottom = c(x[i] - width[i] / 2, y[i] - radius[i] - gap - height,
                             x[i] + width[i] / 2, y[i] - radius[i] - gap))
      if (nrow(placed) && any(b[1] < placed[, 3] & placed[, 1] < b[3] &
                                b[2] < placed[, 4] & placed[, 2] < b[4])) next
      nx <- pmin(pmax(x, b[1]), b[3])
      ny <- pmin(pmax(y, b[2]), b[4])
      hit <- (x - nx)^2 + (y - ny)^2 < radius^2
      hit[i] <- FALSE
      if (any(hit)) next
      placed <- rbind(placed, b)
      out[i] <- side
      break
    }
  }
  out
}

#' Where to write the names of a network's nodes
#'
#' `label_layout()`: for each node, the side where its name goes ("right",
#' "left", "top", "bottom") or `NA` when no side is free, so that no name covers
#' another name or another node. The nodes are taken from the largest
#' (occurrences, then id), at most `limit` of them; each tries the four sides in
#' that order. Distances are those of [network_layout()] (pixels of an 860 x 480
#' map): discs of diameter 10 + 26 sqrt(occurrences / max), names of `font_size`
#' px cut at `chars` characters, a character 0.6 font size wide, a line 1.25
#' high. `attach_labels()`: the network whose nodes carry `label_position`.
#'
#' @param graph A network, with `x` and `y` on its nodes or not.
#' @param coords Positions, as [network_layout()] returns them.
#' @param limit Most names written (`NULL`: all).
#' @param chars Longest name, as on the figures.
#' @param font_size Text height in map pixels.
#' @return A named character vector, or a network.
#' @examples
#' corpus <- example_corpus()
#' g <- attach_layout(co_word(corpus, top_n = 30), "vos")
#' table(label_layout(g), useNA = "ifany")
#' @export
label_layout <- function(graph, coords = NULL, limit = NULL, chars = 28, font_size = 11) {
  nodes <- graph$nodes
  if (is.null(nodes) || !nrow(nodes)) return(character())
  ids <- as.character(nodes$id)
  if (is.null(coords)) {
    coords <- if (all(c("x", "y") %in% names(nodes))) {
      stats::setNames(lapply(seq_along(ids), function(k) c(nodes$x[k], nodes$y[k])), ids)
    } else {
      network_layout(graph)
    }
  }
  occ <- if ("occurrences" %in% names(nodes)) as.numeric(nodes$occurrences) else rep(1, length(ids))
  occ[is.na(occ) | occ == 0] <- 1
  top <- max(occ)
  if (top == 0) top <- 1
  radius <- (10 + 26 * sqrt_cr(occ / top)) / 2
  has <- ids %in% names(coords)
  x <- vapply(ids, function(i) if (is.null(coords[[i]])) NA_real_ else coords[[i]][1], numeric(1),
              USE.NAMES = FALSE)
  y <- vapply(ids, function(i) if (is.null(coords[[i]])) NA_real_ else coords[[i]][2], numeric(1),
              USE.NAMES = FALSE)
  labels <- if ("label" %in% names(nodes)) as.character(nodes$label) else ids
  labels[is.na(labels) | !nzchar(labels)] <- ids[is.na(labels) | !nzchar(labels)]
  width <- 0.6 * font_size * nchar(short_label(labels, chars))
  order <- which(has)[py_order(-occ[has], ids[has])]
  if (!is.null(limit)) order <- utils::head(order, limit)
  out <- rep(NA_character_, length(ids))
  if (any(has)) {
    k <- which(has)
    sides <- label_sides(x[k], y[k], radius[k], width[k], 1.25 * font_size, 5, match(order, k))
    out[k] <- sides
  }
  stats::setNames(out, ids)
}

#' @rdname label_layout
#' @export
attach_labels <- function(graph, limit = NULL, chars = 28) {
  if (is.null(graph$nodes) || !nrow(graph$nodes)) return(graph)
  graph$nodes$label_position <- unname(label_layout(graph, limit = limit, chars = chars))
  graph
}
