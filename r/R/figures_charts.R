# The figures that need their own renderer: treemap,
# word cloud, Sankey diagrams (three fields, thematic evolution), topics over
# time, bursts, PRISMA flow, thematic map, dendrogram, density map.

bare_theme <- function() {
  ggplot2::theme_void() +
    ggplot2::theme(plot.background = ggplot2::element_rect(fill = "white", colour = NA),
                   legend.position = "none")
}

# Rectangles (x, y, w, h) of the squarified treemap (Bruls et al., 2000) in
# the unit square, in the order of the values (descending).
squarify <- function(values) {
  total <- sum(values)
  if (!total) total <- 1
  scaled <- values / total
  x <- 0; y <- 0; w <- 1; h <- 1
  out <- list()
  row <- numeric()
  worst <- function(r, side) {
    s <- sum(r)
    max(pmax(side * side * r / (s * s), (s * s) / (side * side * r)))
  }
  i <- 1
  while (i <= length(scaled)) {
    side <- min(w, h)
    v <- scaled[i]
    if (!length(row) || worst(c(row, v), side) <= worst(row, side)) {
      row <- c(row, v)
      i <- i + 1
      if (i <= length(scaled)) next
    }
    s <- sum(row)
    if (w >= h) {
      dx <- s / h
      cy <- y
      for (r in row) {
        out[[length(out) + 1L]] <- c(x, cy, dx, r / dx)
        cy <- cy + r / dx
      }
      x <- x + dx
      w <- w - dx
    } else {
      dy <- s / w
      cx <- x
      for (r in row) {
        out[[length(out) + 1L]] <- c(cx, y, r / dy, dy)
        cx <- cx + r / dy
      }
      y <- y + dy
      h <- h - dy
    }
    row <- numeric()
  }
  do.call(rbind, out)
}

#' Dedicated figures
#'
#' The figures a generic bar or line chart cannot draw. Each `*_plot()`
#' function returns a ggplot2 plot from the result of the matching analysis;
#' [figure()] draws them by name.
#'
#' * `treemap_plot()`, `word_cloud_plot()`: a ranking such as [top_keywords()].
#' * `sankey_plot()`: [three_fields()] links (`three_fields_plot()`) or a
#'   [thematic_evolution()] (`thematic_evolution_plot()`).
#' * `trend_topics_plot()`: [trend_topics()] or [text_trend()].
#' * `bursts_plot()`: [bursts()], over the corpus's years `span`.
#' * `prisma_plot()`: a [prisma()] flow.
#' * `thematic_map_plot()`: a [thematic_map()].
#' * `dendrogram_plot()`: a [topic_dendrogram()].
#' * `density_map_plot()`: a [density_grid()] and the network it was drawn from.
#' * `heatmap_plot()`: a matrix in one hue from a long table ([cross_table()],
#'   [collaboration_matrix()]); `value` colours and labels the cells, `unit`
#'   follows each number; `diverging = TRUE` colours a value with a sign in two
#'   hues around a neutral zero ([specialization()]'s RSI).
#'
#' @param table,links,evolution,flow,result,dendrogram,density,graph The
#'   analysis result drawn.
#' @param label,value Columns of the ranking.
#' @param unit Text written after each value of a heatmap.
#' @param row,column Columns of a heatmap's rows and columns.
#' @param diverging Two hues around zero, for a value with a sign.
#' @param n How many entries are drawn.
#' @param titles Column titles of a three-field plot.
#' @param span `c(first, last)` year of the corpus.
#' @param labels How many terms name each cluster, or how many nodes are named.
#' @param heat Heat colours (blue, green, yellow, red) instead of one blue hue.
#' @return A ggplot2 object.
#' @examples
#' corpus <- example_corpus()
#' treemap_plot(top_keywords(corpus, n = 30))
#' three_fields_plot(three_fields(corpus, n = 5))
#' @name dedicated_figures
NULL

#' @rdname dedicated_figures
#' @export
treemap_plot <- function(table, label = "keyword", value = "documents", n = 60) {
  t <- table[!is.na(table[[label]]) & !is.na(table[[value]]) & table[[value]] > 0, ]
  t <- utils::head(t[py_order(-t[[value]]), ], n)
  r <- squarify(t[[value]])
  pal <- categorical("light")
  df <- data.frame(x = r[, 1], y = r[, 2], w = r[, 3], h = r[, 4], name = as.character(t[[label]]),
                   fill = pal[(seq_len(nrow(t)) - 1) %% length(pal) + 1], stringsAsFactors = FALSE)
  lab <- df[df$w * df$h > 0.004, ]
  # Wrapped inside its box, the font reduced before a word is cut.
  fw <- getOption("bibliominer.figure_width", 10)
  fh <- fitted_dims(10, 6, fw)[2]
  fitted <- lapply(seq_len(nrow(lab)), function(i) {
    box_label(lab$name[i], lab$w[i] * fw * 0.88, lab$h[i] * fh * 0.85,
              max(6, min(13, 6 * fw * min(lab$w[i], lab$h[i]))))
  })
  lab$text <- vapply(fitted, `[[`, character(1), "text")
  lab$size <- vapply(fitted, function(f) as.numeric(f$size), numeric(1)) / ggplot2::.pt
  ggplot2::ggplot(df) +
    ggplot2::geom_rect(ggplot2::aes(xmin = x, xmax = x + w, ymin = y, ymax = y + h, fill = I(fill)),
                       colour = "white", linewidth = 0.7) +
    ggplot2::geom_text(data = lab, ggplot2::aes(x = x + w / 2, y = y + h / 2, label = text, size = I(size)),
                       colour = "white") +
    ggplot2::coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) + bare_theme()
}

#' @rdname dedicated_figures
#' @export
word_cloud_plot <- function(table, label = "keyword", value = "documents", n = 70) {
  t <- table[!is.na(table[[label]]) & !is.na(table[[value]]), ]
  t <- utils::head(t[py_order(-t[[value]]), ], n)
  top <- max(as.numeric(t[[value]]))
  if (!top) top <- 1
  pal <- categorical("light")
  # Text boxes in the axes' units (a 10 x 6 inch figure, axes from -1 to 1).
  width_in <- 10 * 0.775
  height_in <- 6 * 0.77
  placed <- list()
  rows <- list()
  for (i in seq_len(nrow(t))) {
    word <- as.character(t[[label]][i])
    size <- 8 + 26 * (as.numeric(t[[value]][i]) / top)^0.7
    half_w <- 0.55 * size * nchar(word) / 72 / width_in
    half_h <- 0.62 * size / 72 / height_in
    for (step in 0:2499) {
      angle <- step * 0.35
      radius <- step * 0.0022
      cx <- radius * cos(angle)
      cy <- 0.7 * radius * sin(angle)
      x0 <- cx - half_w; x1 <- cx + half_w; y0 <- cy - half_h; y1 <- cy + half_h
      box <- c(x0 - 0.01, y0 - 0.01, x1 + 0.01, y1 + 0.01)
      inside <- x0 > -1 && x1 < 1 && y0 > -1 && y1 < 1
      if (inside && all(vapply(placed, function(b) box[3] < b[1] || box[1] > b[3] ||
                                 box[4] < b[2] || box[2] > b[4], logical(1)))) {
        placed[[length(placed) + 1L]] <- box
        rows[[length(rows) + 1L]] <- data.frame(x = cx, y = cy, word = word, size = size / ggplot2::.pt,
                                                colour = pal[(i - 1) %% length(pal) + 1],
                                                stringsAsFactors = FALSE)
        break
      }
    }
  }
  df <- do.call(rbind, rows)
  ggplot2::ggplot(df, ggplot2::aes(x = x, y = y, label = word, size = I(size), colour = I(colour))) +
    ggplot2::geom_text() +
    ggplot2::coord_cartesian(xlim = c(-1, 1), ylim = c(-1, 1), expand = FALSE) + bare_theme()
}

bezier_ribbon <- function(x0, x1, y0, y1, h) {
  s <- seq(0, 1, length.out = 25)
  xm <- (x0 + x1) / 2
  bx <- (1 - s)^3 * x0 + 3 * (1 - s)^2 * s * xm + 3 * (1 - s) * s^2 * xm + s^3 * x1
  top <- (1 - s)^3 * y0 + 3 * (1 - s)^2 * s * y0 + 3 * (1 - s) * s^2 * y1 + s^3 * y1
  data.frame(x = c(bx, rev(bx)), y = c(top, rev(top - h)))
}

#' @rdname dedicated_figures
#' @param columns,weight Internal: the node names of each column, and a
#'   minimum height per node.
#' @export
sankey_plot <- function(columns, links, titles, weight = NULL) {
  out_w <- tapply(links$value, links$source, sum)
  in_w <- tapply(links$value, links$target, sum)
  all_nodes <- unlist(columns)
  size <- vapply(all_nodes, function(n) max(c(out_w[n], in_w[n], weight[n], 1e-9), na.rm = TRUE),
                 numeric(1))
  gap <- 0.02
  scale <- min(vapply(Filter(length, columns), function(col) {
    (1 - gap * (length(col) - 1)) / max(sum(size[col]), 1)
  }, numeric(1)))
  # No node taller than half the plot: a lone theme per period stays a bar, not a wall.
  scale <- min(scale, 0.5 / max(size))
  pos <- list()
  for (ci in seq_along(columns)) {
    y <- 1
    col <- columns[[ci]]
    for (n in col[py_order(-size[col])]) {
      hgt <- size[[n]] * scale
      pos[[n]] <- c(ci - 1, y - hgt, y, y, y)
      y <- y - hgt - gap
    }
  }
  pal <- categorical("light")
  first <- columns[[1]]
  first <- first[py_order(-size[first])]
  colour <- stats::setNames(pal[(seq_along(first) - 1) %% length(pal) + 1], first)
  width <- 0.06
  ribbons <- list()
  o <- order(-links$value, method = "radix")
  for (k in o) {
    s <- links$source[k]
    t <- links$target[k]
    if (is.null(pos[[s]]) || is.null(pos[[t]])) next
    h <- links$value[k] * scale
    x0 <- pos[[s]][1] + width
    x1 <- pos[[t]][1]
    y0 <- pos[[s]][4]
    y1 <- pos[[t]][5]
    pos[[s]][4] <- pos[[s]][4] - h
    pos[[t]][5] <- pos[[t]][5] - h
    c_ <- if (!is.na(colour[s])) colour[[s]] else if (!is.na(colour[t])) colour[[t]] else NEUTRAL
    if (is.na(colour[t])) colour[t] <- c_
    r <- bezier_ribbon(x0, x1, y0, y1, h)
    r$id <- k
    r$fill <- c_
    ribbons[[length(ribbons) + 1L]] <- r
  }
  last <- length(columns) - 1
  boxes <- do.call(rbind, lapply(names(pos), function(n) {
    p <- pos[[n]]
    data.frame(name = n, x = p[1], bottom = p[2], top = p[3], stringsAsFactors = FALSE)
  }))
  # Outer columns are labelled outside, the first on its left and the last on its right;
  # inner columns on their right, over the ribbons, so they carry a white halo.
  boxes$outside <- boxes$x %in% c(0, last) & last > 0
  boxes$right <- !boxes$outside | boxes$x == last
  boxes$label <- tick_label(sub("^[^:]*: ", "", boxes$name), 30, 2)
  boxes$lx <- ifelse(boxes$right, boxes$x + width + 0.02, boxes$x - 0.02)
  boxes$ly <- (boxes$bottom + boxes$top) / 2
  inner <- boxes[!boxes$outside, , drop = FALSE]
  halo <- if (nrow(inner)) {
    dx <- 0.0016 * (last + 1.2)
    dy <- 0.0025
    do.call(rbind, lapply(seq(0, 7) * pi / 4, function(a) {
      transform(inner, lx = lx + dx * cos(a), ly = ly + dy * sin(a))
    }))
  } else inner
  heads <- data.frame(x = seq_along(titles) - 1 + width / 2, y = 1.04, title = titles)
  p <- ggplot2::ggplot()
  if (length(ribbons)) {
    p <- p + ggplot2::geom_polygon(data = do.call(rbind, ribbons),
                                   ggplot2::aes(x = x, y = y, group = id, fill = I(fill)), alpha = 0.35)
  }
  p <- p + ggplot2::geom_rect(data = boxes, ggplot2::aes(xmin = x, xmax = x + width, ymin = bottom, ymax = top),
                              fill = INK)
  if (nrow(halo)) {
    p <- p + ggplot2::geom_text(data = halo, ggplot2::aes(x = lx, y = ly, label = label, hjust = ifelse(right, 0, 1)),
                                size = 7 / ggplot2::.pt, colour = "white", lineheight = 0.9)
  }
  low <- if (nrow(boxes)) min(boxes$bottom) else 0
  p <- p + ggplot2::geom_text(data = boxes, ggplot2::aes(x = lx, y = ly, label = label, hjust = ifelse(right, 0, 1)),
                              size = 7 / ggplot2::.pt, colour = INK, lineheight = 0.9) +
    ggplot2::geom_text(data = heads, ggplot2::aes(x = x, y = y, label = title), size = 9 / ggplot2::.pt,
                       fontface = "bold", colour = INK) +
    ggplot2::coord_cartesian(xlim = c(-0.6, last + 0.6), ylim = c(if (low > 0.1) low - 0.04 else -0.02, 1.08),
                             expand = FALSE) +
    bare_theme()
  # When the height cap leaves the lower part empty, the saved figure loses that part.
  if (low > 0.1) attr(p, "height_scale") <- max((1.12 - low) / 1.10, 0.45)
  p
}

#' @rdname dedicated_figures
#' @export
three_fields_plot <- function(links, titles = c("Authors", "Keywords", "Sources")) {
  first <- links[links$depth == 0, ]
  second <- links[links$depth == 1, ]
  columns <- list(unique(paste0("0: ", first$source)),
                  unique(c(paste0("1: ", first$target), paste0("1: ", second$source))),
                  unique(paste0("2: ", second$target)))
  flows <- data.frame(source = paste0(links$depth, ": ", links$source),
                      target = paste0(links$depth + 1, ": ", links$target), value = links$value,
                      stringsAsFactors = FALSE)
  sankey_plot(columns, flows, titles)
}

#' @rdname dedicated_figures
#' @export
thematic_evolution_plot <- function(evolution) {
  periods <- vapply(evolution$periods, `[[`, character(1), "label")
  nodes <- evolution$nodes
  if (!length(nodes)) stop("thematic evolution without themes", call. = FALSE)
  names_ <- vapply(nodes, `[[`, character(1), "name")
  per <- vapply(nodes, `[[`, character(1), "period")
  occ <- vapply(nodes, function(n) as.numeric(n$occurrences), numeric(1))
  columns <- lapply(periods, function(p) names_[per == p])
  flows <- data.frame(source = vapply(evolution$flows, `[[`, character(1), "source"),
                      target = vapply(evolution$flows, `[[`, character(1), "target"),
                      value = vapply(evolution$flows, function(f) as.numeric(f$value), numeric(1)),
                      stringsAsFactors = FALSE)
  sankey_plot(columns, flows, periods, stats::setNames(occ, names_))
}

#' @rdname dedicated_figures
#' @export
trend_topics_plot <- function(table, label = "keyword") {
  t <- table[!is.na(table$year_median), ]
  if (!nrow(t)) stop("topics over time without terms", call. = FALSE)
  skin <- chrome("light")
  base <- categorical("light")[1]
  top <- max(t$documents)
  if (!top) top <- 1
  t$row <- seq_len(nrow(t))
  t$text <- tick_label(t[[label]], 34, 2)
  ggplot2::ggplot(t) +
    ggplot2::geom_segment(ggplot2::aes(x = year_q1, xend = year_q3, y = row, yend = row), colour = base,
                          alpha = 0.35, linewidth = 5 / ggplot2::.pt, lineend = "round") +
    ggplot2::geom_point(ggplot2::aes(x = year_median, y = row, size = I(sqrt(18 + 140 * documents / top) / ggplot2::.pt)),
                        shape = 21, fill = base, colour = "white", stroke = 0.4) +
    ggplot2::geom_text(ggplot2::aes(x = year_q3, y = row, label = documents), hjust = -0.6,
                       size = 7 / ggplot2::.pt, colour = skin[["text_secondary"]]) +
    ggplot2::scale_y_reverse(breaks = t$row, labels = t$text, expand = ggplot2::expansion(add = 0.6)) +
    ggplot2::scale_x_continuous(breaks = integer_breaks,
                                limits = c(min(t$year_q1) - 0.8, max(t$year_q3) + 1.2)) +
    ggplot2::labs(x = "Year (dot: median; bar: first to third quartile; number: documents)", y = NULL) +
    base_theme("light", "x")
}

#' @rdname dedicated_figures
#' @export
bursts_plot <- function(table, span) {
  t <- table[py_order(table$start, -table$strength), ]
  if (!nrow(t)) stop("bursts without any burst", call. = FALSE)
  skin <- chrome("light")
  hue <- categorical("light")[8]
  lo <- as.integer(span[1])
  hi <- as.integer(span[2])
  t$row <- seq_len(nrow(t))
  t$years <- ifelse(t$start == t$end, as.character(t$start), paste0(t$start, "\u2013", t$end))
  t$note <- paste0(py_fixed(t$strength, 2), "   ", t$years)
  ggplot2::ggplot(t) +
    ggplot2::geom_segment(ggplot2::aes(x = lo - 0.45, xend = hi + 0.45, y = row, yend = row),
                          colour = skin[["grid"]], linewidth = 3 / ggplot2::.pt) +
    ggplot2::geom_segment(ggplot2::aes(x = start - 0.45, xend = end + 0.45, y = row, yend = row),
                          colour = hue, linewidth = 6 / ggplot2::.pt) +
    ggplot2::geom_text(ggplot2::aes(x = hi + 0.6, y = row, label = note), hjust = 0,
                       size = 7.5 / ggplot2::.pt, colour = skin[["text_secondary"]]) +
    ggplot2::scale_y_reverse(breaks = t$row, labels = tick_label(t$term, 48, 2),
                             expand = ggplot2::expansion(add = 0.6)) +
    ggplot2::scale_x_continuous(breaks = integer_breaks, limits = c(lo - 1, hi + 3.5)) +
    ggplot2::labs(x = "Year (thick bar: burst; numbers: strength, burst years)", y = NULL) +
    base_theme("light", "none") + ggplot2::theme(axis.line.y = ggplot2::element_blank(),
                                                 axis.ticks.y = ggplot2::element_blank())
}

#' @rdname dedicated_figures
#' @export
prisma_plot <- function(flow) {
  skin <- chrome("light")
  band <- categorical("light")[1]
  n <- function(v) formatC(as.integer(v), format = "d", big.mark = ",")
  lines_ <- function(title, items = list()) {
    out <- c(title, vapply(names(items), function(k) sprintf("%s (n = %s)", k, n(items[[k]])), character(1)))
    paste(vapply(out, function(l) paste(strwrap(l, 46), collapse = "\n"), character(1)), collapse = "\n")
  }
  steps <- flow$steps
  screening <- Filter(function(s) s$stage == "screening", steps)
  eligibility <- Filter(function(s) s$stage == "eligibility", steps)
  excluded <- function(ss) stats::setNames(lapply(ss, `[[`, "excluded"), vapply(ss, `[[`, character(1), "reason"))
  after <- if (length(screening)) screening[[length(screening)]]$remaining else flow$screened
  rows <- list(list("Identification", lines_("Records identified from:", flow$identified),
                    lines_("Records removed before screening:",
                           list("Duplicate records removed" = flow$duplicates))))
  rows[[2]] <- list("Screening", lines_(sprintf("Records screened (n = %s)", n(flow$screened))),
                    if (length(screening)) lines_(sprintf("Records excluded (n = %s):",
                                                          n(sum(vapply(screening, `[[`, numeric(1), "excluded")))),
                                                  excluded(screening)) else NULL)
  if (length(eligibility)) {
    rows[[length(rows) + 1L]] <- list("Eligibility",
                                      lines_(sprintf("Records assessed for eligibility (n = %s)", n(after))),
                                      lines_(sprintf("Records excluded (n = %s):",
                                                     n(sum(vapply(eligibility, `[[`, numeric(1), "excluded")))),
                                             excluded(eligibility)))
  }
  rows[[length(rows) + 1L]] <- list("Included", lines_(sprintf("Documents included in the analysis (n = %s)",
                                                               n(flow$included))), NULL)
  count_lines <- function(t) if (is.null(t)) 0 else length(strsplit(t, "\n", fixed = TRUE)[[1]])
  heights <- vapply(rows, function(r) max(max(count_lines(r[[2]]), count_lines(r[[3]])) * 0.36 + 0.45,
                                          0.135 * nchar(r[[1]])), numeric(1))
  gap <- 0.55
  total <- sum(heights) + gap * (length(rows) - 1)
  main_x <- 1.2; main_w <- 4.2; side_x <- 6.2; side_w <- 4.6
  boxes <- list(); texts <- list(); arrows <- list(); phases <- list()
  y <- total
  previous <- NULL
  for (k in seq_along(rows)) {
    r <- rows[[k]]
    h <- heights[k]
    top <- y
    phases[[k]] <- data.frame(xmin = 0.1, xmax = 0.8, ymin = top - h, ymax = top, label = r[[1]], y = top - h / 2)
    boxes[[length(boxes) + 1L]] <- data.frame(xmin = main_x, xmax = main_x + main_w, ymin = top - h, ymax = top)
    texts[[length(texts) + 1L]] <- data.frame(x = main_x + 0.15, y = top - h / 2, label = r[[2]])
    if (!is.null(r[[3]])) {
      boxes[[length(boxes) + 1L]] <- data.frame(xmin = side_x, xmax = side_x + side_w, ymin = top - h, ymax = top)
      texts[[length(texts) + 1L]] <- data.frame(x = side_x + 0.15, y = top - h / 2, label = r[[3]])
      arrows[[length(arrows) + 1L]] <- data.frame(x = main_x + main_w, xend = side_x, y = top - h / 2, yend = top - h / 2)
    }
    if (!is.null(previous)) {
      arrows[[length(arrows) + 1L]] <- data.frame(x = main_x + main_w / 2, xend = main_x + main_w / 2,
                                                  y = previous, yend = top)
    }
    previous <- top - h
    y <- top - h - gap
  }
  ph <- do.call(rbind, phases)
  ggplot2::ggplot() +
    ggplot2::geom_rect(data = ph, ggplot2::aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
                       fill = band, alpha = 0.85) +
    ggplot2::geom_text(data = ph, ggplot2::aes(x = 0.45, y = y, label = label), angle = 90, colour = "white",
                       fontface = "bold", size = 9 / ggplot2::.pt) +
    ggplot2::geom_rect(data = do.call(rbind, boxes), ggplot2::aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
                       fill = "white", colour = skin[["text_secondary"]], linewidth = 0.3) +
    ggplot2::geom_text(data = do.call(rbind, texts), ggplot2::aes(x = x, y = y, label = label), hjust = 0,
                       size = 8.5 / ggplot2::.pt, colour = skin[["text_primary"]], lineheight = 1.2) +
    ggplot2::geom_segment(data = do.call(rbind, arrows), ggplot2::aes(x = x, xend = xend, y = y, yend = yend),
                          colour = skin[["text_secondary"]],
                          arrow = grid::arrow(length = grid::unit(2, "mm"), type = "closed")) +
    ggplot2::coord_cartesian(xlim = c(0, side_x + side_w + 0.2), ylim = c(-0.1, total + 0.1), expand = FALSE) +
    bare_theme()
}

QUADRANTS <- list(motor = list("Motor themes", c(1, 1), 1), niche = list("Niche themes", c(0, 1), 3),
                  emerging_declining = list("Emerging or declining themes", c(0, 0), 2),
                  basic = list("Basic themes", c(1, 0), 7))

#' @rdname dedicated_figures
#' @export
thematic_map_plot <- function(result, labels = 3) {
  t <- result$clusters
  if (is.null(t) || !nrow(t)) stop("thematic map without clusters", call. = FALSE)
  skin <- chrome("light")
  pal <- categorical("light")
  fw <- getOption("bibliominer.figure_width", 9)
  scale <- fw / 9                    # below 1 at a journal's column width
  narrow <- fw < 6
  top <- max(t$occurrences)
  if (!top) top <- 1
  t$area <- pmax(30 * scale, 2200 * scale * scale * t$occurrences / top)
  t$fill <- vapply(t$quadrant, function(q) pal[(QUADRANTS[[q]] %||% list("", 0, 1))[[3]]], character(1))
  t$text <- vapply(seq_len(nrow(t)), function(i) {
    terms <- py_strip(strsplit(as.character(t$terms[i]), ",", fixed = TRUE)[[1]])
    terms <- terms[nzchar(terms)]
    if (!length(terms)) terms <- as.character(t$label[i])
    paste(short_text(utils::head(terms, max(1, labels)), 26), collapse = "\n")
  }, character(1))
  t <- t[py_order(-t$occurrences), ]
  mc <- result$medians$centrality %||% stats::median(t$centrality)
  md <- result$medians$density %||% stats::median(t$density)
  counts <- table(factor(t$quadrant, levels = names(QUADRANTS)))
  key <- vapply(names(QUADRANTS), function(q) sprintf("%s (%d)", QUADRANTS[[q]][[1]], counts[[q]]), character(1))
  corner_names <- vapply(QUADRANTS, `[[`, character(1), 1)
  if (narrow) corner_names <- unname(tick_label(corner_names, 16, 2))   # "Emerging or / declining themes"
  corners <- data.frame(label = corner_names,
                        x = ifelse(vapply(QUADRANTS, function(q) q[[2]][1], numeric(1)) == 1, Inf, -Inf),
                        y = ifelse(vapply(QUADRANTS, function(q) q[[2]][2], numeric(1)) == 1, Inf, -Inf))
  corners$hjust <- ifelse(is.finite(corners$x) | corners$x > 0, 1.05, -0.05)
  corners$vjust <- ifelse(corners$y > 0, 1.5, -0.5)
  legend_df <- data.frame(x = t$centrality[1], y = t$density[1], q = factor(key, levels = key))
  words <- free_labels(t, corners, fw, fitted_dims(9, 7, fw)[2], if (narrow) 7 else 9, labels,
                       panel_height = if (narrow) 0.5 else 0.62)
  ggplot2::ggplot(t, ggplot2::aes(x = centrality, y = density)) +
    ggplot2::geom_vline(xintercept = mc, colour = skin[["muted"]], linetype = "dashed", linewidth = 0.35) +
    ggplot2::geom_hline(yintercept = md, colour = skin[["muted"]], linetype = "dashed", linewidth = 0.35) +
    ggplot2::geom_point(ggplot2::aes(size = I(sqrt(area) / ggplot2::.pt), fill = I(fill)), shape = 21,
                        colour = "white", stroke = 0.6, alpha = 0.55) +
    ggplot2::geom_text(data = corners, ggplot2::aes(x = x, y = y, label = label, hjust = I(hjust),
                                                    vjust = I(vjust)),
                       size = (if (narrow) 7 else 9) / ggplot2::.pt, fontface = "bold",
                       colour = skin[["text_secondary"]], lineheight = 0.95, show.legend = FALSE) +
    ggplot2::geom_text(data = words, ggplot2::aes(x = x, y = y, label = label, hjust = I(hjust),
                                                  vjust = I(vjust)),
                       size = 7 / ggplot2::.pt, colour = INK, lineheight = 1.05, show.legend = FALSE) +
    ggplot2::geom_point(data = legend_df, ggplot2::aes(x = x, y = y, colour = q), alpha = 0) +
    ggplot2::scale_colour_manual(values = pal[vapply(QUADRANTS, `[[`, numeric(1), 3)],
                                 name = paste0("Bubble area: occurrences of the cluster's terms",
                                               if (narrow) "\n" else " \u00b7 ", "dashed lines: medians"),
                                 guide = ggplot2::guide_legend(override.aes = list(alpha = 0.7, size = 3),
                                                               nrow = if (narrow) 4 else 1,
                                                               title.position = "top")) +
    ggplot2::scale_x_continuous(expand = ggplot2::expansion(mult = 0.16)) +
    ggplot2::scale_y_continuous(expand = ggplot2::expansion(mult = 0.16)) +
    ggplot2::labs(x = if (narrow) "Centrality" else "Centrality (relevance degree)",
                  y = if (narrow) "Density" else "Density (development degree)") +
    base_theme("light", "none") +
    ggplot2::theme(legend.position = "bottom",
                   legend.title = ggplot2::element_text(size = if (narrow) 6.5 else 7.5),
                   legend.text = ggplot2::element_text(size = if (narrow) 7 else 8))
}

#' @rdname dedicated_figures
#' @export
dendrogram_plot <- function(dendrogram) {
  tree <- dendrogram$tree
  if (is.null(tree)) stop("dendrogram without tree", call. = FALSE)
  leaves <- character()
  segs <- list()
  place <- function(node) {
    kids <- node$children
    if (is.null(kids)) {
      leaves <<- c(leaves, node$name %||% "")
      return(c(length(leaves) - 1, 0))
    }
    xs <- lapply(kids, place)
    h <- as.numeric(node$height %||% 0)
    for (p in xs) segs[[length(segs) + 1L]] <<- c(p[1], p[2], p[1], h)
    xv <- vapply(xs, `[`, numeric(1), 1)
    segs[[length(segs) + 1L]] <<- c(min(xv), h, max(xv), h)
    c(mean(xv), h)
  }
  place(tree)
  df <- as.data.frame(do.call(rbind, segs))
  names(df) <- c("x", "y", "xend", "yend")
  ggplot2::ggplot(df) +
    ggplot2::geom_segment(ggplot2::aes(x = x, y = y, xend = xend, yend = yend), colour = INK, linewidth = 0.35) +
    ggplot2::scale_x_continuous(breaks = seq_along(leaves) - 1, labels = short_text(leaves, 26)) +
    ggplot2::labs(x = "Keyword", y = "Distance (1 - association)") +
    base_theme("light", "none") +
    ggplot2::theme(axis.text.x = ggplot2::element_text(angle = 90, hjust = 1, vjust = 0.5, size = 7))
}

# Heat colours, the interface's: lightness rises from blue to yellow, so the
# order still reads without the hue.
HEAT <- c("#253494", "#2c7fb8", "#41b6c4", "#7fcdbb", "#c7e9b4", "#ffffcc", "#fed976",
          "#fd8d3c", "#e31a1c")

#' @rdname dedicated_figures
#' @export
density_map_plot <- function(density, graph, labels = 15, heat = FALSE) {
  if (!length(density$x)) stop("empty density map", call. = FALSE)
  cells <- density$cells
  df <- data.frame(x = density$x[cells$i + 1], y = density$y[cells$j + 1], value = cells$value)
  nodes <- graph$nodes
  lab <- NULL
  if (!is.null(nodes) && all(c("x", "y") %in% names(nodes))) {
    lab <- utils::head(nodes[py_order(-nodes$occurrences), ], labels)
    lab$text <- tick_label(lab$label, 22, 2)
  }
  # Smoothed between the cells: the grid is a sampling of a continuous surface.
  p <- ggplot2::ggplot(df, ggplot2::aes(x = x, y = y, fill = value)) +
    ggplot2::geom_raster(interpolate = TRUE) +
    ggplot2::scale_fill_gradientn(colours = if (heat) HEAT else c("#ffffff", SEQUENTIAL_BLUE)) +
    ggplot2::coord_equal(expand = FALSE) + bare_theme()
  if (!is.null(lab)) {
    # A white outline keeps the labels readable on the dark centre: the
    # label drawn in white around itself, then in ink on top.
    d <- 0.0025 * max(diff(range(density$x)), diff(range(density$y)))
    for (a in seq(0, 2 * pi, length.out = 9)[-9]) {
      p <- p + ggplot2::geom_text(data = lab, ggplot2::aes(x = x, y = y, label = text),
                                  inherit.aes = FALSE, size = 8 / ggplot2::.pt, colour = "#ffffff",
                                  position = ggplot2::position_nudge(x = d * cos(a), y = d * sin(a)))
    }
    p <- p + ggplot2::geom_text(data = lab, ggplot2::aes(x = x, y = y, label = text), inherit.aes = FALSE,
                                size = 8 / ggplot2::.pt, colour = INK)
  }
  p
}

#' @rdname dedicated_figures
#' @export
heatmap_plot <- function(table, value = "documents", unit = "", row = "row", column = "column",
                         diverging = FALSE) {
  t <- table[!is.na(table[[row]]) & !is.na(table[[column]]), , drop = FALSE]
  if (!nrow(t)) stop("empty matrix", call. = FALSE)
  rows <- unique(as.character(t[[row]]))
  # Columns in the rows' order when they are the same units (a collaboration matrix).
  present <- unique(as.character(t[[column]]))
  cols <- unique(c(rows, present))
  cols <- cols[cols %in% present]
  df <- data.frame(r = factor(as.character(t[[row]]), levels = rev(rows)),
                   c = factor(as.character(t[[column]]), levels = cols),
                   v = as.numeric(t[[value]]), stringsAsFactors = FALSE)
  top <- suppressWarnings(max(if (diverging) abs(df$v) else df$v, na.rm = TRUE))
  if (!is.finite(top) || !top) top <- 1
  df$text <- paste0(formatC(df$v, format = "g"), unit)
  df$ink <- ifelse(abs(df$v) > 0.55 * top, "#ffffff", "#3b3f45")
  fill <- if (diverging) {
    ggplot2::scale_fill_gradientn(colours = DIVERGING, limits = c(-top, top), guide = "none")
  } else {
    ggplot2::scale_fill_gradientn(colours = c("#ffffff", SEQUENTIAL_BLUE), limits = c(0, top),
                                  guide = "none")
  }
  ggplot2::ggplot(df, ggplot2::aes(x = c, y = r)) +
    ggplot2::geom_tile(ggplot2::aes(fill = v), colour = "#ffffff", linewidth = 0.8) +
    ggplot2::geom_text(ggplot2::aes(label = text, colour = I(ink)), size = 7 / ggplot2::.pt) +
    fill +
    ggplot2::scale_x_discrete(labels = function(x) tick_label(x, 22, 2)) +
    ggplot2::scale_y_discrete(labels = function(x) tick_label(x, 30, 2)) +
    ggplot2::labs(x = NULL, y = NULL) +
    ggplot2::theme_minimal(base_size = 9) +
    ggplot2::theme(panel.grid = ggplot2::element_blank(),
                   axis.text.x = ggplot2::element_text(angle = 40, hjust = 1, colour = "#3b3f45"),
                   axis.text.y = ggplot2::element_text(colour = "#3b3f45"))
}

# Each cluster named by as many of its terms as fit without covering another
# name or a quadrant's name: first in the bubble, then above, below, beside it
# (the rule of the Python renderer). Positions are worked out in points, on an
# estimate of the panel of a `width_in` x `height_in` figure.
free_labels <- function(t, corners, width_in, height_in, corner_size, labels, panel_height = 0.62) {
  pw <- width_in * 72 * 0.82
  ph <- height_in * 72 * panel_height
  xr <- range(t$centrality)
  yr <- range(t$density)
  xr <- xr + c(-1, 1) * 0.16 * max(diff(xr), 1e-9)
  yr <- yr + c(-1, 1) * 0.16 * max(diff(yr), 1e-9)
  to_x <- function(v) (v - xr[1]) / diff(xr) * pw
  to_y <- function(v) (v - yr[1]) / diff(yr) * ph
  box <- function(cx, cy, w, h, hj, vj) c(cx - w * hj, cy - h * vj, cx + w * (1 - hj), cy + h * (1 - vj))
  size_of <- function(lines, pt) c(0.6 * pt * max(nchar(lines)) * 1.04, 1.2 * pt * length(lines) * 1.1)
  kept <- list()
  for (k in seq_len(nrow(corners))) {
    lines <- strsplit(corners$label[k], "\n", fixed = TRUE)[[1]]
    # Bold, and set off the frame by half a line (vjust 1.5 or -0.5).
    d <- size_of(lines, corner_size) * c(1.15, 1) + c(0, 0.6 * corner_size)
    right <- corners$x[k] > 0
    top <- corners$y[k] > 0
    kept[[k]] <- c(if (right) pw - d[1] else 0, if (top) ph - d[2] else 0,
                   if (right) pw else d[1], if (top) ph else d[2])
  }
  overlaps <- function(b) {
    if (b[1] < 0 || b[2] < 0 || b[3] > pw || b[4] > ph) return(TRUE)
    any(vapply(kept, function(o) b[1] < o[3] && o[1] < b[3] && b[2] < o[4] && o[2] < b[4], logical(1)))
  }
  out <- list()
  for (i in seq_len(nrow(t))) {
    terms <- py_strip(strsplit(as.character(t$terms[i]), ",", fixed = TRUE)[[1]])
    terms <- terms[nzchar(terms)]
    if (!length(terms)) terms <- as.character(t$label[i])
    terms <- short_text(utils::head(terms, max(1, labels)), 26)
    r <- sqrt(t$area[i]) / 2
    cx <- to_x(t$centrality[i])
    cy <- to_y(t$density[i])
    offsets <- list(c(0, 0, 0.5, 0.5), c(0, r + 4, 0.5, 0), c(0, -r - 4, 0.5, 1),
                    c(r + 4, 0, 0, 0.5), c(-r - 4, 0, 1, 0.5))
    placed <- FALSE
    for (count in rev(seq_along(terms))) {
      lines <- terms[seq_len(count)]
      d <- size_of(lines, 7)
      for (o in offsets) {
        b <- box(cx + o[1], cy + o[2], d[1], d[2], o[3], o[4])
        if (overlaps(b)) next
        kept[[length(kept) + 1L]] <- b
        out[[length(out) + 1L]] <- data.frame(
          x = t$centrality[i] + o[1] / pw * diff(xr), y = t$density[i] + o[2] / ph * diff(yr),
          label = paste(lines, collapse = "\n"), hjust = o[3], vjust = o[4], stringsAsFactors = FALSE)
        placed <- TRUE
        break
      }
      if (placed) break
    }
  }
  if (!length(out)) {
    return(data.frame(x = numeric(), y = numeric(), label = character(), hjust = numeric(),
                      vjust = numeric(), stringsAsFactors = FALSE))
  }
  do.call(rbind, out)
}
