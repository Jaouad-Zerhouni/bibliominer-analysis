# Drawing a bibliometric network at the positions of `network_layout()`.
# A disc's area is a computed quantity, its colour its community (neutral
# without one).

MIN_AREA <- 30
MAX_AREA <- 700
LEGEND_MAX <- 10

# Area of each disc, in points^2, proportional to the requested quantity.
node_areas <- function(nodes, size_by) {
  if (!size_by %in% names(nodes) || all(is.na(nodes[[size_by]]))) size_by <- "occurrences"
  values <- as.numeric(nodes[[size_by]])
  values[is.na(values)] <- 0
  if (!length(values)) return(numeric())
  low <- min(values)
  high <- max(values)
  if (high <= low) return(rep((MIN_AREA + MAX_AREA) / 2, length(values)))
  MIN_AREA + (values - low) / (high - low) * (MAX_AREA - MIN_AREA)
}

node_colours <- function(nodes, palette, neutral) {
  if (!"community" %in% names(nodes)) return(rep(neutral, nrow(nodes)))
  com <- nodes$community
  ifelse(is.na(com), neutral, palette[(as.integer(com) %% length(palette)) + 1])
}

#' Draw a network
#'
#' `network_plot()` draws a network as a ggplot2 plot: the positions of
#' [network_layout()] (or `coords`), a disc per node whose area follows
#' `size_by`, its colour its community, links whose width and opacity follow
#' their weight, and the names of the `label_top` largest nodes that do not
#' cover another. `render_network()` writes it as an image.
#'
#' @param graph A network, annotated or not (see [annotate()]).
#' @param coords Positions, as [network_layout()] returns them.
#' @param size_by The node column the area follows ("weight" falls back to
#'   occurrences).
#' @param label_top How many nodes are named.
#' @param label_chars Longest name; a final "(year)" is kept, 0 for full names.
#' @param title Title written above the map.
#' @param mode "light" or "dark".
#' @param directed Arrows from source to target.
#' @param year_axis The horizontal coordinate is a year, and the axis shows it
#'   (see [chronological_layout()]).
#' @param fmt,path,width,height,dpi The image: format, file, size in inches,
#'   resolution.
#' @return A ggplot2 object, or the image's bytes.
#' @examples
#' corpus <- example_corpus()
#' g <- network(corpus, unit = "keywords", top_n = 30)
#' p <- network_plot(g, title = "Keyword co-occurrence")
#' png <- render_network(g, path = tempfile(fileext = ".png"))
#' @export
network_plot <- function(graph, coords = NULL, size_by = "weight", label_top = 15, label_chars = 28,
                         title = "", mode = "light", width = 9, height = 7, directed = FALSE,
                         year_axis = FALSE) {
  # Drawn by figure(width = ...): the names are placed at the size of the file.
  target <- getOption("bibliominer.figure_width")
  if (!is.null(target)) {
    d <- fitted_dims(width, height, target)
    width <- d[1]
    height <- d[2]
  }
  nodes <- graph$nodes
  if (is.null(nodes) || !nrow(nodes)) figure_error("The network has no node to draw.")
  if (!"community" %in% names(nodes)) {
    graph <- annotate(graph)
    nodes <- graph$nodes
  }
  if (is.null(coords)) coords <- network_layout(graph)
  ids <- as.character(nodes$id)
  xy <- t(vapply(ids, function(i) if (is.null(coords[[i]])) c(0, 0) else coords[[i]], numeric(2)))
  skin <- chrome(mode)
  palette <- categorical(mode)
  areas <- node_areas(nodes, size_by)
  df <- data.frame(id = ids, x = xy[, 1], y = xy[, 2], area = areas,
                   fill = node_colours(nodes, palette, NEUTRAL),
                   label = if ("label" %in% names(nodes)) as.character(nodes$label) else ids,
                   stringsAsFactors = FALSE)
  e <- graph$edges
  p <- ggplot2::ggplot()
  if (!is.null(e) && nrow(e)) {
    w <- if ("weight" %in% names(e)) as.numeric(e$weight) else rep(1, nrow(e))
    w[is.na(w)] <- 0
    heaviest <- max(w)
    if (heaviest <= 0) heaviest <- 1
    floor_ <- min(0.15, max(0.04, 0.15 * 3 * nrow(df) / max(nrow(e), 1)))
    m1 <- match(as.character(e$source), ids)
    m2 <- match(as.character(e$target), ids)
    keep <- !is.na(m1) & !is.na(m2)
    share <- w[keep] / heaviest
    ed <- data.frame(x = df$x[m1[keep]], y = df$y[m1[keep]], xend = df$x[m2[keep]],
                     yend = df$y[m2[keep]], lw = (0.3 + 1.7 * share) / ggplot2::.pt,
                     alpha = floor_ + (0.6 - floor_) * share)
    if (directed) {
      # An arrow from the citing to the cited node, stopping at the edge of each disc.
      sy <- diff(range(df$y))
      if (sy == 0) sy <- 1
      pt <- sy / (height * 72 * 0.78)
      r1 <- sqrt(df$area[m1[keep]]) / 2 * pt
      r2 <- (sqrt(df$area[m2[keep]]) / 2 + 1) * pt
      len <- sqrt((ed$xend - ed$x)^2 + (ed$yend - ed$y)^2)
      len[len == 0] <- 1
      ux <- (ed$xend - ed$x) / len
      uy <- (ed$yend - ed$y) / len
      ed$x <- ed$x + ux * r1
      ed$y <- ed$y + uy * r1
      ed$xend <- ed$xend - ux * r2
      ed$yend <- ed$yend - uy * r2
      p <- p + ggplot2::geom_segment(data = ed, ggplot2::aes(x = x, y = y, xend = xend, yend = yend),
                                     colour = skin[["muted"]], linewidth = 0.3, alpha = 0.7,
                                     arrow = ggplot2::arrow(length = ggplot2::unit(1.8, "mm"),
                                                            type = "closed"))
    } else {
      p <- p + ggplot2::geom_segment(data = ed, ggplot2::aes(x = x, y = y, xend = xend, yend = yend,
                                                             linewidth = I(lw), alpha = I(alpha)),
                                     colour = skin[["muted"]], lineend = "round")
    }
  }
  df <- df[py_order(-df$area), ]
  p <- p + ggplot2::geom_point(data = df[rev(seq_len(nrow(df))), ],
                               ggplot2::aes(x = x, y = y, size = I(sqrt(area) / ggplot2::.pt),
                                            fill = I(fill)),
                               shape = 21, colour = skin[["surface"]], stroke = 0.5, alpha = 0.92)
  span_y <- diff(range(df$y))
  if (span_y == 0) span_y <- 1
  span_x <- diff(range(df$x))
  # Data units per point: equal aspect, so the tighter of the two sides decides.
  per_pt <- max(span_y / (height * 72 * 0.78), span_x / (width * 72 * 0.9))
  # Each name on the first free side of its node (`label_layout()`'s rule, in
  # the units of the figure): a name with no free side is left out.
  if (label_top > 0) {
    text <- short_label(df$label, label_chars)
    order <- utils::head(py_order(-df$area, df$id), label_top)
    for (pass in 1:2) {
      radius <- sqrt(df$area) / 2 * per_pt
      side <- label_sides(df$x, df$y, radius, 0.6 * 7.5 * per_pt * nchar(text), 1.25 * 7.5 * per_pt,
                          3.5 * per_pt, order)
      off <- radius + 3.5 * per_pt
      top <- data.frame(x = df$x, y = df$y, text = text, side = side, stringsAsFactors = FALSE)
      top$lx <- top$x + ifelse(side == "right", off, ifelse(side == "left", -off, 0))
      top$ly <- top$y + ifelse(side == "top", off, ifelse(side == "bottom", -off, 0))
      top$hjust <- ifelse(side == "right", 0, ifelse(side == "left", 1, 0.5))
      top$vjust <- ifelse(side == "top", 0, ifelse(side == "bottom", 1, 0.5))
      top <- top[!is.na(side), , drop = FALSE]
      if (!nrow(top)) break
      # The frame takes in the names: a name past the edge would be cut. The
      # wider frame changes the scale, so the sides are chosen a second time.
      w <- 0.6 * 7.5 * per_pt * nchar(top$text)
      h <- 1.25 * 7.5 * per_pt
      xr <- c(min(df$x, top$lx - w * top$hjust), max(df$x, top$lx + w * (1 - top$hjust)))
      yr <- c(min(df$y, top$ly - h * top$vjust), max(df$y, top$ly + h * (1 - top$vjust)))
      per_pt <- max(diff(yr) / (height * 72 * 0.78), diff(xr) / (width * 72 * 0.9))
    }
    if (nrow(top)) {
      p <- p + ggplot2::expand_limits(x = xr, y = yr)
      p <- p + ggplot2::geom_text(data = top, ggplot2::aes(x = lx, y = ly, label = text, hjust = I(hjust),
                                                           vjust = I(vjust)),
                                  size = 7.5 / ggplot2::.pt, colour = skin[["text_primary"]])
    }
  }
  if ("community_label" %in% names(nodes) && length(unique(nodes$community[nodes$community > 0])) > 1) {
    com <- nodes[nodes$community > 0, c("community", "community_label")]
    com <- com[!duplicated(com$community), ]
    com <- com[order(com$community), ]
    shown <- utils::head(com, LEGEND_MAX)
    labels <- sprintf("%d. %s", shown$community, short_text(shown$community_label, 30))
    if (nrow(com) > LEGEND_MAX) labels[length(labels)] <- paste0(labels[length(labels)], sprintf("  (+%d more)", nrow(com) - LEGEND_MAX))
    keydf <- data.frame(x = df$x[1], y = df$y[1], key = factor(labels, levels = labels))
    p <- p + ggplot2::geom_point(data = keydf, ggplot2::aes(x = x, y = y, colour = key), alpha = 0, size = 0) +
      ggplot2::scale_colour_manual(values = palette[(shown$community %% length(palette)) + 1],
                                   guide = ggplot2::guide_legend(override.aes = list(alpha = 1, size = 3),
                                                                 ncol = 2))
  }
  # Nodes on a line (three countries in a star) would give a strip a few
  # pixels high: each side of the frame spans at least 60 % of the other.
  # A chronology is wide by nature: a lower floor, or the documents sit in a
  # band of empty space.
  wx <- diff(range(df$x))
  wy <- diff(range(df$y))
  ratio <- if (year_axis) 0.35 else 0.6
  if (wy < ratio * wx) {
    p <- p + ggplot2::expand_limits(y = mean(range(df$y)) + c(-0.5, 0.5) * ratio * wx)
  } else if (wx < 0.6 * wy) {
    p <- p + ggplot2::expand_limits(x = mean(range(df$x)) + c(-0.3, 0.3) * wy)
  }
  # Whole years only on a chronology.
  years_only <- function(lim) {
    b <- pretty(lim)
    b[b == round(b)]
  }
  p + ggplot2::coord_equal(clip = "off") +
    ggplot2::scale_x_continuous(expand = ggplot2::expansion(mult = 0.06),
                                breaks = if (year_axis) years_only else ggplot2::waiver()) +
    ggplot2::scale_y_continuous(expand = ggplot2::expansion(mult = 0.08)) +
    ggplot2::labs(title = if (nzchar(title)) printable(title) else NULL,
                  x = if (year_axis) "Year" else NULL) +
    ggplot2::theme_void() +
    ggplot2::theme(plot.background = ggplot2::element_rect(fill = skin[["surface"]], colour = NA),
                   plot.title = ggplot2::element_text(colour = skin[["text_primary"]], size = 12,
                                                      face = "bold", hjust = 0),
                   legend.position = "bottom", legend.title = ggplot2::element_blank(),
                   legend.text = ggplot2::element_text(colour = skin[["text_secondary"]], size = 7.5)) +
    # A chronology keeps its years on the horizontal axis.
    if (year_axis) {
      ggplot2::theme(axis.line.x = ggplot2::element_line(colour = skin[["muted"]]),
                     axis.ticks.x = ggplot2::element_line(colour = skin[["muted"]]),
                     axis.ticks.length.x = ggplot2::unit(3, "pt"),
                     axis.text.x = ggplot2::element_text(colour = skin[["text_secondary"]], size = 8),
                     axis.title.x = ggplot2::element_text(colour = skin[["text_secondary"]], size = 9))
    }
}

#' Chronological layout
#'
#' Garfield's historiograph: each document at its year on the horizontal
#' axis; the documents of one year stacked around the axis, the most locally
#' cited in the middle. A document without a year goes before the first.
#'
#' @param graph A network whose nodes carry `year` (see [historiograph()]).
#' @return Positions, as [network_layout()] returns them.
#' @examples
#' corpus <- example_corpus()
#' xy <- chronological_layout(historiograph(corpus, 10))
#' @export
chronological_layout <- function(graph) {
  nodes <- graph$nodes
  if (is.null(nodes) || !nrow(nodes)) return(list())
  year <- if ("year" %in% names(nodes)) as.numeric(nodes$year) else rep(NA_real_, nrow(nodes))
  first <- if (all(is.na(year))) 0 else min(year, na.rm = TRUE) - 1
  year[is.na(year)] <- first
  cites <- if ("local_citations" %in% names(nodes)) as.numeric(nodes$local_citations) else rep(0, nrow(nodes))
  cites[is.na(cites)] <- 0
  ids <- as.character(nodes$id)
  out <- list()
  for (y in unique(year)) {
    at <- which(year == y)
    at <- at[py_order(-cites[at], ids[at])]
    k <- seq_along(at) - 1L
    # 0, 1, -1, 2, -2...: the most cited on the axis line.
    offset <- ((k + 1L) %/% 2L) * ifelse(k %% 2L == 1L, 1, -1)
    for (j in seq_along(at)) out[[ids[at[j]]]] <- c(y, 0.8 * offset[j])
  }
  out
}

#' @rdname network_plot
#' @export
render_network <- function(graph, coords = NULL, size_by = "weight", label_top = 15, label_chars = 28,
                           title = "", fmt = "png", path = NULL, mode = "light", width = 9,
                           height = 7, dpi = 200, directed = FALSE, year_axis = FALSE) {
  save_plot(network_plot(graph, coords, size_by, label_top, label_chars, title, mode, width, height,
                         directed, year_axis),
            fmt = fmt, path = path, width = width, height = height, dpi = dpi)
}
