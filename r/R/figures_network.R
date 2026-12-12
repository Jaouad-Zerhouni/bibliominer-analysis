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
                         title = "", mode = "light", width = 9, height = 7) {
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
    p <- p + ggplot2::geom_segment(data = ed, ggplot2::aes(x = x, y = y, xend = xend, yend = yend,
                                                           linewidth = I(lw), alpha = I(alpha)),
                                   colour = skin[["muted"]], lineend = "round")
  }
  df <- df[py_order(-df$area), ]
  p <- p + ggplot2::geom_point(data = df[rev(seq_len(nrow(df))), ],
                               ggplot2::aes(x = x, y = y, size = I(sqrt(area) / ggplot2::.pt),
                                            fill = I(fill)),
                               shape = 21, colour = skin[["surface"]], stroke = 0.5, alpha = 0.92)
  span_y <- diff(range(df$y))
  if (span_y == 0) span_y <- 1
  per_pt <- span_y / (height * 72 * 0.78)
  # Each name on the first free side of its node (`label_layout()`'s rule, in
  # the units of the figure): a name with no free side is left out.
  if (label_top > 0) {
    text <- short_label(df$label, label_chars)
    radius <- sqrt(df$area) / 2 * per_pt
    order <- utils::head(py_order(-df$area, df$id), label_top)
    side <- label_sides(df$x, df$y, radius, 0.6 * 7.5 * per_pt * nchar(text), 1.25 * 7.5 * per_pt,
                        3.5 * per_pt, order)
    off <- radius + 3.5 * per_pt
    top <- data.frame(x = df$x, y = df$y, text = text, side = side, stringsAsFactors = FALSE)
    top$lx <- top$x + ifelse(side == "right", off, ifelse(side == "left", -off, 0))
    top$ly <- top$y + ifelse(side == "top", off, ifelse(side == "bottom", -off, 0))
    top$hjust <- ifelse(side == "right", 0, ifelse(side == "left", 1, 0.5))
    top$vjust <- ifelse(side == "top", 0, ifelse(side == "bottom", 1, 0.5))
    top <- top[!is.na(side), , drop = FALSE]
    if (nrow(top)) {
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
  p + ggplot2::coord_equal(clip = "off") +
    ggplot2::scale_x_continuous(expand = ggplot2::expansion(mult = 0.06)) +
    ggplot2::scale_y_continuous(expand = ggplot2::expansion(mult = 0.08)) +
    ggplot2::labs(title = if (nzchar(title)) printable(title) else NULL) +
    ggplot2::theme_void() +
    ggplot2::theme(plot.background = ggplot2::element_rect(fill = skin[["surface"]], colour = NA),
                   plot.title = ggplot2::element_text(colour = skin[["text_primary"]], size = 12,
                                                      face = "bold", hjust = 0),
                   legend.position = "bottom", legend.title = ggplot2::element_blank(),
                   legend.text = ggplot2::element_text(colour = skin[["text_secondary"]], size = 7.5))
}

#' @rdname network_plot
#' @export
render_network <- function(graph, coords = NULL, size_by = "weight", label_top = 15, label_chars = 28,
                           title = "", fmt = "png", path = NULL, mode = "light", width = 9,
                           height = 7, dpi = 200) {
  save_plot(network_plot(graph, coords, size_by, label_top, label_chars, title, mode, width, height),
            fmt = fmt, path = path, width = width, height = height, dpi = dpi)
}
