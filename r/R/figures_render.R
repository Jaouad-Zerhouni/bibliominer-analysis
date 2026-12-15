# Simple figures drawn with ggplot2: bars, lollipops, lines, areas, scatters,
# pies and donuts. On request: the title and subtitle (the period) on the
# figure and the value at the end of each bar.

FIGURE_KINDS <- c("bar", "line", "scatter", "area", "lollipop", "pie", "donut")
FIGURE_FORMATS <- c("png", "jpg", "svg", "pdf")
FIGURE_PALETTES <- c("series", "gradient", "category")
MAX_SLICES <- 8
MAX_X_TICKS <- 25
LEGEND_CHARS <- 40

#' Description of a simple figure
#'
#' The description of a bar, line or scatter figure, editable before it is
#' drawn: what [figure_spec()] returns for a figure of the catalogue.
#' `figure_series()` builds one series: `values` for bars and lines (one per
#' category), or `points` (a two-column matrix) and optional `labels` for a
#' scatter; `kind` makes one series a bar or a line on a mixed figure.
#'
#' @param kind "bar", "line", "area", "lollipop", "scatter", "pie" or "donut".
#' @param series A list of series (see `figure_series()`).
#' @param categories The categories of bars and lines.
#' @param title,subtitle Written on the figure when `show_title` is `TRUE`.
#' @param x_label,y_label Axis titles.
#' @param orientation "vertical" or "horizontal" (bars).
#' @param mode "light" or "dark".
#' @param x_log,y_log Logarithmic axes.
#' @param width_in,height_in Size in inches.
#' @param dpi Resolution of PNG and JPG files.
#' @param show_title Write the title and subtitle on the figure.
#' @param palette "series" (one hue per series), "gradient" (one series, light
#'   to dark by value) or "category" (one hue per bar).
#' @param color Base hue of a single series.
#' @param value_labels Write the values on the bars or shares.
#' @param stacked Bars: the series one after the other on a single bar (parts
#'   of a whole, SCP + MCP), instead of side by side.
#' @param name,values,points,labels A series' name and data.
#' @return A `bibliominer_figure_spec`, or a series.
#' @examples
#' spec <- new_figure_spec("line", list(figure_series("Documents", values = c(3, 8, 15, 22))),
#'                         categories = c("2021", "2022", "2023", "2024"))
#' spec$kind
#' @export
new_figure_spec <- function(kind, series, categories = NULL, title = "", x_label = "",
                            y_label = "", orientation = "vertical", mode = "light",
                            x_log = FALSE, y_log = FALSE, width_in = 7.2, height_in = 4.2,
                            dpi = 200, show_title = FALSE, subtitle = "", palette = "series",
                            color = "", value_labels = FALSE, stacked = FALSE) {
  structure(list(kind = kind, series = series, categories = categories, title = title,
                 x_label = x_label, y_label = y_label, orientation = orientation, mode = mode,
                 x_log = x_log, y_log = y_log, width_in = width_in, height_in = height_in,
                 dpi = dpi, show_title = show_title, subtitle = subtitle, palette = palette,
                 color = color, value_labels = value_labels, stacked = stacked),
            class = "bibliominer_figure_spec")
}

#' @rdname new_figure_spec
#' @export
figure_series <- function(name, values = NULL, points = NULL, kind = NULL, labels = NULL) {
  list(name = name, values = if (is.null(values)) NULL else as.numeric(values), points = points,
       kind = kind, labels = labels)
}

#' @export
print.bibliominer_figure_spec <- function(x, ...) {
  cat(sprintf("<figure spec: %s, %d series%s>\n", x$kind, length(x$series),
              if (nzchar(x$title)) paste0(", \"", x$title, "\"") else ""))
  invisible(x)
}

figure_error <- function(...) stop(paste0(...), call. = FALSE)

check_spec <- function(spec) {
  if (!spec$kind %in% FIGURE_KINDS) figure_error("'", spec$kind, "' charts are not covered.")
  if (!length(spec$series)) figure_error("No series to draw.")
  if (!spec$palette %in% FIGURE_PALETTES) figure_error("Unknown palette '", spec$palette, "'.")
  if (!spec$kind %in% c("scatter")) {
    for (s in spec$series) {
      if (is.null(s$points) && length(s$values) != length(spec$categories)) {
        figure_error("'", s$name, "': ", length(s$values), " value(s) for ",
                     length(spec$categories), " categorie(s), the two must match.")
      }
    }
  }
}

base_theme <- function(mode = "light", grid_axis = "y") {
  c <- chrome(mode)
  grid_line <- ggplot2::element_line(colour = c[["grid"]], linewidth = 0.4)
  ggplot2::theme_minimal(base_size = 9) +
    ggplot2::theme(
      plot.background = ggplot2::element_rect(fill = c[["surface"]], colour = NA),
      panel.background = ggplot2::element_rect(fill = c[["surface"]], colour = NA),
      panel.grid.minor = ggplot2::element_blank(),
      panel.grid.major.x = if (grid_axis == "x") grid_line else ggplot2::element_blank(),
      panel.grid.major.y = if (grid_axis == "y") grid_line else ggplot2::element_blank(),
      axis.line = ggplot2::element_line(colour = c[["axis"]], linewidth = 0.4),
      axis.ticks = ggplot2::element_line(colour = c[["muted"]], linewidth = 0.3),
      axis.text = ggplot2::element_text(colour = c[["text_secondary"]], size = 8),
      axis.title = ggplot2::element_text(colour = c[["text_secondary"]], size = 9.5),
      legend.text = ggplot2::element_text(colour = c[["text_secondary"]], size = 8),
      legend.title = ggplot2::element_blank(),
      plot.title = ggplot2::element_text(colour = c[["text_primary"]], size = 13, face = "bold",
                                         hjust = 0),
      plot.subtitle = ggplot2::element_text(colour = c[["text_secondary"]], size = 9.5, hjust = 0),
      plot.title.position = "plot")
}

# A count (documents, citations) has no "2.5" tick.
integer_breaks <- function(limits) {
  b <- pretty(limits)
  b <- unique(round(b[b == round(b)]))
  if (length(b) < 2) pretty(limits) else b
}

all_integers <- function(spec) {
  v <- unlist(lapply(spec$series, function(s) if (!is.null(s$values)) s$values else s$points[, 2]))
  v <- v[is.finite(v)]
  length(v) > 0 && all(v == round(v))
}

# The categories shown on the x axis: one in two (three...) beyond 25.
shown_categories <- function(cats) {
  step <- max(1, ceiling(length(cats) / MAX_X_TICKS))
  shown <- seq(1, length(cats), by = step)
  if (length(shown) && shown[length(shown)] != length(cats) &&
      length(cats) - shown[length(shown)] >= step / 2) {
    shown <- c(shown, length(cats))
  }
  shown
}

series_colours <- function(spec, s, index) {
  colours <- categorical(spec$mode)
  base <- if (nzchar(spec$color) && length(spec$series) == 1) spec$color else
    colours[(index - 1) %% length(colours) + 1]
  if (length(spec$series) > 1 || spec$palette == "series") return(base)
  if (spec$palette == "gradient") return(gradient_colours(base, s$values, chrome(spec$mode)[["surface"]]))
  spread_colours(colours, length(s$values))
}

legend_position <- function(spec, names) {
  names <- short_text(names, LEGEND_CHARS)
  if (length(names) > 8 || max(nchar(names)) > 24) "bottom" else "right"
}

with_titles <- function(p, spec) {
  if (!isTRUE(spec$show_title)) return(p)
  p + ggplot2::labs(title = if (nzchar(spec$title)) printable(spec$title) else NULL,
                    subtitle = if (nzchar(spec$subtitle)) printable(spec$subtitle) else NULL)
}

parts_plot <- function(spec) {
  if (length(spec$series) != 1) figure_error("A pie or donut chart shows a single series.")
  s <- spec$series[[1]]
  values <- s$values
  if (any(values[is.finite(values)] < 0)) figure_error("A pie or donut chart needs positive values.")
  keep <- is.finite(values) & values > 0
  cats <- as.character(spec$categories)[keep]
  values <- values[keep]
  if (!length(values)) figure_error("Nothing to share out: every value is zero.")
  o <- order(-values, method = "radix")
  cats <- cats[o]
  values <- values[o]
  if (length(values) > MAX_SLICES) {
    values <- c(values[seq_len(MAX_SLICES - 1)], sum(values[MAX_SLICES:length(values)]))
    cats <- c(cats[seq_len(MAX_SLICES - 1)], "Other")
  }
  total <- sum(values)
  share <- 100 * values / total
  legend <- sprintf("%s (%s%%)", short_text(cats, LEGEND_CHARS), py_fixed(share, 0))
  df <- data.frame(slice = factor(legend, levels = legend), value = values,
                   share = share, stringsAsFactors = FALSE)
  pct <- ifelse(share < 4, "", if (spec$value_labels) sprintf("%s%%\n%s", py_fixed(share, 0), fmt_number(values))
                else sprintf("%s%%", py_fixed(share, 0)))
  fill <- spread_colours(categorical(spec$mode), length(values))
  rgb <- grDevices::col2rgb(fill) / 255
  ink <- ifelse(0.299 * rgb[1, ] + 0.587 * rgb[2, ] + 0.114 * rgb[3, ] > 0.62, "#0b0b0b", "#ffffff")
  donut <- spec$kind == "donut"
  c <- chrome(spec$mode)
  p <- ggplot2::ggplot(df, ggplot2::aes(x = if (donut) 2 else 1, y = value, fill = slice)) +
    ggplot2::geom_col(width = 1, colour = c[["surface"]], linewidth = 0.8) +
    ggplot2::geom_text(ggplot2::aes(label = pct), position = ggplot2::position_stack(vjust = 0.5),
                       colour = ink, size = 3, fontface = "bold") +
    ggplot2::coord_polar(theta = "y", direction = -1, start = 0) +
    ggplot2::scale_fill_manual(values = fill) +
    ggplot2::theme_void() +
    ggplot2::theme(plot.background = ggplot2::element_rect(fill = c[["surface"]], colour = NA),
                   legend.text = ggplot2::element_text(colour = c[["text_secondary"]], size = 8),
                   legend.title = ggplot2::element_blank(),
                   plot.title = ggplot2::element_text(colour = c[["text_primary"]], size = 13,
                                                      face = "bold"),
                   plot.subtitle = ggplot2::element_text(colour = c[["text_secondary"]], size = 9.5))
  if (donut) {
    p <- p + ggplot2::xlim(c(0.2, 2.5)) +
      ggplot2::annotate("text", x = 0.2, y = 0, label = paste0(fmt_number(total), "\n",
                                                               if (nzchar(s$name)) s$name else "total"),
                        colour = c[["text_primary"]], size = 3.4)
  }
  p
}

bars_plot <- function(spec) {
  cats <- as.character(spec$categories)
  horizontal <- spec$orientation == "horizontal"
  # Three lines when the bars leave room for them, two otherwise.
  labels <- if (horizontal) tick_label(cats, 34, if (length(cats) <= 15) 3 else 2) else cats
  lev <- make.unique(labels, sep = " ")
  rows <- lapply(seq_along(spec$series), function(i) {
    s <- spec$series[[i]]
    data.frame(category = lev, position = seq_along(cats), series = s$name, value = s$values,
               index = i, stringsAsFactors = FALSE)
  })
  df <- do.call(rbind, rows)
  # The series in their own order (stacked: the first next to the axis), never alphabetical.
  df$series <- factor(df$series, levels = unique(vapply(spec$series, `[[`, character(1), "name")))
  n <- length(spec$series)
  stacked <- isTRUE(spec$stacked)
  width <- if (stacked) 0.8 else 0.8 / n
  df$x <- if (stacked) df$position else df$position + (df$index - (n + 1) / 2) * width
  fills <- unlist(lapply(seq_along(spec$series), function(i) {
    col <- series_colours(spec, spec$series[[i]], i)
    rep_len(col, length(cats))
  }))
  df$fill <- fills
  c <- chrome(spec$mode)
  lollipop <- spec$kind == "lollipop"
  p <- ggplot2::ggplot(df)
  if (lollipop) {
    if (n != 1) figure_error("A lollipop chart shows a single series.")
    p <- p + ggplot2::geom_segment(ggplot2::aes(x = x, xend = x, y = 0, yend = value, colour = I(fill)),
                                   linewidth = 0.8) +
      ggplot2::geom_point(ggplot2::aes(x = x, y = value, colour = I(fill)), size = 2.6)
  } else if (n > 1) {
    p <- p + ggplot2::geom_col(ggplot2::aes(x = x, y = value, fill = series), width = width * 0.92,
                               position = if (stacked) ggplot2::position_stack(reverse = TRUE) else "identity") +
      ggplot2::scale_fill_manual(values = stats::setNames(
        vapply(seq_len(n), function(i) series_colours(spec, spec$series[[i]], i)[1], character(1)),
        vapply(spec$series, `[[`, character(1), "name")),
        breaks = vapply(spec$series, `[[`, character(1), "name"),
        labels = short_text(vapply(spec$series, `[[`, character(1), "name"), LEGEND_CHARS))
  } else {
    p <- p + ggplot2::geom_col(ggplot2::aes(x = x, y = value, fill = I(fill)), width = width * 0.92)
  }
  if (isTRUE(spec$value_labels)) {
    p <- p + ggplot2::geom_text(ggplot2::aes(x = x, y = value, label = fmt_number(value)),
                                hjust = if (horizontal) -0.2 else 0.5,
                                vjust = if (horizontal) 0.5 else -0.4, size = 2.7,
                                colour = c[["text_secondary"]])
  }
  shown <- if (horizontal) seq_along(cats) else shown_categories(cats)
  # Horizontal bars: the first category at the top, as on screen.
  position_scale <- if (horizontal) ggplot2::scale_x_reverse else ggplot2::scale_x_continuous
  p <- p + position_scale(breaks = shown, labels = labels[shown],
                          expand = ggplot2::expansion(add = 0.6)) +
    value_scale(spec, expand_top = isTRUE(spec$value_labels))
  if (horizontal) p <- p + ggplot2::coord_flip()
  rotate <- !horizontal && length(shown) > 12
  p <- p + ggplot2::labs(x = spec$x_label, y = spec$y_label) +
    base_theme(spec$mode, if (horizontal) "x" else "y")
  if (horizontal) p <- p + ggplot2::labs(x = spec$y_label, y = spec$x_label)
  if (rotate) p <- p + ggplot2::theme(axis.text.x = ggplot2::element_text(angle = 45, hjust = 1))
  if (n > 1) p <- p + ggplot2::theme(legend.position = legend_position(spec, df$series))
  p
}

value_scale <- function(spec, expand_top = FALSE, log = FALSE) {
  expand <- ggplot2::expansion(mult = c(0, if (expand_top) 0.12 else 0.05))
  if (log) return(ggplot2::scale_y_log10())
  if (all_integers(spec)) {
    ggplot2::scale_y_continuous(breaks = integer_breaks, expand = expand)
  } else {
    ggplot2::scale_y_continuous(expand = expand)
  }
}

lines_plot <- function(spec, fill = FALSE) {
  cats <- as.character(spec$categories)
  rows <- lapply(seq_along(spec$series), function(i) {
    s <- spec$series[[i]]
    data.frame(x = seq_along(cats), value = s$values, series = s$name,
               colour = series_colours(spec, s, i)[1], kind = s$kind %||% spec$kind,
               stringsAsFactors = FALSE)
  })
  df <- do.call(rbind, rows)
  names_ <- vapply(spec$series, `[[`, character(1), "name")
  colours <- stats::setNames(vapply(seq_along(spec$series), function(i) series_colours(spec, spec$series[[i]], i)[1],
                                    character(1)), names_)
  c <- chrome(spec$mode)
  p <- ggplot2::ggplot(df, ggplot2::aes(x = x, y = value, colour = series))
  bars <- df[df$kind == "bar", ]
  lines_ <- df[df$kind != "bar", ]
  if (nrow(bars)) {
    nb <- length(unique(bars$series))
    w <- 0.8 / nb
    bars$x <- bars$x + (match(bars$series, unique(bars$series)) - (nb + 1) / 2) * w
    p <- p + ggplot2::geom_col(data = bars, ggplot2::aes(x = x, y = value, fill = series),
                               width = w * 0.92, colour = NA)
  }
  if (fill && nrow(lines_)) {
    p <- p + ggplot2::geom_area(data = lines_, ggplot2::aes(fill = series),
                                alpha = if (length(spec$series) > 1) 0.18 else 0.28,
                                position = "identity", colour = NA, na.rm = TRUE)
  }
  if (nrow(lines_)) {
    p <- p + ggplot2::geom_line(data = lines_, linewidth = 0.9, na.rm = TRUE)
    if (length(cats) <= 40) p <- p + ggplot2::geom_point(data = lines_, size = 1.6, na.rm = TRUE)
  }
  if (isTRUE(spec$value_labels) && length(cats) <= 40) {
    p <- p + ggplot2::geom_text(data = df, ggplot2::aes(label = fmt_number(value)), vjust = -0.8,
                                size = 2.5, colour = c[["text_secondary"]], na.rm = TRUE)
  }
  shown <- shown_categories(cats)
  p <- p + ggplot2::scale_colour_manual(values = colours, breaks = names_,
                                        labels = short_text(names_, LEGEND_CHARS)) +
    ggplot2::scale_fill_manual(values = colours, breaks = names_, guide = "none") +
    ggplot2::scale_x_continuous(breaks = shown, labels = cats[shown],
                                expand = ggplot2::expansion(add = 0.5)) +
    value_scale(spec, log = isTRUE(spec$y_log)) +
    ggplot2::labs(x = spec$x_label, y = spec$y_label) + base_theme(spec$mode, "y")
  if (length(shown) > 12) p <- p + ggplot2::theme(axis.text.x = ggplot2::element_text(angle = 45, hjust = 1))
  if (length(spec$series) > 1) {
    p <- p + ggplot2::theme(legend.position = legend_position(spec, names_))
  } else {
    p <- p + ggplot2::theme(legend.position = "none")
  }
  p
}

scatter_plot <- function(spec) {
  rows <- lapply(seq_along(spec$series), function(i) {
    s <- spec$series[[i]]
    pts <- matrix(s$points, ncol = 2)
    data.frame(x = pts[, 1], y = pts[, 2], series = s$name, kind = s$kind %||% "scatter",
               label = if (is.null(s$labels)) NA_character_ else as.character(s$labels),
               stringsAsFactors = FALSE)
  })
  df <- do.call(rbind, rows)
  names_ <- vapply(spec$series, `[[`, character(1), "name")
  colours <- stats::setNames(spread_colours(categorical(spec$mode), length(names_)), names_)
  c <- chrome(spec$mode)
  # A scatter can carry lines of its own: a Lorenz curve, and its diagonal of
  # equality, a reference rather than data (muted and dashed).
  ref <- unique(df$series[df$kind == "reference"])
  colours[ref] <- c[["muted"]]
  p <- ggplot2::ggplot(df, ggplot2::aes(x = x, y = y, colour = series)) +
    ggplot2::geom_point(data = df[df$kind == "scatter", , drop = FALSE], size = 2.2, alpha = 0.85) +
    ggplot2::geom_line(data = df[df$kind == "line", , drop = FALSE], linewidth = 0.9) +
    ggplot2::geom_line(data = df[df$kind == "reference", , drop = FALSE], linewidth = 0.4,
                       linetype = "dashed")
  if (any(!is.na(df$label))) {
    # The points furthest from the centre are named first, and a name that
    # would cover another is left out.
    lab <- df[!is.na(df$label), ]
    d <- (lab$x - mean(lab$x))^2 + (lab$y - mean(lab$y))^2
    lab <- lab[py_order(-d), ]
    p <- p + ggplot2::geom_text(data = lab, ggplot2::aes(label = short_text(label, 26)), size = 2.4,
                                vjust = -0.9, check_overlap = TRUE, show.legend = FALSE)
  }
  p <- p + ggplot2::scale_colour_manual(values = colours, breaks = names_,
                                        labels = short_text(names_, LEGEND_CHARS)) +
    ggplot2::labs(x = spec$x_label, y = spec$y_label) + base_theme(spec$mode, "y")
  if (isTRUE(spec$x_log)) p <- p + ggplot2::scale_x_log10()
  if (isTRUE(spec$y_log)) p <- p + ggplot2::scale_y_log10()
  p + ggplot2::theme(legend.position = if (length(names_) > 1) legend_position(spec, names_) else "none")
}

#' Draw a figure description
#'
#' `figure_plot_spec()` turns a [new_figure_spec()] into a ggplot2 plot, to
#' change before saving; `render_figure()` writes it as an image.
#'
#' @param spec A `bibliominer_figure_spec`.
#' @param fmt "png", "jpg", "svg" or "pdf".
#' @param path Where to write the image; `NULL` to only return its bytes.
#' @return A ggplot2 object, or the image's bytes (a raw vector), invisibly
#'   when written to `path`.
#' @examples
#' spec <- new_figure_spec("bar", list(figure_series("Documents", values = c(12, 30, 21))),
#'                         categories = c("2022", "2023", "2024"), title = "Documents per year")
#' p <- figure_plot_spec(spec)
#' svg <- render_figure(spec, fmt = "svg", path = tempfile(fileext = ".svg"))
#' @export
figure_plot_spec <- function(spec) {
  check_spec(spec)
  kinds <- unique(vapply(spec$series, function(s) s$kind %||% spec$kind, character(1)))
  p <- if (spec$kind %in% c("pie", "donut")) {
    parts_plot(spec)
  } else if (length(kinds) > 1 && spec$kind != "scatter") {
    if (!all(kinds %in% c("bar", "line"))) {
      figure_error("A scatter plot cannot be mixed with bars or lines on the same figure.")
    }
    lines_plot(spec)
  } else if (spec$kind %in% c("bar", "lollipop")) {
    bars_plot(spec)
  } else if (spec$kind %in% c("line", "area")) {
    lines_plot(spec, fill = spec$kind == "area")
  } else {
    scatter_plot(spec)
  }
  with_titles(p, spec)
}

#' @rdname figure_plot_spec
#' @export
render_figure <- function(spec, fmt = "png", path = NULL) {
  save_plot(figure_plot_spec(spec), fmt = fmt, path = path, width = spec$width_in,
            height = spec$height_in, dpi = spec$dpi)
}

# The PDF device dates its files; the date is replaced by a fixed one, of the
# same length, so that the same data give the same bytes.
pdf_without_date <- function(bytes) {
  for (at in grepRaw("\\(D:[0-9]{14}", bytes, all = TRUE, fixed = FALSE)) {
    bytes[(at + 3):(at + 16)] <- charToRaw("19800101000000")
  }
  bytes
}

# Whether the cairo library loads. R for macOS is built with cairo but loads it
# only when XQuartz is installed: `capabilities("cairo")` then says TRUE and
# the device fails.
cairo_works <- function() {
  isTRUE(capabilities("cairo")) &&
    nzchar(tryCatch(suppressWarnings(grDevices::grSoftVersion()[["cairo"]]),
                    error = function(e) ""))
}

# The bitmap device: cairo, else Quartz on a Mac, else R's default.
bitmap_type <- function(cairo) {
  if (cairo) "cairo" else if (isTRUE(capabilities("aqua"))) "quartz" else getOption("bitmapType")
}

# The SVG device: R's own needs cairo; without it, 'svglite' when installed.
open_svg <- function(file, width, height, bg, cairo) {
  if (cairo) return(grDevices::svg(file, width = width, height = height, bg = bg))
  if (requireNamespace("svglite", quietly = TRUE)) {
    return(svglite::svglite(file, width = width, height = height, bg = bg))
  }
  figure_error("An SVG figure needs the cairo library, which this R cannot load ",
               "(on macOS it comes with XQuartz), or the 'svglite' package: ",
               "install.packages(\"svglite\").")
}

# Draws a plot on a file device and returns the file's bytes.
save_plot <- function(plot, fmt = "png", path = NULL, width = 7.2, height = 4.2, dpi = 200) {
  fmt <- tolower(sub("^\\.", "", fmt))
  if (fmt == "jpeg") fmt <- "jpg"
  if (!fmt %in% FIGURE_FORMATS) figure_error("Unknown format '", fmt, "'.")
  file <- tempfile(fileext = paste0(".", fmt))
  on.exit(unlink(file), add = TRUE)
  cairo <- cairo_works()
  # The device takes the plot's background: a map drawn at a fixed aspect
  # ratio leaves a band of device around it.
  bg <- if (inherits(plot, "ggplot")) plot$theme$plot.background$fill else NULL
  if (is.null(bg)) bg <- "white"
  switch(fmt,
    png = grDevices::png(file, width = width, height = height, units = "in", res = dpi, bg = bg,
                         type = bitmap_type(cairo)),
    jpg = grDevices::jpeg(file, width = width, height = height, units = "in", res = dpi, bg = bg,
                          quality = 95, type = bitmap_type(cairo)),
    svg = open_svg(file, width, height, bg, cairo),
    pdf = grDevices::pdf(file, width = width, height = height, useDingbats = FALSE, bg = bg))
  tryCatch(if (inherits(plot, "ggplot")) print(plot) else plot(),
           finally = grDevices::dev.off())
  bytes <- readBin(file, "raw", file.info(file)$size)
  if (fmt == "pdf") bytes <- pdf_without_date(bytes)
  if (!is.null(path)) {
    writeBin(bytes, path)
    return(invisible(bytes))
  }
  bytes
}
