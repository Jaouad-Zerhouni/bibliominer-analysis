# World maps: a country map coloured by value, or a collaboration map with
# arcs between co-signing countries. A country too small
# for the 1:110 m base map is drawn as a point at its capital; a name that is
# not a known country is listed below the map, never silently lost.

WORLD_SCALES <- c("linear", "log", "classes")
BLUES <- c("#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5",
           "#08519c", "#08306b")

blues <- function(x) {
  ramp <- grDevices::colorRamp(BLUES)
  m <- ramp(pmin(pmax(x, 0), 1))
  grDevices::rgb(m[, 1], m[, 2], m[, 3], maxColorValue = 255)
}

tint <- function(colour) {
  m <- grDevices::col2rgb(colour) / 255
  grDevices::rgb(0.8 * m[1, ] + 0.2, 0.8 * m[2, ] + 0.2, 0.8 * m[3, ] + 0.2)
}

# The countries of a map: key (base-map name, or "point:..." for a small
# country), summed value, the name shown, the position; and what is missing.
locate_countries <- function(values) {
  keys <- character()
  value <- numeric()
  shown <- character()
  lon <- numeric()
  lat <- numeric()
  dot <- logical()
  missing <- character()
  for (country in names(values)) {
    name <- atlas_name(country)
    if (!is.na(name)) {
      key <- name
      where <- centroids()[[name]]
      is_dot <- FALSE
    } else {
      where <- country_position(country)
      if (is.null(where)) {
        missing <- c(missing, country)
        next
      }
      key <- paste0("point:", country_key(country))
      is_dot <- TRUE
    }
    k <- match(key, keys)
    if (is.na(k)) {
      keys <- c(keys, key)
      value <- c(value, 0)
      shown <- c(shown, country)
      lon <- c(lon, where[1])
      lat <- c(lat, where[2])
      dot <- c(dot, is_dot)
      k <- length(keys)
    }
    value[k] <- value[k] + as.numeric(values[[country]] %||% 0)
  }
  list(table = data.frame(key = keys, value = value, shown = shown, lon = lon, lat = lat,
                          dot = dot, stringsAsFactors = FALSE),
       missing = missing)
}

world_polygons <- function() {
  shapes <- atlas()$shapes
  rows <- list()
  for (name in setdiff(names(shapes), "Antarctica")) {
    for (k in seq_along(shapes[[name]])) {
      r <- shapes[[name]][[k]]
      rows[[length(rows) + 1L]] <- data.frame(name = name, group = paste(name, k),
                                              lon = r[, 1], lat = r[, 2], stringsAsFactors = FALSE)
    }
  }
  do.call(rbind, rows)
}

# Upper bounds of `classes` classes holding about as many countries each.
class_breaks <- function(values, classes = 5) {
  v <- sort(as.numeric(values))
  if (!length(v)) return(numeric())
  classes <- max(2, as.integer(classes))
  integer <- all(v == round(v))
  bounds <- numeric()
  for (i in seq_len(classes - 1)) {
    q <- stats::quantile(v, i / classes, names = FALSE, type = 7)
    q <- if (integer) ceiling(q) else py_round(q, 2)
    if (q < v[length(v)] && (!length(bounds) || q > bounds[length(bounds)])) bounds <- c(bounds, q)
  }
  c(bounds, v[length(v)])
}

world_value <- function(v) ifelse(v == round(v), as.character(round(v)), py_fixed(v, 1))

class_labels <- function(bounds, low) {
  integer <- all(bounds == round(bounds)) && low == round(low)
  out <- character()
  start <- low
  for (b in bounds) {
    if (integer) {
      out <- c(out, if (start == b) world_value(start) else paste0(world_value(start), "\u2013", world_value(b)))
      start <- b + 1
    } else {
      out <- c(out, paste0(world_value(start), "\u2013", world_value(b)))
      start <- b
    }
  }
  out
}

#' World maps
#'
#' `world_map_plot()` without `links`: each country coloured by its value (a
#' single hue from light to dark; light grey: absent from the corpus).
#' With `links` (a data frame `from`, `to`, `weight`): the collaboration map,
#' one colour per country defined in the legend, and an arc for each pair,
#' thicker as the weight grows. `render_world_map()` writes the image.
#'
#' @param values A named numeric vector: country -> value.
#' @param value_label The name of the value.
#' @param links Collaboration links between countries.
#' @param scale "linear", "log" or "classes" (`classes` classes of about as
#'   many countries each).
#' @param classes Number of classes.
#' @param fmt,path,dpi The image.
#' @return A ggplot2 object, or the image's bytes.
#' @examples
#' corpus <- example_corpus()
#' counts <- production_by_country(corpus)
#' p <- world_map_plot(setNames(counts$documents, counts$country))
#' @export
world_map_plot <- function(values, value_label = "Documents", links = NULL, scale = "linear",
                           classes = 5) {
  if (!scale %in% WORLD_SCALES) {
    stop(sprintf("unknown scale '%s': use %s", scale, paste(WORLD_SCALES, collapse = ", ")), call. = FALSE)
  }
  located <- locate_countries(values)
  ct <- located$table
  poly <- world_polygons()
  base <- ggplot2::ggplot() +
    ggplot2::coord_quickmap(xlim = c(-170, 190), ylim = c(-58, 85), expand = FALSE) +
    ggplot2::theme_void() +
    ggplot2::theme(plot.background = ggplot2::element_rect(fill = "white", colour = NA),
                   legend.text = ggplot2::element_text(size = 7.5, colour = INK),
                   legend.title = ggplot2::element_text(size = 8, colour = "#5f6368"),
                   plot.caption = ggplot2::element_text(size = 7, colour = "#5f6368", hjust = 0))
  missing <- if (length(located$missing)) {
    missing_label(py_sort(located$missing))
  } else {
    NULL
  }
  if (is.null(links)) {
    top <- if (nrow(ct)) max(ct$value) else 1
    if (top == 0) top <- 1
    fills <- if (!nrow(ct)) character() else if (scale == "classes") {
      positive <- ct$value[ct$value > 0]
      if (!length(positive)) positive <- 0
      bounds <- class_breaks(positive, classes)
      shade <- blues(0.25 + 0.75 * (seq_along(bounds) - 1) / max(length(bounds) - 1, 1))
      vapply(ct$value, function(v) shade[c(which(v <= bounds), length(bounds))[1]], character(1))
    } else if (scale == "log") {
      low <- if (any(ct$value > 0)) min(ct$value[ct$value > 0]) else 1
      lo <- min(low, top)
      hi <- max(top, low * 1.0001)
      blues(0.15 + 0.85 * (log(pmax(ct$value, low)) - log(lo)) / (log(hi) - log(lo)))
    } else {
      blues(0.15 + 0.85 * ct$value / top)
    }
    poly$fill <- fills[match(poly$name, ct$key)]
    poly$fill[is.na(poly$fill)] <- "#eceef1"
    p <- base + ggplot2::geom_polygon(data = poly, ggplot2::aes(lon, lat, group = group, fill = I(fill)),
                                      colour = "white", linewidth = 0.1)
    dots <- ct[ct$dot, ]
    if (nrow(dots)) {
      p <- p + ggplot2::geom_point(data = cbind(dots, fill = fills[ct$dot]),
                                   ggplot2::aes(lon, lat, fill = I(fill)), shape = 21, size = 2.2,
                                   colour = "#5f6368", stroke = 0.3)
    }
    if (scale == "classes" && nrow(ct)) {
      low <- if (any(ct$value > 0)) min(ct$value[ct$value > 0]) else 0
      labels <- class_labels(bounds, low)
      key <- data.frame(lon = 0, lat = 0, cls = factor(labels, levels = labels))
      p <- p + ggplot2::geom_point(data = key, ggplot2::aes(lon, lat, colour = cls), alpha = 0) +
        ggplot2::scale_colour_manual(values = shade, name = value_label,
                                     guide = ggplot2::guide_legend(override.aes = list(alpha = 1, shape = 15, size = 4))) +
        ggplot2::theme(legend.position = c(0.08, 0.25))
    } else if (nrow(ct)) {
      key <- data.frame(lon = 0, lat = 0, v = c(if (scale == "log") max(min(ct$value[ct$value > 0], top), 1e-9) else 0, top))
      grad <- blues(0.15 + 0.85 * (0:255) / 255)
      p <- p + ggplot2::geom_point(data = key, ggplot2::aes(lon, lat, colour = v), alpha = 0) +
        ggplot2::scale_colour_gradientn(colours = grad, trans = if (scale == "log") "log10" else "identity",
                                        name = paste0(value_label, if (scale == "log") " (log scale)" else ""),
                                        labels = function(b) world_value(b))
    }
    return(p + ggplot2::labs(caption = missing))
  }
  ranked <- ct[py_order(-ct$value, ct$key), ]
  pal <- categorical("light")
  colour <- stats::setNames(ifelse(seq_len(nrow(ranked)) <= length(pal), pal[seq_len(nrow(ranked))], NEUTRAL),
                            ranked$key)
  land <- ct[!ct$dot, ]
  poly$fill <- ifelse(poly$name %in% land$key,
                      ifelse(colour[poly$name] == NEUTRAL, "#c3c7cd", tint(colour[poly$name])), "#eceef1")
  poly$fill[is.na(poly$fill)] <- "#eceef1"
  p <- base + ggplot2::geom_polygon(data = poly, ggplot2::aes(lon, lat, group = group, fill = I(fill)),
                                    colour = "white", linewidth = 0.1)
  links <- as.data.frame(links)
  if (nrow(links)) {
    where <- function(cn) {
      loc <- locate_countries(stats::setNames(1, cn))$table
      if (nrow(loc)) list(lon = loc$lon, lat = loc$lat, key = loc$key) else NULL
    }
    from <- lapply(as.character(links[[1]]), where)
    to <- lapply(as.character(links[[2]]), where)
    w <- as.numeric(links[[3]])
    placed <- which(vapply(seq_len(nrow(links)), function(i) {
      !is.null(from[[i]]) && !is.null(to[[i]]) && from[[i]]$key != to[[i]]$key
    }, logical(1)))
    wmax <- if (length(placed)) max(w[placed]) else 1
    if (wmax == 0) wmax <- 1
    s <- (0:30) / 30
    # An arc rather than a segment: overlapping links stay distinct; a
    # neutral colour, since colour designates the countries.
    arcs <- lapply(placed[py_order(w[placed])], function(i) {
      x0 <- from[[i]]$lon; y0 <- from[[i]]$lat; x1 <- to[[i]]$lon; y1 <- to[[i]]$lat
      mx <- (x0 + x1) / 2
      my <- (y0 + y1) / 2 + 0.15 * abs(x1 - x0)
      data.frame(id = i, lon = (1 - s)^2 * x0 + 2 * (1 - s) * s * mx + s^2 * x1,
                 lat = (1 - s)^2 * y0 + 2 * (1 - s) * s * my + s^2 * y1,
                 lw = (0.6 + 3.4 * w[i] / wmax) / ggplot2::.pt)
    })
    if (length(arcs)) {
      p <- p + ggplot2::geom_path(data = do.call(rbind, arcs),
                                  ggplot2::aes(lon, lat, group = id, linewidth = I(lw)),
                                  colour = "#6b7280", alpha = 0.45, lineend = "round")
    }
  }
  dots <- ct[ct$dot, ]
  if (nrow(dots)) {
    p <- p + ggplot2::geom_point(data = dots, ggplot2::aes(lon, lat, fill = I(colour[key])), shape = 21,
                                 size = 2, colour = "white", stroke = 0.3)
  }
  shown <- utils::head(ranked, length(pal))
  labels <- sprintf("%s (%s)", shown$shown, world_value(shown$value))
  fills <- tint(colour[shown$key])
  others <- ranked[-seq_len(nrow(shown)), ]
  if (nrow(others)) {
    # Counted, not named: named one by one, they took more room than the map. The table lists them.
    labels <- c(labels, sprintf("Other: %d %s", nrow(others), if (nrow(others) == 1) "country" else "countries"))
    fills <- c(fills, "#c3c7cd")
  }
  labels <- vapply(labels, function(l) paste(strwrap(l, 90), collapse = "\n"), character(1), USE.NAMES = FALSE)
  key <- data.frame(lon = 0, lat = 0, country = factor(labels, levels = labels))
  p + ggplot2::geom_point(data = key, ggplot2::aes(lon, lat, colour = country), alpha = 0) +
    ggplot2::scale_colour_manual(values = fills,
                                 name = sprintf("Colour: country (%s) \u00b7 arc: co-authored documents, thicker = more",
                                                py_lower(value_label)),
                                 guide = ggplot2::guide_legend(override.aes = list(alpha = 1, shape = 15, size = 4),
                                                               ncol = 4, title.position = "top")) +
    ggplot2::theme(legend.position = "bottom") +
    ggplot2::labs(caption = missing)
}

# The names a map cannot place, the first few of them.
missing_label <- function(names, shown = 5) {
  text <- paste("Not a recognised country:", paste(utils::head(names, shown), collapse = ", "))
  if (length(names) > shown) text <- sprintf("%s and %d more", text, length(names) - shown)
  text
}

#' @rdname world_map_plot
#' @export
render_world_map <- function(values, value_label = "Documents", links = NULL, fmt = "png", path = NULL,
                             dpi = 200, scale = "linear", classes = 5) {
  save_plot(world_map_plot(values, value_label, links, scale, classes), fmt = fmt, path = path,
            width = 11, height = 5.6, dpi = dpi)
}
