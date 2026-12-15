# The interface's palette, so that an exported figure has the colours seen
# on screen.

CATEGORICAL_LIGHT <- c("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
                       "#4a3aa7", "#e34948")
CATEGORICAL_DARK <- c("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300",
                      "#9085e9", "#e66767")
CHROME <- list(
  light = c(surface = "#fcfcfb", text_primary = "#0b0b0b", text_secondary = "#52514e",
            muted = "#898781", grid = "#e1e0d9", axis = "#c3c2b7"),
  dark = c(surface = "#1a1a19", text_primary = "#ffffff", text_secondary = "#c3c2b7",
           muted = "#898781", grid = "#2c2c2a", axis = "#383835"))
# Sequential ramp, one hue, light to dark (the interface's SEQUENTIAL_BLUE).
SEQUENTIAL_BLUE <- c("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
# Diverging ramp, for a value with a sign: orange below zero, a neutral grey at
# zero, blue above.
DIVERGING <- c("#8f3a14", "#d95926", "#f2a37c", "#f4f3ef", "#9ec5f4", "#3987e5", "#184f95")
INK <- "#1f2328"
NEUTRAL <- "#9aa0a6"

categorical <- function(mode = "light") if (identical(mode, "dark")) CATEGORICAL_DARK else CATEGORICAL_LIGHT
chrome <- function(mode = "light") if (identical(mode, "dark")) CHROME$dark else CHROME$light

# A text the font knows how to draw: typographic hyphens as plain ones.
printable <- function(text) {
  t <- as.character(text)
  t[is.na(t)] <- ""
  stringi::stri_replace_all_regex(t, "[\\u2010-\\u2012]", "-")
}

# A short text on one line, shortened with an ellipsis.
short_text <- function(text, limit = 24) {
  s <- py_strip(printable(text))
  long <- nchar(s) > limit
  s[long] <- paste0(sub("\\s+$", "", substr(s[long], 1, limit - 1)), "\u2026")
  s
}

# An axis label wrapped at word boundaries on `lines` lines of at most `width`
# characters, then shortened with an ellipsis.
# A text fitted in a box of width_in x height_in inches: the largest font size,
# down to `smallest`, at which every word fits whole on the lines the box holds;
# at the smallest size, shortened with an ellipsis. list(text, size).
box_label <- function(text, width_in, height_in, largest = 13, smallest = 6) {
  s <- py_strip(printable(text))
  # Whole words first; then a compound may break after its hyphens.
  for (candidate in c(s, gsub("-", "- ", s, fixed = TRUE))) {
    words <- py_split_ws(candidate)
    size <- largest
    while (size >= smallest) {
      per_line <- as.integer(width_in * 72 / (size * 0.68))
      rows <- as.integer(height_in * 72 / (size * 1.3))
      if (per_line >= 3 && rows >= 1 && length(words) && max(nchar(words)) <= per_line) {
        wrapped <- unname(tick_label(candidate, per_line, rows))
        if (gsub("\\s", "", wrapped) == paste(words, collapse = "")) {
          return(list(text = gsub("- ", "-", wrapped, fixed = TRUE), size = size))
        }
      }
      size <- size - 1
    }
  }
  per_line <- max(3L, as.integer(width_in * 72 / (smallest * 0.68)))
  rows <- max(1L, as.integer(height_in * 72 / (smallest * 1.3)))
  list(text = unname(tick_label(s, per_line, rows)), size = smallest)
}

tick_label <- function(text, width = 34, lines = 2) {
  vapply(printable(text), function(t) {
    words <- py_split_ws(t)
    out <- character()
    current <- ""
    left <- FALSE
    for (k in seq_along(words)) {
      candidate <- py_strip(paste(current, words[k]))
      if (nchar(candidate) <= width || !nzchar(current)) {
        current <- candidate
        next
      }
      out <- c(out, current)
      current <- words[k]
      if (length(out) == lines) {
        left <- TRUE
        break
      }
    }
    if (!left) {
      out <- c(out, current)
      long <- nchar(out) > width
      out[long] <- paste0(sub("\\s+$", "", substr(out[long], 1, width - 1)), "\u2026")
      return(paste(out, collapse = "\n"))
    }
    last <- out[length(out)]
    out[length(out)] <- if (nchar(last) >= width) {
      paste0(sub("\\s+$", "", substr(last, 1, width - 1)), "\u2026")
    } else {
      paste0(last, " \u2026")
    }
    paste(out, collapse = "\n")
  }, character(1), USE.NAMES = FALSE)
}

# The on-screen label of a node: before " \u00b7 ", cut at `limit` characters,
# a final "(year)" always kept.
short_label <- function(label, limit = 28) {
  vapply(printable(label), function(text) {
    text <- py_strip(text)
    if (grepl(" \u00b7 ", text, fixed = TRUE)) text <- py_strip(strsplit(text, " \u00b7 ", fixed = TRUE)[[1]][1])
    if (limit <= 0 || nchar(text) <= limit) return(text)
    year <- regmatches(text, regexpr("\\s*\\(\\d{4}[a-z]?\\)$", text))
    if (length(year) && limit - nchar(year) >= 6) {
      head <- substr(text, 1, nchar(text) - nchar(year))
      room <- limit - nchar(year) - 1
      return(paste0(sub("\\s+$", "", substr(head, 1, room)), "\u2026", year))
    }
    paste0(sub("\\s+$", "", substr(text, 1, limit - 1)), "\u2026")
  }, character(1), USE.NAMES = FALSE)
}

# A number written on a figure: an integer without decimals, otherwise two.
fmt_number <- function(v) {
  out <- character(length(v))
  ok <- !is.na(v)
  int <- ok & v == round(v)
  out[int] <- formatC(v[int], format = "d", big.mark = ",")
  dec <- ok & !int
  out[dec] <- sub("\\.?0+$", "", formatC(py_round(v[dec], 2), format = "f", digits = 2, big.mark = ","))
  out
}

hex_mix <- function(a, b, f) {
  ca <- grDevices::col2rgb(a) / 255
  cb <- grDevices::col2rgb(b) / 255
  m <- ca + (cb - ca) * rep(f, each = 3)
  grDevices::rgb(m[1, ], m[2, ], m[3, ])
}

# `n` distinct hues in the palette's order; beyond eight, intermediate hues
# between neighbours, never recycled.
spread_colours <- function(colours, n) {
  if (n <= length(colours)) return(colours[seq_len(n)])
  pos <- (seq_len(n) - 1) * (length(colours) - 1) / max(n - 1, 1)
  lo <- floor(pos)
  hi <- pmin(lo + 1, length(colours) - 1)
  vapply(seq_len(n), function(k) hex_mix(colours[lo[k] + 1], colours[hi[k] + 1], pos[k] - lo[k]),
         character(1))
}

# One hue, from light (small value) to dark (large value); the lightest keeps
# 35 % of the hue.
gradient_colours <- function(base, values, surface = "#ffffff") {
  finite <- values[is.finite(values)]
  lo <- if (length(finite)) min(finite) else 0
  hi <- if (length(finite)) max(finite) else 1
  f <- ifelse(hi == lo | !is.finite(values), 1, (values - lo) / (hi - lo))
  hex_mix(surface, base, 0.35 + 0.65 * f)
}
