# Countries: recognising them, naming them as the base map does, placing them.
#
# Sources, in `inst/extdata`:
#   - `countries-110m.json`, the interface's base map (world-atlas, Natural
#     Earth, ISC licence);
#   - `countries.csv`, the 249 ISO 3166-1 countries and territories (+ Kosovo),
#     with their name on the base map, or the position of their capital when
#     they are too small to appear on it.

# Corpus spelling (without accents, lower case) -> base-map name.
ATLAS_ALIASES <- c(
  "united states" = "United States of America",
  "usa" = "United States of America",
  "us" = "United States of America",
  "russian federation" = "Russia",
  "viet nam" = "Vietnam",
  "czech republic" = "Czechia",
  "korea" = "South Korea",
  "republic of korea" = "South Korea",
  "korea, republic of" = "South Korea",
  "korea, democratic people's republic of" = "North Korea",
  "democratic people's republic of korea" = "North Korea",
  "iran, islamic republic of" = "Iran",
  "islamic republic of iran" = "Iran",
  "syrian arab republic" = "Syria",
  "lao people's democratic republic" = "Laos",
  "bosnia and herzegovina" = "Bosnia and Herz.",
  "central african republic" = "Central African Rep.",
  "democratic republic of the congo" = "Dem. Rep. Congo",
  "democratic republic of congo" = "Dem. Rep. Congo",
  "dr congo" = "Dem. Rep. Congo",
  "congo, the democratic republic of the" = "Dem. Rep. Congo",
  "republic of the congo" = "Congo",
  "republic of congo" = "Congo",
  "dominican republic" = "Dominican Rep.",
  "equatorial guinea" = "Eq. Guinea",
  "south sudan" = "S. Sudan",
  "solomon islands" = "Solomon Is.",
  "falkland islands" = "Falkland Is.",
  "ivory coast" = "C\u00f4te d'Ivoire",
  "cote d'ivoire" = "C\u00f4te d'Ivoire",
  "north macedonia" = "Macedonia",
  "tanzania, united republic of" = "Tanzania",
  "united republic of tanzania" = "Tanzania",
  "taiwan, province of china" = "Taiwan",
  "state of palestine" = "Palestine",
  "palestine, state of" = "Palestine",
  "falkland islands (malvinas)" = "Falkland Is.",
  "palestinian territory" = "Palestine",
  "timor leste" = "Timor-Leste",
  "east timor" = "Timor-Leste",
  "eswatini" = "eSwatini",
  "swaziland" = "eSwatini",
  "brunei darussalam" = "Brunei",
  "moldova, republic of" = "Moldova",
  "republic of moldova" = "Moldova",
  "libyan arab jamahiriya" = "Libya",
  "western sahara" = "W. Sahara",
  "turkiye" = "Turkey",
  "the netherlands" = "Netherlands",
  "the bahamas" = "Bahamas",
  "the gambia" = "Gambia",
  "uk" = "United Kingdom",
  "great britain" = "United Kingdom"
)

.cache <- new.env(parent = emptyenv())

extdata <- function(name) {
  path <- system.file("extdata", name, package = "bibliominerAnalysis")
  if (!nzchar(path)) stop("Reference file missing from the package: ", name, call. = FALSE)
  path
}

country_key <- function(name) {
  x <- as.character(name)
  x[is.na(x)] <- ""
  x <- strip_combining(stringi::stri_trans_nfkd(x))
  x <- stringi::stri_replace_all_fixed(py_lower(x), "\u2019", "'")
  py_strip(stringi::stri_replace_all_regex(x, "\\s+", " "))
}

# A ring that crosses the 180 degree line jumps from +180 to -180: drawn as
# is, it strikes a band across the whole map. It is joined back on one side.
unwrap_ring <- function(xy) {
  x <- xy[, 1]
  if (length(x) > 1) {
    for (i in 2:length(x)) {
      px <- x[i - 1]
      while (x[i] - px > 180) x[i] <- x[i] - 360
      while (px - x[i] > 180) x[i] <- x[i] + 360
    }
  }
  if (min(x) < -180) x <- x + 360
  cbind(x, xy[, 2])
}

# {name -> outer rings (lon, lat)} and {normalised key -> name}.
atlas <- function() {
  if (!is.null(.cache$atlas)) return(.cache$atlas)
  topo <- jsonlite::fromJSON(extdata("countries-110m.json"), simplifyVector = FALSE)
  sc <- unlist(topo$transform$scale)
  tr <- unlist(topo$transform$translate)
  arcs <- lapply(topo$arcs, function(arc) {
    d <- matrix(unlist(arc), ncol = 2, byrow = TRUE)
    cbind(cumsum(d[, 1]) * sc[1] + tr[1], cumsum(d[, 2]) * sc[2] + tr[2])
  })
  ring <- function(indices) {
    out <- NULL
    for (i in unlist(indices)) {
      pts <- if (i >= 0) arcs[[i + 1]] else arcs[[-i]][rev(seq_len(nrow(arcs[[-i]]))), , drop = FALSE]
      out <- if (is.null(out)) pts else rbind(out, pts[-1, , drop = FALSE])
    }
    out
  }
  shapes <- list()
  for (geo in topo$objects$countries$geometries) {
    name <- geo$properties$name
    if (is.null(name) || is.null(geo$arcs)) next
    polygons <- if (identical(geo$type, "MultiPolygon")) geo$arcs else list(geo$arcs)
    # The outer ring of each polygon; holes (lakes) are negligible at this scale.
    shapes[[name]] <- lapply(polygons, function(poly) unwrap_ring(ring(poly[[1]])))
  }
  by_key <- stats::setNames(names(shapes), country_key(names(shapes)))
  by_key <- by_key[!duplicated(names(by_key), fromLast = TRUE)]
  .cache$atlas <- list(shapes = shapes, by_key = by_key)
  .cache$atlas
}

# The country table, and {normalised name -> row} for all of its names.
countries_table <- function() {
  if (!is.null(.cache$countries)) return(.cache$countries)
  tab <- utils::read.csv(extdata("countries.csv"), colClasses = "character",
                         na.strings = character(), encoding = "UTF-8",
                         check.names = FALSE)
  keys <- character()
  rows <- integer()
  for (i in seq_len(nrow(tab))) {
    for (col in c("name", "common_name", "official_name")) {
      v <- tab[[col]][i]
      if (nzchar(v)) {
        k <- country_key(v)
        if (!k %in% keys) {
          keys <- c(keys, k)
          rows <- c(rows, i)
        }
      }
    }
  }
  .cache$countries <- list(table = tab, index = stats::setNames(rows, keys))
  .cache$countries
}

country_row <- function(country) {
  k <- country_key(country)
  ct <- countries_table()
  tab <- ct$table
  row <- unname(ct$index[k])
  if (is.na(row) && k %in% names(ATLAS_ALIASES)) {
    target <- country_key(ATLAS_ALIASES[[k]])
    hit <- which(country_key(tab$atlas) == target)
    if (length(hit)) row <- hit[1]
  }
  if (is.na(row)) {
    a <- unname(atlas()$by_key[k])
    if (!is.na(a)) {
      hit <- which(tab$atlas == a)
      if (length(hit)) row <- hit[1]
    }
  }
  if (is.na(row)) NULL else tab[row, , drop = FALSE]
}

# Is this text a country (or a territory)? Every ISO name, official and
# common, the known Scopus spellings and those of the base map, regardless of
# case and accents.
is_country <- function(name) {
  k <- country_key(name)
  nzchar(k) & (k %in% names(countries_table()$index) | k %in% names(ATLAS_ALIASES) |
                 k %in% names(atlas()$by_key))
}

#' The base-map name of a country
#'
#' @param country A country as the corpus writes it.
#' @return Its name on the package's world map, or `NA` when the 1:110 m map
#'   does not draw it (a micro-state, for example).
#' @examples
#' atlas_name(c("Morocco", "United States", "Czechia"))
#' @export
atlas_name <- function(country) {
  vapply(country, function(cn) {
    a <- atlas()
    k <- country_key(cn)
    if (k %in% names(a$by_key)) return(unname(a$by_key[k]))
    alias <- unname(ATLAS_ALIASES[k])
    if (!is.na(alias) && alias %in% names(a$shapes)) return(alias)
    row <- country_row(cn)
    if (!is.null(row) && row$atlas %in% names(a$shapes)) return(row$atlas)
    NA_character_
  }, character(1), USE.NAMES = FALSE)
}

# Centre of the largest polygon (shoelace formula): France is placed on the
# mainland, not between Paris and French Guiana.
ring_centroid <- function(rings) {
  shoelace <- function(r) {
    x0 <- r[, 1]; y0 <- r[, 2]
    x1 <- c(x0[-1], x0[1]); y1 <- c(y0[-1], y0[1])
    x0 * y1 - x1 * y0
  }
  best <- rings[[1]]
  best_area <- -1
  for (r in rings) {
    area <- abs(sum(shoelace(r))) / 2
    if (area > best_area) {
      best <- r
      best_area <- area
    }
  }
  f <- shoelace(best)
  a <- sum(f)
  if (abs(a) < 1e-12) return(c(mean(best[, 1]), mean(best[, 2])))
  x0 <- best[, 1]; y0 <- best[, 2]
  x1 <- c(x0[-1], x0[1]); y1 <- c(y0[-1], y0[1])
  c(sum((x0 + x1) * f) / (3 * a), sum((y0 + y1) * f) / (3 * a))
}

centroids <- function() {
  if (is.null(.cache$centroids)) .cache$centroids <- lapply(atlas()$shapes, ring_centroid)
  .cache$centroids
}

# (lon, lat) where to place a country: the centre of its territory on the base
# map, or its capital if it is too small to appear on it.
country_position <- function(country) {
  name <- atlas_name(country)
  if (!is.na(name)) return(centroids()[[name]])
  row <- country_row(country)
  if (!is.null(row) && nzchar(row$lon) && nzchar(row$lat)) {
    return(c(as.numeric(row$lon), as.numeric(row$lat)))
  }
  NULL
}
