# Cities: production and impact below the country level.
#
# Collaboration scale: local (one city), national (several cities, one
# country) or international (several countries). A single affiliation is
# not a collaboration.

valid_city <- function(city) {
  c <- py_strip(ifelse(is.na(city), "nan", city))
  list(city = c, ok = nzchar(c) & !py_lower(c) %in% c("nan", "none"))
}

# Unique (document, city) pairs, with country, citations and year.
city_frame <- function(corpus) {
  aff <- corpus$affiliations
  empty <- data.table::data.table(eid = character(), city = character(), country = character(),
                                  citations = integer(), year = integer())
  if (!nrow(aff) || !"city" %in% names(aff)) return(empty)
  v <- valid_city(aff$city)
  a <- data.table::data.table(eid = aff$eid, city = v$city, country = aff$country)[v$ok]
  if (!nrow(a)) return(empty)
  a <- a[!duplicated(a[, c("eid", "city")])]
  d <- corpus$documents
  m <- match(a$eid, d$eid)
  a[, citations := citations_of(corpus)[m]]
  a[is.na(citations), citations := 0L]
  a[, year := d$year[m]]
  a
}

#' Cities
#'
#' `top_cities()`: cities by documents, with their institutions.
#' `cities_impact()`: h, g and m per city. `collaboration_scale()`: documents
#' by single affiliation, local, national and international collaboration,
#' always the four rows. `cities_over_time()`: yearly and cumulative
#' production of the main cities. `city_hierarchy()`: country, city and the
#' institutions of each city with their affiliations.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param n How many cities; `NULL` for all.
#' @param min_documents The fewest documents shown.
#' @return A data frame.
#' @examples
#' corpus <- example_corpus()
#' top_cities(corpus, n = 5)
#' collaboration_scale(corpus)
#' @export
top_cities <- function(corpus, n = 20) {
  check_corpus(corpus)
  cols <- c("city", "country", "documents", "citations", "institutions", "citations_per_document")
  a <- city_frame(corpus)
  if (!nrow(a)) {
    return(data.frame(city = character(), country = character(), documents = integer(),
                      citations = integer(), institutions = integer(),
                      citations_per_document = numeric()))
  }
  rows <- institution_rows(corpus$affiliations)
  inst <- NULL
  if (nrow(rows) && "city" %in% names(rows)) {
    i <- data.table::data.table(city = rows$city, institution = rows$institution)
    i <- i[!is.na(city) & !is.na(institution)]
    i[, city := py_strip(city)]
    i <- unique(i[nzchar(city)])
    inst <- i[, list(institutions = data.table::uniqueN(institution)), by = "city"]
  }
  out <- a[, list(documents = data.table::uniqueN(eid), citations = as.integer(sum(citations)),
                  country = mode_first(country)), keyby = "city"]
  out[, institutions := if (is.null(inst)) 0L else inst$institutions[match(city, inst$city)]]
  out[is.na(institutions), institutions := 0L]
  out[, citations_per_document := np_round(citations / documents, 2)]
  out <- out[py_order(-documents, -citations), cols, with = FALSE]
  as_result(head_n(out, if (!is.null(n) && n == 0) NULL else n))
}

#' @rdname top_cities
#' @export
cities_impact <- function(corpus, n = 20, min_documents = 1) {
  check_corpus(corpus)
  cols <- c("city", "country", "documents", "citations", "h_index", "g_index", "m_index",
            "first_year", "last_year")
  a <- city_frame(corpus)
  if (!nrow(a)) {
    return(data.frame(city = character(), country = character(), documents = integer(),
                      citations = integer(), h_index = integer(), g_index = integer(),
                      m_index = numeric(), first_year = integer(), last_year = integer()))
  }
  corpus_last <- if (any(!is.na(a$year))) max(a$year, na.rm = TRUE) else NA
  out <- a[, {
    h <- h_index(citations)
    fy <- if (all(is.na(year))) NA_integer_ else min(year, na.rm = TRUE)
    ly <- if (all(is.na(year))) NA_integer_ else max(year, na.rm = TRUE)
    list(country = mode_first(country), documents = data.table::uniqueN(eid),
         citations = as.integer(sum(citations)), h_index = h, g_index = g_index(citations),
         m_index = m_index(h, fy, corpus_last), first_year = as.integer(fy),
         last_year = as.integer(ly))
  }, by = "city"]
  out <- out[documents >= min_documents][py_order(-h_index, -citations, -documents), cols, with = FALSE]
  as_result(head_n(out, if (!is.null(n) && n == 0) NULL else n))
}

#' @rdname top_cities
#' @export
collaboration_scale <- function(corpus) {
  check_corpus(corpus)
  labels <- c(single = "Single affiliation", local = "Local (same city)",
              national = "National (same country)", international = "International")
  a <- city_frame(corpus)
  if (!nrow(a)) {
    return(data.frame(scale = unname(labels), documents = 0L, share = 0, citations = 0L,
                      citations_per_document = 0, stringsAsFactors = FALSE))
  }
  per_doc <- a[, list(cities = data.table::uniqueN(city), countries = n_distinct(country),
                      citations = citations[1]), keyby = "eid"]
  raw <- corpus$affiliations
  key <- if ("parent1" %in% names(raw)) "parent1" else "raw"
  affs <- unique(data.table::data.table(eid = raw$eid, k = raw[[key]])[!is.na(eid) & !is.na(k)])
  affs <- affs[, .N, by = "eid"]
  per_doc[, affiliations := affs$N[match(eid, affs$eid)]]
  per_doc[is.na(affiliations), affiliations := 1L]
  per_doc[, scale := ifelse(countries > 1, "international",
                            ifelse(cities > 1, "national",
                                   ifelse(affiliations > 1, "local", "single")))]
  total <- nrow(per_doc)
  rows <- lapply(names(labels), function(k) {
    sel <- per_doc$scale == k
    count <- sum(sel)
    cites <- as.integer(sum(per_doc$citations[sel]))
    data.frame(scale = labels[[k]], documents = count,
               share = if (total) py_round(100 * count / total, 1) else 0, citations = cites,
               citations_per_document = if (count) py_round(cites / count, 2) else 0,
               stringsAsFactors = FALSE)
  })
  as_result(do.call(rbind, rows))
}

#' @rdname top_cities
#' @export
cities_over_time <- function(corpus, n = 8) {
  check_corpus(corpus)
  a <- city_frame(corpus)[!is.na(year)]
  if (!nrow(a)) {
    return(data.frame(year = integer(), city = character(), documents = integer(),
                      cumulative = integer()))
  }
  per <- a[, list(n = data.table::uniqueN(eid)), keyby = "city"]
  top <- utils::head(per$city[py_order(-per$n)], n)
  a <- a[city %in% top]
  counts <- a[, list(documents = data.table::uniqueN(eid)), by = c("city", "year")]
  years <- seq(min(a$year), max(a$year))
  grid <- data.table::data.table(city = rep(top, each = length(years)),
                                 year = rep(years, times = length(top)))
  m <- match(paste(grid$city, grid$year, sep = "\x1f"), paste(counts$city, counts$year, sep = "\x1f"))
  grid[, documents := ifelse(is.na(m), 0L, counts$documents[m])]
  grid[, cumulative := cumsum(documents), by = "city"]
  as_result(grid[, c("year", "city", "documents", "cumulative")])
}

#' @rdname top_cities
#' @export
city_hierarchy <- function(corpus, n = 40) {
  check_corpus(corpus)
  cols <- c("country", "city", "institutions", "documents", "top_institution",
            "share_of_country", "institution_affiliations")
  empty <- data.frame(country = character(), city = character(), institutions = integer(),
                      documents = integer(), top_institution = character(),
                      share_of_country = numeric(), institution_affiliations = character())
  aff <- corpus$affiliations
  if (!nrow(aff) || !"city" %in% names(aff)) return(empty)
  v <- valid_city(aff$city)
  a <- data.table::copy(aff)
  a[, city := v$city]
  a <- a[v$ok]
  if (!nrow(a)) return(empty)
  bc <- unique(a[!is.na(country), c("eid", "country")])[, list(n = data.table::uniqueN(eid)),
                                                          by = "country"]
  by_country <- stats::setNames(bc$n, bc$country)
  inst <- institution_rows(a)[!is.na(country)]
  groups <- unique(a[!is.na(country), c("country", "city")])
  rows <- lapply(seq_len(nrow(groups)), function(i) {
    co <- groups$country[i]
    ci <- groups$city[i]
    docs <- data.table::uniqueN(a$eid[!is.na(a$country) & a$country == co & a$city == ci])
    names_ <- py_strip(as.character(inst$institution[inst$country == co & inst$city == ci]))
    names_ <- names_[!is.na(names_) & nzchar(names_)]
    if (length(names_)) {
      u <- unique(names_)
      cnt <- tabulate(match(names_, u), length(u))
      o <- py_order(-cnt, u)
      u <- u[o]
      cnt <- cnt[o]
    } else {
      u <- character()
      cnt <- integer()
    }
    denom <- if (co %in% names(by_country)) by_country[[co]] else docs
    data.frame(country = co, city = ci, institutions = length(u), documents = docs,
               top_institution = if (length(u)) u[1] else NA_character_,
               share_of_country = np_round(100 * docs / denom, 1),
               institution_affiliations = paste(sprintf("%s (%d)", u, cnt), collapse = "; "),
               stringsAsFactors = FALSE)
  })
  out <- data.table::rbindlist(rows)
  out <- out[py_order(country, -documents, city), cols, with = FALSE]
  as_result(head_n(out, if (!is.null(n) && n == 0) NULL else n))
}
