# Reference Publication Year Spectroscopy, RPYS (Marx et al., 2014).
#
#   deviation(t) = citations(t) - median(citations over t-2 ... t+2)
#
# A positive peak signals a year the corpus cites far more than the trend:
# almost always a founding work published that year. The first and last two
# years have no median: their window is incomplete.

HALF_WINDOW <- 2

#' Reference Publication Year Spectroscopy
#'
#' The publication years of the works the corpus cites, and the deviation
#' from the 5-year rolling median. `is_peak` marks the years whose deviation
#' reaches the median of the positive deviations; `top_reference` names the
#' most cited reference of each peak year.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param year_min,year_max The range shown; the years around it stay in the
#'   window of the median.
#' @return A data frame: year, references, median_5, deviation, is_peak,
#'   top_reference.
#' @examples
#' corpus <- example_corpus()
#' head(reference_spectroscopy(corpus))
#' @export
reference_spectroscopy <- function(corpus, year_min = NULL, year_max = NULL) {
  check_corpus(corpus)
  empty <- data.frame(year = integer(), references = integer(), median_5 = numeric(),
                      deviation = numeric(), is_peak = logical(), top_reference = character())
  refs <- corpus$references
  if (!nrow(refs)) return(empty)
  r <- refs[!is.na(refs$ref_year)]
  dy <- corpus$documents$year
  last <- if (any(!is.na(dy)) && max(dy, na.rm = TRUE) != 0) max(dy, na.rm = TRUE) else max(r$ref_year)
  r <- r[ref_year >= 1800 & ref_year <= last]
  if (!nrow(r)) return(empty)
  years <- seq(min(r$ref_year), max(r$ref_year))
  counts <- tabulate(match(r$ref_year, years), length(years))
  values <- as.numeric(counts)
  medians <- rep(NA_real_, length(values))
  if (length(values) > 2 * HALF_WINDOW) {
    for (i in (HALF_WINDOW + 1):(length(values) - HALF_WINDOW)) {
      medians[i] <- stats::median(values[(i - HALF_WINDOW):(i + HALF_WINDOW)])
    }
  }
  out <- data.frame(year = years, references = counts, median_5 = np_round(medians, 1),
                    deviation = np_round(values - medians, 1))
  if (!is.null(year_min)) {
    out <- out[out$year >= year_min, ]
    r <- r[ref_year >= year_min]
  }
  if (!is.null(year_max)) {
    out <- out[out$year <= year_max, ]
    r <- r[ref_year <= year_max]
  }
  if (!nrow(out)) return(empty)
  dev <- out$deviation
  positive <- dev[!is.na(dev) & dev > 0]
  threshold <- if (length(positive)) stats::median(positive) else 0
  out$is_peak <- !is.na(dev) & dev > 0 & dev >= threshold
  top <- top_reference_per_year(r)
  out$top_reference <- unname(top[as.character(out$year)])
  out$top_reference[!out$is_peak] <- NA_character_
  as_result(out)
}

# A missing cell written "None".
str_or_none <- function(x) ifelse(is.na(x), "None", as.character(x))

# The most cited reference of each year: "authors: title (n\u00d7)".
top_reference_per_year <- function(refs) {
  key <- py_lower(py_strip(str_or_none(refs$ref_doi)))
  fallback <- py_lower(py_strip(str_or_none(refs$ref_title)))
  key <- ifelse(key %in% c("", "nan", "none"), fallback, key)
  r <- data.table::data.table(eid = refs$eid, ref_year = refs$ref_year, ref = key,
                              title = empty_na(py_strip(refs$ref_title)),
                              authors = empty_na(py_strip(refs$ref_authors)))
  r <- r[!is.na(ref) & ref != "" & ref != "nan"]
  if (!nrow(r)) return(character())
  counts <- r[, list(n = data.table::uniqueN(eid), label = title[!is.na(title)][1],
                     authors = authors[!is.na(authors)][1]), keyby = c("ref_year", "ref")]
  counts <- counts[py_order(ref_year, -n)]
  best <- counts[!duplicated(counts$ref_year)]
  label <- ifelse(is.na(best$label) | !nzchar(best$label), "?", best$label)
  label <- ifelse(!is.na(best$authors) & nzchar(best$authors), paste0(best$authors, ": ", label), label)
  stats::setNames(sprintf("%s (%d\u00d7)", substr(label, 1, 110), best$n), best$ref_year)
}
