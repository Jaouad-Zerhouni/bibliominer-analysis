# Ageing of the literature: Price index, age of references.
#
# Price index (1970): share of references less than five years old at the time
# of publication. Age is computed document by document (citing year minus
# reference year), never globally.

PRICE_WINDOW <- 5
MAX_REFERENCE_AGE <- 200

# One row per dated reference: eid, year, ref_year, age.
reference_ages <- function(corpus) {
  refs <- corpus$references
  empty <- data.table::data.table(eid = character(), year = integer(), ref_year = integer(),
                                  age = numeric())
  if (!nrow(refs)) return(empty)
  d <- corpus$documents
  r <- data.table::data.table(eid = refs$eid, ref_year = refs$ref_year)
  r[, year := d$year[match(eid, d$eid)]]
  r <- r[!is.na(ref_year) & !is.na(year)]
  if (!nrow(r)) return(empty)
  r[, age := as.numeric(year - ref_year)]
  # A slightly negative age is legitimate (an "in press" reference); an absurd
  # one comes from a misread year.
  r <- r[age >= -2 & age <= MAX_REFERENCE_AGE]
  r[, age := pmax(age, 0)]
  r
}

#' Ageing of the cited literature
#'
#' `price_index()`: share of references less than `window` years old (Price,
#' 1970), with the median and mean ages and the cited half-life.
#' `price_index_by_year()`: the same year by year. `reference_age_distribution()`:
#' references per age, with the cumulative share computed on the real total.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param window Price threshold, in years.
#' @param max_age Oldest age shown.
#' @return A named list or a data frame.
#' @examples
#' corpus <- example_corpus()
#' price_index(corpus)
#' head(reference_age_distribution(corpus))
#' @export
price_index <- function(corpus, window = PRICE_WINDOW) {
  check_corpus(corpus)
  r <- reference_ages(corpus)
  if (!nrow(r)) {
    return(list(price_index = NULL, references = 0L, median_age = NULL, mean_age = NULL,
                half_life = NULL, documents_with_references = 0L, window = window))
  }
  ages <- r$age
  list(price_index = py_round(100 * sum(ages < window) / length(ages), 1),
       references = length(ages),
       median_age = py_round(stats::median(ages), 1),
       mean_age = py_round(mean(ages), 1),
       half_life = py_round(stats::median(ages), 1),
       documents_with_references = data.table::uniqueN(r$eid),
       window = window)
}

#' @rdname price_index
#' @export
price_index_by_year <- function(corpus, window = PRICE_WINDOW) {
  check_corpus(corpus)
  r <- reference_ages(corpus)
  if (!nrow(r)) {
    return(data.frame(year = integer(), documents = integer(), references = integer(),
                      price_index = numeric(), median_age = numeric()))
  }
  out <- r[, list(documents = data.table::uniqueN(eid), references = .N,
                  price_index = py_round(100 * sum(age < window) / .N, 1),
                  median_age = py_round(stats::median(age), 1)), keyby = "year"]
  as_result(out)
}

#' @rdname price_index
#' @export
reference_age_distribution <- function(corpus, max_age = 40) {
  check_corpus(corpus)
  r <- reference_ages(corpus)
  if (!nrow(r)) {
    return(data.frame(age = integer(), references = integer(), share = numeric(),
                      cumulative_share = numeric()))
  }
  ages <- as.integer(r$age)
  grid <- 0:as.integer(min(max_age, max(ages)))
  refs <- tabulate(match(ages, grid), length(grid))
  share <- np_round(100 * refs / length(ages), 2)
  data.frame(age = grid, references = refs, share = share,
             cumulative_share = np_round(cumsum(share), 2))
}
