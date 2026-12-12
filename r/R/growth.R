# Growth indicators and sample size.
#
#   CAGR   ((N_end / N_start)^(1/n) - 1) x 100      (n = number of intervals)
#   AGR    (N_t - N_{t-1}) / N_{t-1} x 100
#   RGR    (ln W2 - ln W1) / (T2 - T1), W the cumulative count (Mahapatra, 1985)
#   Dt     ln(2) / RGR
#   Cochran n0 = Z^2 p q / e^2, then n = n0 / (1 + (n0 - 1) / N)
#
# Articles in press are left out of every growth figure: Scopus dates them to
# the next year. The CAGR ends on the last complete year: a last year holding
# less than a quarter of the year before is not finished. The rule reads the
# file, never the calendar.

PARTIAL_SHARE <- 0.25

is_in_press <- function(documents) {
  s <- documents$stage
  if (is.null(s)) return(rep(FALSE, nrow(documents)))
  s[is.na(s)] <- ""
  grepl("press", py_lower(s), fixed = TRUE)
}

in_press_count <- function(corpus) sum(is_in_press(corpus$documents))

# Documents per year with no gap, as a named integer vector (names = years).
docs_per_year <- function(corpus, include_in_press = FALSE) {
  d <- corpus$documents
  if (!include_in_press) d <- d[!is_in_press(d)]
  y <- d$year[!is.na(d$year)]
  if (!length(y)) return(stats::setNames(integer(), character()))
  span <- seq(min(y), max(y))
  stats::setNames(tabulate(match(y, span), length(span)), span)
}

partial_years <- function(per_year, last_year = NULL) {
  years <- as.integer(names(per_year))
  if (!is.null(last_year)) return(years[years > as.integer(last_year)])
  out <- integer()
  counts <- per_year
  while (length(counts) >= 3 && counts[length(counts)] < PARTIAL_SHARE * counts[length(counts) - 1]) {
    out <- c(as.integer(names(counts)[length(counts)]), out)
    counts <- counts[-length(counts)]
  }
  out
}

complete_years <- function(corpus, in_press = FALSE, last_year = NULL) {
  per_year <- docs_per_year(corpus, in_press)
  cut <- partial_years(per_year, last_year)
  if (length(cut)) per_year[!as.integer(names(per_year)) %in% cut] else per_year
}

#' Growth of a corpus
#'
#' `cagr()`: compound annual growth (%) from the first year to the last
#' complete one. `agr()`: simple annual growth, year by year.
#' `rgr_doubling_time()`: relative growth rate and doubling time per year.
#' `growth_summary()`: the tiles of the interface, `agr_median` being the
#' figure to quote. `trend_forecast()`: least-squares trend (linear or
#' exponential) and projection. `cochran_sample_size()`: how many documents to
#' read for conclusions that hold for the whole corpus.
#'
#' Articles in press are left out unless `in_press = TRUE`; the last
#' unfinished years (less than a quarter of the year before) are left out of
#' the CAGR and the means, or every year after `last_year`.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param in_press Count the articles in press.
#' @param last_year The last complete year, chosen by the user.
#' @param horizon Years projected.
#' @param model "linear" or "exponential".
#' @param confidence,margin,proportion Cochran's parameters.
#' @return A number, a data frame or a named list.
#' @examples
#' corpus <- example_corpus()
#' cagr(corpus)
#' growth_summary(corpus)
#' cochran_sample_size(corpus)
#' @export
cagr <- function(corpus, in_press = FALSE, last_year = NULL) {
  check_corpus(corpus)
  per_year <- complete_years(corpus, in_press, last_year)
  if (length(per_year) < 2) return(NULL)
  first <- per_year[[1]]
  last <- per_year[[length(per_year)]]
  n <- length(per_year) - 1
  if (first <= 0 || n <= 0) return(NULL)
  py_round(((last / first)^(1 / n) - 1) * 100, 2)
}

#' @rdname cagr
#' @export
agr <- function(corpus, in_press = FALSE) {
  check_corpus(corpus)
  per_year <- docs_per_year(corpus, in_press)
  if (!length(per_year)) {
    return(data.frame(year = integer(), documents = integer(), agr = numeric(),
                      cumulative = integer()))
  }
  docs <- as.integer(per_year)
  prev <- c(NA, docs[-length(docs)])
  data.frame(year = as.integer(names(per_year)), documents = docs,
             agr = ifelse(!is.na(prev) & prev > 0, np_round((docs - prev) / prev * 100, 2), NA_real_),
             cumulative = cumsum(docs))
}

#' @rdname cagr
#' @export
rgr_doubling_time <- function(corpus, in_press = FALSE) {
  check_corpus(corpus)
  per_year <- docs_per_year(corpus, in_press)
  if (!length(per_year)) {
    return(data.frame(year = integer(), documents = integer(), cumulative = integer(),
                      ln_cumulative = numeric(), rgr = numeric(), doubling_time = numeric()))
  }
  docs <- as.integer(per_year)
  cum <- cumsum(docs)
  ln <- ifelse(cum > 0, log(pmax(cum, 1)), NA_real_)
  rgr <- ln - c(NA, ln[-length(ln)])
  dt <- ifelse(!is.na(rgr) & rgr > 0, log(2) / rgr, NA_real_)
  data.frame(year = as.integer(names(per_year)), documents = docs, cumulative = cum,
             ln_cumulative = np_round(ln, 4), rgr = np_round(rgr, 4),
             doubling_time = np_round(dt, 2))
}

Z_TABLE <- c("0.8" = 1.2816, "0.85" = 1.4395, "0.9" = 1.6449, "0.95" = 1.9600,
             "0.98" = 2.3263, "0.99" = 2.5758)

z_score <- function(confidence) {
  keys <- as.numeric(names(Z_TABLE))
  hit <- which(abs(confidence - keys) < 1e-9)
  if (length(hit)) return(unname(Z_TABLE[hit[1]]))
  # Abramowitz & Stegun (26.2.23), error < 4.5e-4.
  p <- 1 - (1 - confidence) / 2
  t <- if (p > 0.5) sqrt(-2 * log(1 - p)) else sqrt(-2 * log(p))
  num <- 2.515517 + 0.802853 * t + 0.010328 * t * t
  den <- 1 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t^3
  abs(t - num / den)
}

#' @rdname cagr
#' @export
cochran_sample_size <- function(corpus, confidence = 0.95, margin = 0.05, proportion = 0.5) {
  check_corpus(corpus)
  n_pop <- nrow(corpus$documents)
  z <- z_score(confidence)
  p <- as.numeric(proportion)
  q <- 1 - p
  n0 <- z^2 * p * q / margin^2
  n <- if (n_pop > 0) n0 / (1 + (n0 - 1) / n_pop) else n0
  required <- if (n_pop) as.integer(ceiling(min(n, n_pop))) else 0L
  list(population = n_pop, confidence = confidence, margin_of_error = margin,
       proportion = p, z_score = py_round(z, 4),
       sample_size_infinite = as.integer(ceiling(n0)), sample_size = required,
       sampling_fraction = if (n_pop) py_round(100 * required / n_pop, 1) else 0)
}

# Least squares line: slope and intercept.
fit_line <- function(x, y) {
  b <- sum((x - mean(x)) * (y - mean(y))) / sum((x - mean(x))^2)
  c(slope = b, intercept = mean(y) - b * mean(x))
}

#' @rdname cagr
#' @export
trend_forecast <- function(corpus, horizon = 5, model = "linear", in_press = FALSE,
                           last_year = NULL) {
  check_corpus(corpus)
  per_year <- docs_per_year(corpus, in_press)
  if (!is.null(last_year)) per_year <- per_year[as.integer(names(per_year)) <= as.integer(last_year)]
  empty <- data.frame(year = integer(), documents = integer(), fitted = numeric(),
                      kind = character())
  if (length(per_year) < 3) {
    return(list(table = empty, fit = NULL, message = "At least three years are needed."))
  }
  years <- as.numeric(names(per_year))
  counts <- as.numeric(per_year)
  t <- years - years[1]
  if (identical(model, "exponential")) {
    mask <- counts > 0
    if (sum(mask) < 3) {
      return(list(table = empty, fit = NULL,
                  message = "Too many empty years for an exponential fit."))
    }
    f <- fit_line(t[mask], log(counts[mask]))
    b <- f[["slope"]]
    a <- f[["intercept"]]
    predict <- function(x) exp(a) * exp(b * x)
    slope_label <- "annual growth factor"
    slope_value <- py_round(exp(b), 4)
  } else {
    f <- fit_line(t, counts)
    b <- f[["slope"]]
    a <- f[["intercept"]]
    predict <- function(x) a + b * x
    slope_label <- "additional documents per year"
    slope_value <- py_round(b, 3)
  }
  fitted <- predict(t)
  ss_res <- sum((counts - fitted)^2)
  ss_tot <- sum((counts - mean(counts))^2)
  r2 <- if (ss_tot > 0) 1 - ss_res / ss_tot else NaN
  rmse <- sqrt(ss_res / max(length(counts) - 2, 1))
  last <- as.integer(years[length(years)])
  d <- corpus$documents
  pressed_years <- d$year[is_in_press(d)]
  pressed_years <- pressed_years[!is.na(pressed_years)]
  ahead <- seq_len(horizon)
  table <- data.frame(
    year = c(as.integer(years), last + ahead),
    documents = c(as.integer(counts), rep(NA_integer_, horizon)),
    fitted = c(py_round(fitted, 2),
               py_round(pmax(predict(last + ahead - years[1]), 0), 2)),
    kind = c(rep("observed", length(years)), rep("forecast", horizon)),
    stringsAsFactors = FALSE)
  list(table = table,
       fit = list(model = model, slope = slope_value, slope_label = slope_label,
                  intercept = py_round(a, 3), r2 = py_round(r2, 4), rmse = py_round(rmse, 2),
                  years_used = length(counts), last_year = last,
                  last_year_partial = any(pressed_years >= last) ||
                    last %in% partial_years(per_year),
                  in_press_documents = length(pressed_years)))
}

#' @rdname cagr
#' @export
growth_summary <- function(corpus, in_press = FALSE, last_year = NULL) {
  check_corpus(corpus)
  a <- agr(corpus, in_press)
  r <- rgr_doubling_time(corpus, in_press)
  per_year <- docs_per_year(corpus, in_press)
  left_out <- partial_years(per_year, last_year)
  if (length(left_out)) {
    a <- a[!a$year %in% left_out, ]
    r <- r[!r$year %in% left_out, ]
  }
  rates <- a$agr[!is.na(a$agr)]
  rgr <- r$rgr[!is.na(r$rgr)]
  dt <- r$doubling_time[!is.na(r$doubling_time)]
  count_of <- function(y) {
    v <- per_year[as.character(y)]
    if (is.na(v)) 0L else as.integer(v)
  }
  list(
    cagr = cagr(corpus, in_press, last_year),
    agr_median = if (length(rates)) py_round(stats::median(rates), 2) else NULL,
    agr_mean = if (length(rates)) py_round(mean(rates), 2) else NULL,
    in_press_excluded = if (in_press) 0L else in_press_count(corpus),
    partial_years = left_out,
    partial_rule = if (length(left_out)) (if (!is.null(last_year)) "chosen" else "detected") else NULL,
    partial_years_documents = stats::setNames(lapply(left_out, count_of), as.character(left_out)),
    year_before = if (length(left_out)) count_of(left_out[1] - 1) else NULL,
    partial_share = PARTIAL_SHARE,
    last_complete_year = if (nrow(a)) max(a$year) else NULL,
    rgr_mean = if (length(rgr)) py_round(mean(rgr), 4) else NULL,
    doubling_time_mean = if (length(dt)) py_round(mean(dt), 2) else NULL
  )
}
