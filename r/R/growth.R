# Growth indicators and sample size.
#
#   CAGR   ((N_end / N_start)^(1/n) - 1) x 100      (n = number of intervals)
#   AGR    (N_t - N_{t-1}) / N_{t-1} x 100
#   RGR    (ln W2 - ln W1) / (T2 - T1), W the cumulative count (Mahapatra, 1985)
#   Dt     ln(2) / RGR
#   Cochran n0 = Z^2 p q / e^2, then n = n0 / (1 + (n0 - 1) / N)
#
# Articles in press are left out of every growth figure: Scopus dates them to
# the next year. Every growth figure runs over the same years (growth_years):
# from the first year of continuous production to the last complete one. A last
# year holding less than a quarter of the year before is not finished; leading
# years cut from the rest by two empty years or more and holding less than 5 %
# of the documents are isolated. The rules read the file, never the calendar.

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

ISOLATED_GAP <- 2L
ISOLATED_SHARE <- 0.05

# The isolated first years: from the start, the years before a run of
# ISOLATED_GAP empty years or more, when they hold less than ISOLATED_SHARE of
# the documents, and that run itself.
isolated_years <- function(per_year) {
  counts <- as.integer(per_year)
  years <- as.integer(names(per_year))
  total <- sum(counts)
  n <- length(counts)
  start <- 1L
  i <- 1L
  out <- integer()
  while (i <= n) {
    if (counts[i] == 0L) {
      j <- i
      while (j <= n && counts[j] == 0L) j <- j + 1L
      if (j <= n && j - i >= ISOLATED_GAP) {
        if (sum(counts[start:(i - 1L)]) < ISOLATED_SHARE * total) {
          out <- c(out, years[start:(j - 1L)])
          start <- j
        } else {
          break
        }
      }
      i <- j
    } else {
      i <- i + 1L
    }
  }
  out
}

# The years every growth figure leaves out: isolated first, partial last.
growth_years <- function(per_year, last_year = NULL) {
  c(isolated_years(per_year), partial_years(per_year, last_year))
}

complete_years <- function(corpus, in_press = FALSE, last_year = NULL) {
  per_year <- docs_per_year(corpus, in_press)
  cut <- growth_years(per_year, last_year)
  if (length(cut)) per_year[!as.integer(names(per_year)) %in% cut] else per_year
}

# What complete_years() leaves out, in words: the articles in press, the
# documents of the isolated first years and of the partial last years. NULL
# when nothing is left out.
left_out_message <- function(corpus, in_press = FALSE, last_year = NULL) {
  per_year <- docs_per_year(corpus, in_press)
  parts <- character()
  if (!in_press) {
    n_press <- sum(docs_per_year(corpus, TRUE)) - sum(per_year)
    if (n_press) parts <- c(parts, sprintf("%d article(s) in press (in_press keeps them)",
                                           as.integer(n_press)))
  }
  lone <- isolated_years(per_year)
  n_lone <- if (length(lone)) sum(per_year[as.character(lone)]) else 0
  if (n_lone) {
    kept <- lone[per_year[as.character(lone)] > 0]
    parts <- c(parts, sprintf("%d document(s) of the isolated year(s) %s, followed by %d empty year(s)",
                              as.integer(n_lone), paste(kept, collapse = ", "),
                              length(lone) - length(kept)))
  }
  cut <- partial_years(per_year, last_year)
  n_cut <- if (length(cut)) sum(per_year[as.character(cut)]) else 0
  if (n_cut) {
    parts <- c(parts, sprintf("%d document(s) of the partial year(s) %s (last_year sets the last complete year)",
                              as.integer(n_cut), paste(cut, collapse = ", ")))
  }
  if (length(parts)) paste0("Left out: ", paste(parts, collapse = "; "), ".") else NULL
}

#' Growth of a corpus
#'
#' `cagr()`: compound annual growth (%) from the first year of continuous
#' production to the last complete one. `agr()`: simple annual growth, year by year.
#' `rgr_doubling_time()`: relative growth rate and doubling time per year.
#' `growth_summary()`: the tiles of the interface, `agr_median` being the
#' figure to quote. `trend_forecast()`: least-squares trend (linear or
#' exponential) and projection. `cochran_sample_size()`: how many documents to
#' read for conclusions that hold for the whole corpus.
#'
#' Articles in press are left out unless `in_press = TRUE`. Every growth
#' figure runs over the same years: the last unfinished years (less than a
#' quarter of the year before, or every year after `last_year`) and the
#' isolated first years (before two empty years or more, under 5 % of the
#' documents) have no rate and are left out of the CAGR, the means and the
#' trend.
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
agr <- function(corpus, in_press = FALSE, last_year = NULL) {
  check_corpus(corpus)
  per_year <- docs_per_year(corpus, in_press)
  if (!length(per_year)) {
    return(data.frame(year = integer(), documents = integer(), agr = numeric(),
                      cumulative = integer()))
  }
  docs <- as.integer(per_year)
  prev <- c(NA, docs[-length(docs)])
  rate <- ifelse(!is.na(prev) & prev > 0, np_round((docs - prev) / prev * 100, 2), NA_real_)
  years <- as.integer(names(per_year))
  rate[years %in% growth_years(per_year, last_year)] <- NA_real_
  data.frame(year = years, documents = docs, agr = rate, cumulative = cumsum(docs))
}

#' @rdname cagr
#' @export
rgr_doubling_time <- function(corpus, in_press = FALSE, last_year = NULL) {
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
  out <- as.integer(names(per_year)) %in% growth_years(per_year, last_year)
  rgr[out] <- NA_real_
  dt[out] <- NA_real_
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
  per_year <- complete_years(corpus, in_press, last_year)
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
    fitted = c(py_round(pmax(fitted, 0), 2),
               py_round(pmax(predict(last + ahead - years[1]), 0), 2)),
    kind = c(rep("observed", length(years)), rep("forecast", horizon)),
    stringsAsFactors = FALSE)
  list(table = table,
       fit = list(model = model, slope = slope_value, slope_label = slope_label,
                  intercept = py_round(a, 3), r2 = py_round(r2, 4), rmse = py_round(rmse, 2),
                  years_used = length(counts), last_year = last,
                  last_year_partial = any(pressed_years >= last),
                  in_press_documents = length(pressed_years)),
       message = left_out_message(corpus, in_press, last_year))
}

#' @rdname cagr
#' @export
growth_summary <- function(corpus, in_press = FALSE, last_year = NULL) {
  check_corpus(corpus)
  a <- agr(corpus, in_press, last_year)
  r <- rgr_doubling_time(corpus, in_press, last_year)
  per_year <- docs_per_year(corpus, in_press)
  left_out <- partial_years(per_year, last_year)
  lone <- isolated_years(per_year)
  if (length(left_out) || length(lone)) {
    a <- a[!a$year %in% c(left_out, lone), ]
    r <- r[!r$year %in% c(left_out, lone), ]
  }
  rates <- a$agr[!is.na(a$agr)]
  rgr <- r$rgr[!is.na(r$rgr)]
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
    isolated_years = lone,
    partial_rule = if (length(left_out)) (if (!is.null(last_year)) "chosen" else "detected") else NULL,
    partial_years_documents = stats::setNames(lapply(left_out, count_of), as.character(left_out)),
    year_before = if (length(left_out)) count_of(left_out[1] - 1) else NULL,
    partial_share = PARTIAL_SHARE,
    last_complete_year = if (nrow(a)) max(a$year) else NULL,
    rgr_mean = if (length(rgr)) py_round(mean(rgr), 4) else NULL,
    # ln 2 over the mean RGR: a mean of the yearly doubling times would leave out
    # the years without growth, whose doubling time is undefined.
    doubling_time_mean = if (length(rgr) && mean(rgr) > 0) py_round(log(2) / mean(rgr), 2) else NULL
  )
}

#' Trend test and laws of growth
#'
#' `trend_test()`: Mann-Kendall test of a monotonic trend in the yearly
#' production (variance corrected for ties, two-sided p-value) and Sen's slope,
#' the median of the slopes between every pair of years. The test assumes
#' independent years; a yearly production is usually autocorrelated, which
#' makes the p-value optimistic. Under five complete years no result is given.
#'
#' `growth_models()`: linear, exponential, logistic and Gompertz laws fitted
#' by least squares to the cumulative number of documents, compared by R² and
#' AIC (`n ln(SSE/n) + 2k`); the lowest AIC is the law to retain. For the two
#' saturating laws, `ceiling` is K, `inflection_year` the year of fastest
#' growth and `inflection_observed` whether it falls inside the years fitted
#' (when it does not, the ceiling is an extrapolation).
#'
#' Both work on the complete years (articles in press, isolated first years
#' and unfinished last years left out, as for [cagr()]).
#'
#' @inheritParams cagr
#' @return A named list.
#' @examples
#' corpus <- example_corpus()
#' trend_test(corpus)$result$trend
#' growth_models(corpus)$models
#' @export
trend_test <- function(corpus, in_press = FALSE, last_year = NULL) {
  check_corpus(corpus)
  per_year <- complete_years(corpus, in_press, last_year)
  n <- length(per_year)
  if (n < 5) return(list(result = NULL, message = "At least five complete years are needed."))
  x <- as.numeric(per_year)
  years <- as.numeric(names(per_year))
  t <- years - years[1]
  pairs <- utils::combn(n, 2)
  i <- pairs[1, ]
  j <- pairs[2, ]
  s <- sum(sign(x[j] - x[i]))
  slope <- stats::median((x[j] - x[i]) / (t[j] - t[i]))
  ties <- as.numeric(table(x))
  ties <- ties[ties > 1]
  var <- (n * (n - 1) * (2 * n + 5) - sum(ties * (ties - 1) * (2 * ties + 5))) / 18
  z <- if (var > 0) (s - sign(s)) / sqrt(var) else 0
  p <- 2 * stats::pnorm(-abs(z))
  trend <- if (p < TREND_ALPHA) (if (s > 0) "increasing" else "decreasing") else "no trend"
  list(result = list(
    first_year = as.integer(years[1]), last_year = as.integer(years[n]), years = n,
    s = as.integer(s), variance = py_round(var, 4), z = py_round(z, 4),
    p_value = py_round(p, 6), tau = py_round(s / (n * (n - 1) / 2), 4),
    trend = trend, alpha = TREND_ALPHA, sen_slope = py_round(slope, 4),
    sen_intercept = py_round(stats::median(x - slope * t), 4)),
    message = NULL)
}

TREND_ALPHA <- 0.05

logistic_curve <- function(x) 1 / (1 + exp(-x))
gompertz_curve <- function(x) exp(-exp(-x))

# Least-squares ceiling K of K g(r (t - t0)) for given r and t0, and the
# residual sum of squares.
curve_profile <- function(t, c, g, r, t0) {
  v <- g(r * (t - t0))
  den <- sum(v * v)
  if (!is.finite(den) || den <= 0) return(c(sse = Inf, k = 0))
  k <- sum(v * c) / den
  sse <- sum((c - k * v)^2)
  c(sse = if (is.finite(sse)) sse else Inf, k = k)
}

# K in closed form, r and t0 by a grid then a pattern search halving its
# steps; the same steps as the Python package, so the same values.
fit_curve <- function(t, c, g, free_t0 = TRUE) {
  span <- if (t[length(t)] > 0) t[length(t)] else 1
  log_rs <- seq(log(0.005), log(5), length.out = 41)
  t0s <- if (free_t0) seq(-span, 3 * span, length.out = 41) else 0
  best <- c(Inf, 0, 0)
  for (lr in log_rs) for (t0 in t0s) {
    sse <- curve_profile(t, c, g, exp(lr), t0)[["sse"]]
    if (sse < best[1]) best <- c(sse, lr, t0)
  }
  step_lr <- log_rs[2] - log_rs[1]
  step_t0 <- if (free_t0) t0s[2] - t0s[1] else 0
  shifts <- -2:2
  for (iter in seq_len(400)) {
    moved <- FALSE
    current <- best
    for (i in shifts) for (j in (if (free_t0) shifts else 0)) {
      if (i == 0 && j == 0) next
      lr <- current[2] + i * step_lr
      t0 <- current[3] + j * step_t0
      sse <- curve_profile(t, c, g, exp(lr), t0)[["sse"]]
      if (sse < best[1]) {
        best <- c(sse, lr, t0)
        moved <- TRUE
      }
    }
    if (!moved) {
      step_lr <- step_lr / 2
      step_t0 <- step_t0 / 2
      if (step_lr < 1e-10 && step_t0 < 1e-8 * span) break
    }
  }
  p <- curve_profile(t, c, g, exp(best[2]), best[3])
  list(k = p[["k"]], r = exp(best[2]), t0 = best[3], sse = p[["sse"]])
}

#' @rdname trend_test
#' @export
growth_models <- function(corpus, in_press = FALSE, last_year = NULL) {
  check_corpus(corpus)
  per_year <- complete_years(corpus, in_press, last_year)
  models <- c(linear = 2L, exponential = 2L, logistic = 3L, gompertz = 3L)
  if (length(per_year) < 5) {
    return(list(models = data.frame(model = character(), parameters = integer(),
                                    r2 = numeric(), aic = numeric(), delta_aic = numeric(),
                                    rate = numeric(), ceiling = numeric(),
                                    inflection_year = numeric(),
                                    inflection_observed = logical(),
                                    peak_rate = numeric(), best = logical()),
                table = data.frame(), best = NULL,
                message = "At least five complete years are needed."))
  }
  years <- as.numeric(names(per_year))
  c <- cumsum(as.numeric(per_year))
  t <- years - years[1]
  n <- length(c)
  span <- t[n]
  ss_tot <- sum((c - mean(c))^2)
  fitted <- list()
  rows <- lapply(names(models), function(name) {
    ceiling <- inflection <- peak <- NA_real_
    observed <- NA
    if (name == "linear") {
      f <- fit_line(t, c)
      fit <- f[["intercept"]] + f[["slope"]] * t
      rate <- f[["slope"]]
    } else if (name == "exponential") {
      p <- fit_curve(t, c, exp, free_t0 = FALSE)
      fit <- p$k * exp(p$r * t)
      rate <- p$r
    } else {
      g <- if (name == "logistic") logistic_curve else gompertz_curve
      p <- fit_curve(t, c, g)
      fit <- p$k * g(p$r * (t - p$t0))
      rate <- p$r
      ceiling <- p$k
      inflection <- years[1] + p$t0
      observed <- p$t0 >= 0 && p$t0 <= span
      peak <- p$k * p$r / (if (name == "logistic") 4 else exp(1))
    }
    fitted[[name]] <<- fit
    sse <- sum((c - fit)^2)
    data.frame(model = name, parameters = models[[name]],
               r2 = if (ss_tot > 0) py_round(1 - sse / ss_tot, 6) else NA_real_,
               aic = n * log(max(sse, 1e-12) / n) + 2 * models[[name]],
               rate = py_round(rate, 6), ceiling = py_round(ceiling, 2),
               inflection_year = py_round(inflection, 2),
               inflection_observed = observed, peak_rate = py_round(peak, 2),
               stringsAsFactors = FALSE)
  })
  out <- do.call(rbind, rows)
  best_aic <- min(out$aic)
  best <- out$model[which(out$aic == best_aic)[1]]
  out$delta_aic <- py_round(out$aic - best_aic, 4)
  out$aic <- py_round(out$aic, 4)
  out$best <- out$model == best
  out <- out[c("model", "parameters", "r2", "aic", "delta_aic", "rate", "ceiling",
               "inflection_year", "inflection_observed", "peak_rate", "best")]
  table <- data.frame(year = as.integer(years), documents = as.integer(per_year),
                      cumulative = as.integer(c))
  for (name in names(models)) table[[name]] <- py_round(fitted[[name]], 2)
  list(models = out, table = table, best = best,
       message = left_out_message(corpus, in_press, last_year))
}
