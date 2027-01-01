# Bibliometric laws: Lotka, Bradford, Zipf. Each function returns the
# observed data and the theoretical fit, to judge whether the law holds.

# y = C x^(-b) by least squares on the logarithms, with its R^2.
fit_power_law <- function(x, y) {
  mask <- x > 0 & y > 0
  if (sum(mask) < 2) return(list(exponent = NaN, constant = NaN, r2 = NaN))
  lx <- log10(x[mask])
  ly <- log10(y[mask])
  f <- fit_line(lx, ly)
  predicted <- f[["slope"]] * lx + f[["intercept"]]
  ss_res <- sum((ly - predicted)^2)
  ss_tot <- sum((ly - mean(ly))^2)
  list(exponent = -f[["slope"]], constant = 10^f[["intercept"]],
       r2 = if (ss_tot > 0) 1 - ss_res / ss_tot else NaN)
}

# Zipf's exponent by maximum likelihood over the ranks 1..N (Clauset, Shalizi
# & Newman, 2009), found by bisection on the derivative of the likelihood.
fit_zipf <- function(frequencies) {
  f <- as.numeric(frequencies)
  f <- f[f > 0]
  nan <- list(exponent = NaN, constant = NaN, r2 = NaN, ks_statistic = NaN,
              log_likelihood = NaN, method = "maximum likelihood")
  if (length(f) < 2) return(nan)
  f <- sort(f, decreasing = TRUE)
  ranks <- seq_along(f)
  logs <- log(ranks)
  total <- sum(f)
  weighted <- sum(f * logs)
  slope <- function(e) {
    w <- ranks^(-e)
    -weighted + total * sum(w * logs) / sum(w)
  }
  lo <- 1e-6
  hi <- 10
  if (slope(lo) <= 0) return(nan)
  for (i in 1:200) {
    mid <- (lo + hi) / 2
    if (slope(mid) > 0) lo <- mid else hi <- mid
    if (hi - lo < 1e-10) break
  }
  e <- (lo + hi) / 2
  harmonic <- sum(ranks^(-e))
  fitted <- total * ranks^(-e) / harmonic
  ly <- log10(f)
  lf <- log10(fitted)
  ss_tot <- sum((ly - mean(ly))^2)
  r2 <- if (ss_tot > 0) 1 - sum((ly - lf)^2) / ss_tot else NaN
  ks <- max(abs(cumsum(f) / total - cumsum(fitted) / total))
  list(exponent = e, constant = total / harmonic, r2 = r2, ks_statistic = py_round(ks, 4),
       log_likelihood = -e * weighted - total * log(harmonic), method = "maximum likelihood")
}

# zeta(a), truncated and completed by the Euler-Maclaurin term.
zeta_fn <- function(a, terms = 2000) {
  if (!is.finite(a) || a <= 1) return(NaN)
  n <- seq_len(terms)
  sum(n^(-a)) + terms^(1 - a) / (a - 1) - 0.5 * terms^(-a)
}

MLE_TERMS <- 200000

# Lotka exponent by maximum likelihood (discrete zeta distribution): the
# equation E[ln x] = observed mean of ln x solved by bisection.
lotka_mle <- function(values, lo = 1.01, hi = 6, iterations = 60) {
  v <- as.numeric(values)
  v <- v[!is.na(v) & v >= 1]
  if (!length(v)) return(NaN)
  target <- mean(log(v))
  grid <- seq_len(MLE_TERMS)
  log_grid <- log(grid)
  for (i in seq_len(iterations)) {
    mid <- 0.5 * (lo + hi)
    w <- grid^(-mid)
    if (sum(log_grid * w) / sum(w) > target) lo <- mid else hi <- mid
  }
  0.5 * (lo + hi)
}

#' Kolmogorov-Smirnov test of a productivity distribution
#'
#' Compares the cumulative distributions of observed and theoretical shares
#' per level: `d` is their largest gap, the critical value at 5 % is
#' `1.36 / sqrt(N)` with N the number of authors (Pao, 1985).
#'
#' @param observed,theoretical Shares per productivity level.
#' @param sample_size The number of observations (authors).
#' @return A named list: d, p_value, critical_5pct, follows_lotka.
#' @examples
#' kolmogorov_smirnov(c(0.62, 0.17, 0.08, 0.05, 0.08), c(0.61, 0.15, 0.07, 0.04, 0.13),
#'                    sample_size = 200)
#' @export
kolmogorov_smirnov <- function(observed, theoretical, sample_size = NULL) {
  obs <- as.numeric(observed)
  theo <- as.numeric(theoretical)
  if (!length(obs) || !all(is.finite(theo))) {
    return(list(d = NULL, p_value = NULL, critical_5pct = NULL, follows_lotka = NULL))
  }
  n <- if (!is.null(sample_size) && sample_size) as.integer(sample_size) else length(obs)
  d <- max(abs(cumsum(obs) - cumsum(theo)))
  critical <- 1.36 / sqrt(n)
  t <- sqrt(n) * d
  p <- if (t <= 0) 1 else {
    k <- 1:100
    min(1, max(0, 2 * sum((-1)^(k - 1) * exp(-2 * k^2 * t^2))))
  }
  list(d = py_round(d, 4), p_value = py_round(p, 4), critical_5pct = py_round(critical, 4),
       follows_lotka = d <= critical)
}

# Parametric bootstrap of the fitted law (Clauset, Shalizi & Newman, 2009),
# with the Park-Miller "minimal standard" generator: the same draws as Python.
LCG_A <- 16807
LCG_M <- 2147483647
LCG_BLOCK <- 1024L
BOOT_TERMS <- 20000
BOOT_ITERATIONS <- 40L

# x * y mod LCG_M, exact in doubles: y is split in 16-bit halves.
lcg_mulmod <- function(x, y) {
  hi <- y %/% 65536
  lo <- y %% 65536
  ((x * hi) %% LCG_M * 65536 + x * lo) %% LCG_M
}

# n draws in (0, 1): x_k = seed * A^k mod M, k = 1..n, by blocks.
lcg_uniforms <- function(n, seed) {
  powers <- numeric(LCG_BLOCK)
  p <- 1
  for (i in seq_len(LCG_BLOCK)) {
    p <- (p * LCG_A) %% LCG_M
    powers[i] <- p
  }
  x <- seed %% LCG_M
  if (x == 0) x <- 1
  blocks <- ceiling(n / LCG_BLOCK)
  out <- numeric(blocks * LCG_BLOCK)
  for (b in seq_len(blocks)) {
    out[(b - 1L) * LCG_BLOCK + seq_len(LCG_BLOCK)] <- lcg_mulmod(x, powers)
    x <- lcg_mulmod(x, powers[LCG_BLOCK])
  }
  out[seq_len(n)] / LCG_M
}

# Largest gap between the cumulative shares of `values` and those of C/x^a.
ks_gap <- function(values, exponent) {
  zeta_a <- zeta_fn(exponent)
  if (!is.finite(zeta_a) || zeta_a <= 0) return(NaN)
  top <- max(values)
  observed <- tabulate(as.integer(values), nbins = top) / length(values)
  grid <- seq_len(top)
  max(abs(cumsum(observed) - cumsum(grid^(-exponent) / zeta_a)))
}

boot_mle <- function(values, grid, log_grid) {
  target <- mean(log(values))
  lo <- 1.01
  hi <- 6
  for (i in seq_len(BOOT_ITERATIONS)) {
    mid <- 0.5 * (lo + hi)
    w <- grid^(-mid)
    if (sum(log_grid * w) / sum(w) > target) lo <- mid else hi <- mid
  }
  0.5 * (lo + hi)
}

# p-value of the fitted law by parametric bootstrap: the share of samples of
# the fitted law, each refitted, whose gap is at least the observed one.
lotka_bootstrap <- function(per_author, exponent, n_boot = 500, seed = 1) {
  values <- as.numeric(per_author)
  if (n_boot <= 0 || !length(values) || !is.finite(exponent)) return(NULL)
  d_obs <- ks_gap(values, exponent)
  if (!is.finite(d_obs)) return(NULL)
  terms <- BOOT_TERMS
  if (exponent > 1) {
    tail <- (1e-9 * (exponent - 1))^(1 / (1 - exponent))
    terms <- min(BOOT_TERMS, max(1000, ceiling(tail)))
  }
  grid <- seq_len(terms)
  log_grid <- log(grid)
  w <- grid^(-exponent)
  cdf <- cumsum(w / sum(w))
  n <- length(values)
  u <- lcg_uniforms(n * n_boot, seed)
  hits <- 0L
  for (b in seq_len(n_boot)) {
    draws <- findInterval(u[(b - 1) * n + seq_len(n)], cdf) + 1L
    sample <- as.numeric(pmin(draws, terms))
    if (ks_gap(sample, boot_mle(sample, grid, log_grid)) >= d_obs) hits <- hits + 1L
  }
  hits / n_boot
}

#' Bibliometric laws
#'
#' `lotka()`: how many authors published x documents each, with the observed
#' share, the fitted law (exponent by maximum likelihood, constant 1/zeta(a))
#' and strict Lotka (exponent 2), and a Kolmogorov-Smirnov test of each.
#' `bradford()`: sources ranked by productivity and split into zones holding
#' the same number of documents; the multiplier is the mean ratio of sources
#' between successive zones. `zipf()`: keyword frequency against rank, with
#' the exponent by maximum likelihood fitted on the whole distribution.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param n_boot Samples of the parametric bootstrap that tests the fitted law
#'   (`p_value_bootstrap`, which `follows_lotka` then reads); 0 for none.
#' @param seed Seed of the bootstrap draws (the same draws as the Python package).
#' @param zones Bradford zones.
#' @param n Rows of the Zipf table shown; the fit always covers all.
#' @param kind Keywords read: "author".
#' @return A named list holding tables and fits.
#' @examples
#' corpus <- example_corpus()
#' str(lotka(corpus), max.level = 1)
#' bradford(corpus)
#' @export
lotka <- function(corpus, n_boot = 500, seed = 1) {
  check_corpus(corpus)
  a <- corpus$authors
  a <- a[nonblank(a$name)]
  if (!nrow(a)) {
    return(list(table = data.frame(documents_written = integer(), n_authors = integer(),
                                   share_observed = numeric(), share_lotka = numeric()),
                fit = fit_power_law(numeric(), numeric())))
  }
  a <- data.table::copy(a)
  a[, key := person_key(a)]
  a <- a[!duplicated(a[, c("key", "eid")])]
  per_author <- a[, .N, keyby = "key"]$N
  dist <- table(per_author)
  x <- as.numeric(names(dist))
  y <- as.numeric(dist)
  total_authors <- as.integer(sum(y))
  observed <- y / total_authors
  zeta2 <- pi^2 / 6
  share_lotka <- (1 / x^2) / zeta2
  ols <- fit_power_law(x, y)
  exponent <- lotka_mle(per_author)
  zeta_a <- zeta_fn(exponent)
  if (is.finite(zeta_a) && zeta_a > 0) {
    constant <- 1 / zeta_a
    share_fitted <- constant * x^(-exponent)
  } else {
    constant <- NaN
    share_fitted <- rep(NaN, length(x))
  }
  table <- data.frame(documents_written = as.integer(x), n_authors = as.integer(y),
                      share_observed = np_round(observed, 4),
                      share_fitted = np_round(share_fitted, 4),
                      share_lotka = np_round(share_lotka, 4))
  grid <- seq_len(max(x))
  observed_grid <- rep(0, length(grid))
  observed_grid[x] <- observed
  fitted_grid <- if (is.finite(constant)) constant * grid^(-exponent) else rep(NaN, length(grid))
  lotka_grid <- (1 / grid^2) / zeta2
  ks <- kolmogorov_smirnov(observed_grid, fitted_grid, total_authors)
  p_boot <- lotka_bootstrap(per_author, exponent, n_boot, seed)
  ks["p_value_bootstrap"] <- list(if (is.null(p_boot)) NULL else py_round(p_boot, 4))
  ks$n_boot <- if (is.null(p_boot)) 0L else as.integer(n_boot)
  if (!is.null(p_boot)) ks$follows_lotka <- p_boot >= 0.05
  list(table = table,
       fit = list(exponent = exponent, constant = constant, r2 = ols$r2,
                  exponent_ols = ols$exponent),
       total_authors = total_authors,
       ks_test = ks,
       ks_test_strict = kolmogorov_smirnov(observed_grid, lotka_grid, total_authors))
}

#' @rdname lotka
#' @export
bradford <- function(corpus, zones = 3) {
  check_corpus(corpus)
  d <- corpus$documents
  d <- d[nonblank(d$source)]
  if (!nrow(d)) {
    return(list(table = data.frame(rank = integer(), source = character(), documents = integer(),
                                   cumulative = integer(), zone = integer()),
                zones = data.frame(zone = integer(), sources = integer(), documents = integer()),
                multiplier = NaN))
  }
  counts <- d[, list(documents = data.table::uniqueN(eid)), keyby = "source"]
  counts <- counts[py_order(-documents)]
  counts[, rank := seq_len(.N)]
  counts[, cumulative := cumsum(documents)]
  total <- sum(counts$documents)
  # A source belongs to the zone it is filling, not the one it overflows into.
  target <- total / zones
  zone <- 1L
  acc <- 0
  assigned <- integer(nrow(counts))
  for (i in seq_len(nrow(counts))) {
    assigned[i] <- zone
    acc <- acc + counts$documents[i]
    # `while`: a journal can fill two zones at once.
    while (zone < zones && acc >= target * zone) zone <- zone + 1L
  }
  counts[, zone := assigned]
  summary <- counts[, list(sources = .N, documents = sum(documents)), keyby = "zone"]
  # A zone filled by the journal before it is listed with no source, not left out.
  summary <- summary[data.table::data.table(zone = seq_len(zones)), on = "zone"]
  summary[is.na(sources), `:=`(sources = 0L, documents = 0L)]
  s <- summary$sources
  both <- if (length(s) > 1) s[-length(s)] > 0 & s[-1] > 0 else logical()
  ratios <- s[-1][both] / s[-length(s)][both]
  multiplier <- if (length(ratios)) mean(ratios) else NaN
  list(table = as_result(counts[, c("rank", "source", "documents", "cumulative", "zone")]),
       zones = as_result(summary), multiplier = py_round(multiplier, 2),
       total_documents = as.integer(total), total_sources = nrow(counts))
}

#' @rdname lotka
#' @export
zipf <- function(corpus, n = 100, kind = "author") {
  check_corpus(corpus)
  k <- keyword_table(corpus$keywords, kind)
  k <- k[!is.na(k$keyword)]
  if (!nrow(k)) {
    return(list(table = data.frame(rank = integer(), keyword = character(), frequency = integer(),
                                   predicted = numeric()),
                fit = fit_zipf(numeric())))
  }
  k <- data.table::copy(k)
  k[, norm := py_lower(py_strip(keyword))]
  counts <- k[, list(keyword = mode_first(keyword), frequency = data.table::uniqueN(eid)),
              keyby = "norm"]
  counts <- counts[py_order(-frequency)]
  counts[, rank := seq_len(.N)]
  fit <- fit_zipf(counts$frequency)
  out <- if (!is.null(n) && n != 0) utils::head(counts, n) else counts
  out <- data.table::copy(out)
  out[, predicted := if (!is.nan(fit$exponent)) np_round(fit$constant * rank^(-fit$exponent), 2) else NaN]
  list(table = as_result(out[, c("rank", "keyword", "frequency", "predicted")]),
       fit = fit, total_keywords = nrow(counts))
}
