# Concentration of production: Gini, Lorenz curve, ratios.

CONCENTRATION_UNITS <- c("authors", "institutions", "countries", "sources", "cities")

#' Concentration of production
#'
#' `gini()`: 0 when every entity produces the same, 1 when one produces
#' everything; zero values count. `lorenz()`: the curve the Gini summarises.
#' `concentration()`: Gini, CR4, CR10 and the share of the 10 % most active,
#' for one dimension. `concentration_summary()`: every dimension side by side.
#'
#' @param values Production of each entity.
#' @param points Points of the sampled Lorenz curve.
#' @param corpus A `bibliominer_corpus`.
#' @param unit Among "authors", "institutions", "countries", "sources", "cities".
#' @return A number, a data frame or a named list.
#' @examples
#' corpus <- example_corpus()
#' gini(c(1, 1, 2, 10, 40))
#' head(lorenz(c(1, 1, 2, 10, 40)))
#' concentration_summary(corpus)
#' @export
gini <- function(values) {
  x <- as.numeric(values)
  x <- sort(x[!is.na(x) & x >= 0])
  n <- length(x)
  if (!n) return(NULL)
  total <- sum(x)
  if (total <= 0) return(0)
  py_round(2 * sum(seq_len(n) * x) / (n * total) - (n + 1) / n, 4)
}

#' @rdname gini
#' @export
lorenz <- function(values, points = 40) {
  x <- as.numeric(values)
  x <- sort(x[!is.na(x) & x >= 0])
  if (!length(x) || sum(x) <= 0) {
    return(data.frame(population_share = c(0, 100), value_share = c(0, 100)))
  }
  cum <- c(0, cumsum(x) / sum(x))
  pop <- seq(0, 1, length.out = length(x) + 1)
  if (length(pop) > points) {
    keep <- unique(as.integer(seq(0, length(pop) - 1, length.out = points))) + 1L
    pop <- pop[keep]
    cum <- cum[keep]
  }
  data.frame(population_share = np_round(100 * pop, 2), value_share = np_round(100 * cum, 2))
}

# Documents per entity, for the requested unit; attribute `documents`: the distinct documents.
unit_series <- function(corpus, unit) {
  with_docs <- function(n, eid) structure(n, documents = data.table::uniqueN(eid))
  if (unit == "authors") {
    a <- corpus$authors
    a <- a[nonblank(a$name)]
    if (!nrow(a)) return(integer())
    a <- data.table::copy(a)
    a[, key := person_key(a)]
    a <- a[!duplicated(a[, c("key", "eid")])]
    return(with_docs(a[, .N, by = "key"]$N, a$eid))
  }
  if (unit == "sources") {
    d <- corpus$documents
    d <- d[!is.na(d$eid) & nonblank(d$source)]
    return(with_docs(d[, list(n = data.table::uniqueN(eid)), by = "source"]$n, d$eid))
  }
  frame <- switch(unit,
    institutions = {
      f <- org_frame(corpus, "parent")
      data.table::data.table(eid = f$eid, v = f$org)
    },
    countries = data.table::data.table(eid = corpus$affiliations$eid, v = corpus$affiliations$country),
    cities = data.table::data.table(eid = corpus$affiliations$eid, v = corpus$affiliations$city),
    NULL)
  if (is.null(frame)) return(integer())
  frame <- frame[!is.na(eid) & nonblank(v)]
  if (!nrow(frame)) return(integer())
  with_docs(unique(frame)[, list(n = data.table::uniqueN(eid)), by = "v"]$n, frame$eid)
}

#' @rdname gini
#' @export
concentration <- function(corpus, unit = "authors") {
  check_corpus(corpus)
  s <- unit_series(corpus, unit)
  empty <- list(unit = unit, entities = 0L, documents = 0L, assignments = 0L, gini = NULL,
                cr4 = NULL,
                cr10 = NULL, top_share_10pct = NULL, top_share_20pct = NULL,
                entities_for_80pct = NULL, hhi = NULL, hhi_equivalent = NULL,
                lorenz = lorenz(numeric()))
  if (!length(s)) return(empty)
  values <- sort(as.numeric(s), decreasing = TRUE)
  total <- sum(values)
  if (total <= 0) return(empty)
  n <- length(values)
  top10 <- max(1L, as.integer(round(0.1 * n)))
  top20 <- max(1L, as.integer(round(0.2 * n)))
  hhi <- sum((values / total)^2)
  reach <- which(cumsum(values) >= 0.8 * total)[1]
  # Distinct documents; `assignments` counts each entity of a document (three authors: three).
  list(unit = unit, entities = n, documents = as.integer(attr(s, "documents")),
       assignments = as.integer(total), gini = gini(values),
       cr4 = np_round(100 * sum(utils::head(values, 4)) / total, 1),
       cr10 = np_round(100 * sum(utils::head(values, 10)) / total, 1),
       top_share_10pct = np_round(100 * sum(utils::head(values, top10)) / total, 1),
       top_share_20pct = np_round(100 * sum(utils::head(values, top20)) / total, 1),
       entities_for_80pct = np_round(100 * reach / n, 1),
       hhi = np_round(hhi, 4), hhi_equivalent = np_round(1 / hhi, 2),
       lorenz = lorenz(values))
}

#' @rdname gini
#' @export
concentration_summary <- function(corpus) {
  check_corpus(corpus)
  rows <- lapply(CONCENTRATION_UNITS, function(u) {
    r <- concentration(corpus, u)
    na <- function(v) if (is.null(v)) NA_real_ else v
    data.frame(unit = u, entities = r$entities, documents = r$documents,
               assignments = r$assignments, gini = na(r$gini),
               cr4 = na(r$cr4), cr10 = na(r$cr10), top_share_10pct = na(r$top_share_10pct),
               top_share_20pct = na(r$top_share_20pct),
               entities_for_80pct = na(r$entities_for_80pct), hhi = na(r$hhi),
               hhi_equivalent = na(r$hhi_equivalent), stringsAsFactors = FALSE)
  })
  as_result(do.call(rbind, rows))
}
