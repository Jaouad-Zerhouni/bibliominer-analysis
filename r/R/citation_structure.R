# The shape of the local citation network: late recognition, disruption, the
# main path, all three on the citations between the documents of the corpus
# (a Scopus export gives each document's total citations, not when they came
# in nor who cited it).

# A sleeping beauty sleeps this many years at least before its awakening.
BEAUTY_MIN_SLEEP <- 3L

#' Sleeping beauties, disruption and main path
#'
#' Three readings of the citations between the documents of the corpus
#' ([citation_pairs()]).
#'
#' `sleeping_beauties()`: the beauty coefficient of Ke et al. (2015). With
#' `c_t` the local citations received `t` years after publication and `t_m`
#' the year of the peak, `B = sum over t = 0..t_m of ((c_tm - c_0) / t_m * t +
#' c_0 - c_t) / max(1, c_t)`: a long sleep then a sudden peak gives a high B.
#' The awakening year is the one farthest below the line from `c_0` to the
#' peak. Only documents with `min_citations` local citations or more, a
#' positive B and an awakening three years after publication or later (a
#' document cited from its first years never slept); a citation dated before
#' the document counts in its publication year.
#'
#' `disruption()`: the CD index (Funk & Owen-Smith, 2017; Wu, Wang & Evans,
#' 2019). Among the documents of the same year or later citing a document f or
#' its references, `CD = (n_i - n_j) / (n_i + n_j + n_k)`, `n_i` citing f
#' alone, `n_j` citing f and one of its references, `n_k` citing its references
#' but not f. 1: the field cites f in place of what came before; -1: along
#' with it. A document needs a reference in the corpus and `min_citations`
#' local citations.
#'
#' `main_path()`: the search path count (SPC, Hummon & Doreian, 1989) of each
#' citation, seen as a flow from the cited document to the citing one: the
#' paths from a source (a document citing nothing in the corpus) to the cited
#' document, times those from the citing one to a sink. The main path starts
#' with the citation of highest count leaving a source, then follows the
#' highest outgoing citation; a tie goes to the first identifiers. A citation
#' to a later document is dropped; of two documents of the same year citing
#' each other, only the first citation in identifier order is kept.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param n How many rows; `NULL` (or 0) for all.
#' @param min_citations The fewest local citations of a document listed.
#' @return A data frame; for `main_path()`, a graph (`nodes`, `edges` from the
#'   citing document to the cited one, with `spc` and `spc_share`, the count
#'   over all source-to-sink paths) and `table`, the path in order.
#' @examples
#' corpus <- example_corpus()
#' sleeping_beauties(corpus, 5)
#' disruption(corpus, 5)
#' main_path(corpus)$table
#' @export
sleeping_beauties <- function(corpus, n = 20, min_citations = 5) {
  check_corpus(corpus)
  empty <- data.frame(label = character(), title = character(), year = integer(),
                      local_citations = integer(), awakening_year = integer(),
                      peak_year = integer(), peak_citations = integer(), beauty = numeric(),
                      stringsAsFactors = FALSE)
  pairs <- citation_pairs(corpus)
  d <- doc_frame(corpus)
  d[, label := short_labels(d)]
  last <- if (any(!is.na(d$year))) max(d$year, na.rm = TRUE) else NA
  if (!nrow(pairs) || is.na(last)) return(empty)
  cy <- d$year[match(pairs$citing, d$eid)]
  ok <- !is.na(cy)
  cited <- pairs$cited[ok]
  cy <- cy[ok]
  rows <- list()
  for (eid in py_sort(unique(cited))) {
    years <- cy[cited == eid]
    i <- match(eid, d$eid)
    year <- d$year[i]
    if (is.na(year) || length(years) < min_citations) next
    span <- last - year
    if (span < 0) next
    t <- pmin(pmax(years - year, 0), span)
    c <- tabulate(t + 1, span + 1)
    tm <- which.max(c) - 1
    beauty <- 0
    ta <- 0
    if (tm > 0) {
      s <- 0:tm
      cs <- c[s + 1]
      beauty <- sum(((c[tm + 1] - c[1]) / tm * s + c[1] - cs) / pmax(1, cs))
      norm <- sqrt((c[tm + 1] - c[1])^2 + tm^2)
      dist <- abs((c[tm + 1] - c[1]) * s - tm * cs + tm * c[1]) / norm
      ta <- which.max(dist) - 1
    }
    if (beauty <= 0 || ta < BEAUTY_MIN_SLEEP) next
    rows[[length(rows) + 1]] <- data.frame(
      eid = eid, label = d$label[i], title = d$title[i], year = as.integer(year),
      local_citations = length(years), awakening_year = as.integer(year + ta),
      peak_year = as.integer(year + tm), peak_citations = as.integer(c[tm + 1]),
      beauty = py_round(beauty, 2), stringsAsFactors = FALSE)
  }
  if (!length(rows)) return(empty)
  out <- do.call(rbind, rows)
  out <- out[py_order(-out$beauty, -out$local_citations, out$eid), names(empty)]
  rownames(out) <- NULL
  as_result(if (!is.null(n) && n != 0) utils::head(out, n) else out)
}

#' @rdname sleeping_beauties
#' @export
disruption <- function(corpus, n = 20, min_citations = 3) {
  check_corpus(corpus)
  empty <- data.frame(label = character(), title = character(), year = integer(),
                      local_citations = integer(), local_references = integer(),
                      citing_alone = integer(), citing_both = integer(),
                      citing_references = integer(), disruption = numeric(),
                      stringsAsFactors = FALSE)
  pairs <- citation_pairs(corpus)
  if (!nrow(pairs)) return(empty)
  d <- doc_frame(corpus)
  d[, label := short_labels(d)]
  year_of <- stats::setNames(d$year, d$eid)
  cites <- split(pairs$cited, pairs$citing)
  cited_by <- split(pairs$citing, pairs$cited)
  rows <- list()
  for (f in py_sort(names(cited_by))) {
    refs <- cites[[f]]
    citers <- cited_by[[f]]
    if (!length(refs) || length(citers) < min_citations) next
    year <- year_of[[f]]
    later <- unique(unlist(cited_by[intersect(refs, names(cited_by))], use.names = FALSE))
    later <- setdiff(later, f)
    if (!is.na(year)) {
      ly <- year_of[later]
      later <- later[!is.na(ly) & ly >= year]
    }
    n_j <- sum(vapply(citers, function(x) any(cites[[x]] %in% refs), logical(1)))
    n_i <- length(citers) - n_j
    n_k <- length(setdiff(later, citers))
    i <- match(f, d$eid)
    rows[[length(rows) + 1]] <- data.frame(
      eid = f, label = d$label[i], title = d$title[i], year = as.integer(year),
      local_citations = length(citers), local_references = length(refs),
      citing_alone = as.integer(n_i), citing_both = as.integer(n_j),
      citing_references = as.integer(n_k),
      disruption = py_round((n_i - n_j) / (n_i + n_j + n_k), 3), stringsAsFactors = FALSE)
  }
  if (!length(rows)) return(empty)
  out <- do.call(rbind, rows)
  out <- out[py_order(-out$disruption, -out$local_citations, out$eid), names(empty)]
  rownames(out) <- NULL
  as_result(if (!is.null(n) && n != 0) utils::head(out, n) else out)
}

# The citations as a flow cited -> citing, without the citations to a later
# document, and with one citation of two same-year documents citing each other.
flow_edges <- function(pairs, year_of) {
  o <- py_order(pairs$citing, pairs$cited)
  citing <- pairs$citing[o]
  cited <- pairs$cited[o]
  keep <- logical(length(o))
  seen <- character()
  for (k in seq_along(o)) {
    yc <- year_of[citing[k]]
    yd <- year_of[cited[k]]
    if (is.na(yc) || is.na(yd) || yd > yc) next
    if (yd == yc && paste(citing[k], cited[k], sep = "\r") %in% seen) next
    seen <- c(seen, paste(cited[k], citing[k], sep = "\r"))
    keep[k] <- TRUE
  }
  data.frame(from = cited[keep], to = citing[keep], stringsAsFactors = FALSE)
}

# Kahn's order, the smallest identifier first; NULL when a cycle is left.
topological_order <- function(nodes, edges) {
  indeg <- stats::setNames(integer(length(nodes)), nodes)
  tab <- table(edges$to)
  indeg[names(tab)] <- as.integer(tab)
  succ <- split(edges$to, edges$from)
  ready <- py_sort(nodes[indeg == 0])
  out <- character()
  while (length(ready)) {
    v <- ready[1]
    ready <- ready[-1]
    out <- c(out, v)
    for (w in py_sort(as.character(succ[[v]]))) {
      indeg[[w]] <- indeg[[w]] - 1L
      if (indeg[[w]] == 0L) ready <- py_sort(c(ready, w))
    }
  }
  if (length(out) == length(nodes)) out else NULL
}

#' @rdname sleeping_beauties
#' @export
main_path <- function(corpus) {
  check_corpus(corpus)
  empty <- list(nodes = data.frame(), edges = data.frame(), n_nodes = 0L, n_edges = 0L,
                directed = TRUE,
                table = data.frame(step = integer(), label = character(), year = integer(),
                                   title = character(), spc_share = numeric(),
                                   stringsAsFactors = FALSE))
  pairs <- citation_pairs(corpus)
  if (!nrow(pairs)) return(empty)
  d <- doc_frame(corpus)
  d[, label := short_labels(d)]
  year_of <- stats::setNames(d$year, d$eid)
  edges <- flow_edges(pairs, year_of)
  if (!nrow(edges)) return(empty)
  nodes <- py_sort(unique(c(edges$from, edges$to)))
  ord <- topological_order(nodes, edges)
  if (is.null(ord)) {
    edges <- edges[year_of[edges$from] != year_of[edges$to], , drop = FALSE]
    nodes <- py_sort(unique(c(edges$from, edges$to)))
    ord <- if (nrow(edges)) topological_order(nodes, edges) else NULL
    if (is.null(ord)) return(empty)
  }
  succ <- split(edges$to, edges$from)
  has_pred <- nodes %in% edges$to
  has_succ <- nodes %in% edges$from
  before <- stats::setNames(ifelse(has_pred, 0, 1), nodes)
  for (v in ord) for (w in succ[[v]]) before[[w]] <- before[[w]] + before[[v]]
  after <- stats::setNames(ifelse(has_succ, 0, 1), nodes)
  for (v in rev(ord)) for (w in succ[[v]]) after[[v]] <- after[[v]] + after[[w]]
  total <- sum(before[!has_succ])
  edges$spc <- unname(before[edges$from] * after[edges$to])
  best <- function(cand) cand[py_order(-cand$spc, cand$from, cand$to)[1], ]
  sources <- nodes[!has_pred]
  path <- best(edges[edges$from %in% sources, ])
  repeat {
    v <- path$to[nrow(path)]
    out <- edges[edges$from == v, ]
    if (!nrow(out)) break
    path <- rbind(path, best(out))
  }
  path$spc_share <- if (total) py_round(path$spc / total, 4) else 0
  on_path <- c(path$from[1], path$to)
  i <- match(on_path, d$eid)
  lc <- table(pairs$cited)
  local <- as.integer(lc[on_path])
  local[is.na(local)] <- 0L
  nodes_out <- data.frame(id = on_path, label = d$label[i], year = as.integer(d$year[i]),
                          local_citations = local, title = d$title[i], stringsAsFactors = FALSE)
  table <- data.frame(step = seq_along(on_path), label = d$label[i], year = as.integer(d$year[i]),
                      title = d$title[i], spc_share = c(NA_real_, path$spc_share),
                      stringsAsFactors = FALSE)
  list(nodes = nodes_out,
       # Drawn as the historiograph: from the citing document to the cited one.
       edges = data.frame(source = path$to, target = path$from, spc = path$spc,
                          spc_share = path$spc_share, stringsAsFactors = FALSE),
       n_nodes = length(on_path), n_edges = nrow(path), directed = TRUE,
       table = as_result(table))
}
