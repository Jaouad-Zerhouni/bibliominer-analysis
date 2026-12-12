# Flows between three dimensions of the corpus, for a Sankey diagram: two
# values are linked when they appear in the same
# document, the width of the link is the number of shared documents. Only the
# most frequent values of each column are kept.

FLOW_FIELDS <- c("authors", "keywords", "sources", "countries", "institutions")

check_flow_field <- function(field) {
  if (!field %in% FLOW_FIELDS) {
    stop(sprintf("unknown field '%s' (expected: %s)", field, paste(FLOW_FIELDS, collapse = ", ")),
         call. = FALSE)
  }
}

# (eid, value) pairs of one dimension, each value once per document.
values_by_doc <- function(corpus, field) {
  check_flow_field(field)
  src <- switch(field,
    authors = {
      a <- person_rows(corpus)
      labels <- person_labels(a)
      data.table::data.table(eid = a$eid, v = unname(labels[a$key]))
    },
    keywords = {
      k <- corpus$keywords
      k <- k[k$kind == "author" & !is.na(k$keyword)]
      data.table::data.table(eid = k$eid, v = k$keyword)
    },
    sources = {
      d <- corpus$documents
      d <- d[nonblank(d$source)]
      data.table::data.table(eid = d$eid, v = d$source)
    },
    countries = {
      f <- corpus$affiliations
      f <- f[nonblank(f$country)]
      data.table::data.table(eid = f$eid, v = f$country)
    },
    institutions = {
      f <- org_frame(corpus, "parent")
      data.table::data.table(eid = f$eid, v = f$org)
    })
  if (!nrow(src)) return(src)
  src[, v := py_strip(as.character(v))]
  unique(src)
}

# The `n` values found in most documents, ties in code-point order.
top_values <- function(by_doc, n) {
  counts <- by_doc[, .N, by = "v"]
  utils::head(counts$v[py_order(-counts$N, counts$v)], n)
}

flow_links <- function(left, right, keep_left, keep_right, depth) {
  l <- left[v %in% keep_left]
  r <- right[v %in% keep_right]
  m <- merge(l, r, by = "eid", allow.cartesian = TRUE, sort = FALSE)
  if (!nrow(m)) {
    return(data.table::data.table(source = character(), target = character(), value = integer(),
                                  depth = integer()))
  }
  m[, list(value = .N), by = list(source = v.x, target = v.y)][, depth := as.integer(depth)]
}

#' Three-field plot
#'
#' The links of a Sankey diagram between three dimensions, typically authors,
#' keywords and sources: "who works on what and publishes where". `depth` is
#' the position of the source column (0 left, 1 middle). Labels are prefixed
#' with their column number when two columns carry the same dimension.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param left,middle,right Among "authors", "keywords", "sources",
#'   "countries", "institutions".
#' @param n Values kept per column.
#' @param min_weight Smallest link width.
#' @return A data frame: source, target, value, depth.
#' @examples
#' corpus <- example_corpus()
#' three_fields(corpus, n = 5)
#' @export
three_fields <- function(corpus, left = "authors", middle = "keywords", right = "sources",
                         n = 10, min_weight = 1) {
  check_corpus(corpus)
  empty <- data.frame(source = character(), target = character(), value = integer(),
                      depth = integer())
  fields <- c(left, middle, right)
  for (f in fields) check_flow_field(f)
  cols <- lapply(fields, function(f) values_by_doc(corpus, f))
  if (any(vapply(cols, nrow, integer(1)) == 0)) return(empty)
  tops <- lapply(cols, top_values, n = n)
  for (i in seq_along(fields)) {
    if (sum(fields == fields[i]) > 1) {
      pfx <- sprintf("%d\u00b7 ", i)
      cols[[i]] <- data.table::copy(cols[[i]])[, v := paste0(pfx, v)]
      tops[[i]] <- paste0(pfx, tops[[i]])
    }
  }
  links <- data.table::rbindlist(list(flow_links(cols[[1]], cols[[2]], tops[[1]], tops[[2]], 0),
                                      flow_links(cols[[2]], cols[[3]], tops[[2]], tops[[3]], 1)))
  links <- links[value >= min_weight]
  if (!nrow(links)) return(empty)
  as_result(links[py_order(depth, -value, source, target)])
}
