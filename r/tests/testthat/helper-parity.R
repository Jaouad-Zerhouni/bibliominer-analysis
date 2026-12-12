# Parity with the Python package: a fixture is what `tools/make_fixtures.py`
# wrote for one call of the Python package; the R result of the same call must
# match it cell by cell (numbers to 1e-9).

read_fixture <- function(name, dir) {
  jsonlite::read_json(file.path(dir, paste0(name, ".json")), simplifyVector = FALSE)
}

is_missing <- function(x) is.null(x) || (length(x) == 1 && is.atomic(x) && is.na(x))

scalar_diff <- function(r, py, path) {
  if (is.null(py)) {
    if (is_missing(r)) return(character())
    return(sprintf("%s: R %s, Python None", path, format(r)))
  }
  if (is_missing(r)) return(sprintf("%s: R NA, Python %s", path, format(py)))
  if (is.character(py) && py %in% c("Inf", "-Inf") && is.numeric(r)) py <- as.numeric(py)
  if (is.numeric(py) && (is.numeric(r) || is.logical(r))) {
    r <- as.numeric(r)
    if (is.infinite(py) || is.infinite(r)) {
      if (identical(py, r)) return(character())
    } else if (abs(r - py) <= 1e-9 * max(1, abs(py))) {
      return(character())
    }
    return(sprintf("%s: R %.12g, Python %.12g", path, r, py))
  }
  if (is.logical(py) && is.logical(r) && identical(as.logical(r), py)) return(character())
  if (is.character(py) && identical(as.character(r), py)) return(character())
  sprintf("%s: R %s, Python %s", path, encodeString(format(r), quote = "\""),
          encodeString(format(py), quote = "\""))
}

vector_diff <- function(r, py, path) {
  if (length(r) != length(py)) {
    return(sprintf("%s: R has %d values, Python %d", path, length(r), length(py)))
  }
  out <- character()
  for (i in seq_along(py)) {
    ri <- if (is.list(r)) r[[i]] else r[i]
    out <- c(out, value_diff(ri, py[[i]], sprintf("%s[%d]", path, i)))
    if (length(out) > 20) break
  }
  out
}

value_diff <- function(r, py, path = "") {
  if (is.list(py) && !is.null(py[["__error__"]])) {
    return(sprintf("%s: Python raised %s: %s", path, py[["__error__"]], py[["message"]]))
  }
  if (is.list(py) && !is.null(py[["__df__"]])) {
    if (!is.data.frame(r)) return(sprintf("%s: R is not a data frame", path))
    cols <- unlist(py[["__df__"]])
    if (is.null(cols)) cols <- character()
    if (!identical(names(r), cols)) {
      return(sprintf("%s: columns R [%s], Python [%s]", path, paste(names(r), collapse = ", "),
                     paste(cols, collapse = ", ")))
    }
    out <- character()
    for (col in cols) {
      out <- c(out, vector_diff(r[[col]], py$data[[col]], sprintf("%s$%s", path, col)))
      if (length(out) > 20) break
    }
    return(out)
  }
  if (is.list(py) && !is.null(names(py))) {
    if (!is.list(r) && !(is.atomic(r) && !is.null(names(r)))) {
      return(sprintf("%s: R is not a named list", path))
    }
    missing <- setdiff(names(py), names(r))
    extra <- setdiff(names(r), names(py))
    out <- character()
    if (length(missing)) out <- c(out, sprintf("%s: missing in R: %s", path, paste(missing, collapse = ", ")))
    if (length(extra)) out <- c(out, sprintf("%s: not in Python: %s", path, paste(extra, collapse = ", ")))
    for (nm in intersect(names(py), names(r))) {
      out <- c(out, value_diff(r[[nm]], py[[nm]], sprintf("%s$%s", path, nm)))
      if (length(out) > 20) break
    }
    return(out)
  }
  if (is.list(py)) {
    if (is.data.frame(r)) r <- lapply(seq_len(nrow(r)), function(i) as.list(r[i, , drop = FALSE]))
    return(vector_diff(r, py, path))
  }
  if (length(r) > 1) return(sprintf("%s: R has %d values, Python one", path, length(r)))
  scalar_diff(r, py, path)
}

expect_parity <- function(r, name, dir) {
  diffs <- value_diff(r, read_fixture(name, dir), name)
  testthat::expect(length(diffs) == 0,
                   paste(c(sprintf("%d difference(s) with Python:", length(diffs)),
                           utils::head(diffs, 20)), collapse = "\n"))
}
