# Text helpers. The analysis groups authors, keywords and organisations on
# these keys: a fold that differs by one character changes the counts.

`%||%` <- function(a, b) if (is.null(a)) b else a

# A cell as text: NA, "None" and "nan" become "".
py_cell <- function(x) {
  if (is.null(x)) return(character())
  x <- as.character(x)
  x[is.na(x)] <- ""
  x <- stringi::stri_trim_both(x)
  x[stringi::stri_trans_tolower(x, "en") == "nan"] <- ""
  x
}

# "" -> NA.
empty_na <- function(x) {
  x <- as.character(x)
  x[!is.na(x) & x == ""] <- NA_character_
  x
}

py_lower <- function(x) stringi::stri_trans_tolower(x, "en")

py_strip <- function(x) stringi::stri_trim_both(x)

# Characters whose canonical combining class is not 0 (accents and other marks).
strip_combining <- function(x) stringi::stri_replace_all_regex(x, "\\P{ccc=0}", "")

# Keyword fold: NFKD, no combining marks, lower case, single spaces.
fold_text <- function(x) {
  x <- as.character(x)
  x[is.na(x)] <- "NA"
  s <- py_lower(strip_combining(stringi::stri_trans_nfkd(x)))
  py_strip(stringi::stri_replace_all_regex(s, "\\s+", " "))
}

# Language fold: lower case first, then NFKD without combining marks.
fold_word <- function(x) strip_combining(stringi::stri_trans_nfkd(py_lower(x)))

# Letters and digits only, after `fold_text`.
loose_key <- function(x) {
  # "+" and "#" stay: "C++" and "C#" are not "C".
  stringi::stri_replace_all_regex(fold_text(x), "[^\\p{L}\\p{N}+#]", "")
}

# Upper case: at least one cased character, none lower or title case.
py_isupper <- function(x) {
  x <- as.character(x)
  out <- stringi::stri_detect_regex(x, "\\p{Uppercase}") &
    !stringi::stri_detect_regex(x, "[\\p{Lowercase}\\p{Lt}]")
  out[is.na(out)] <- FALSE
  out
}

# Whether a whole string is letters, or letters and digits.
py_isalpha <- function(x) nchar(x) > 0 & stringi::stri_detect_regex(x, "^\\p{L}+$")
py_isalnum <- function(x) nchar(x) > 0 & stringi::stri_detect_regex(x, "^[\\p{L}\\p{N}]+$")

# Split on runs of white space, no empty item.
py_split_ws <- function(x) {
  x <- py_strip(x)
  if (is.na(x) || !nzchar(x)) return(character())
  stringi::stri_split_regex(x, "\\s+")[[1]]
}

# An integer written with digits only, otherwise NA.
py_int <- function(x) {
  s <- py_strip(as.character(x))
  ok <- !is.na(s) & stringi::stri_detect_regex(s, "^[+-]?[0-9]+$")
  out <- rep(NA_integer_, length(s))
  out[ok] <- suppressWarnings(as.integer(s[ok]))
  out
}

# An integer from a number written as an integer or a decimal (truncated).
py_int_float <- function(x) {
  s <- py_cell(x)
  ok <- stringi::stri_detect_regex(s, "^[+-]?([0-9]+\\.?[0-9]*|\\.[0-9]+)([eE][+-]?[0-9]+)?$")
  out <- rep(NA_integer_, length(s))
  out[ok] <- suppressWarnings(as.integer(trunc(as.numeric(s[ok]))))
  out
}

# The rounding error of the product a * b, computed exactly (Dekker): a * b is
# exactly p + two_product_error(a, b, p) when p = a * b.
two_product_error <- function(a, b, p) {
  t <- 134217729 * a
  ah <- t - (t - a)
  al <- a - ah
  t <- 134217729 * b
  bh <- t - (t - b)
  bl <- b - bh
  ((ah * bh - p) + ah * bl + al * bh) + al * bl
}

# Correct rounding: the exact binary value rounded to the nearest decimal,
# ties to even. x * 10^digits is held exactly as the sum of two doubles and
# the rounding is decided on that sum. Not `sprintf`: on Windows it rounds
# some near-ties the wrong way (6.25000000000000013e-05 gives 0.000062).
py_round <- function(x, digits = 0) {
  out <- as.numeric(x)
  digits <- as.integer(digits)
  i <- which(is.finite(out) & out != 0)
  if (!length(i)) return(out)
  if (digits < 0L || digits > 22L) {
    out[i] <- as.numeric(sprintf(paste0("%.", max(digits, 0L), "f"), out[i]))
    return(out)
  }
  scale <- prod(rep(10, digits))         # 10^digits, exact up to 10^22
  a <- abs(out[i])
  value <- a
  hi <- a * scale
  # From 2^53 on, the nearest double to the rounded decimal is the value itself.
  k <- which(hi < 2^53)
  hi <- hi[k]
  lo <- two_product_error(a[k], scale, hi)  # a * scale == hi + lo exactly
  whole <- floor(hi)
  rest <- ((hi - whole) - 0.5) + lo         # its sign is exact
  up <- rest > 0 | (rest == 0 & whole %% 2 == 1)
  value[k] <- (whole + up) / scale
  out[i] <- sign(out[i]) * value
  out
}

# Fixed decimals: rounded by `py_round` first, so that `sprintf` only prints
# a value it does not have to round.
py_fixed <- function(x, digits = 0) {
  sprintf(paste0("%.", digits, "f"), py_round(x, digits))
}

# Rounding of table columns: multiplied by 10^digits, rounded half to even,
# divided back. It differs from `py_round` near the ties (1.115 -> 1.12).
np_round <- function(x, digits = 0) {
  m <- 10^digits
  round(as.numeric(x) * m) / m
}

# c * c - x, computed exactly (Dekker's product): the sign and size of the
# error of a candidate square root.
square_error <- function(c, x) {
  t <- 134217729 * c
  hi <- t - (t - c)
  lo <- c - hi
  p <- c * c
  (p - x) + (((hi * hi - p) + 2 * hi * lo) + lo * lo)
}

# A correctly rounded square root. On Windows (mingw-w64) `sqrt` misses the
# nearest double about once in 4,000 calls, and the spring layout turns that
# last bit into another map. Of the result and its two neighbours, the one
# closest to the true root is kept.
sqrt_cr <- function(x) {
  r <- sqrt(x)
  ok <- is.finite(r) & r > 0
  if (!any(ok)) return(r)
  rr <- r[ok]
  xx <- x[ok]
  e <- floor(log2(rr))
  e <- ifelse(rr < 2^e, e - 1, e)
  up <- 2^(e - 52)
  down <- ifelse(rr == 2^e, up / 2, up)
  e0 <- abs(square_error(rr, xx))
  eu <- abs(square_error(rr + up, xx))
  ed <- abs(square_error(rr - down, xx))
  r[ok] <- ifelse(eu < e0, rr + up, ifelse(ed < e0, rr - down, rr))
  r
}

# Sorting strings by code point, whatever the locale.
py_order <- function(...) order(..., method = "radix")
py_sort <- function(x, decreasing = FALSE) sort(x, decreasing = decreasing, method = "radix")

# key -> its most used text, ties in code-point order.
most_used_by <- function(keys, text) {
  d <- data.table::data.table(k = keys, t = text)
  counts <- d[, list(n = .N), by = c("k", "t")]
  data.table::setorderv(counts, c("k", "n", "t"), c(1L, -1L, 1L))
  counts <- counts[!duplicated(counts$k)]
  stats::setNames(counts$t, counts$k)
}

# Every word of a text, in any script: runs of letters.
WORD_PATTERN <- "[\\p{L}\\p{Nl}\\p{No}]+"

# Latin or Greek letters only: in science, Greek letters are symbols, not
# another language.
latin_words <- function(words) {
  u <- unique(words)
  if (!length(u)) return(logical(length(words)))
  names_ <- stringi::stri_trans_general(u, "Any-Name")
  parts <- stringi::stri_match_all_regex(names_, "\\\\N\\{([^}]*)\\}")
  ok <- vapply(parts, function(m) {
    if (is.na(m[1, 1])) return(FALSE)
    all(grepl("LATIN", m[, 2], fixed = TRUE) | grepl("GREEK", m[, 2], fixed = TRUE))
  }, logical(1))
  ok[match(words, u)]
}

typed_na <- function(type, n) {
  switch(type, character = rep(NA_character_, n), integer = rep(NA_integer_, n),
         logical = rep(NA, n), numeric = rep(NA_real_, n), double = rep(NA_real_, n),
         stop("unknown column type ", type))
}

# The occurrences of each node, 0 when the network does not carry them.
node_occurrences <- function(nodes, field = "occurrences") {
  v <- if (field %in% names(nodes)) as.numeric(nodes[[field]]) else rep(0, nrow(nodes))
  v[is.na(v)] <- 0
  v
}

# An empty table with typed columns.
empty_table <- function(types) {
  cols <- lapply(types, function(t) vector(t, 0))
  data.table::as.data.table(cols)
}

# A data.frame without data.table attributes, as the package returns it.
as_result <- function(x) {
  x <- as.data.frame(x, stringsAsFactors = FALSE)
  rownames(x) <- NULL
  x
}
