# Enriching journals with SCImago: SJR, quartile and the rest.
#
# Matching goes from the safest to the least safe: by ISSN, then by normalised
# title, and the method is always returned (`matched_by`). What is not found
# stays empty, never guessed: a journal absent from SCImago has no quartile.
# The SCImago table is not shipped: SCImago's terms allow its data for
# non-commercial use only, which a free licence cannot pass on. Each user
# downloads it from the portal and installs it once (`install_scimago()`); the
# table read is the one given (`path`), the one `BIBLIOMINER_SCIMAGO` names, or
# the one installed. Without any, the results are empty and a warning says why.

SCIMAGO_COLUMNS <- c(Sourceid = "scimago_id", Title = "scimago_title", Type = "source_type",
                     Publisher = "publisher", Country = "publisher_country",
                     Region = "publisher_region", Coverage = "coverage",
                     Categories = "categories", Areas = "areas")
SCIMAGO_NUMERIC <- c("SJR" = "sjr", "H index" = "source_h_index",
                     "Total Docs. (2025)" = "docs_year", "Total Docs. (3years)" = "docs_3y",
                     "Total Refs." = "total_refs", "Total Citations (3years)" = "citations_3y",
                     "Citable Docs. (3years)" = "citable_docs_3y",
                     "Citations / Doc. (2years)" = "citations_per_doc_2y",
                     "Ref. / Doc." = "refs_per_doc", "%Female" = "female_share",
                     "Overton" = "overton")
QUARTILES <- c("Q1", "Q2", "Q3", "Q4")
NOT_INDEXED <- "Not indexed"

# The texts read as missing in the SCImago file.
PANDAS_NA <- c("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
               "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a",
               "nan", "null")

SCIMAGO_ENV <- "BIBLIOMINER_SCIMAGO"
SCIMAGO_PAGE <- "https://www.scimagojr.com/journalrank.php"
SCIMAGO_MISSING <- paste0(
  "No SCImago table: it is not shipped with the package (SCImago's terms allow ",
  "non-commercial use only). Download it from ", SCIMAGO_PAGE, " (\"Download data\") and ",
  "call install_scimago(path) once, or set ", SCIMAGO_ENV, ". Cite it as: SCImago (n.d.). ",
  "SJR - SCImago Journal & Country Rank [Portal]. https://www.scimagojr.com")

scimago_installed_path <- function() {
  file.path(tools::R_user_dir("bibliominerAnalysis", "cache"), "scimagojr.csv")
}

# The table read when none is given: BIBLIOMINER_SCIMAGO, then the one installed; "" if none.
scimago_default_path <- function() {
  named <- trimws(Sys.getenv(SCIMAGO_ENV))
  for (p in c(if (nzchar(named)) named, scimago_installed_path())) {
    if (file.exists(p) && !dir.exists(p)) return(p)
  }
  ""
}

#' Install the SCImago table
#'
#' SCImago's table is not shipped with the package: its terms allow its data
#' for non-commercial use only. Download it from
#' <https://www.scimagojr.com/journalrank.php> ("Download data", any edition)
#' and install it once: it is copied to the user's cache folder
#' (`tools::R_user_dir()`), where every session finds it. A table named by the
#' environment variable `BIBLIOMINER_SCIMAGO` is read before it.
#'
#' @param path The CSV downloaded from SCImago (semicolon separated).
#' @return Where the table is kept, invisibly.
#' @examples
#' table <- tempfile(fileext = ".csv")
#' writeLines(c("Rank;Sourceid;Title;Issn;SJR;SJR Best Quartile",
#'              "1;1;Journal of Examples;12345678;1,5;Q1"), table)
#' \dontrun{
#' install_scimago(table)
#' }
#' @export
install_scimago <- function(path) {
  header <- readLines(path, n = 1L, encoding = "UTF-8", warn = FALSE)
  if (!length(header) || !grepl("Sourceid", header, fixed = TRUE) ||
      !grepl(";", header, fixed = TRUE)) {
    stop(path, ": not a SCImago table (its first line names no Sourceid)", call. = FALSE)
  }
  target <- scimago_installed_path()
  dir.create(dirname(target), recursive = TRUE, showWarnings = FALSE)
  if (!file.copy(path, target, overwrite = TRUE)) {
    stop("could not copy the table to ", target, call. = FALSE)
  }
  clear_scimago_cache()
  invisible(target)
}

# The table read once per session, forgotten when another one is installed.
clear_scimago_cache <- function() {
  .cache$scimago <- NULL
  .cache$scimago_index <- NULL
  invisible(NULL)
}

#' ISSN reduced to its eight characters
#'
#' @param raw ISSNs as written.
#' @return The eight characters, "" when it is not an ISSN.
#' @examples
#' normalize_issn(c("1542-4863", "0921030x", "not an ISSN"))
#' @export
normalize_issn <- function(raw) {
  s <- as.character(raw)
  s[is.na(s)] <- "None"
  s <- toupper(gsub("[^0-9Xx]", "", s))
  ifelse(nchar(s) == 8, s, "")
}

normalize_title <- function(value) {
  t <- norm_title(value)
  t[is.na(t)] <- ""
  t
}

scimago_number <- function(x) {
  s <- as.character(x)
  s[is.na(s)] <- "nan"
  s <- py_strip(gsub(",", ".", gsub(".", "", s, fixed = TRUE), fixed = TRUE))
  suppressWarnings(as.numeric(s))
}

#' The SCImago reference table
#'
#' Read once and kept in memory. A missing file gives an empty table: the
#' absence of the reference table degrades the analysis, never stops it.
#'
#' @param path A SCImago CSV (semicolon separated, decimal commas); `NULL` for
#'   the one installed (`install_scimago()`) or named by `BIBLIOMINER_SCIMAGO`.
#' @return A data frame: one row per journal, its ISSNs in `issns`.
#' @examples
#' # A made-up table: the example corpus's journals, invented indicators.
#' table <- load_scimago(system.file("extdata", "scimago_example.csv",
#'                                   package = "bibliominerAnalysis"))
#' head(table[, c("scimago_title", "quartile", "sjr")])
#' @export
load_scimago <- function(path = NULL) {
  if (is.null(path) && !is.null(.cache$scimago)) return(.cache$scimago)
  target <- if (is.null(path)) scimago_default_path() else path
  if (!nzchar(target) || !file.exists(target)) {
    if (is.null(path)) {
      warning(SCIMAGO_MISSING, call. = FALSE)
      .cache$scimago <- data.frame()
      .cache$scimago_index <- NULL
    }
    return(data.frame())
  }
  con <- file(target, encoding = "UTF-8")
  df <- utils::read.table(con, sep = ";", quote = "\"", header = TRUE, colClasses = "character",
                          check.names = FALSE, na.strings = PANDAS_NA, comment.char = "",
                          fill = TRUE, strip.white = FALSE, encoding = "UTF-8")
  # The documents of the edition's own year, whatever the edition ("Total Docs. (2024)").
  names(df) <- sub("^Total Docs\\. \\((19|20)[0-9]{2}\\)$", "Total Docs. (2025)", names(df))
  out <- data.frame(row.names = seq_len(nrow(df)))
  for (src in names(SCIMAGO_COLUMNS)) {
    v <- if (src %in% names(df)) df[[src]] else rep(NA_character_, nrow(df))
    v <- gsub("^\"+|\"+$", "", py_strip(v))
    out[[SCIMAGO_COLUMNS[[src]]]] <- empty_na(v)
  }
  for (src in names(SCIMAGO_NUMERIC)) {
    out[[SCIMAGO_NUMERIC[[src]]]] <- if (src %in% names(df)) scimago_number(df[[src]]) else NA_real_
  }
  q <- if ("SJR Best Quartile" %in% names(df)) toupper(py_strip(df[["SJR Best Quartile"]])) else ""
  out$quartile <- ifelse(q %in% QUARTILES, q, NA_character_)
  issn_cell <- if ("Issn" %in% names(df)) df$Issn else rep(NA_character_, nrow(df))
  out$issns <- lapply(issn_cell, function(cell) {
    if (is.na(cell)) return(character())
    parts <- normalize_issn(strsplit(gsub("\"", "", cell, fixed = TRUE), ",", fixed = TRUE)[[1]])
    parts[nzchar(parts)]
  })
  out$scimago_rank <- if ("Rank" %in% names(df)) scimago_number(df$Rank) else NA_real_
  if ("Open Access" %in% names(df)) {
    out$open_access <- py_lower(py_strip(ifelse(is.na(df[["Open Access"]]), "nan", df[["Open Access"]]))) == "yes"
  }
  if ("Open Access Diamond" %in% names(df)) {
    v <- df[["Open Access Diamond"]]
    out$open_access_diamond <- py_lower(py_strip(ifelse(is.na(v), "nan", v))) == "yes"
  }
  if (is.null(path)) {
    .cache$scimago <- out
    .cache$scimago_index <- NULL
  }
  out
}

# ISSN -> row and normalised title (8 characters at least) -> row.
scimago_index <- function(path = NULL) {
  if (is.null(path) && !is.null(.cache$scimago_index)) return(.cache$scimago_index)
  table <- load_scimago(path)
  by_issn <- integer()
  by_title <- integer()
  if (nrow(table)) {
    issns <- unlist(table$issns, use.names = FALSE)
    rows <- rep(seq_len(nrow(table)), lengths(table$issns))
    keep <- !duplicated(issns)
    by_issn <- stats::setNames(rows[keep], issns[keep])
    t <- normalize_title(table$scimago_title)
    ok <- nchar(t) >= 8 & !duplicated(t)
    by_title <- stats::setNames(which(ok), t[ok])
  }
  idx <- list(table = table, by_issn = by_issn, by_title = by_title)
  if (is.null(path)) .cache$scimago_index <- idx
  idx
}

match_scimago <- function(idx, issn, title) {
  pos <- ifelse(nzchar(issn), unname(idx$by_issn[issn]), NA_integer_)
  method <- ifelse(!is.na(pos), "issn", "")
  t <- normalize_title(title)
  todo <- is.na(pos) & nchar(t) >= 8
  pos[todo] <- unname(idx$by_title[t[todo]])
  method[todo & !is.na(pos)] <- "title"
  list(pos = as.integer(pos), method = method)
}

SCIMAGO_OUT <- c("source", "documents", "citations", "matched_by", "quartile", "sjr",
                 "scimago_rank", "source_h_index", "citations_per_doc_2y", "source_type",
                 "publisher", "publisher_country", "publisher_region", "open_access",
                 "coverage", "categories", "areas", "docs_3y", "citations_3y", "refs_per_doc",
                 "female_share", "scimago_title")

#' Journals of the corpus in SCImago
#'
#' `scimago_sources()`: every journal of the corpus with what SCImago knows
#' about it (quartile, SJR, h-index, publisher, categories...) and how it was
#' matched. `quartile_distribution()` and `quartile_over_time()`: documents by
#' the quartile of their journal, `Not indexed` always shown; with
#' `editions`, each document takes the quartile its journal had the year it
#' was published. `document_quartiles()`: that quartile, per document.
#' `scimago_coverage()`: what the matching found and missed.
#' `subject_areas()`, `subject_categories()`, `interdisciplinarity()` (Shannon,
#' Simpson, evenness) and `journal_open_access()`: what the journals tell.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param path Another SCImago file; `NULL` for the one installed
#'   (`install_scimago()`) or named by `BIBLIOMINER_SCIMAGO`.
#' @param editions SCImago's yearly files: a folder of files with the year in
#'   their name, or a named vector `c("2019" = "scimagojr 2019.csv")`.
#' @param n How many categories.
#' @return A data frame or a named list.
#' @examples
#' corpus <- example_corpus()
#' # A made-up table (see load_scimago()); install_scimago() sets the real one.
#' example_table <- system.file("extdata", "scimago_example.csv", package = "bibliominerAnalysis")
#' head(scimago_sources(corpus, path = example_table))
#' quartile_distribution(corpus, path = example_table)
#' scimago_coverage(corpus, path = example_table)
#' @export
scimago_sources <- function(corpus, path = NULL) {
  check_corpus(corpus)
  docs <- corpus$documents
  empty <- stats::setNames(data.frame(matrix(nrow = 0, ncol = length(SCIMAGO_OUT))), SCIMAGO_OUT)
  if (!nrow(docs)) return(empty)
  src <- py_strip(ifelse(is.na(docs$source), "nan", docs$source))
  d <- data.table::data.table(eid = docs$eid, source = src, citations = citations_of(corpus),
                              issn = normalize_issn(docs$issn))
  d <- d[nzchar(source) & py_lower(source) != "nan"]
  if (!nrow(d)) return(empty)
  g <- d[, list(documents = data.table::uniqueN(eid), citations = as.integer(sum(citations)),
                issn = c(issn[nzchar(issn)], "")[1]), keyby = "source"]
  idx <- scimago_index(path)
  m <- match_scimago(idx, g$issn, g$source)
  g[, matched_by := m$method]
  table <- idx$table
  for (col in setdiff(SCIMAGO_OUT, c("source", "documents", "citations", "matched_by"))) {
    value <- if (col %in% names(table)) table[[col]][m$pos] else rep(NA, nrow(g))
    data.table::set(g, j = col, value = value)
  }
  g <- g[py_order(-documents, -citations)]
  as_result(g[, SCIMAGO_OUT, with = FALSE])
}

edition_files <- function(editions) {
  if (is.null(editions)) return(character())
  if (length(editions) > 1 || !is.null(names(editions))) {
    files <- as.character(unlist(editions))
    names(files) <- names(editions)
    return(files[order(as.integer(names(files)))])
  }
  folder <- as.character(editions)
  if (!dir.exists(folder)) stop(folder, ": not a folder of yearly SCImago files", call. = FALSE)
  files <- py_sort(list.files(folder, pattern = "\\.csv$", full.names = TRUE))
  years <- vapply(files, function(f) {
    m <- stringi::stri_extract_all_regex(tools::file_path_sans_ext(basename(f)), "(?:19|20)\\d{2}")[[1]]
    if (is.na(m[1])) NA_character_ else m[length(m)]
  }, character(1))
  files <- files[!is.na(years)]
  names(files) <- years[!is.na(years)]
  if (!length(files)) stop(folder, ": no SCImago file with a year in its name", call. = FALSE)
  files <- files[!duplicated(names(files), fromLast = TRUE)]
  files[order(as.integer(names(files)))]
}

edition_index <- function(path) {
  key <- paste(normalizePath(path), file.mtime(path))
  if (is.null(.cache$editions)) .cache$editions <- list()
  if (is.null(.cache$editions[[key]])) .cache$editions[[key]] <- scimago_index(path)
  .cache$editions[[key]]
}

#' @rdname scimago_sources
#' @export
document_quartiles <- function(corpus, editions) {
  check_corpus(corpus)
  empty <- data.frame(eid = character(), year = integer(), source = character(),
                      edition = integer(), quartile = character(), matched_by = character())
  files <- edition_files(editions)
  docs <- corpus$documents
  if (!length(files) || !nrow(docs)) return(empty)
  years <- as.integer(names(files))
  ed <- vapply(docs$year, function(y) {
    if (is.na(y)) return(years[length(years)])
    earlier <- years[years <= y]
    if (length(earlier)) earlier[length(earlier)] else years[1]
  }, integer(1))
  issn <- normalize_issn(docs$issn)
  rows <- lapply(sort(unique(ed)), function(e) {
    sel <- which(ed == e)
    idx <- edition_index(files[[as.character(e)]])
    m <- match_scimago(idx, issn[sel], docs$source[sel])
    data.frame(eid = docs$eid[sel], year = docs$year[sel], source = docs$source[sel],
               edition = e, quartile = idx$table$quartile[m$pos], matched_by = m$method,
               stringsAsFactors = FALSE)
  })
  as_result(do.call(rbind, rows))
}

# eid, year, quartile bucket and source: of the loaded edition, or of the year.
quartile_per_document <- function(corpus, path, editions) {
  if (!is.null(editions)) {
    q <- document_quartiles(corpus, editions)
    q$quartile <- ifelse(q$quartile %in% QUARTILES, q$quartile, NOT_INDEXED)
    return(data.table::data.table(eid = q$eid, year = q$year, quartile = q$quartile, source = q$source))
  }
  e <- scimago_sources(corpus, path)
  bucket <- stats::setNames(ifelse(e$quartile %in% QUARTILES, e$quartile, NOT_INDEXED), e$source)
  d <- corpus$documents
  src <- py_strip(ifelse(is.na(d$source), "nan", d$source))
  q <- unname(bucket[src])
  q[is.na(q)] <- NOT_INDEXED
  data.table::data.table(eid = d$eid, source = d$source, year = d$year, quartile = q)
}

bucket_rows <- function(labels, label_col, sources, documents, citations, total, share_col = "share") {
  rows <- lapply(seq_along(labels), function(i) {
    docs <- documents[i]
    cites <- citations[i]
    r <- data.frame(x = labels[i], sources = sources[i], documents = docs,
                    share = if (total) py_round(100 * docs / total, 1) else 0,
                    citations = cites, citations_per_document = if (docs) py_round(cites / docs, 2) else 0,
                    stringsAsFactors = FALSE)
    names(r)[c(1, 4)] <- c(label_col, share_col)
    r
  })
  as_result(do.call(rbind, rows))
}

#' @rdname scimago_sources
#' @export
quartile_distribution <- function(corpus, path = NULL, editions = NULL) {
  check_corpus(corpus)
  order_ <- c(QUARTILES, NOT_INDEXED)
  if (!is.null(editions)) {
    d <- quartile_per_document(corpus, path, editions)
    cites <- citations_of(corpus)[match(d$eid, corpus$documents$eid)]
    cites[is.na(cites)] <- 0L
    d[, citations := cites]
    s <- lapply(order_, function(q) d[quartile == q])
    return(bucket_rows(order_, "quartile",
                       vapply(s, function(x) n_distinct(x$source), integer(1)),
                       vapply(s, function(x) data.table::uniqueN(x$eid), integer(1)),
                       vapply(s, function(x) as.integer(sum(x$citations)), integer(1)), nrow(d)))
  }
  e <- scimago_sources(corpus, path)
  if (!nrow(e)) return(bucket_rows(order_, "quartile", rep(0L, 5), rep(0L, 5), rep(0L, 5), 0))
  bucket <- ifelse(e$quartile %in% QUARTILES, e$quartile, NOT_INDEXED)
  bucket_rows(order_, "quartile",
              vapply(order_, function(q) sum(bucket == q), integer(1)),
              vapply(order_, function(q) as.integer(sum(e$documents[bucket == q])), integer(1)),
              vapply(order_, function(q) as.integer(sum(e$citations[bucket == q])), integer(1)),
              sum(e$documents))
}

#' @rdname scimago_sources
#' @export
quartile_over_time <- function(corpus, path = NULL, editions = NULL) {
  check_corpus(corpus)
  empty <- data.frame(year = integer(), quartile = character(), documents = integer(),
                      share = numeric())
  if (is.null(editions) && !nrow(scimago_sources(corpus, path))) return(empty)
  d <- quartile_per_document(corpus, path, editions)[!is.na(year)]
  if (!nrow(d)) return(empty)
  counts <- d[, list(documents = data.table::uniqueN(eid)), by = c("year", "quartile")]
  order_ <- c(QUARTILES, NOT_INDEXED)
  years <- sort(unique(counts$year))
  grid <- data.table::data.table(year = rep(years, each = 5), quartile = rep(order_, times = length(years)))
  m <- match(paste(grid$year, grid$quartile), paste(counts$year, counts$quartile))
  grid[, documents := ifelse(is.na(m), 0L, counts$documents[m])]
  grid[, total := sum(documents), by = "year"]
  grid[, share := ifelse(total > 0, np_round(100 * documents / total, 1), 0)]
  as_result(grid[, c("year", "quartile", "documents", "share")])
}

#' @rdname scimago_sources
#' @export
scimago_coverage <- function(corpus, path = NULL) {
  check_corpus(corpus)
  e <- scimago_sources(corpus, path)
  available <- nzchar(scimago_default_path()) || nrow(load_scimago(path)) > 0
  if (!nrow(e)) {
    return(list(available = available, sources = 0L, matched_sources = 0L, matched_by_issn = 0L,
                matched_by_title = 0L, documents = 0L, matched_documents = 0L,
                document_share = 0))
  }
  total <- sum(e$documents)
  matched <- e$matched_by != ""
  md <- sum(e$documents[matched])
  list(available = available, sources = nrow(e), matched_sources = sum(matched),
       matched_by_issn = sum(e$matched_by == "issn"), matched_by_title = sum(e$matched_by == "title"),
       documents = as.integer(total), matched_documents = as.integer(md),
       document_share = if (total) py_round(100 * md / total, 1) else 0)
}

split_areas <- function(cell) {
  if (is.na(cell) || !nzchar(py_strip(cell))) return(character())
  p <- py_strip(strsplit(cell, ";", fixed = TRUE)[[1]])
  p[nzchar(p)]
}

#' @rdname scimago_sources
#' @export
subject_areas <- function(corpus, path = NULL) {
  check_corpus(corpus)
  empty <- data.frame(area = character(), sources = integer(), documents = integer(),
                      share = numeric(), citations = integer())
  e <- scimago_sources(corpus, path)
  if (!nrow(e)) return(empty)
  rows <- lapply(seq_len(nrow(e)), function(i) {
    a <- split_areas(e$areas[i])
    if (!length(a)) return(NULL)
    data.table::data.table(area = a, source = e$source[i], documents = e$documents[i],
                           citations = e$citations[i])
  })
  df <- data.table::rbindlist(rows)
  if (!nrow(df)) return(empty)
  total <- sum(e$documents)
  out <- df[, list(sources = data.table::uniqueN(source), documents = as.integer(sum(documents)),
                   citations = as.integer(sum(citations))), keyby = "area"]
  out[, share := if (total) np_round(100 * documents / total, 1) else 0]
  out <- out[py_order(-documents, -citations), c("area", "sources", "documents", "share", "citations")]
  as_result(out)
}

#' @rdname scimago_sources
#' @export
subject_categories <- function(corpus, n = 25, path = NULL) {
  check_corpus(corpus)
  empty <- data.frame(category = character(), sources = integer(), documents = integer(),
                      best_quartile = character())
  e <- scimago_sources(corpus, path)
  if (!nrow(e)) return(empty)
  rows <- lapply(seq_len(nrow(e)), function(i) {
    raw <- split_areas(e$categories[i])
    if (!length(raw)) return(NULL)
    q <- stringi::stri_match_first_regex(raw, "\\((Q[1-4])\\)\\s*$")[, 2]
    data.table::data.table(category = py_strip(sub("\\s*\\(Q[1-4]\\)\\s*$", "", raw)),
                           source = e$source[i], documents = e$documents[i], quartile = q)
  })
  df <- data.table::rbindlist(rows)
  if (!nrow(df)) return(empty)
  out <- df[, list(sources = data.table::uniqueN(source), documents = as.integer(sum(documents)),
                   best_quartile = if (all(is.na(quartile))) NA_character_ else
                     py_sort(quartile[!is.na(quartile)])[1]), keyby = "category"]
  out <- out[py_order(-documents, -sources), c("category", "sources", "documents", "best_quartile")]
  as_result(head_n(out, if (!is.null(n) && n == 0) NULL else n))
}

# Rao-Stirling diversity over the SCImago categories: sum over i != j of
# p_i p_j d_ij, a journal's documents divided equally between its categories,
# d_ij = 1 - cosine of the two categories over the journals of the whole table.
rao_stirling <- function(corpus, path = NULL) {
  base <- list(categories = 0L, rao_stirling = NULL, disparity = NULL)
  e <- scimago_sources(corpus, path)
  shares <- numeric()
  for (r in seq_len(nrow(e))) {
    cats <- py_sort(unique(py_strip(sub("\\s*\\(Q[1-4]\\)\\s*$", "", split_areas(e$categories[r])))))
    for (cat in cats) {
      shares[cat] <- (if (is.na(shares[cat])) 0 else shares[cat]) + e$documents[r] / length(cats)
    }
  }
  total <- sum(shares)
  if (!length(shares) || total <= 0) return(base)
  cats <- py_sort(names(shares))
  p <- unname(shares[cats] / total)
  table <- load_scimago(path)
  cells <- table$categories
  parts <- strsplit(ifelse(is.na(cells), "", cells), ";", fixed = TRUE)
  row <- rep(seq_along(parts), lengths(parts))
  found <- py_strip(sub("\\s*\\(Q[1-4]\\)\\s*$", "", py_strip(unlist(parts))))
  keep <- nzchar(found) & found %in% cats
  hits <- unique(data.frame(category = found[keep], row = row[keep]))
  journals <- split(hits$row, factor(hits$category, levels = cats))
  delta <- 0
  distances <- 0
  pairs <- 0L
  k <- length(cats)
  for (i in seq_len(k - 1L)) for (j in seq.int(i + 1L, length.out = k - i)) {
    a <- journals[[cats[i]]]
    b <- journals[[cats[j]]]
    cos <- if (length(a) && length(b)) length(intersect(a, b)) / sqrt(length(a) * length(b)) else 0
    d <- 1 - cos
    delta <- delta + 2 * p[i] * p[j] * d
    distances <- distances + d
    pairs <- pairs + 1L
  }
  list(categories = k, rao_stirling = py_round(delta, 4),
       disparity = if (pairs) py_round(distances / pairs, 4) else 0)
}

#' @rdname scimago_sources
#' @export
interdisciplinarity <- function(corpus, path = NULL) {
  check_corpus(corpus)
  base <- list(areas = 0L, shannon = NULL, simpson = NULL, evenness = NULL, top_area = NULL,
               top_area_share = NULL, coverage = 0, categories = 0L, rao_stirling = NULL,
               disparity = NULL)
  areas <- subject_areas(corpus, path)
  if (!nrow(areas)) return(base)
  counts <- as.numeric(areas$documents)
  total <- sum(counts)
  if (total <= 0) return(base)
  p <- counts / total
  shannon <- -sum(p * log(p))
  k <- length(p)
  rs <- rao_stirling(corpus, path)
  list(areas = k, shannon = py_round(shannon, 3), simpson = py_round(1 - sum(p^2), 3),
       evenness = if (k > 1) np_round(shannon / log(k), 3) else 0,
       top_area = areas$area[1], top_area_share = areas$share[1],
       coverage = scimago_coverage(corpus, path)$document_share,
       categories = rs$categories, rao_stirling = rs$rao_stirling, disparity = rs$disparity)
}

#' @rdname scimago_sources
#' @export
journal_open_access <- function(corpus, path = NULL) {
  check_corpus(corpus)
  order_ <- c("Open access", "Subscription", "Unknown")
  e <- scimago_sources(corpus, path)
  if (!nrow(e)) {
    return(bucket_rows(order_, "access", rep(0L, 3), rep(0L, 3), rep(0L, 3), 0))
  }
  oa <- e$open_access
  access <- ifelse(is.na(oa), "Unknown", ifelse(oa, "Open access", "Subscription"))
  bucket_rows(order_, "access",
              vapply(order_, function(a) sum(access == a), integer(1)),
              vapply(order_, function(a) as.integer(sum(e$documents[access == a])), integer(1)),
              vapply(order_, function(a) as.integer(sum(e$citations[access == a])), integer(1)),
              sum(e$documents))
}
