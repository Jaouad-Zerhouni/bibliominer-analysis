# Reading a cleaned CSV into six tidy tables.
#
#   documents            one row per document
#   authors              one row per (document, author)            + position
#   affiliations         one row per (document, affiliation)
#   author_affiliations  one row per (document, author, affiliation)
#   keywords             one row per (document, keyword)
#   references           one row per (document, cited reference)
#
# Reading is the only costly step: every indicator is then a grouping over
# these tables.

# Every column read as text: an 11-digit Scopus identifier must not become a
# number, nor "0123" lose its zero. `read.csv`, not `fread`: `fread` guesses
# the quote escaping from a sample and can keep doubled quotes.
read_export <- function(path) {
  if (!file.exists(path)) stop("No such file: ", path, call. = FALSE)
  # A file saved again by Excel is often no longer UTF-8 but Windows-1252,
  # which `read.csv` would stop at the first invalid byte without an error: it
  # is decoded as such, with a warning. Excel may also put semicolons between
  # the columns.
  bytes <- readBin(path, "raw", file.size(path))
  bytes <- bytes[bytes != as.raw(0)]
  if (length(bytes) >= 3 && identical(bytes[1:3], as.raw(c(0xef, 0xbb, 0xbf)))) bytes <- bytes[-(1:3)]
  text <- rawToChar(bytes)
  if (!validUTF8(text)) {
    # Five bytes have no character in Windows-1252.
    undefined <- any(bytes %in% as.raw(c(0x81, 0x8d, 0x8f, 0x90, 0x9d)))
    text <- iconv(text, from = "CP1252", to = "UTF-8")
    if (undefined || is.na(text)) {
      stop("The file is neither UTF-8 nor Windows-1252. Use the file exported by ",
           "the cleaning, or save it as \"CSV UTF-8 (comma delimited)\".", call. = FALSE)
    }
    warning("The file is not in UTF-8, probably saved again by Excel: it is read as ",
            "Windows-1252. Check the accented letters, or use the file exported by ",
            "the cleaning.", call. = FALSE)
  }
  Encoding(text) <- "UTF-8"
  head <- sub("\n.*", "", substr(text, 1L, 100000L))
  count <- function(ch) lengths(regmatches(head, gregexpr(ch, head, fixed = TRUE)))
  df <- utils::read.csv(text = text, colClasses = "character", na.strings = "",
                        check.names = FALSE, encoding = "UTF-8", strip.white = FALSE,
                        quote = "\"", comment.char = "",
                        sep = if (count(";") > count(",")) ";" else ",")
  data.table::as.data.table(df)
}

not_cleaned_error <- function(message) {
  structure(class = c("NotCleanedError", "error", "condition"),
            list(message = message, call = NULL))
}

# "1:A.; 2:B.; 3:C." yes; "A.; B." or "1:A.; 3:B." no. With `gaps`
# ("Author(s) ID"), "2:X; 3:Y" yes: the number is the author's place, and a Web
# of Science author without identifier leaves his number out.
numbered_in_order <- function(cell, gaps = FALSE) {
  parts <- py_strip(stringi::stri_split_fixed(cell, LIST_SEP)[[1]])
  parts <- parts[nzchar(parts)]
  if (!length(parts)) return(FALSE)
  m <- stringi::stri_match_first_regex(parts, AUTHOR_INDEX_PATTERN)
  if (anyNA(m[, 1])) return(FALSE)
  places <- suppressWarnings(as.integer(m[, 2]))
  if (anyNA(places)) return(FALSE)
  if (gaps) places[1] >= 1L && all(diff(places) > 0L) else identical(places, seq_along(parts))
}

# Refuses a file that did not go through the Bibliominer cleaning: its final
# export, and only that, numbers the authors in order in the three author
# columns ("1:Varela A.; 2:Okafor M.").
check_cleaned <- function(df) {
  columns <- intersect(c(COL_AUTHORS, COL_AUTHOR_FULL, COL_AUTHOR_IDS), names(df))
  filled <- 0L
  bad <- 0L
  example <- ""
  for (col in columns) {
    cells <- py_cell(df[[col]])
    has <- nzchar(cells)
    filled <- filled + sum(has)
    u <- unique(cells[has])
    ok <- vapply(u, numbered_in_order, logical(1), gaps = identical(col, COL_AUTHOR_IDS))
    wrong <- has & !ok[match(cells, u)] %in% TRUE
    bad <- bad + sum(wrong)
    if (any(wrong) && !nzchar(example)) {
      row <- which(wrong)[1]
      cell <- cells[row]
      shown <- if (nchar(cell) <= 60) cell else paste0(stringi::stri_sub(cell, 1L, 57L), "...")
      # +1: the header line (rows are numbered from 1 here).
      example <- sprintf(" For example, line %d, column \"%s\": \"%s\".", row + 1L, col, shown)
    }
  }
  if (COL_AUTHORS %in% columns && filled > 0 && bad == 0) return(invisible(TRUE))
  found <- if (bad > 0) {
    sprintf("%d author cell(s) out of %d are not numbered.%s", bad, filled, example)
  } else {
    sprintf("The file has no \"%s\" column filled in.", COL_AUTHORS)
  }
  stop(not_cleaned_error(paste0(
    "This file has not been cleaned with Bibliominer. The analysis reads ",
    "the file exported by the Bibliominer cleaning application, where ",
    "authors are numbered in order (\"1:Varela A.; 2:Okafor M.\"). ", found,
    " Clean the Scopus or Web of Science export first, then import the ",
    "file the cleaning exports.")))
}

# Stable identifier of a document: EID, otherwise DOI, otherwise a hash of the
# title. Needed to join the six tables together. Two documents without EID or
# DOI can share a title ("Preface", "Editorial"): the second becomes "t:...-2",
# the third "t:...-3", in file order, so that they are never merged.
doc_ids <- function(df) {
  n <- nrow(df)
  get <- function(name) if (name %in% names(df)) py_cell(df[[name]]) else rep("", n)
  eid <- get(COL_EID)
  doi <- get(COL_DOI)
  title <- get(COL_TITLE)
  out <- ifelse(nzchar(eid), eid, doi)
  todo <- which(!nzchar(out) & nzchar(title))
  for (i in todo) {
    out[i] <- paste0("t:", substr(digest::digest(enc2utf8(py_lower(title[i])), algo = "md5",
                                                 serialize = FALSE), 1, 16))
  }
  if (length(todo)) {
    ids <- out[todo]
    rank <- stats::ave(seq_along(ids), ids, FUN = seq_along)
    out[todo] <- ifelse(rank > 1L, paste0(ids, "-", rank), ids)
  }
  none <- !nzchar(out)
  out[none] <- sprintf("row:%d", which(none) - 1L)
  out
}

# The database that counted a document's citations, or where it comes from.
named_database <- function(named, database) {
  ifelse(nzchar(named), named,
         ifelse(database %in% CITATION_DATABASES, database, NA_character_))
}

EXPECTED_COLUMNS <- list(
  documents = c(eid = "character", title = "character", year = "integer",
                source = "character", source_abbr = "character", doc_type = "character",
                language = "character", cited_by = "integer", cited_known = "logical",
                cited_by_source = "character", databases = "character", doi = "character",
                link = "character", abstract = "character", open_access = "character",
                issn = "character", publisher = "character", stage = "character",
                correspondence = "character", funding = "character", funded = "logical"),
  authors = c(eid = "character", position = "integer", name = "character",
              full_name = "character", scopus_id = "character"),
  affiliations = c(eid = "character", aff_pos = "integer", raw = "character",
                   labelled = "logical", subparent = "character", parent1 = "character",
                   parent2 = "character", city = "character", site = "character",
                   region = "character", country = "character"),
  author_affiliations = c(eid = "character", position = "integer", aff_pos = "integer",
                          raw = "character"),
  keywords = c(eid = "character", keyword = "character", kind = "character"),
  references = c(eid = "character", ref_pos = "integer", ref_doi = "character",
                 ref_year = "integer", ref_authors = "character", ref_title = "character",
                 ref_raw = "character")
)

# Guaranteed columns of each table, in order, even on an empty corpus:
# downstream code never has to test whether a column exists.
ensure_columns <- function(name, table) {
  types <- EXPECTED_COLUMNS[[name]]
  if (is.null(table) || !nrow(table)) return(empty_table(types))
  for (col in names(types)) {
    if (!col %in% names(table)) data.table::set(table, j = col, value = typed_na(types[[col]], nrow(table)))
  }
  data.table::setcolorder(table, names(types))
  table
}

# Raw table -> the six tidy tables.
build_tables <- function(df) {
  df <- data.table::as.data.table(df)
  missing <- setdiff(REQUIRED_COLUMNS, names(df))
  if (length(missing)) {
    stop("Required columns missing: ", paste(missing, collapse = ", "), ". ",
         "This file does not look like a cleaned Scopus or Web of Science export.",
         call. = FALSE)
  }
  n <- nrow(df)
  col <- function(name) if (name %in% names(df)) py_cell(df[[name]]) else rep("", n)
  raw <- function(name) if (name %in% names(df)) as.character(df[[name]]) else rep(NA_character_, n)
  eid <- doc_ids(df)
  cited <- py_int_float(raw(COL_CITED_BY))

  docs <- data.table::data.table(
    eid = eid,
    title = empty_na(col(COL_TITLE)),
    year = py_int_float(raw(COL_YEAR)),
    source = empty_na(col(COL_SOURCE)),
    source_abbr = empty_na(col(COL_SOURCE_ABBR)),
    doc_type = empty_na(col(COL_DOC_TYPE)),
    language = empty_na(col(COL_LANGUAGE)),
    # 0 when unknown, for the indices; `cited_known` keeps the difference for
    # the means and the uncited.
    cited_by = ifelse(is.na(cited), 0L, cited),
    cited_known = !is.na(cited),
    cited_by_source = named_database(col(COL_CITED_BY_SOURCE), col(COL_DATABASE)),
    databases = named_database(col(COL_DATABASES), col(COL_DATABASE)),
    doi = empty_na(col(COL_DOI)),
    link = empty_na(col(COL_LINK)),
    abstract = empty_na(col(COL_ABSTRACT)),
    open_access = empty_na(col(COL_OPEN_ACCESS)),
    issn = empty_na(col(COL_ISSN)),
    publisher = empty_na(col(COL_PUBLISHER)),
    stage = empty_na(col(COL_STAGE)),
    correspondence = empty_na(col(COL_CORRESPONDENCE)),
    funding = empty_na(col(COL_FUNDING)),
    # NA when the export has neither funding column: unknown, not unfunded.
    funded = if (any(c(COL_FUNDING, COL_FUNDING_TEXT) %in% names(df)))
      nzchar(col(COL_FUNDING)) | nzchar(col(COL_FUNDING_TEXT)) else rep(NA, n)
  )

  au_col <- raw(COL_AUTHORS)
  full_col <- raw(COL_AUTHOR_FULL)
  ids_col <- raw(COL_AUTHOR_IDS)
  aff_col <- raw(COL_AFFILIATIONS)
  awa_col <- raw(COL_AUTHORS_AFF)
  kw_col <- raw(COL_AUTHOR_KW)
  ref_col <- raw(COL_REFERENCES)

  authors <- vector("list", n)
  affs <- vector("list", n)
  auth_affs <- vector("list", n)
  kws <- vector("list", n)
  refs <- vector("list", n)
  read_aff <- affiliation_reader()

  for (i in seq_len(n)) {
    e <- eid[i]
    pa <- parse_authors(au_col[i], full_col[i], ids_col[i])
    if (length(pa$name)) authors[[i]] <- c(list(eid = e), pa)

    parsed_affs <- parse_affiliations(aff_col[i], read_aff)
    if (length(parsed_affs)) {
      recs <- do.call(rbind, lapply(parsed_affs, `[[`, "rec"))
      affs[[i]] <- c(list(eid = e, aff_pos = seq_along(parsed_affs),
                          raw = vapply(parsed_affs, `[[`, character(1), "raw"),
                          labelled = vapply(parsed_affs, function(a) a$labelled, logical(1))),
                     lapply(AFF_COLUMNS, function(c) unname(recs[, c])) |>
                       stats::setNames(AFF_COLUMNS))
    }

    # Author x affiliation: one block per author, in order, possibly with
    # several affiliations; each row points to the matching affiliation.
    awa <- split_list(awa_col[i])
    if (length(awa) && length(pa$name)) {
      ranks <- seq_len(min(length(awa), length(pa$name)))
      found <- lapply(ranks, function(rank) author_affiliation_positions(awa[rank], parsed_affs, read_aff))
      hits <- lengths(lapply(found, `[[`, "pos"))
      if (sum(hits)) {
        auth_affs[[i]] <- list(eid = e, position = rep(pa$position[ranks], hits),
                               aff_pos = unlist(lapply(found, `[[`, "pos"), use.names = FALSE),
                               raw = empty_na(unlist(lapply(found, `[[`, "text"), use.names = FALSE)))
      }
    }

    # Author keywords only: index keywords are assigned by the database.
    k <- parse_keywords(kw_col[i])
    if (length(k)) kws[[i]] <- list(eid = e, keyword = k, kind = "author")

    r <- parse_references(ref_col[i])
    if (length(r$ref_raw)) refs[[i]] <- c(list(eid = e), r)
  }

  # The documents' records, column by column: each is a list of equal-length
  # vectors, its `eid` of length 1.
  bind <- function(x) {
    x <- Filter(Negate(is.null), x)
    if (!length(x)) return(NULL)
    rows <- vapply(x, function(r) max(lengths(r)), integer(1))
    cols <- unique(unlist(lapply(x, names), use.names = FALSE))
    out <- lapply(cols, function(cn) {
      unlist(lapply(seq_along(x), function(i) {
        v <- x[[i]][[cn]]
        if (is.null(v)) rep(NA, rows[i]) else rep_len(v, rows[i])
      }), use.names = FALSE)
    })
    data.table::setDT(stats::setNames(out, cols))[]
  }
  tables <- list(documents = docs, authors = bind(authors), affiliations = bind(affs),
                 author_affiliations = bind(auth_affs), keywords = bind(kws),
                 references = bind(refs))
  stats::setNames(lapply(TABLE_NAMES, function(nm) ensure_columns(nm, tables[[nm]])),
                  TABLE_NAMES)
}

# One institution's name written in two countries names two institutions ("Northeastern
# University" in Shenyang and in Boston): each takes its country, "Northeastern University
# (China)", so no ranking adds them up. Without a country, the name stays as written.
countries_told_apart <- function(f) {
  if (!"country" %in% names(f)) return(f)
  cty <- py_strip(as.character(f$country))
  # A city written in two countries is two cities too: "Cambridge (United Kingdom)".
  for (col in c("parent1", "parent2", "city")) {
    if (!col %in% names(f) || !is.character(f[[col]])) next
    v <- f[[col]]
    nm <- py_strip(v)
    ok <- !is.na(nm) & nzchar(nm) & !is.na(cty) & nzchar(cty) & nm != INDEPENDENT_LABEL
    ok[is.na(ok)] <- FALSE
    if (!any(ok)) next
    pairs <- unique(data.frame(n = nm[ok], c = cty[ok], stringsAsFactors = FALSE))
    counts <- table(pairs$n)
    shared <- names(counts)[counts >= 2]
    if (!length(shared)) next
    hit <- ok & nm %in% shared
    v[hit] <- paste0(nm[hit], " (", cty[hit], ")")
    data.table::set(f, j = col, value = v)
  }
  f
}

# A single spelling per author, organisation and keyword, for all analyses:
# every Scopus identifier takes its most used name, every organisation (up to
# case, accents and punctuation) and every keyword (up to case) its most used
# spelling.
unify_spellings <- function(tables) {
  a <- tables$authors
  if (!is.null(a) && nrow(a) && all(c("scopus_id", "name") %in% names(a))) {
    known <- !is.na(a$scopus_id) & !is.na(a$name)
    if (any(known)) {
      a <- data.table::copy(a)
      names_ <- py_strip(as.character(a$name[known]))
      ids <- a$scopus_id[known]
      best <- most_used_by(ids, names_)
      data.table::set(a, i = which(known), j = "name", value = unname(best[ids]))
      tables$authors <- a
    }
  }
  f <- tables$affiliations
  if (!is.null(f) && nrow(f)) {
    f <- data.table::copy(f)
    for (col in c("subparent", "parent1", "parent2")) {
      if (!col %in% names(f) || !is.character(f[[col]])) next
      v <- f[[col]]
      known <- !is.na(v) & nzchar(py_strip(v))
      if (!any(known)) next
      text <- py_strip(v[known])
      loose <- loose_key(text)
      best <- most_used_by(loose, text)
      v[known] <- unname(best[loose])
      data.table::set(f, j = col, value = v)
    }
    tables$affiliations <- countries_told_apart(f)
  }
  k <- tables$keywords
  if (!is.null(k) && nrow(k) && "keyword" %in% names(k)) {
    known <- !is.na(k$keyword)
    if (any(known)) {
      k <- data.table::copy(k)
      # A keyword loses the acronym it defines ("machine unlearning (MU)").
      text <- without_own_acronym(py_strip(as.character(k$keyword[known])))
      kind <- if ("kind" %in% names(k)) as.character(k$kind[known]) else rep("", length(text))
      norm <- paste0(kind, "|", py_lower(text))
      best <- most_used_by(norm, text)
      data.table::set(k, i = which(known), j = "keyword", value = unname(best[norm]))
      tables$keywords <- k
    }
  }
  tables
}

# Duplicates

DUPLICATES_REMOVED <- "duplicates_removed"

year_text <- function(x) {
  y <- suppressWarnings(as.numeric(as.character(x)))
  ifelse(is.na(y), "", as.character(as.integer(y)))
}

# One version of each document listed twice, so that no indicator counts it
# twice: the same DOI, or, without DOI, the same title (25 characters or more),
# year and authors. The most complete version stays (most references, then most
# citations, then the first in the file) and names the others, with their year,
# in `duplicates_removed`.
drop_duplicate_documents <- function(tables) {
  docs <- data.table::as.data.table(tables$documents)
  if (nrow(docs) < 2) return(tables)
  filled <- if ("doi" %in% names(docs)) is_filled(docs$doi) else rep(FALSE, nrow(docs))
  key <- rep("", nrow(docs))
  key[filled] <- paste0("doi:", py_lower(py_strip(as.character(docs$doi[filled]))))
  title <- norm_title(docs$title)
  a <- data.table::as.data.table(tables$authors)
  a <- a[py_order(a$eid, a$position)]
  a <- a[!is.na(a$name)]
  names_ <- a[, list(n = paste(as.character(name), collapse = "; ")), by = "eid"]
  years <- year_text(docs$year)
  no_doi <- !filled & !is.na(title) & nchar(title) >= 25
  who <- names_$n[match(docs$eid[no_doi], names_$eid)]
  who[is.na(who)] <- ""
  key[no_doi] <- paste0("title:", title[no_doi], "|", years[no_doi], "|", who)
  has <- key != ""
  twice <- unique(key[has][duplicated(key[has])])
  if (!length(twice)) return(tables)
  refs <- data.table::as.data.table(tables$references)
  per <- refs[, list(n = .N), by = "eid"]
  n_refs <- per$n[match(docs$eid, per$eid)]
  n_refs[is.na(n_refs)] <- 0L
  cites <- suppressWarnings(as.numeric(as.character(docs$cited_by)))
  cites[is.na(cites)] <- 0
  removed <- character()
  note <- rep(NA_character_, nrow(docs))
  for (k in py_sort(twice)) {
    rows <- which(key == k)
    best <- rows[py_order(-n_refs[rows], -cites[rows])][1]
    others <- rows[rows != best]
    eids <- as.character(docs$eid[others])
    removed <- c(removed, eids)
    note[best] <- paste(ifelse(nzchar(years[others]), sprintf("%s (%s)", eids, years[others]), eids),
                        collapse = "; ")
  }
  out <- tables
  for (nm in TABLE_NAMES) {
    t <- data.table::as.data.table(tables[[nm]])
    out[[nm]] <- t[!t$eid %in% removed]
  }
  out$documents[, (DUPLICATES_REMOVED) := note[!docs$eid %in% removed]]
  out
}
