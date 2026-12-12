# Countries of the main author, SCP and MCP.
#
# SCP: all authors from the same country; MCP: at least two. The
# corresponding author is the author of the "Correspondence Address", matched
# to the document's authors (their cleaned affiliation gives the country),
# otherwise the country written at the end of the address; a document
# without a usable address falls back on its first author, and the table
# says how many (`first_author_fallback`).

LEAD_COLS <- c("country", "documents", "scp", "mcp", "mcp_ratio", "citations",
               "citations_per_document")

fold_lower <- function(x) py_lower(strip_combining(stringi::stri_trans_nfkd(as.character(x))))

alnum_only <- function(x) stringi::stri_replace_all_regex(x, "[^\\p{L}\\p{N}]", "")

# (surname key, first initial) of "D.L. Trejo-Arroyo" or "Trejo-Arroyo D.L.".
name_key <- function(name) {
  if (is.na(name) || !nzchar(py_strip(name))) return(NULL)
  words <- stringi::stri_split_regex(py_strip(name), "\\s+")[[1]]
  words <- words[nzchar(words)]
  stripped <- gsub("^[.,]+|[.,]+$", "", words)
  is_initial <- grepl(".", words, fixed = TRUE) | nchar(stripped) == 1
  initials <- words[is_initial]
  surname <- words[!words %in% initials]
  if (!length(surname)) return(NULL)
  key <- alnum_only(fold_lower(paste(surname, collapse = " ")))
  first <- stringi::stri_extract_first_regex(fold_lower(paste(initials, collapse = "")), "\\p{L}")
  c(key, if (is.na(first)) "" else first)
}

# eid, position, country, aff_pos: every author's countries.
countries_of_authors <- function(corpus, aff) {
  link <- corpus$author_affiliations
  if (!nrow(link) || !nrow(aff)) {
    return(data.table::data.table(eid = character(), position = integer(), country = character(),
                                  aff_pos = integer()))
  }
  l <- data.table::data.table(eid = link$eid, position = link$position, aff_pos = link$aff_pos)
  l <- l[!is.na(aff_pos)]
  a <- data.table::data.table(eid = aff$eid, aff_pos = aff$aff_pos, country = aff$country)
  m <- merge(l, a, by = c("eid", "aff_pos"), sort = FALSE)
  m <- m[py_order(m$eid, m$position, m$aff_pos), c("eid", "position", "country", "aff_pos")]
  m
}

first_author_lead <- function(corpus, aff) {
  linked <- countries_of_authors(corpus, aff)
  first <- linked[!is.na(position) & position == 1]
  lead <- first[!duplicated(first$eid), c("eid", "country")]
  missing <- setdiff(unique(aff$eid), lead$eid)
  if (length(missing)) {
    fb <- aff[aff$eid %in% missing]
    fb <- fb[py_order(fb$aff_pos)]
    fb <- fb[!duplicated(fb$eid), c("eid", "country")]
    lead <- data.table::rbindlist(list(lead, fb))
  }
  lead
}

corresponding_lead <- function(corpus, aff) {
  docs <- corpus$documents
  corr <- docs$correspondence
  first <- first_author_lead(corpus, aff)
  if (is.null(corr) || all(is.na(corr))) return(first[, fallback := TRUE])
  linked <- countries_of_authors(corpus, aff)
  linked <- linked[!duplicated(linked[, c("eid", "position")])]
  country_of <- stats::setNames(linked$country, paste(linked$eid, linked$position, sep = "\x1f"))
  au <- corpus$authors[!is.na(corpus$authors$name)]
  keys <- lapply(au$name, name_key)
  by_doc <- split(seq_len(nrow(au)), au$eid)
  ctry <- unique(aff$country[!is.na(aff$country)])
  known <- stats::setNames(ctry, alnum_only(fold_lower(ctry)))
  known <- known[!duplicated(names(known), fromLast = TRUE)]
  rows <- list()
  for (i in seq_len(nrow(docs))) {
    cell <- corr[i]
    if (is.na(cell) || !nzchar(py_strip(cell))) next
    e <- docs$eid[i]
    parts <- py_strip(strsplit(cell, ";", fixed = TRUE)[[1]])
    key <- name_key(parts[1])
    country <- NA_character_
    if (!is.null(key)) {
      idx <- by_doc[[e]]
      if (length(idx)) {
        pos <- au$position[idx]
        idx <- idx[py_order(is.na(pos), pos)]
        for (j in idx) {
          other <- keys[[j]]
          if (!is.null(other) && other[1] == key[1] &&
              (!nzchar(key[2]) || !nzchar(other[2]) || other[2] == key[2])) {
            country <- unname(country_of[paste(e, au$position[j], sep = "\x1f")])
            if (!is.na(country) && nzchar(country)) break
          }
        }
      }
    }
    if (is.na(country) && length(parts) > 1) {
      pieces <- py_strip(strsplit(parts[2], ",", fixed = TRUE)[[1]])
      pieces <- pieces[nzchar(pieces)]
      for (size in 1:2) {
        if (length(pieces) >= size) {
          tail_ <- alnum_only(fold_lower(paste(utils::tail(pieces, size), collapse = ", ")))
          if (tail_ %in% names(known)) {
            country <- unname(known[tail_])
            break
          }
        }
      }
    }
    if (!is.na(country) && nzchar(country)) {
      rows[[length(rows) + 1L]] <- list(eid = e, country = country, fallback = FALSE)
    }
  }
  lead <- if (length(rows)) data.table::rbindlist(rows) else
    data.table::data.table(eid = character(), country = character(), fallback = logical())
  rest <- first[!first$eid %in% lead$eid][, fallback := TRUE]
  data.table::rbindlist(list(lead, rest), use.names = TRUE)
}

lead_table <- function(corpus, lead, per_doc, n) {
  if (!nrow(lead)) return(stats::setNames(data.frame(matrix(nrow = 0, ncol = 7)), LEAD_COLS))
  lead <- data.table::copy(lead)
  cites <- citations_of(corpus)[match(lead$eid, corpus$documents$eid)]
  cites[is.na(cites)] <- 0L
  lead[, citations := cites]
  nc <- unname(per_doc[lead$eid])
  nc[is.na(nc)] <- 1L
  lead[, is_mcp := nc > 1]
  has_fb <- "fallback" %in% names(lead)
  lead <- lead[!is.na(country)]
  out <- lead[, c(list(documents = data.table::uniqueN(eid), mcp = as.integer(sum(is_mcp)),
                       citations = as.integer(sum(citations))),
                  if (has_fb) list(first_author_fallback = as.integer(sum(fallback)))),
              keyby = "country"]
  out[, scp := documents - mcp]
  out[, mcp_ratio := np_round(100 * mcp / documents, 1)]
  out[, citations_per_document := np_round(citations / documents, 2)]
  cols <- c(LEAD_COLS, if (has_fb) "first_author_fallback")
  out <- out[py_order(-documents, -citations), cols, with = FALSE]
  as_result(head_n(out, if (!is.null(n) && n == 0) NULL else n))
}

signed_countries <- function(corpus) {
  aff <- corpus$affiliations
  aff <- aff[nonblank(aff$country)]
  per <- aff[, list(n = data.table::uniqueN(country)), by = "eid"]
  list(aff = aff, per_doc = stats::setNames(per$n, per$eid))
}

#' Countries of the main author
#'
#' `first_author_countries()` and `corresponding_author_countries()`:
#' documents by country of the first or of the corresponding author, with
#' single-country (SCP) and multiple-country (MCP) publications;
#' `first_author_fallback` counts the documents read by their first author
#' for want of a usable correspondence address. `countries_impact()`: h, g
#' and m per country, in full counting.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param n How many countries; `NULL` for all.
#' @param min_documents The fewest documents shown.
#' @return A data frame.
#' @examples
#' corpus <- example_corpus()
#' first_author_countries(corpus, n = 5)
#' countries_impact(corpus, n = 5)
#' @export
first_author_countries <- function(corpus, n = 20) {
  check_corpus(corpus)
  s <- signed_countries(corpus)
  if (!nrow(s$aff)) return(stats::setNames(data.frame(matrix(nrow = 0, ncol = 7)), LEAD_COLS))
  lead_table(corpus, first_author_lead(corpus, s$aff), s$per_doc, n)
}

#' @rdname first_author_countries
#' @export
corresponding_author_countries <- function(corpus, n = 20) {
  check_corpus(corpus)
  s <- signed_countries(corpus)
  if (!nrow(s$aff)) {
    return(stats::setNames(data.frame(matrix(nrow = 0, ncol = 8)),
                           c(LEAD_COLS, "first_author_fallback")))
  }
  lead_table(corpus, corresponding_lead(corpus, s$aff), s$per_doc, n)
}

#' @rdname first_author_countries
#' @export
countries_impact <- function(corpus, n = 20, min_documents = 1) {
  check_corpus(corpus)
  cols <- c("country", "documents", "citations", "h_index", "g_index", "m_index",
            "first_year", "last_year")
  aff <- corpus$affiliations
  aff <- aff[nonblank(aff$country)]
  if (!nrow(aff)) return(stats::setNames(data.frame(matrix(nrow = 0, ncol = 8)), cols))
  pairs <- unique(aff[, c("eid", "country")])
  d <- corpus$documents
  m <- match(pairs$eid, d$eid)
  pairs[, citations := citations_of(corpus)[m]]
  pairs[is.na(citations), citations := 0L]
  pairs[, year := d$year[m]]
  corpus_last <- if (any(!is.na(d$year))) max(d$year, na.rm = TRUE) else NA
  out <- pairs[, {
    h <- h_index(citations)
    fy <- if (all(is.na(year))) NA_integer_ else min(year, na.rm = TRUE)
    ly <- if (all(is.na(year))) NA_integer_ else max(year, na.rm = TRUE)
    list(documents = data.table::uniqueN(eid), citations = as.integer(sum(citations)),
         h_index = h, g_index = g_index(citations), m_index = m_index(h, fy, corpus_last),
         first_year = as.integer(fy), last_year = as.integer(ly))
  }, by = "country"]
  out <- out[documents >= min_documents][py_order(-h_index, -citations, -documents)]
  as_result(head_n(out, if (!is.null(n) && n == 0) NULL else n))
}
