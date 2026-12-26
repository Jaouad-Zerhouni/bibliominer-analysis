# Who an author is: one key per person, the same in every analysis.
#
# The key is the Scopus identifier when the file gives one, otherwise the name
# ("name:Wenmormor F."). The label shown is the person's most used name; two
# people with the same name get their identifier beside it.

person_key <- function(authors) {
  ifelse(is.na(authors$scopus_id), paste0("name:", authors$name), authors$scopus_id)
}

# One row per (document, person): eid, key, name, scopus_id, position.
person_rows <- function(corpus) {
  a <- corpus$authors
  a <- a[!is.na(a$name) & nzchar(py_strip(a$name))]
  if (!nrow(a)) {
    return(empty_table(c(eid = "character", key = "character", name = "character",
                         scopus_id = "character", position = "integer")))
  }
  a <- data.table::copy(a)
  a[, key := person_key(a)]
  a <- a[!duplicated(a[, c("eid", "key")])]
  a[, intersect(c("eid", "key", "name", "scopus_id", "position", "full_name"), names(a)),
    with = FALSE]
}

# key -> the name shown. Namesakes are told apart by their given name, from
# their most used full name ("Selrosgar B. (Bruno)", "Selrosgar B. (Beatriz)"); by
# their identifier when it is unknown or the same.
person_labels <- function(rows) {
  if (!nrow(rows)) return(character())
  names_ <- most_used_by(rows$key, as.character(rows$name))
  shared <- duplicated(names_) | duplicated(names_, fromLast = TRUE)
  out <- names_
  given <- character()
  if (any(shared) && "full_name" %in% names(rows)) {
    keep <- rows$key %in% names(names_)[shared] & !is.na(rows$full_name) &
      grepl(",", rows$full_name, fixed = TRUE)
    if (any(keep)) {
      full <- most_used_by(rows$key[keep], as.character(rows$full_name[keep]))
      first <- py_strip(sub("^[^,]*,", "", full))
      full <- full[nzchar(first)]
      given <- stats::setNames(sprintf("%s (%s)", names_[names(full)], first[nzchar(first)]),
                               names(full))
    }
  }
  clash <- names(given)[duplicated(given) | duplicated(given, fromLast = TRUE)]
  for (key in names(names_)[shared & !startsWith(names(names_), "name:")]) {
    out[[key]] <- if (key %in% names(given) && !key %in% clash) given[[key]]
                  else sprintf("%s (%s)", names_[[key]], key)
  }
  out
}

# eid -> number of distinct people signing it.
authors_per_document <- function(corpus) {
  rows <- person_rows(corpus)
  if (!nrow(rows)) return(integer())
  counts <- rows[, .N, by = "eid"]
  stats::setNames(counts$N, counts$eid)
}

# What `with_affiliations` adds to an author ranking: institution and country
# beside the name, affiliations at the end.
AFFILIATION_COLUMNS <- c("institution", "country", "affiliations")

# Where each person signs from in the corpus, one row per key: the institution
# they sign the most documents with (a document counting once per institution;
# a tie goes to the one of their latest document, then to code-point order),
# that institution's country (the one most of those documents give), and all
# their institutions with their documents, the most frequent first. An author
# whose affiliations name no institution gets the country they sign the most
# documents from. `keys`: only these people.
author_affiliations <- function(corpus, keys = NULL) {
  # Built from a list: `data.table(key = ...)` would sort the table instead of naming a column.
  empty <- data.table::as.data.table(list(key = character(), institution = character(),
                                          country = character(), affiliations = character()))
  link <- corpus$author_affiliations
  aff <- corpus$affiliations
  if (!nrow(link) || !nrow(aff) || !nrow(corpus$authors)) return(empty)
  a <- corpus$authors
  a <- a[nonblank(a$name)]
  au <- data.table::as.data.table(list(eid = a$eid, position = a$position, key = person_key(a)))
  if (!is.null(keys)) au <- au[au$key %in% keys]
  rows <- merge(data.table::data.table(eid = link$eid, position = link$position,
                                       aff_pos = link$aff_pos),
                au, by = c("eid", "position"), sort = FALSE)
  if (!nrow(rows)) return(empty)
  m <- match(paste(rows$eid, rows$aff_pos, sep = "\x1f"), paste(aff$eid, aff$aff_pos, sep = "\x1f"))
  m[is.na(rows$aff_pos)] <- NA
  rows[, institution := named_text(aff$parent1[m])]
  rows[, country := named_text(aff$country[m])]
  rows[, year := as.numeric(corpus$documents$year)[match(rows$eid, corpus$documents$eid)]]

  # Documents per (person, institution), the latest of them for the tie.
  named <- rows[!is.na(institution)]
  named <- named[!duplicated(named[, c("key", "eid", "institution")])]
  per_inst <- named[, list(n = .N,
                           latest = if (all(is.na(year))) NA_real_ else max(year, na.rm = TRUE)),
                    by = c("key", "institution")]
  data.table::setorderv(per_inst, c("key", "n", "latest", "institution"), c(1L, -1L, -1L, 1L),
                        na.last = TRUE)
  main <- per_inst[!duplicated(per_inst$key)]
  listed <- per_inst[, list(affiliations = paste0(institution, " (", n, ")", collapse = "; ")),
                     by = "key"]

  # The country: of the main institution's documents, otherwise of all of them.
  placed <- rows[!is.na(country)]
  placed <- placed[!duplicated(placed[, c("key", "eid", "country")])]
  main_of <- main$institution[match(placed$key, main$key)]
  at_main <- most_documents(placed[!is.na(placed$institution) & !is.na(main_of) &
                                     placed$institution == main_of])
  anywhere <- most_documents(placed)

  out <- data.table::as.data.table(list(key = py_sort(unique(rows$key))))
  out[, institution := main$institution[match(key, main$key)]]
  out[, country := unname(at_main[key])]
  out[is.na(country), country := unname(anywhere[key])]
  out[, affiliations := listed$affiliations[match(key, listed$key)]]
  out
}

# The text of a cell, NA when empty.
named_text <- function(x) {
  x <- py_strip(as.character(x))
  x[!is.na(x) & !nzchar(x)] <- NA_character_
  x
}

# key -> the country of most of the person's documents, ties in code-point order.
most_documents <- function(rows) {
  if (!nrow(rows)) return(stats::setNames(character(), character()))
  counts <- rows[, list(n = .N), by = c("key", "country")]
  data.table::setorderv(counts, c("key", "n", "country"), c(1L, -1L, 1L))
  counts <- counts[!duplicated(counts$key)]
  stats::setNames(counts$country, counts$key)
}

# `table` (a ranking with a key column) with institution and country after
# `after` and affiliations at the end (`author_affiliations`); key is dropped.
with_affiliations <- function(table, corpus, after = "scopus_id") {
  found <- author_affiliations(corpus, keys = table$key)
  m <- match(table$key, found$key)
  out <- data.table::copy(data.table::as.data.table(table))
  out[, institution := found$institution[m]]
  out[, country := found$country[m]]
  out[, affiliations := found$affiliations[m]]
  cols <- setdiff(names(table), "key")
  at <- match(after, cols)
  if (is.na(at)) at <- length(cols)
  keep <- c(cols[seq_len(at)], "institution", "country", cols[-seq_len(at)], "affiliations")
  out[, keep, with = FALSE]
}
