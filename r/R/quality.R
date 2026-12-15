# Data quality: what the corpus allows to compute. A missing value can be
# written "", "nan" or "None": each counts as missing.

MISSING_TEXT <- c("", "nan", "none", "na", "null", "<na>", "nat", "-")
READY <- "ready"
PARTIAL <- "partial"
LIMITED <- "limited"

is_filled <- function(x) {
  if (!length(x)) return(logical())
  t <- py_lower(py_strip(as.character(x)))
  !is.na(x) & !t %in% MISSING_TEXT
}

fill_share <- function(x) if (length(x)) py_round(100 * sum(is_filled(x)) / length(x), 1) else 0

readiness_status <- function(share) {
  if (share >= 90) READY else if (share >= 50) PARTIAL else LIMITED
}

DOCUMENT_FIELDS <- list(
  c("title", "Title", "Document lists, local citation matching by title"),
  c("year", "Year", "Everything time-based: production, growth, trends"),
  c("source", "Source", "Sources, Bradford, SCImago"),
  c("doc_type", "Document type", "Type filter and breakdown"),
  c("cited_by", "Citations", "All impact indices: h, g, i10, e, m"),
  c("doi", "DOI", "Local citation matching, deduplication"),
  c("issn", "ISSN", "SCImago matching, hence quartiles and SJR"),
  c("abstract", "Abstract", "Text mining on abstracts"),
  c("open_access", "Open access", "Open access status and routes"),
  c("publisher", "Publisher", "Publisher breakdown"),
  c("language", "Language", "Language breakdown")
)

#' Data quality
#'
#' `field_completeness()`: fill rate of every document field and what it
#' conditions. `table_completeness()`: the same for the linked tables.
#' `duplicates()`: probable duplicates, by DOI then by normalised title.
#' `anomalies()`: inconsistencies that distort the indicators without an
#' error. `indicator_readiness()`: which analysis is reliable on this corpus,
#' with its real coverage. `quality_summary()`: how many analyses are fully
#' usable.
#'
#' @param corpus A `bibliominer_corpus`.
#' @return A data frame or a named list.
#' @examples
#' corpus <- example_corpus()
#' field_completeness(corpus)
#' quality_summary(corpus)
#' @export
field_completeness <- function(corpus) {
  check_corpus(corpus)
  docs <- corpus$documents
  if (!nrow(docs)) {
    return(data.frame(field = character(), label = character(), filled = integer(),
                      total = integer(), share = numeric(), status = character(),
                      unlocks = character()))
  }
  total <- nrow(docs)
  rows <- lapply(DOCUMENT_FIELDS, function(f) {
    filled <- if (f[1] %in% names(docs)) sum(is_filled(docs[[f[1]]])) else 0L
    share <- if (f[1] %in% names(docs)) py_round(100 * filled / total, 1) else 0
    data.frame(field = f[1], label = f[2], filled = filled, total = total, share = share,
               status = if (f[1] %in% names(docs)) readiness_status(share) else LIMITED,
               unlocks = f[3], stringsAsFactors = FALSE)
  })
  as_result(do.call(rbind, rows))
}

# The affiliations that must have a city: "site: virtual" has none by decision.
with_a_city <- function(affiliations) {
  if (!"site" %in% names(affiliations)) return(affiliations)
  keep <- py_lower(py_strip(ifelse(is.na(affiliations$site), "", affiliations$site))) != VIRTUAL_SITE
  affiliations[keep]
}

TABLE_CHECKS <- list(c("authors", "name"), c("authors", "scopus_id"),
                     c("affiliations", "parent1"), c("affiliations", "subparent"),
                     c("affiliations", "city"), c("affiliations", "country"),
                     c("keywords", "keyword"), c("references", "ref_doi"),
                     c("references", "ref_year"), c("references", "ref_title"))

#' @rdname field_completeness
#' @export
table_completeness <- function(corpus) {
  check_corpus(corpus)
  rows <- lapply(TABLE_CHECKS, function(chk) {
    table <- corpus[[chk[1]]]
    if (is.null(table) || !nrow(table) || !chk[2] %in% names(table)) {
      return(data.frame(table = chk[1], field = chk[2], filled = 0L,
                        total = if (is.null(table)) 0L else nrow(table), share = 0,
                        status = LIMITED, stringsAsFactors = FALSE))
    }
    if (chk[1] == "affiliations" && chk[2] == "city") table <- with_a_city(table)
    n <- nrow(table)
    filled <- if (n) sum(is_filled(table[[chk[2]]])) else 0L
    share <- if (n) py_round(100 * filled / n, 1) else 0
    data.frame(table = chk[1], field = chk[2], filled = filled, total = n, share = share,
               status = readiness_status(share), stringsAsFactors = FALSE)
  })
  as_result(do.call(rbind, rows))
}

#' @rdname field_completeness
#' @export
duplicates <- function(corpus) {
  check_corpus(corpus)
  empty <- data.frame(kind = character(), key = character(), documents = integer(),
                      titles = character(), status = character())
  docs <- corpus$documents
  if (!nrow(docs)) return(empty)
  short <- function(t) ifelse(is.na(t), "None", substr(t, 1, 60))
  rows <- list()
  if (DUPLICATES_REMOVED %in% names(docs)) {
    kept <- docs[is_filled(docs[[DUPLICATES_REMOVED]])]
    has_doi <- if ("doi" %in% names(kept)) is_filled(kept$doi) else rep(FALSE, nrow(kept))
    found <- lapply(seq_len(nrow(kept)), function(i) {
      left <- as.character(kept[[DUPLICATES_REMOVED]][i])
      if (has_doi[i]) {
        kind <- "DOI"
        key <- py_lower(py_strip(as.character(kept$doi[i])))
      } else {
        kind <- "Title"
        key <- substr(normalize_title(kept$title[i]), 1, 80)
      }
      year <- year_text(kept$year[i])
      here <- if (nzchar(year)) sprintf("%s (%s)", kept$eid[i], year) else as.character(kept$eid[i])
      list(kind = kind, key = key, documents = 1L + length(strsplit(left, "; ", fixed = TRUE)[[1]]),
           titles = short(kept$title[i]),
           status = sprintf("Counted once: %s kept, %s left out", here, left))
    })
    if (length(found)) {
      rows <- found[py_order(vapply(found, `[[`, "", "kind"), vapply(found, `[[`, "", "key"))]
    }
  }
  if ("title" %in% names(docs)) {
    key <- normalize_title(docs$title)
    ok <- nchar(key) >= 25
    for (k in py_sort(unique(key[ok]))) {
      sel <- ok & key == k
      if (sum(sel) > 1) {
        rows[[length(rows) + 1L]] <- list(kind = "Title", key = substr(k, 1, 80), documents = sum(sel),
                                          titles = paste(short(docs$title[sel]), collapse = " | "),
                                          status = "Counted separately: different DOI, year or authors")
      }
    }
  }
  if (!length(rows)) return(empty)
  out <- data.table::rbindlist(rows)
  as_result(out[py_order(-documents)])
}

#' @rdname field_completeness
#' @export
anomalies <- function(corpus) {
  check_corpus(corpus)
  docs <- corpus$documents
  if (!nrow(docs)) {
    return(data.frame(check = character(), documents = integer(), share = numeric(),
                      severity = character(), detail = character()))
  }
  total <- nrow(docs)
  years <- docs$year
  cites <- docs$cited_by
  complete <- complete_years(corpus)
  final_last <- if (length(complete)) max(as.integer(names(complete))) else NULL
  eids <- unique(docs$eid)
  row <- function(check, n, severity, detail) {
    data.frame(check = check, documents = as.integer(n),
               share = if (total) py_round(100 * n / total, 1) else 0,
               severity = severity, detail = detail, stringsAsFactors = FALSE)
  }
  as_result(rbind(
    row("Missing year", sum(is.na(years)), "high", "Excluded from every time-based indicator."),
    row("Article in press", sum(is_in_press(docs)), "low",
        paste0("Not yet in a volume, often dated to the next year: left out of the ",
               "growth rates (CAGR, AGR, RGR).")),
    row("Year after the last complete year",
        if (!is.null(final_last)) sum(!is.na(years) & years > final_last) else 0L, "low",
        paste0("An unfinished last year (indexing in progress, or dated to the next ",
               "volume): left out of the growth rates; it stretches the time axis.")),
    row("Negative or unreadable citations", sum(!is.na(cites) & cites < 0), "high",
        "Impact indices would be wrong."),
    row("No author", length(setdiff(eids, corpus$authors$eid)), "high",
        "Absent from author rankings and from co-authorship."),
    row("No affiliation", length(setdiff(eids, corpus$affiliations$eid)), "medium",
        "Absent from institutions, cities and countries."),
    row("No reference", length(setdiff(eids, corpus$references$eid)), "medium",
        "Cannot cite locally, nor take part in coupling."),
    row("No keyword", length(setdiff(eids, corpus$keywords$eid)), "medium",
        "Absent from co-word, thematic map and evolution.")
  ))
}

#' @rdname field_completeness
#' @export
indicator_readiness <- function(corpus) {
  check_corpus(corpus)
  docs <- corpus$documents
  if (!nrow(docs)) {
    return(data.frame(analysis = character(), status = character(), coverage = numeric(),
                      basis = character(), note = character()))
  }
  share_of <- function(table, field) {
    t <- corpus[[table]]
    if (is.null(t) || !nrow(t) || !field %in% names(t)) return(0)
    if (table == "affiliations" && field == "city") {
      t <- with_a_city(t)
      if (!nrow(t)) return(0)
    }
    py_round(100 * sum(is_filled(t[[field]])) / nrow(t), 1)
  }
  rows <- list()
  add <- function(analysis, coverage, basis, note) {
    rows[[length(rows) + 1L]] <<- data.frame(analysis = analysis,
                                             status = readiness_status(coverage),
                                             coverage = coverage, basis = basis, note = note,
                                             stringsAsFactors = FALSE)
  }
  add("Production and growth", fill_share(docs$year), "Publication year",
      "Documents without a year are excluded from every time series.")
  add("Impact indices (h, g, i10, e, m)", fill_share(docs$cited_by), "Citation count",
      "Computed on THIS corpus, not on each person's whole body of work.")
  add("Author analysis", share_of("authors", "name"), "Author names",
      sprintf(paste0("Scopus identifier present on %s %% of rows, homonyms are only ",
                     "separable where it is."), py_fixed(share_of("authors", "scopus_id"), 0)))
  add("Institutions", share_of("affiliations", "parent1"), "Parent organisation",
      sprintf("Internal units filled on %s %% of affiliations.",
              py_fixed(share_of("affiliations", "subparent"), 0)))
  add("Cities and geography", share_of("affiliations", "city"), "City",
      "Drives the local / national / international collaboration scale.")
  add("Keywords and thematic map", share_of("keywords", "keyword"), "Keywords",
      "Co-word, thematic map and evolution all rest on this field.")
  add("Text mining", fill_share(docs$abstract), "Abstract",
      "Terms are extracted from titles and abstracts.")
  add("Local citations and historiograph", share_of("references", "ref_doi"), "Reference DOIs",
      sprintf("%d internal citation links actually matched.", nrow(citation_pairs(corpus))))
  cov <- tryCatch(scimago_coverage(corpus), error = function(e) e)
  if (inherits(cov, "error")) {
    add("SCImago quartiles and SJR", 0, "ISSN matching",
        paste("Reference file unreadable:", conditionMessage(cov)))
  } else {
    add("SCImago quartiles and SJR", cov$document_share, "ISSN matching",
        sprintf("%d of %d sources matched.", cov$matched_sources, cov$sources))
  }
  add("Open access", fill_share(docs$open_access), "Open access flag",
      "Scopus only flags OPEN articles; a blank is not a closed article.")
  as_result(do.call(rbind, rows))
}

#' @rdname field_completeness
#' @export
quality_summary <- function(corpus) {
  check_corpus(corpus)
  readiness <- indicator_readiness(corpus)
  if (!nrow(readiness)) {
    return(list(documents = 0L, analyses = 0L, ready = 0L, partial = 0L, limited = 0L,
                duplicate_groups = 0L, high_severity_issues = 0L, mean_coverage = 0))
  }
  anom <- anomalies(corpus)
  list(documents = nrow(corpus$documents), analyses = nrow(readiness),
       ready = sum(readiness$status == READY), partial = sum(readiness$status == PARTIAL),
       limited = sum(readiness$status == LIMITED), duplicate_groups = nrow(duplicates(corpus)),
       high_severity_issues = sum(anom$severity == "high" & anom$documents > 0),
       mean_coverage = py_round(mean(readiness$coverage), 1))
}
