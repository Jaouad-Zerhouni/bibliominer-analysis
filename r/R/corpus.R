# The corpus: six tidy tables linked by `eid`. Every function of the package
# takes a corpus first, so that a pipeline reads
#
#   corpus <- read_corpus("corpus_cleaned.csv")
#   corpus |> filter_corpus(years = c(2023, 2025)) |> authors_impact(n = 10)

new_corpus <- function(tables, source_path = NULL, prepared = FALSE) {
  # Before any analysis: one spelling per author and keyword, English titles
  # and author keywords only. `prepared` skips it for tables taken from a
  # prepared corpus (a filter, a keyword removed).
  if (!prepared) tables <- unify_spellings(english_only(drop_duplicate_documents(tables)))
  out <- lapply(TABLE_NAMES, function(nm) data.table::as.data.table(tables[[nm]]))
  names(out) <- TABLE_NAMES
  out$source_path <- if (is.null(source_path)) NULL else as.character(source_path)
  structure(out, class = "bibliominer_corpus")
}

check_corpus <- function(corpus) {
  if (!inherits(corpus, "bibliominer_corpus")) {
    stop("`corpus` must be a corpus read with read_corpus().", call. = FALSE)
  }
  invisible(corpus)
}

#' Read a corpus cleaned with Bibliominer
#'
#' `read_corpus()` reads the CSV exported by the Bibliominer cleaning
#' application and builds the six tables every analysis reads: documents,
#' authors, affiliations, author_affiliations, keywords and references.
#'
#' A Scopus or Web of Science export that did not go through the cleaning is
#' refused with an error of class `NotCleanedError`: the analysis would draw
#' wrong numbers from it without saying so (one author counted under two
#' spellings, no cities, co-citation on free text). The cleaned file is
#' recognised by its numbered authors (`1:...; 2:...`), which only the cleaning
#' export writes.
#'
#' `corpus_from_data_frame()` builds a corpus from a table assembled in memory,
#' without that check; `corpus_from_tables()` rebuilds one from its six tables,
#' as a server does after reading them back.
#'
#' @param path Path of the cleaned CSV.
#' @param df A data frame with the export's columns.
#' @param tables A named list of the six tables (see [corpus_tables()]).
#' @return A `bibliominer_corpus`: a list of six `data.table`s.
#' @examples
#' corpus <- example_corpus()
#' corpus
#' @export
read_corpus <- function(path) {
  df <- read_export(path)
  check_cleaned(df)
  new_corpus(build_tables(df), source_path = path)
}

#' @rdname read_corpus
#' @export
corpus_from_data_frame <- function(df) new_corpus(build_tables(df))

#' @rdname read_corpus
#' @export
corpus_from_tables <- function(tables) new_corpus(tables)

#' The six tables of a corpus
#'
#' @param corpus A `bibliominer_corpus`.
#' @return A named list of `data.table`s: documents, authors, affiliations,
#'   author_affiliations, keywords, references.
#' @examples
#' corpus <- example_corpus()
#' tables <- corpus_tables(corpus)
#' names(tables)
#' @export
corpus_tables <- function(corpus) {
  check_corpus(corpus)
  stats::setNames(lapply(TABLE_NAMES, function(nm) corpus[[nm]]), TABLE_NAMES)
}

# A new corpus from modified tables, the spellings of the whole corpus kept.
derive_corpus <- function(corpus, tables) {
  new_corpus(tables, source_path = corpus$source_path, prepared = TRUE)
}

#' Size of a corpus
#'
#' `n_documents()`, `n_authors()` (the Scopus identifier if it exists,
#' otherwise the name), `n_institutions()` (distinct parent organisations,
#' parent 1 and parent 2) and `year_range()`.
#'
#' @param corpus A `bibliominer_corpus`.
#' @return An integer; `year_range()` returns `c(min, max)` or `NULL`.
#' @examples
#' corpus <- example_corpus()
#' n_documents(corpus)
#' n_authors(corpus)
#' year_range(corpus)
#' @export
n_documents <- function(corpus) nrow(check_corpus(corpus)$documents)

#' @rdname n_documents
#' @export
n_authors <- function(corpus) {
  a <- check_corpus(corpus)$authors
  if (!nrow(a)) return(0L)
  key <- ifelse(is.na(a$scopus_id), paste0("name:", a$name), a$scopus_id)
  length(unique(key))
}

#' @rdname n_documents
#' @export
n_institutions <- function(corpus) {
  rows <- institution_rows(check_corpus(corpus)$affiliations)
  if (!nrow(rows)) return(0L)
  length(unique(rows$institution))
}

#' @rdname n_documents
#' @export
year_range <- function(corpus) {
  y <- check_corpus(corpus)$documents$year
  y <- y[!is.na(y)]
  if (!length(y)) return(NULL)
  c(min(y), max(y))
}

#' @export
print.bibliominer_corpus <- function(x, ...) {
  y <- year_range(x)
  span <- if (is.null(y)) "?" else paste0(y[1], "-", y[2])
  cat(sprintf("<Corpus %d documents, %s, %d authors, %d institutions>\n",
              n_documents(x), span, n_authors(x), n_institutions(x)))
  invisible(x)
}

n_distinct <- function(x) length(unique(x[!is.na(x)]))

#' Key figures of a corpus
#'
#' What the application's home page displays: documents, years, authors,
#' affiliations as written, institutions, countries, sources, author keywords,
#' references, citations and documents without references.
#'
#' @param object A `bibliominer_corpus`.
#' @param ... Not used.
#' @return A named list.
#' @examples
#' corpus <- example_corpus()
#' summary(corpus)
#' @export
summary.bibliominer_corpus <- function(object, ...) {
  y <- year_range(object)
  d <- object$documents
  k <- object$keywords
  list(
    documents = nrow(d),
    year_min = if (is.null(y)) NULL else y[1],
    year_max = if (is.null(y)) NULL else y[2],
    authors = n_authors(object),
    # Distinct affiliations as written: the standardisation work, not the institutions.
    affiliations = n_distinct(object$affiliations$raw),
    institutions = n_institutions(object),
    countries = n_distinct(object$affiliations$country),
    sources = n_distinct(d$source),
    keywords = n_distinct(k$keyword[k$kind == "author"]),
    references = nrow(object$references),
    citations = sum(as.numeric(d$cited_by), na.rm = TRUE),
    documents_without_references = length(setdiff(unique(d$eid), object$references$eid))
  )
}

as_terms <- function(x) if (is.null(x)) NULL else as.character(unlist(x))

#' Restrict a corpus
#'
#' Returns a new corpus; the original is not modified. It is what the
#' interface's filter bar drives: every indicator is then recomputed on the
#' new corpus.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param years A range `c(first, last)`, an end left open with `NA`
#'   (`c(2020, NA)`: 2020 onwards); a list keeps those years only
#'   (`list(2015, 2020)`: 2015 and 2020), and so does a vector of another length.
#' @param doc_types,countries,sources Values of the document type, the
#'   affiliation country and the source title.
#' @param keywords The documents carrying one of these author keywords (case,
#'   accents, punctuation and plural do not matter; `"estimat*"` for every
#'   keyword starting with "estimat").
#' @param text The documents in which one of these terms is written, as a
#'   whole word or phrase, in `text_fields`; `"classifier*"` also finds "classifiers".
#'   For all the terms, chain the filters.
#' @param text_fields Among "title", "abstract", "keywords".
#' @param authors Scopus identifiers ("57000000009", the safe way) or names
#'   ("Wenmormor F.", every namesake then).
#' @param institutions Organisations, parent or unit (case, accents and
#'   punctuation do not matter).
#' @param languages The documents written in one of these languages, and those
#'   whose language the file does not state.
#' @param eids These documents only.
#' @param min_citations The documents cited at least that many times.
#' @param databases The documents found in one of these databases ("Scopus",
#'   "Web of Science"), in both ("Scopus and Web of Science") or in one only
#'   ("Scopus only").
#' @param open_access `TRUE` for the documents the export flags as open,
#'   `FALSE` for the others.
#' @param in_press `FALSE` leaves out the articles in press.
#' @param quartiles The documents whose journal is in one of these SCImago
#'   quartiles ("Q1" to "Q4", or "Not indexed"), read in the SCImago list
#'   installed ([install_scimago()]) or the file `scimago`.
#' @param scimago Another SCImago file, for `quartiles`.
#' @param exclude The documents to leave out, a named list with the names and
#'   rules above (`list(countries = "China", keywords = "review")`): a document
#'   matching any of them goes. For `languages`, only the documents that state
#'   the language go.
#' @param cities The documents with an affiliation in one of these cities
#'   (the city of the cleaned affiliation).
#' @param funded `TRUE` for the documents with Funding Details or Funding
#'   Texts filled, `FALSE` for those without; a file without these columns
#'   keeps no document either way.
#' @param collaboration One or more of `"single"` (one author), `"national"`
#'   (several authors, at most one country) and `"international"` (two
#'   countries or more).
#' @param actors_only With `countries`, `cities` or `institutions`: the
#'   documents are kept as above, and in them only the affiliations matching
#'   these filters and the authors who sign from them. The rankings, profiles
#'   and networks of authors, institutions, cities and countries then show
#'   these actors alone; team sizes and collaboration count them alone too.
#'   Without one of these three filters it changes nothing.
#' @return A `bibliominer_corpus`.
#' @examples
#' corpus <- example_corpus()
#' recent <- filter_corpus(corpus, years = c(2022, 2024))
#' ai <- filter_corpus(corpus, text = c("machine learning", "neural network*"))
#' cited <- filter_corpus(corpus, min_citations = 10, exclude = list(doc_types = "Review"))
#' spain <- filter_corpus(corpus, countries = "Spain", actors_only = TRUE)
#' @export
filter_corpus <- function(corpus, years = NULL, doc_types = NULL, countries = NULL,
                          sources = NULL, keywords = NULL, text = NULL,
                          text_fields = TEXT_FIELDS, authors = NULL, institutions = NULL,
                          languages = NULL, eids = NULL, min_citations = NULL,
                          databases = NULL, open_access = NULL, in_press = TRUE,
                          quartiles = NULL, scimago = NULL, exclude = NULL, cities = NULL,
                          funded = NULL, collaboration = NULL, actors_only = FALSE) {
  check_corpus(corpus)
  d <- corpus$documents
  keep <- rep(TRUE, nrow(d))
  if (length(exclude)) keep <- keep & !d$eid %in% excluded_eids(corpus, exclude, text_fields)
  if (length(min_citations) && !is.na(min_citations) && min_citations > 0) {
    cites <- suppressWarnings(as.numeric(d$cited_by))
    cites[is.na(cites)] <- 0
    keep <- keep & cites >= as.integer(min_citations)
  }
  if (length(databases)) keep <- keep & documents_in_databases(d, as_terms(databases))
  if (!is.null(open_access)) {
    is_open <- if (is.null(d$open_access)) rep(FALSE, nrow(d)) else lengths(routes_of(d$open_access)) > 0
    keep <- keep & is_open == isTRUE(open_access)
  }
  if (!isTRUE(in_press)) keep <- keep & !is_in_press(d)
  if (length(quartiles)) {
    q <- quartile_per_document(corpus, scimago, NULL)
    keep <- keep & d$eid %in% q$eid[q$quartile %in% py_strip(as_terms(quartiles))]
  }
  if (!is.null(eids)) keep <- keep & as.character(d$eid) %in% as.character(unlist(eids))
  if (length(languages)) {
    wanted <- py_lower(py_strip(as_terms(languages)))
    langs <- lapply(d$language, languages_of)
    keep <- keep & vapply(langs, function(l) !length(l) || any(py_lower(l) %in% wanted),
                          logical(1))
  }
  if (length(authors)) keep <- keep & d$eid %in% documents_with_authors(corpus, as_terms(authors))
  if (length(institutions)) {
    keep <- keep & d$eid %in% documents_with_institutions(corpus, as_terms(institutions))
  }
  if (length(keywords)) keep <- keep & d$eid %in% documents_with_keywords(corpus, as_terms(keywords))
  if (length(text)) {
    keep <- keep & d$eid %in% documents_with_text(corpus, as_terms(text), text_fields)
  }
  if (length(years)) {
    yr <- d$year
    if (!is.list(years) && length(years) == 2) {
      years <- as.integer(years)
      inside <- !is.na(yr)
      if (!is.na(years[1])) inside <- inside & yr >= years[1]
      if (!is.na(years[2])) inside <- inside & yr <= years[2]
      keep <- keep & inside
    } else {
      keep <- keep & yr %in% as.integer(unlist(years))
    }
  }
  if (length(doc_types)) keep <- keep & d$doc_type %in% as_terms(doc_types)
  if (length(sources)) keep <- keep & d$source %in% as_terms(sources)
  if (length(countries)) {
    a <- corpus$affiliations
    keep <- keep & d$eid %in% a$eid[a$country %in% as_terms(countries)]
  }
  if (length(cities)) {
    a <- corpus$affiliations
    keep <- keep & d$eid %in% a$eid[a$city %in% as_terms(cities)]
  }
  if (!is.null(funded)) {
    flag <- if (is.null(d$funded)) rep(NA, nrow(d)) else as.logical(d$funded)
    keep <- keep & !is.na(flag) & flag == isTRUE(funded)
  }
  if (length(collaboration)) {
    wanted <- as_terms(collaboration)
    unknown <- setdiff(wanted, COLLABORATION_KINDS)
    if (length(unknown)) {
      stop(sprintf("collaboration: %s is not one of %s", paste(unknown, collapse = ", "),
                   paste(COLLABORATION_KINDS, collapse = ", ")), call. = FALSE)
    }
    kinds <- collaboration_kinds(corpus)
    keep <- keep & kinds[as.character(d$eid)] %in% wanted
  }
  ids <- unique(d$eid[keep])
  tables <- list(documents = d[keep])
  for (nm in TABLE_NAMES[-1]) {
    t <- corpus[[nm]]
    tables[[nm]] <- t[t$eid %in% ids]
  }
  if (isTRUE(actors_only) && (length(countries) || length(cities) || length(institutions))) {
    tables <- keep_matching_actors(tables, countries, cities, institutions)
  }
  derive_corpus(corpus, tables)
}

# `filter_corpus(actors_only = TRUE)`: only the affiliations matching every one of
# `countries`, `cities` and `institutions` given, the author links to them, and the
# authors who sign from at least one of them.
keep_matching_actors <- function(tables, countries, cities, institutions) {
  aff <- tables$affiliations
  hit <- rep(TRUE, nrow(aff))
  if (length(countries)) hit <- hit & aff$country %in% as_terms(countries)
  if (length(cities)) hit <- hit & aff$city %in% as_terms(cities)
  if (length(institutions)) hit <- hit & institution_match(aff, as_terms(institutions))
  kept <- aff[hit]
  links <- tables$author_affiliations
  links <- links[paste(links$eid, links$aff_pos) %in% paste(kept$eid, kept$aff_pos)]
  authors <- tables$authors
  tables$affiliations <- kept
  tables$author_affiliations <- links
  tables$authors <- authors[paste(authors$eid, authors$position) %in%
                              paste(links$eid, links$position)]
  tables
}

EXCLUDABLE <- c("doc_types", "countries", "cities", "sources", "keywords", "text", "authors",
                "institutions", "languages", "databases")

# The documents matching any rule of `exclude` (see filter_corpus()).
excluded_eids <- function(corpus, exclude, text_fields) {
  unknown <- setdiff(names(exclude), EXCLUDABLE)
  if (length(unknown)) {
    stop("exclude: unknown filter(s) ", paste(sort(unknown), collapse = ", "),
         "; expected among ", paste(EXCLUDABLE, collapse = ", "), call. = FALSE)
  }
  out <- character()
  for (name in names(exclude)) {
    values <- exclude[[name]]
    if (!length(values)) next
    if (name == "languages") {
      wanted <- py_lower(py_strip(as_terms(values)))
      d <- corpus$documents
      hit <- vapply(d$language, function(c) any(py_lower(languages_of(c)) %in% wanted), logical(1))
      out <- union(out, d$eid[hit])
    } else {
      args <- stats::setNames(list(values), name)
      if (name == "text") args$text_fields <- text_fields
      out <- union(out, do.call(filter_corpus, c(list(corpus), args))$documents$eid)
    }
  }
  out
}

#' One name per concept in the author keywords
#'
#' Authors write one concept in many ways ("Support vector machines",
#' "support-vector machine", "SVM"). `keyword_variants()` lists the merges the
#' automatic rules propose, to read before applying them; saved and corrected
#' by hand, the table becomes your thesaurus. `apply_thesaurus()` returns a
#' new corpus with your thesaurus applied first, then the rules.
#' `without_keywords()` removes keywords, the query's terms above all: every
#' document carries them, so they link to everything.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param rules Among "spelling" (case, accents, hyphens), "plural" (only when
#'   the singular is a keyword of the corpus too) and "acronym" (only when the
#'   corpus defines it, always the same way). `character()`: your thesaurus
#'   alone.
#' @param thesaurus Your merges, the only place for synonyms: a named vector
#'   (`c(SVM = "support vector machines")`), a two-column table, or a two-column file
#'   (`label` / `replace by`). An empty replacement removes the keyword.
#' @param terms Keywords to remove; case, accents, punctuation and plural do
#'   not matter, `"estimat*"` removes every keyword starting with "estimat".
#' @return `keyword_variants()`: a data frame with keyword (as written),
#'   replace_by, rule, documents and evidence. The others: a new corpus.
#' @examples
#' corpus <- example_corpus()
#' head(keyword_variants(corpus))
#' merged <- apply_thesaurus(corpus, c("deep neural networks" = "deep learning"))
#' fewer <- without_keywords(corpus, c("review", "survey"))
#' @export
keyword_variants <- function(corpus, rules = THESAURUS_RULES) {
  check_corpus(corpus)
  variant_table(corpus_tables(corpus), rules)
}

#' @rdname keyword_variants
#' @export
apply_thesaurus <- function(corpus, thesaurus = NULL, rules = THESAURUS_RULES) {
  check_corpus(corpus)
  tables <- thesaurus_tables(corpus_tables(corpus), thesaurus, rules)
  # Only the keywords take their most used spelling again (a replacement may
  # differ only in case).
  tables$keywords <- unify_spellings(list(keywords = tables$keywords))$keywords
  derive_corpus(corpus, tables)
}

#' @rdname keyword_variants
#' @export
without_keywords <- function(corpus, terms) {
  check_corpus(corpus)
  derive_corpus(corpus, without_keywords_tables(corpus_tables(corpus), as_terms(terms)))
}

#' Languages of a corpus
#'
#' `language_breakdown()`: documents per language, a document written in two
#' languages counting in each. `keywords_set_aside()`: the author keywords left
#' out of the analyses for their language. `documents_without_english_keywords()`:
#' the documents whose author keywords were all set aside.
#'
#' @param corpus A `bibliominer_corpus`.
#' @return A named integer vector, or a data frame.
#' @examples
#' corpus <- example_corpus()
#' language_breakdown(corpus)
#' head(keywords_set_aside(corpus))
#' @export
language_breakdown <- function(corpus) {
  d <- check_corpus(corpus)$documents
  langs <- unlist(lapply(d$language, languages_of), use.names = FALSE)
  if (!length(langs)) return(integer())
  counts <- table(langs)
  nm <- names(counts)
  o <- py_order(-as.integer(counts), nm)
  stats::setNames(as.integer(counts)[o], nm[o])
}

#' @rdname language_breakdown
#' @export
keywords_set_aside <- function(corpus) {
  d <- check_corpus(corpus)$documents
  empty <- data.frame(keyword = character(), documents = integer(), languages = character())
  if (!SET_ASIDE %in% names(d)) return(empty)
  d <- d[!is.na(d[[SET_ASIDE]])]
  if (!nrow(d)) return(empty)
  words <- character()
  docs <- integer()
  langs <- list()
  for (i in seq_len(nrow(d))) {
    for (w in strsplit(d[[SET_ASIDE]][i], "; ", fixed = TRUE)[[1]]) {
      if (!w %in% words) {
        words <- c(words, w)
        docs <- c(docs, 0L)
        langs[[w]] <- character()
      }
      j <- match(w, words)
      docs[j] <- docs[j] + 1L
      langs[[w]] <- union(langs[[w]], languages_of(d$language[i]))
    }
  }
  out <- data.frame(keyword = words, documents = docs,
                    languages = vapply(words, function(w) paste(py_sort(langs[[w]]), collapse = ", "),
                                       character(1), USE.NAMES = FALSE),
                    stringsAsFactors = FALSE)
  as_result(out[py_order(-out$documents, out$keyword), ])
}

#' @rdname language_breakdown
#' @export
documents_without_english_keywords <- function(corpus) {
  check_corpus(corpus)
  d <- corpus$documents
  cols <- c("eid", "title", "language", "keywords_set_aside")
  if (!SET_ASIDE %in% names(d)) {
    return(data.frame(eid = character(), title = character(), language = character(),
                      keywords_set_aside = character()))
  }
  kept <- unique(corpus$keywords$eid)
  lost <- d[!is.na(d[[SET_ASIDE]]) & !d$eid %in% kept]
  as_result(lost[, cols, with = FALSE])
}
