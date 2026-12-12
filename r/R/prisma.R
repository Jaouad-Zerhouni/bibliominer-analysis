# The PRISMA 2020 flow (Page et al., 2021, BMJ 372:n71), from the records
# found to the documents analysed. Identification comes from the
# "Databases" column; each exclusion applies its rule to the corpus.

PRISMA_STAGES <- c("screening", "eligibility")

prisma_identified <- function(corpus) {
  cells <- corpus$documents$databases
  if (is.null(cells) || all(is.na(cells))) return(list(Records = nrow(corpus$documents)))
  names_ <- unlist(lapply(strsplit(cells[!is.na(cells)], ";", fixed = TRUE), py_strip))
  names_ <- names_[nzchar(names_)]
  u <- unique(names_)
  out <- stats::setNames(as.list(tabulate(match(names_, u), length(u))), u)
  unknown <- sum(is.na(cells))
  if (unknown) out[["Database not stated"]] <- unknown
  out
}

prisma_apply <- function(corpus, rule) {
  if (is.function(rule)) return(rule(corpus))
  if (is.list(rule)) return(do.call(filter_corpus, c(list(corpus), rule)))
  keep <- corpus$documents$eid[!as.character(corpus$documents$eid) %in% as.character(rule)]
  filter_corpus(corpus, eids = keep)
}

#' The PRISMA 2020 flow
#'
#' From this corpus to the documents analysed. Each step is
#' `list(reason, rule)` or `list(reason, rule, "eligibility")`, applied in
#' order; the rule is a list of [filter_corpus()] arguments, a function
#' `corpus -> corpus`, or the EIDs excluded. The identification is read in the
#' corpus (databases, duplicates between them); `records` and `duplicates`
#' give what happened before the cleaned file.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param steps A list of steps.
#' @param records Records per database, as a named list or vector.
#' @param duplicates Duplicates removed before screening.
#' @param flow The result of `prisma()`.
#' @return `prisma()`: a list with identified, duplicates, screened, steps,
#'   included and `corpus`, the corpus to analyse. `prisma_table()`: one row
#'   per box of the diagram.
#' @examples
#' corpus <- example_corpus()
#' flow <- prisma(corpus, list(
#'   list("Published after 2023", list(years = c(2014, 2023))),
#'   list("Not an article", list(doc_types = "Article"))))
#' prisma_table(flow)
#' @export
prisma <- function(corpus, steps = list(), records = NULL, duplicates = NULL) {
  check_corpus(corpus)
  identified <- if (!is.null(records)) as.list(records) else prisma_identified(corpus)
  found <- sum(unlist(identified))
  if (is.null(duplicates)) duplicates <- max(found - n_documents(corpus), 0)
  current <- corpus
  flow <- list()
  for (step in steps) {
    if (!length(step) %in% c(2, 3)) stop("a step is (reason, rule) or (reason, rule, stage)", call. = FALSE)
    stage <- if (length(step) == 3) step[[3]] else "screening"
    if (!stage %in% PRISMA_STAGES) {
      stop(sprintf("stage must be one of %s, not '%s'", paste(PRISMA_STAGES, collapse = ", "), stage),
           call. = FALSE)
    }
    after <- prisma_apply(current, step[[2]])
    flow[[length(flow) + 1L]] <- list(reason = as.character(step[[1]]), stage = stage,
                                      excluded = n_documents(current) - n_documents(after),
                                      remaining = n_documents(after))
    current <- after
  }
  stages <- vapply(flow, `[[`, character(1), "stage")
  if (is.unsorted(match(stages, PRISMA_STAGES))) {
    stop("eligibility steps come after the screening steps", call. = FALSE)
  }
  list(identified = identified, duplicates = as.integer(duplicates),
       screened = n_documents(corpus), steps = flow, included = n_documents(current),
       corpus = current)
}

#' @rdname prisma
#' @export
prisma_table <- function(flow) {
  rows <- list()
  for (db in names(flow$identified)) {
    rows[[length(rows) + 1L]] <- data.frame(stage = "Identification",
                                            box = paste("Records identified from", db),
                                            n = as.integer(flow$identified[[db]]))
  }
  rows[[length(rows) + 1L]] <- data.frame(stage = "Identification", box = "Duplicate records removed",
                                          n = as.integer(flow$duplicates))
  rows[[length(rows) + 1L]] <- data.frame(stage = "Screening", box = "Records screened",
                                          n = as.integer(flow$screened))
  for (s in flow$steps) {
    rows[[length(rows) + 1L]] <- data.frame(stage = paste0(toupper(substr(s$stage, 1, 1)),
                                                           substr(s$stage, 2, nchar(s$stage))),
                                            box = paste0("Excluded: ", s$reason), n = s$excluded)
  }
  rows[[length(rows) + 1L]] <- data.frame(stage = "Included", box = "Documents included in the analysis",
                                          n = as.integer(flow$included))
  as_result(do.call(rbind, rows))
}
