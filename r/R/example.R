#' The synthetic corpus shipped with the package
#'
#' A small made-up corpus (documents, authors and institutions are invented)
#' with the columns of a corpus cleaned with 'Bibliominer', to try every
#' function without a file of one's own. The same file ships with the 'Python'
#' package (`example_corpus()` there too).
#'
#' @return `example_corpus()`: a `bibliominer_corpus` read with [read_corpus()].
#'   `example_path()`: the path of the CSV file.
#' @examples
#' corpus <- example_corpus()
#' year_range(corpus)
#' example_path()
#' @name example_corpus
NULL

#' @rdname example_corpus
#' @export
example_path <- function() {
  system.file("extdata", "synthetic_cleaned.csv", package = "bibliominerAnalysis")
}

#' @rdname example_corpus
#' @export
example_corpus <- function() {
  read_corpus(example_path())
}
