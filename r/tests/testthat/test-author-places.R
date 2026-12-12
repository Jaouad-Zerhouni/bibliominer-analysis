# Web of Science: an author without identifier. The cleaning writes the place of
# each identifier ("2:..."), and each stays with its author.

write_corpus <- function(ids) {
  path <- tempfile(fileext = ".csv")
  utils::write.csv(data.frame(
    Title = "T", Year = "2024", Authors = "1:Antonio Sanchez J.; 2:Moros Valle B.",
    `Author full names` = "1:Antonio Sanchez, Jose; 2:Moros Valle, Begona",
    `Author(s) ID` = ids, check.names = FALSE), path, row.names = FALSE)
  path
}

test_that("an author without identifier keeps the others in place", {
  authors <- corpus_tables(read_corpus(write_corpus("2:0000-0002-3092-7654")))$authors
  expect_identical(authors$scopus_id, c(NA, "0000-0002-3092-7654"))
})

test_that("identifiers out of place are refused", {
  for (ids in c("2:22; 1:11", "1:11; 1:22", "0:11")) {
    expect_error(read_corpus(write_corpus(ids)), class = "NotCleanedError")
  }
})

test_that("the names keep their numbers 1, 2, 3", {
  expect_false(bibliominerAnalysis:::numbered_in_order("1:A.; 3:B."))
  expect_true(bibliominerAnalysis:::numbered_in_order("1:A.; 3:B.", gaps = TRUE))
})
