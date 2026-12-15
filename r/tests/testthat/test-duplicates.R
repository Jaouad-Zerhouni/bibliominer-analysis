# A document listed twice is counted once; a file saved again by Excel is read.
# Same cases as the Python tests.

dup_corpus <- function(...) {
  corpus_from_data_frame(data.frame(..., Authors = "1:A.", `Document Type` = "Article",
                                    check.names = FALSE))
}

test_that("a document listed twice is counted once", {
  t <- "A chapter of a book listed twice by the database"
  c <- dup_corpus(Title = c(t, t, "Another chapter of the same book, listed once"),
                  Year = c("2017", "2018", "2018"), EID = paste0("eid-", 1:3),
                  DOI = c("10.1000/same", "10.1000/SAME", "10.1000/other"),
                  `Cited by` = c("0", "3", "0"))
  expect_equal(sort(c$documents$eid), c("eid-2", "eid-3"))
  expect_equal(c$documents[eid == "eid-2"]$duplicates_removed, "eid-1 (2017)")
  expect_equal(sort(unique(c$authors$eid)), c("eid-2", "eid-3"))
  expect_equal(duplicates(c)$status, "Counted once: eid-2 (2018) kept, eid-1 (2017) left out")
  expect_equal(main_information(c)$duplicates_removed, 1L)
})

test_that("without DOI, title, year and authors make a duplicate", {
  t <- "Making the case for artificial intelligence at government"
  c <- corpus_from_data_frame(data.frame(
    Title = t, Year = c("2020", "2020", "2020", "2021"), EID = paste0("eid-", 1:4),
    Authors = c("1:A.", "1:A.", "1:B.", "1:A."), check.names = FALSE))
  expect_equal(sort(c$documents$eid), c("eid-1", "eid-3", "eid-4"))
  d <- duplicates(c)
  expect_equal(d$documents, c(3L, 2L))
  expect_match(d$status[1], "^Counted separately")
})

test_that("a file saved again by Excel is read, with a warning", {
  f <- tempfile(fileext = ".csv")
  writeBin(c(charToRaw("Title;EID\n"), as.raw(c(0x43, 0x61, 0x66, 0xe9)), charToRaw(";1\n")), f)
  expect_warning(d <- read_export(f), "Windows-1252")
  expect_equal(d$Title, "Café")
  g <- tempfile(fileext = ".csv")
  writeBin(c(charToRaw("Title,EID\n"), as.raw(c(0x43, 0x61, 0x66, 0x81)), charToRaw(",1\n")), g)
  expect_error(read_export(g), "neither UTF-8 nor Windows-1252")
})
