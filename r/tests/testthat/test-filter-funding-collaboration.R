# The funded and collaboration filters; same cases as the Python tests.

filter_corpus_fixture <- function() {
  two <- "parent 1: U, city: X, country: Morocco; parent 1: V, city: Y, country: Spain"
  one <- "parent 1: U, city: X, country: Morocco"
  corpus_from_data_frame(data.frame(
    Title = sprintf("Document number %d", 0:3), Year = "2020", EID = paste0("eid-", 0:3),
    `Source title` = "J1", `Document Type` = "Article", `Cited by` = "0",
    Authors = c("1:A1.", "1:A1.; 2:A2.", "1:A1.; 2:A2.", "1:A1."),
    Affiliations = c(one, one, two, two),
    `Funding Details` = c("Agency A", "", "", ""),
    `Funding Texts` = c("", "Thanks to a grant.", "", ""),
    check.names = FALSE))
}

test_that("funded keeps the documents with funding filled, and its opposite the others", {
  c <- filter_corpus_fixture()
  expect_equal(sort(filter_corpus(c, funded = TRUE)$documents$eid), c("eid-0", "eid-1"))
  expect_equal(sort(filter_corpus(c, funded = FALSE)$documents$eid), c("eid-2", "eid-3"))
})

test_that("collaboration: single, national, international", {
  c <- filter_corpus_fixture()
  expect_equal(filter_corpus(c, collaboration = "single")$documents$eid, "eid-0")
  expect_equal(filter_corpus(c, collaboration = "national")$documents$eid, "eid-1")
  expect_equal(sort(filter_corpus(c, collaboration = "international")$documents$eid),
               c("eid-2", "eid-3"))
  expect_equal(nrow(filter_corpus(c, collaboration = c("single", "national"))$documents), 2L)
  expect_error(filter_corpus(c, collaboration = "regional"), "collaboration")
})
