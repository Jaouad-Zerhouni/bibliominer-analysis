# Funders: grant numbers dropped, acronyms kept, a bare acronym joined to the
# funder that carries it elsewhere. Same cases as the Python tests.

funding_corpus <- function(details, years = rep("2021", length(details))) {
  corpus_from_data_frame(data.frame(
    Title = paste("Document number", seq_along(details)), Year = years,
    EID = paste0("eid-", seq_along(details)), `Funding Details` = details,
    check.names = FALSE))
}

test_that("grant numbers go and acronyms stay", {
  f <- parse_funders(paste0(
    "National Natural Science Foundation of China, NSFC (61772001); ",
    "University of California, Berkeley; Ministry X: 2020-11; ",
    "national natural science foundation of china; 12345"))
  expect_equal(f$name, c("National Natural Science Foundation of China",
                         "University of California, Berkeley", "Ministry X"))
  expect_equal(f$acronym, c("NSFC", NA, NA))
})

test_that("a bare acronym joins its funder", {
  f <- funders(funding_corpus(c("Agri Research Initiative, AFRI", "AFRI; Other Fund",
                                "AFRI; Agri Research Initiative, AFRI")))
  expect_equal(f$funder, c("Agri Research Initiative", "Other Fund"))
  expect_equal(f$documents, c(3L, 1L))
})

test_that("no funding column gives no answer", {
  s <- funding_summary(corpus_from_data_frame(data.frame(Title = "T", Year = "2024")))
  expect_false(s$known)
  expect_null(s$funded_share)
})
