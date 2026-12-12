# One institution's name in two countries: two institutions, each with its country
# ("Northeastern University" in Shenyang and in Boston), as the Python package counts them.

doc <- function(i, year, parent, country) {
  data.frame(Title = paste("Doc", i), Year = as.character(year), `Cited by` = "0",
             EID = paste0("eid-", i), `Source title` = "J", `Document Type` = "Article",
             Authors = "1:A.",
             Affiliations = sprintf("parent 1: %s, city: X, country: %s", parent, country),
             check.names = FALSE, stringsAsFactors = FALSE)
}

test_that("one name in two countries is two institutions", {
  df <- rbind(doc(1, 2020, "Northeastern University", "China"),
              doc(2, 2021, "Northeastern University", "China"),
              doc(3, 2021, "Northeastern University", "United States"),
              doc(4, 2021, "Univ A", "Morocco"))
  t <- top_institutions(corpus_from_data_frame(df), n = 10)
  docs <- stats::setNames(t$documents, t$institution)
  expect_equal(unname(docs["Northeastern University (China)"]), 2)
  expect_equal(unname(docs["Northeastern University (United States)"]), 1)
  expect_true("Univ A" %in% t$institution)
})
