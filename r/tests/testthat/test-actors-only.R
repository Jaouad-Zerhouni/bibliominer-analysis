# `filter_corpus(actors_only = TRUE)`: the actors of the countries, cities or institutions
# chosen, not every co-author of their documents (as the Python package).

test_that("same documents, fewer actors", {
  corpus <- example_corpus()
  country <- names(sort(table(corpus$affiliations$country), decreasing = TRUE))[2]
  docs <- filter_corpus(corpus, countries = country)
  actors <- filter_corpus(corpus, countries = country, actors_only = TRUE)
  expect_setequal(actors$documents$eid, docs$documents$eid)
  expect_equal(unique(stats::na.omit(actors$affiliations$country)), country)
  expect_lt(nrow(actors$authors), nrow(docs$authors))
})

test_that("nothing changes without a place", {
  corpus <- example_corpus()
  plain <- filter_corpus(corpus, years = c(2018, NA))
  flagged <- filter_corpus(corpus, years = c(2018, NA), actors_only = TRUE)
  expect_equal(nrow(flagged$authors), nrow(plain$authors))
})
