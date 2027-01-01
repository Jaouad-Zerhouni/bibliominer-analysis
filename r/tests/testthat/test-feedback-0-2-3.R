# The points of the 0.2.3 feedback, on the R side: the same answers as the
# Python package (test_feedback_0_2_3.py).

test_that("authors separated by commas are all authors", {
  r <- parse_references("Raza M.A., Karim A., Aman M., Global progress towards coal, Gondwana Research, 139, (2025)")
  expect_equal(r$ref_authors, "Raza M.A., Karim A., Aman M.")
  expect_equal(r$ref_title, "Global progress towards coal")
  r <- parse_references("Adoption of the Paris Agreement: Draft decision (COP21), UNFCCC, (2015)")
  expect_true(is.na(r$ref_authors))
  expect_equal(r$ref_title, "Adoption of the Paris Agreement: Draft decision (COP21)")
  r <- parse_references("Ali A.; Brandt C., A systematic literature review, Journal, 31, (2019)")
  expect_equal(r$ref_authors, "Ali A., Brandt C.")
})

test_that("initial forms join their full name", {
  counts <- c("massimo aria" = 600, "aria m." = 40, "chaomei chen" = 380, "chen c." = 50,
              "cheng chen" = 20, "nees jan van eck" = 900, "van eck n.j." = 15,
              "manuel j. cobo" = 280, "cobo m.j." = 16, "cobo a." = 3, "popescu g." = 200)
  m <- initial_forms_to_full_names(counts)
  expect_equal(unname(m["aria m."]), "massimo aria")
  expect_equal(unname(m["chen c."]), "chaomei chen")
  expect_equal(unname(m["van eck n.j."]), "nees jan van eck")
  expect_equal(unname(m["cobo m.j."]), "manuel j. cobo")
  expect_false(any(c("cobo a.", "popescu g.") %in% names(m)))
  expect_equal(first_cited_author(c("Park, T.", "Park T. J.")), c("park t.", "park t.j."))
})

test_that("the draws are those of the minimal standard generator", {
  expect_equal(round(lcg_uniforms(3, 1) * LCG_M), c(16807, 282475249, 1622650073))
})

test_that("the small points are refused with a clear message", {
  corpus <- example_corpus()
  expect_error(conceptual_structure(corpus, method = "PCA"), "'CA', 'MCA' or 'MDS'")
  expect_error(figure_width_in(3.5), "millimetres")
  expect_true(abs(figure_width_in("single") - 90 / 25.4) < 1e-12)
  ks0 <- lotka(corpus, n_boot = 0)$ks_test
  expect_null(ks0$p_value_bootstrap)
  expect_equal(ks0$n_boot, 0L)
})
