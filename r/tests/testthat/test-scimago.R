# The SCImago table is installed by the user, never shipped: without one the
# results are empty and say why; installed, every session reads it.

with_cache <- function(code) {
  old <- Sys.getenv(c("R_USER_CACHE_DIR", "BIBLIOMINER_SCIMAGO"))
  cache <- file.path(tempdir(), paste0("scimago-cache-", Sys.getpid()))
  Sys.setenv(R_USER_CACHE_DIR = cache, BIBLIOMINER_SCIMAGO = "")
  bibliominerAnalysis:::clear_scimago_cache()
  on.exit({
    do.call(Sys.setenv, as.list(old))
    unlink(cache, recursive = TRUE)
    bibliominerAnalysis:::clear_scimago_cache()
  })
  code
}

test_that("without a table the results are empty and say how to get one", {
  with_cache({
    expect_warning(table <- load_scimago(), "install_scimago")
    expect_equal(nrow(table), 0L)
  })
})

test_that("an installed table is read in every session, whatever its edition", {
  with_cache({
    downloaded <- tempfile(fileext = ".csv")
    writeLines(c("Rank;Sourceid;Title;Issn;SJR;SJR Best Quartile;Total Docs. (2024)",
                 "1;1;Journal of Tests;12345678;1,5;Q1;40"), downloaded)
    target <- install_scimago(downloaded)
    expect_true(file.exists(target))
    table <- load_scimago()
    expect_equal(table$quartile, "Q1")
    expect_equal(table$docs_year, 40)
    expect_error(suppressWarnings(install_scimago(tempfile())))
  })
})
