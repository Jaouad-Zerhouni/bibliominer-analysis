# The files the package writes: images, network files, workbooks, reports.
# Each must open in the program it is made for, and the same data must give
# the same bytes.

corpus <- read_corpus(system.file("extdata", "synthetic_cleaned.csv", package = "bibliominerAnalysis"))

starts_with <- function(bytes, text) identical(bytes[seq_len(nchar(text))], charToRaw(text))

test_that("figures are written in every format, the same bytes every time", {
  png <- figure(corpus, "documents-per-year", dpi = 72)
  expect_true(identical(png[1:4], as.raw(c(0x89, 0x50, 0x4e, 0x47))))
  expect_identical(png, figure(corpus, "documents-per-year", dpi = 72))
  pdf <- figure(corpus, "top-authors", fmt = "pdf", n = 5)
  expect_true(starts_with(pdf, "%PDF"))
  expect_identical(pdf, figure(corpus, "top-authors", fmt = "pdf", n = 5))
  svg <- figure(corpus, "co-word-network", fmt = "svg")
  expect_true(grepl("<svg", rawToChar(svg[1:300]), fixed = TRUE))
  jpg <- figure(corpus, "country-map", fmt = "jpg", dpi = 72)
  expect_true(identical(jpg[1:2], as.raw(c(0xff, 0xd8))))
})

test_that("a figure takes the style of the export dialog and refuses an unknown option", {
  p <- figure_plot(corpus, "document-types", style = list(kind = "donut", show_title = TRUE,
                                                          subtitle = "All years"))
  expect_s3_class(p, "ggplot")
  expect_error(figure(corpus, "top-authors", colour = "red"), "unknown option")
  expect_error(figure(corpus, "top-authors", style = list(font = "x")), "unknown style")
  expect_error(figure(corpus, "no-such-figure"), "no figure named")
  expect_identical(figure_spec(corpus, "top_authors", n = 3)$categories,
                   authors_impact(corpus, 3)$author)
})

test_that("networks are written as GraphML and GEXF", {
  g <- network(corpus, "keywords", 20, 1)
  graphml <- rawToChar(write_network(g, fmt = "graphml"))
  expect_match(graphml, "<graphml", fixed = TRUE)
  expect_equal(lengths(regmatches(graphml, gregexpr("<node ", graphml, fixed = TRUE))), nrow(g$nodes))
  expect_equal(lengths(regmatches(graphml, gregexpr("<edge ", graphml, fixed = TRUE))), nrow(g$edges))
  gexf <- rawToChar(write_network(g, fmt = "gexf"))
  expect_match(gexf, "<viz:position", fixed = TRUE)
  expect_error(write_network(g, fmt = "json"), "unknown network format")
  path <- tempfile(fileext = ".gexf")
  export_network(corpus, path, "keywords", top_n = 15)
  expect_true(file.exists(path))
  expect_error(write_network(empty_graph_for_test <- list(nodes = data.frame()), fmt = "graphml"), "empty network")
})

test_that("a workbook opens as a ZIP of Excel parts, one sheet per table", {
  path <- tempfile(fileext = ".xlsx")
  write_workbook(list(Authors = authors_impact(corpus, 5), "Bad/name*" = production_by_year(corpus)), path)
  parts <- utils::unzip(path, list = TRUE)$Name
  expect_true(all(c("[Content_Types].xml", "xl/workbook.xml", "xl/worksheets/sheet1.xml",
                    "xl/worksheets/sheet2.xml") %in% parts))
  dir <- tempfile()
  utils::unzip(path, exdir = dir)
  workbook <- paste(readLines(file.path(dir, "xl", "workbook.xml"), warn = FALSE), collapse = "")
  expect_match(workbook, 'name="Bad name"', fixed = TRUE)
  expect_identical(write_workbook(list(A = production_by_year(corpus))),
                   write_workbook(list(A = production_by_year(corpus))))
})

test_that("a report gathers figures and tables by section", {
  report <- new_report(filters = list(years = "2014-2025"), dpi = 72) |>
    report_table("Actors", "Top 10 authors", authors_impact(corpus, 10)) |>
    report_indicators("Impact", "Collaboration", collaboration_indicators(corpus)) |>
    report_corpus_figure(corpus, "top-authors", n = 10, period = "2014-2025")
  path <- tempfile(fileext = ".zip")
  report_save(report, path)
  files <- utils::unzip(path, list = TRUE)$Name
  expect_true(all(c("README.txt", "all_tables.xlsx", "2-actors/actors_tables.xlsx",
                    "2-actors/figures/top-authors_2014-2025.png",
                    "2-actors/figures/top-authors_2014-2025.svg", "3-impact/impact_tables.xlsx") %in% files))
  expect_error(report_bytes(new_report()), "empty")
})
