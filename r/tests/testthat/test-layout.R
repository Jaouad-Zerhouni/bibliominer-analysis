# Node positions compared with the Python package's.
#
# numpy and LAPACK each choose the sign of an MDS axis, and no rule tells
# which one numpy will pick: the R map of a network can differ from the
# Python one. Everything after the MDS is compared: started from the Python
# MDS coordinates, the R package must place every node where the Python
# package does, pull the discs apart the same way, and draw the same density
# grid. Its own map must not move from one run to the next.
#
# The Python package visits the nodes of a small component in the order of a
# Python set, which changes with every process; `tools/make_fixtures.py`
# draws them in sorted order, as the R package does, so that the fixtures do
# not change from one run to the next.

layout_cases <- function(c) {
  list(co_word = co_word(c), co_authorship = co_authorship(c), co_citation = co_citation(c, 60, 1),
       countries = co_country(c), institutions = co_institution(c))
}

final_names <- c(co_word = "layout_co_word", co_authorship = "layout_co_authorship",
                 co_citation = "layout_co_citation", countries = "layout_countries",
                 institutions = "attach_layout_institutions")

python_coords <- function(fixture) {
  if (!is.null(fixture[["__error__"]])) return(list())
  if (!is.null(fixture$nodes)) {
    return(stats::setNames(lapply(fixture$nodes, function(n) c(n$x, n$y)),
                           vapply(fixture$nodes, function(n) as.character(n$id), character(1))))
  }
  lapply(fixture, function(p) as.numeric(unlist(p)))
}

largest_gap <- function(a, b) {
  max(c(0, vapply(names(b), function(i) max(abs(a[[i]] - b[[i]])), numeric(1))))
}

check_layouts <- function(corpus, dir) {
  cases <- layout_cases(corpus)
  for (name in names(cases)) {
    if (!file.exists(file.path(dir, paste0("packed_", name, ".json")))) next
    graph <- cases[[name]]
    py_packed <- python_coords(read_fixture(paste0("packed_", name), dir))
    if (!length(py_packed)) next
    py_mds <- python_coords(read_fixture(paste0("mds_", name), dir))
    testthat::test_that(paste("nodes placed as in Python from the same MDS:", name), {
      start <- function(ids) do.call(rbind, py_mds[ids])
      r_packed <- bibliominerAnalysis:::packed_layout(graph, start)
      testthat::expect_setequal(names(r_packed), names(py_packed))
      testthat::expect_lt(largest_gap(r_packed, py_packed), 1e-6)
    })
    testthat::test_that(paste("discs pulled apart as in Python:", name), {
      r_final <- bibliominerAnalysis:::declutter(graph, py_packed)
      py_final <- python_coords(read_fixture(final_names[[name]], dir))
      testthat::expect_setequal(names(r_final), names(py_final))
      testthat::expect_lte(largest_gap(r_final, py_final), 0.011)
    })
    testthat::test_that(paste("the map does not move between runs:", name), {
      testthat::expect_identical(network_layout(graph), network_layout(graph))
    })
  }
  vos_cases <- list(co_word = co_word(corpus), co_authorship = co_authorship(corpus),
                    keywords_assoc = network(corpus, "keywords", 30, 1, "association"),
                    institutions = co_institution(corpus))
  for (name in names(vos_cases)) {
    fixture <- paste0("packed_vos_", name)
    if (!file.exists(file.path(dir, paste0(fixture, ".json")))) next
    py <- python_coords(read_fixture(fixture, dir))
    if (!length(py)) next
    testthat::test_that(paste("VOS layout as in Python:", name), {
      r <- bibliominerAnalysis:::packed_layout(vos_cases[[name]], method = "vos")
      testthat::expect_setequal(names(r), names(py))
      testthat::expect_lt(largest_gap(r, py), 1e-6)
    })
  }
  if (file.exists(file.path(dir, "layout_vos_co_word.json"))) {
    testthat::test_that("VOS map with its discs pulled apart as in Python", {
      py <- python_coords(read_fixture("layout_vos_co_word", dir))
      r <- network_layout(co_word(corpus), "vos")
      testthat::expect_lte(largest_gap(r, py), 0.011)
      testthat::expect_identical(r, network_layout(co_word(corpus), "vos"))
    })
  }
  label_cases <- list(co_word = list(graph = co_word(corpus), limit = NULL, chars = 28),
                      co_authorship = list(graph = co_authorship(corpus), limit = 30, chars = 20))
  for (name in names(label_cases)) {
    fixture <- paste0("labels_vos_", name)
    if (!file.exists(file.path(dir, paste0(fixture, ".json")))) next
    testthat::test_that(paste("names placed as in Python from the same positions:", name), {
      py_xy <- python_coords(read_fixture(paste0("layout_vos_", name), dir))
      py <- read_fixture(fixture, dir)
      case <- label_cases[[name]]
      r <- label_layout(case$graph, py_xy, case$limit, case$chars)
      expected <- vapply(names(r), function(i) if (is.null(py[[i]])) NA_character_ else py[[i]],
                         character(1))
      testthat::expect_identical(unname(r), unname(expected))
    })
  }
  if (file.exists(file.path(dir, "density_co_word.json"))) {
    py_layout <- python_coords(read_fixture("layout_co_word", dir))
    if (length(py_layout)) {
      testthat::test_that("same density grid as Python from the same positions", {
        expect_parity(density_grid(co_word(corpus), py_layout, size = 20), "density_co_word", dir)
      })
    }
  }
}

check_layouts(read_corpus(system.file("extdata", "synthetic_cleaned.csv",
                                      package = "bibliominerAnalysis")),
              testthat::test_path("fixtures", "synthetic"))
check_layouts(corpus_from_data_frame(bibliominerAnalysis:::read_export(
  testthat::test_path("fixtures", "edge_cases.csv"))), testthat::test_path("fixtures", "edge"))

for (real_csv in strsplit(Sys.getenv("BIBLIOMINER_REAL_CSV"), ";", fixed = TRUE)[[1]]) {
  real_dir <- testthat::test_path("fixtures",
                                  paste0("real_", tools::file_path_sans_ext(basename(real_csv))))
  if (file.exists(real_csv) && dir.exists(real_dir)) check_layouts(read_corpus(real_csv), real_dir)
}
