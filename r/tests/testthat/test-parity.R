# Every result of the package compared with the Python package's on the same
# corpus: the synthetic corpus shipped with the package, and a corpus of edge
# cases read without the cleaning check. Real corpora are checked the same way,
# without committing them: their fixtures go to `fixtures/real_<name>`, and
# BIBLIOMINER_REAL_CSV lists their full paths, separated by ";":
#
#   sh tools/fixtures.sh /full/path/corpus.csv
#   BIBLIOMINER_REAL_CSV=/full/path/corpus.csv Rscript -e 'devtools::test()'

synthetic_csv <- system.file("extdata", "synthetic_cleaned.csv", package = "bibliominerAnalysis")
run_parity(read_corpus(synthetic_csv), testthat::test_path("fixtures", "synthetic"), synthetic_csv)

edge_csv <- testthat::test_path("fixtures", "edge_cases.csv")
edge <- corpus_from_data_frame(bibliominerAnalysis:::read_export(edge_csv))
run_parity(edge, testthat::test_path("fixtures", "edge"), edge_csv)

for (real_csv in strsplit(Sys.getenv("BIBLIOMINER_REAL_CSV"), ";", fixed = TRUE)[[1]]) {
  name <- tools::file_path_sans_ext(basename(real_csv))
  real_dir <- testthat::test_path("fixtures", paste0("real_", name))
  if (file.exists(real_csv) && dir.exists(real_dir)) {
    run_parity(read_corpus(real_csv), real_dir, real_csv)
  }
}
