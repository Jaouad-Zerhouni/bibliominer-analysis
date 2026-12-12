# The parity compares SCImago's results on the synthetic table
# (`tools/make_option_inputs.py`), the one the Python fixtures were written
# with: no SCImago data ships with the package or its tests.
Sys.setenv(BIBLIOMINER_SCIMAGO = normalizePath(
  testthat::test_path("fixtures", "inputs", "scimago_synthetic.csv")))
