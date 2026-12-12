## New submission

This is the first submission of bibliominerAnalysis.

## Test environments

* Windows 11, R 4.3.3 (local): `R CMD check --as-cran`.
* GitHub Actions: ubuntu-latest, macos-latest and windows-latest (R release),
  and R 4.2 with the package versions of its time.
* win-builder: R-devel (2026-12-10 r91053 ucrt), 1 NOTE (see below).

## R CMD check results

win-builder (R-devel): 0 errors | 0 warnings | 1 note

* New submission.
* "Possibly misspelled words in DESCRIPTION": Bibliometric, bibliometric and
  Scopus are spelled correctly: the name of the field and of the citation
  database the package reads.

Local check (Windows 11, R 4.3.3): the same, plus the URLs
https://www.scimagojr.com and https://www.scimagojr.com/journalrank.php
reported "403 Forbidden": the site sits behind Cloudflare, which refuses
automated requests. Both open in a browser; they are where users download the
journal list.

## Data

* No SCImago data is shipped: its terms allow non-commercial use only. Users
  download the journal list from SCImago and install it with
  `install_scimago()`; without it the quartile functions warn and return
  empty results. The examples and tests read made-up tables
  (`inst/extdata/scimago_example.csv`, `tests/testthat/fixtures/inputs/`).
* `inst/extdata/countries-110m.json` is the world-atlas base map by Mike
  Bostock (ISC licence, in `inst/extdata/countries-110m.LICENSE`), listed as
  copyright holder in Authors@R.
