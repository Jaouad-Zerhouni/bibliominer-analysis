"""Input files of the parity calls that read a file: thesauri in the three
layouts `read_thesaurus` accepts, a SCImago table and two yearly editions.

The SCImago tables are synthetic: the journals of the committed corpora (their
titles and ISSNs, as the corpora write them) with made-up indicators. No
SCImago data is shipped (its terms allow non-commercial use only); the parity
tests read `scimago_synthetic.csv` through `BIBLIOMINER_SCIMAGO`, the help
pages' examples its copy `inst/extdata/scimago_example.csv`.

    python tools/make_option_inputs.py

Writes tests/testthat/fixtures/inputs/ and the example copy (committed, a few
kilobytes)."""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
OUT = PACKAGE / "tests" / "testthat" / "fixtures" / "inputs"
SCIMAGO = OUT / "scimago_synthetic.csv"
EXAMPLE = PACKAGE / "inst" / "extdata" / "scimago_example.csv"
CORPORA = [PACKAGE / "inst" / "extdata" / "synthetic_cleaned.csv",
           PACKAGE / "tests" / "testthat" / "fixtures" / "edge_cases.csv"]

# A thesaurus file in its common layout: tab, a header, a chain (neural networks -> deep
# learning -> machine learning), a removal, a variant written otherwise.
TAB_FILE = ("﻿label\treplace by\r\n"
             "neural networks\tdeep learning\r\n"
             "Deep-Learning\tmachine learning\r\n"
             "systematic review\t\r\n"
             "Random Forests\tensemble learning\r\n")
# No header, semicolons, a quoted replacement holding the separator.
SEMICOLON = ("cloud computing;\"distributed systems; cloud\"\n"
             "mobile health;mHealth\n"
             "fuzzy logic;fuzzy logic\n")
# The table `keyword_variants` writes, corrected by hand.
COMMA = ("keyword,replace_by,rule\n"
         "\"support vector machines\",\"SVM, kernel methods\",manual\n"
         "data mining,knowledge discovery,manual\n"
         "Case-Based Reasoning,analogy-based estimation,manual\n")

ROTATE = {"Q1": "Q2", "Q2": "Q3", "Q3": "Q4", "Q4": "Q1"}


def issn_of(value: str) -> set:
    return {s.strip().replace("-", "").upper() for s in str(value).split(",") if s.strip()}


HEADER = ["Rank", "Sourceid", "Title", "Type", "Issn", "Publisher", "Open Access",
          "Open Access Diamond", "SJR", "SJR Best Quartile", "H index", "Total Docs. (2025)",
          "Total Docs. (3years)", "Total Refs.", "Total Citations (3years)",
          "Citable Docs. (3years)", "Citations / Doc. (2years)", "Ref. / Doc.", "%Female",
          "Overton", "Country", "Region", "Publisher", "Coverage", "Categories", "Areas"]
AREAS = ["Engineering", "Energy", "Computer Science", "Environmental Science",
         "Materials Science", "Physics and Astronomy"]
COUNTRIES = [("Netherlands", "Western Europe"), ("United Kingdom", "Western Europe"),
             ("United States", "Northern America"), ("Switzerland", "Western Europe")]


def corpus_journals() -> dict:
    """{journal title -> its ISSNs}, as the committed corpora write them."""
    out = {}
    for path in CORPORA:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                title = (row.get("Source title") or "").strip()
                if title:
                    out.setdefault(title, set()).update(issn_of(row.get("ISSN", "")))
    return out


def number(title: str, salt: str, low: int, high: int) -> int:
    """A made-up value, always the same for one journal."""
    h = int(hashlib.sha1(f"{salt}|{title}".encode("utf-8")).hexdigest()[:8], 16)
    return low + h % (high - low + 1)


def comma(value: float) -> str:
    return f"{value:.3f}".replace(".", ",")


def synthetic() -> list:
    """One row per journal of the corpora, made-up indicators. Every seventh journal is left
    out (not indexed), every fifth is listed without its ISSN (found by its title)."""
    rows = []
    for i, (title, issns) in enumerate(sorted(corpus_journals().items())):
        if i % 7 == 6:
            continue
        q = "Q" + str(number(title, "q", 1, 4))
        area = AREAS[number(title, "a", 0, len(AREAS) - 1)]
        country, region = COUNTRIES[number(title, "c", 0, len(COUNTRIES) - 1)]
        docs = number(title, "d", 20, 900)
        rows.append([
            str(len(rows) + 1), str(90000000 + i), title,
            "conference and proceedings" if "conference" in title.lower() else "journal",
            "" if i % 5 == 4 else ", ".join(sorted(issns)), f"Publisher {i % 9}",
            "Yes" if number(title, "oa", 0, 3) == 0 else "No", "No",
            comma(number(title, "s", 100, 9000) / 1000), q, str(number(title, "h", 5, 400)),
            str(docs), str(docs * 3), str(docs * 40), str(docs * 9), str(docs * 3 - 5),
            comma(number(title, "cd", 50, 1200) / 100), comma(number(title, "rd", 2000, 6000) / 100),
            comma(number(title, "f", 1000, 6000) / 100), str(number(title, "o", 0, 30)),
            country, region, f"Publisher {i % 9}", "2000-2025",
            f"{area} ({q}); Engineering (miscellaneous) (Q{number(title, 'q2', 1, 4)})",
            f"{area}; Engineering"])
    return rows


def write(name: str, table: list) -> None:
    buffer = io.StringIO()
    w = csv.writer(buffer, delimiter=";", lineterminator="\n")
    w.writerow(HEADER)
    w.writerows(table)
    (OUT / name).parent.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(buffer.getvalue(), encoding="utf-8")


def editions() -> None:
    rows = synthetic()
    write(SCIMAGO.name, rows)
    # The same table, shipped for the help pages' examples (made up, no licence to respect).
    EXAMPLE.write_bytes(SCIMAGO.read_bytes())
    q, issn = HEADER.index("SJR Best Quartile"), HEADER.index("Issn")
    with_issn = [r for r in rows if r[issn]]
    # 2016: every quartile one step lower; 2021: as in 2025, but the first journal without its
    # ISSN, found by its title. (No space in the names: CRAN wants portable file names.)
    write("scimago_editions/scimagojr-2016.csv",
          [r[:q] + [ROTATE.get(r[q], r[q])] + r[q + 1:] for r in with_issn])
    write("scimago_editions/scimagojr_2021.csv",
          [r[:issn] + [""] + r[issn + 1:] if i == 0 else r for i, r in enumerate(with_issn)])
    print(f"{len(rows)} journals in the synthetic table")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "thesaurus_tab.txt").write_bytes(TAB_FILE.encode("utf-8"))
    (OUT / "thesaurus_semicolon.csv").write_bytes(SEMICOLON.encode("utf-8"))
    (OUT / "thesaurus_comma.csv").write_bytes(COMMA.encode("utf-8"))
    editions()


if __name__ == "__main__":
    main()
