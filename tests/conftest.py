"""The SCImago table the tests read. The package does not ship one (SCImago's terms allow
non-commercial use only): the tests read the copy the repository holds for the cleaning
package; without it, the tests that need the real table are skipped (`test_scimago.py`)."""

import os
from pathlib import Path

_REPO_COPY = (Path(__file__).resolve().parents[2] / "cleaning" / "cleaning_package" / "src"
              / "bibliominer_cleaning" / "data_ref" / "scimagojr_2025.csv")
if "BIBLIOMINER_SCIMAGO" not in os.environ and _REPO_COPY.is_file():
    os.environ["BIBLIOMINER_SCIMAGO"] = str(_REPO_COPY)
