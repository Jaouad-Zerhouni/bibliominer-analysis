import pandas as pd

from bibliominer_analysis import example_corpus
from bibliominer_analysis.metrics.production import top_institutions, units_told_apart


def test_a_unit_name_under_two_institutions_names_two_units():
    out = units_told_apart(pd.DataFrame({
        "eid": ["1", "2", "3", "4"],
        "org": ["Faculty of Sciences", "Faculty of Sciences", "Data Lab", "Faculty of Sciences"],
        "country": ["Morocco", "Spain", "Spain", None],
        "parent1": ["University A", "University B", "University B", None],
    }))
    assert list(out["org"]) == ["Faculty of Sciences (University A)",
                                "Faculty of Sciences (University B)", "Data Lab",
                                "Faculty of Sciences"]


def test_units_are_never_added_up_across_institutions():
    units = top_institutions(example_corpus(), n=None, level="subparent")
    assert not units["institution"].eq("Software Engineering Group").any()
    assert units["institution"].str.startswith("Software Engineering Group (").sum() >= 2
