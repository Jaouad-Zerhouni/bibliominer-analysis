"""Figures fed the worst realistic data: long institution names in a single
journal column, names in other scripts, the density map's colours."""
import csv
from pathlib import Path


from bibliominer_analysis import Corpus
from bibliominer_analysis.figures import render
from bibliominer_analysis.figures.palette import RENDER_RC, render_rc

SYNTHETIC = Path(__file__).parent / "data" / "synthetic_cleaned.csv"
LONG = ("Russian Presidential Academy of National Economy and Public Administration "
        "under the President of the Russian Federation")


def test_horizontal_bars_keep_room_for_their_labels_in_one_column():
    cats = [f"{LONG} {i}" for i in range(20)]
    spec = render.FigureSpec(kind="bar", orientation="horizontal", categories=cats,
                             series=[render.Series(name="documents", values=list(range(20)))])
    lines = max(label.count("\n") + 1 for label in render._row_labels(cats, 3.5))
    height = render._rows_height(spec, 3.5, 2.0)
    # Every row holds its label lines: the height does not shrink with the width.
    assert height >= 20 * lines * render._TICK_LINE_IN


def test_vertical_bars_keep_their_height():
    spec = render.FigureSpec(kind="bar", categories=["a", "b"],
                             series=[render.Series(name="n", values=[1, 2])])
    assert render._rows_height(spec, 3.5, 2.0) == 2.0


def test_fonts_are_named_one_by_one_latin_first():
    rc = render_rc()
    stack = rc["font.family"]
    assert stack == rc["font.sans-serif"]
    assert "DejaVu Sans" in stack
    latin = [f for f in RENDER_RC["font.sans-serif"] if f in stack]
    assert stack[:len(latin)] == latin


def test_institution_in_another_script_is_drawn(tmp_path):
    rows = list(csv.DictReader(open(SYNTHETIC, encoding="utf-8")))
    aff = "parent 1: 清华大学, city: Beijing, country: China"
    first = rows[0]["Authors"].split(";")[0].split(":", 1)[1].strip()
    rows[0]["Affiliations"] = aff
    rows[0]["Authors with affiliations"] = f"{first}, {aff}"
    path = tmp_path / "corpus.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with _no_missing_glyph():
        assert Corpus.from_csv(path).figure("top-institutions", n=30, fmt="png", width="single")


class _no_missing_glyph:
    """Fails when matplotlib reports a glyph missing, on a machine that has a
    face for the script; passes without checking on one that has none."""

    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings(record=True)
        self._log = self._w.__enter__()
        warnings.simplefilter("always")

    def __exit__(self, *exc):
        self._w.__exit__(*exc)
        if exc[0] is None and len(render_rc()["font.family"]) > len(RENDER_RC["font.sans-serif"]):
            missing = [str(w.message) for w in self._log if "missing from font" in str(w.message)]
            assert not missing, missing
        return False


def test_density_map_defaults_to_one_hue():
    import inspect
    from bibliominer_analysis.figures.charts import render_density_map
    assert inspect.signature(render_density_map).parameters["heat"].default is False


def test_dedicated_figure_draws_another_script():
    import pandas as pd
    from bibliominer_analysis.figures.charts import render_treemap
    table = pd.DataFrame({"keyword": ["机器学习", "深度学习", "machine learning"],
                          "documents": [12, 8, 5]})
    with _no_missing_glyph():
        assert render_treemap(table, fmt="png", dpi=60)
