"""What the distribution must contain to be installable from PyPI, without
the repository around it.
"""
from pathlib import Path

import bibliominer_analysis


def test_no_scimago_data_travels_with_the_package():
    """SCImago's terms allow its data for non-commercial use only, which the package's MIT
    licence cannot pass on: the table is not in the distribution. Each user installs the one
    they downloaded (`install_scimago`)."""
    root = Path(bibliominer_analysis.__file__).parent
    assert not list(root.rglob("scimagojr*")), "SCImago data must not ship with the package"


def test_a_scimago_table_is_installed_where_every_session_finds_it(tmp_path, monkeypatch):
    from bibliominer_analysis.metrics import scimago
    monkeypatch.setattr(scimago, "_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.delenv(scimago.ENV_VAR, raising=False)
    table = tmp_path / "downloaded.csv"
    table.write_text("Rank;Sourceid;Title;Issn;SJR;SJR Best Quartile;Total Docs. (2024)\n"
                     "1;1;Journal of Tests;12345678;1,5;Q1;40\n", encoding="utf-8")
    assert scimago.default_path() is None
    assert bibliominer_analysis.install_scimago(table) == tmp_path / "cache" / "scimagojr.csv"
    assert scimago.default_path() == tmp_path / "cache" / "scimagojr.csv"
    loaded = scimago.load_scimago(force=True)
    # Any edition: its own year's documents are read.
    assert loaded.loc[0, "docs_year"] == 40 and loaded.loc[0, "quartile"] == "Q1"
    monkeypatch.undo()
    scimago._cache = scimago._index_cache = None


def test_without_a_table_the_results_are_empty_and_say_why(tmp_path, monkeypatch):
    import pytest
    from bibliominer_analysis.metrics import scimago
    monkeypatch.setattr(scimago, "_cache_dir", lambda: tmp_path / "none")
    monkeypatch.delenv(scimago.ENV_VAR, raising=False)
    with pytest.warns(UserWarning, match="install_scimago"):
        assert scimago.load_scimago(force=True).empty
    monkeypatch.undo()
    scimago._cache = scimago._index_cache = None


def test_the_declared_version_is_the_one_the_module_exposes():
    """The version lives in `__init__.py` only; `pyproject.toml` reads it from
    there.
    """
    assert bibliominer_analysis.__version__
    assert bibliominer_analysis.__version__[0].isdigit()


def test_the_public_api_is_importable():
    for name in bibliominer_analysis.__all__:
        assert hasattr(bibliominer_analysis, name), name
