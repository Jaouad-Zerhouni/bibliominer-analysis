"""The package explains itself: every public method has a docstring, the
synthetic corpus ships with it, and the README's examples run on that corpus."""
from __future__ import annotations

import contextlib
import inspect
import io
import os
import re
from pathlib import Path

import pytest

from bibliominer_analysis import Corpus, example_corpus, example_path

README = Path(__file__).resolve().parent.parent / "README.md"


def test_every_public_method_has_a_docstring():
    missing = [name for name, member in inspect.getmembers(Corpus)
               if not name.startswith("_") and callable(member)
               and not (member.__doc__ or "").strip()]
    assert missing == []


def test_the_example_corpus_ships_with_the_package():
    assert os.path.exists(example_path())
    corpus = example_corpus()
    assert len(corpus.documents) > 100
    assert corpus.year_range() is not None


def test_the_readme_examples_run(tmp_path, monkeypatch):
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S)
    assert blocks
    monkeypatch.chdir(tmp_path)
    (tmp_path / "corpus_cleaned.csv").write_bytes(Path(example_path()).read_bytes())
    (tmp_path / "my_thesaurus.txt").write_text("label\treplace by\nSVM\tsupport vector machines\n",
                                               encoding="utf-8")
    namespace: dict = {}
    for i, block in enumerate(blocks):
        if "scimagojr" in block:          # needs the user's own SCImago download
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                exec(compile(block, f"README block {i}", "exec"), namespace)
            except Exception as error:  # noqa: BLE001 - report which block failed
                pytest.fail(f"README block {i} fails: {type(error).__name__}: {error}")
