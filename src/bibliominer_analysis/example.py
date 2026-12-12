"""A small synthetic corpus shipped with the package, to try every function
without a file of one's own. Its documents, authors and institutions are made
up; it has the columns of a corpus cleaned with Bibliominer."""
from __future__ import annotations

from pathlib import Path

_PATH = Path(__file__).resolve().parent / "data_ref" / "synthetic_cleaned.csv"


def example_path() -> str:
    """Path of the synthetic cleaned CSV shipped with the package."""
    return str(_PATH)


def example_corpus():
    """The synthetic corpus shipped with the package, read with `Corpus.from_csv`.

    Examples
    --------
    >>> from bibliominer_analysis import example_corpus
    >>> corpus = example_corpus()
    >>> corpus.top_sources(3).shape[0]
    3
    """
    from .model.corpus import Corpus
    return Corpus.from_csv(_PATH)
