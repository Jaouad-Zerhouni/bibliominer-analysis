"""Authors named as people read them.

Observed on a Web of Science corpus: "Hosni, Mohamed (0000-0001-7336-4276)" shown as a full
name (only a Scopus identifier was taken out of the brackets), and the two "Toval A." of the
corpus shown with their ORCID beside the name instead of their given names.
"""
from __future__ import annotations

import pandas as pd

from bibliominer_analysis import Corpus


def _corpus(tmp_path, rows):
    path = tmp_path / "corpus.csv"
    pd.DataFrame([dict({"Title": "T%d" % i, "Year": "2024", "EID": "e%d" % i}, **r)
                  for i, r in enumerate(rows)]).to_csv(path, index=False)
    return Corpus.from_csv(path)


def _row(full, ids):
    return {"Authors": "; ".join("%d:%s" % (i, s) for i, (s, _) in enumerate(full, 1)),
            "Author full names": "; ".join("%d:%s (%s)" % (i, f, d)
                                           for i, ((_, f), d) in enumerate(zip(full, ids), 1)),
            "Author(s) ID": "; ".join("%d:%s" % (i, d) for i, d in enumerate(ids, 1))}


def test_an_identifier_of_any_kind_leaves_the_full_name(tmp_path):
    c = _corpus(tmp_path, [_row([("Hosni M.", "Hosni, Mohamed"), ("Misnevs B.", "Misnevs, Boriss"),
                                 ("Puptsau A.", "Puptsau, Aliaksander"), ("Idri A.", "Idri, Ali")],
                                ["0000-0001-7336-4276", "AAY-6684-2020", "A5065979239", "6602789810"])])
    a = c.tables()["authors"]
    assert a["full_name"].tolist() == ["Hosni, Mohamed", "Misnevs, Boriss", "Puptsau, Aliaksander",
                                       "Idri, Ali"]
    assert a["scopus_id"].tolist() == ["0000-0001-7336-4276", "AAY-6684-2020", "A5065979239",
                                       "6602789810"]


def test_namesakes_are_told_apart_by_their_given_names(tmp_path):
    c = _corpus(tmp_path, [
        _row([("Toval A.", "Toval, Ambrosio")], ["0000-0002-8273-5937"]),
        _row([("Toval A.", "Toval, Ambrosio")], ["0000-0002-8273-5937"]),
        _row([("Toval A.", "Toval, Angel")], ["0000-0003-4798-1216"])])
    assert c.top_authors(n=None)["author"].tolist() == ["Toval A. (Ambrosio)", "Toval A. (Angel)"]


def test_the_identifier_when_the_given_names_are_the_same(tmp_path):
    c = _corpus(tmp_path, [_row([("Zhang X.", "Zhang, Xin")], ["111111"]),
                           _row([("Zhang X.", "Zhang, Xin")], ["333333"])])
    assert sorted(c.top_authors(n=None)["author"]) == ["Zhang X. (111111)", "Zhang X. (333333)"]
