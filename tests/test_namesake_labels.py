"""Authors named as people read them.

A full name followed by an identifier of any kind ("Varela, Ana (0000-0002-1825-0097)")
loses the identifier, not only a Scopus one; two namesakes are told apart by their given
names before their identifiers.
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
    c = _corpus(tmp_path, [_row([("Varela A.", "Varela, Ana"), ("Okafor M.", "Okafor, Malik"),
                                 ("Tornel E.", "Tornel, Elif"), ("Argar D.", "Argar, Dimitri")],
                                ["0000-0002-1825-0097", "ABC-1234-2020", "A5000000001", "59990000003"])])
    a = c.tables()["authors"]
    assert a["full_name"].tolist() == ["Varela, Ana", "Okafor, Malik", "Tornel, Elif",
                                       "Argar, Dimitri"]
    assert a["scopus_id"].tolist() == ["0000-0002-1825-0097", "ABC-1234-2020", "A5000000001",
                                       "59990000003"]


def test_namesakes_are_told_apart_by_their_given_names(tmp_path):
    c = _corpus(tmp_path, [
        _row([("Selrosgar B.", "Selrosgar, Bruno")], ["0000-0002-1825-0097"]),
        _row([("Selrosgar B.", "Selrosgar, Bruno")], ["0000-0002-1825-0097"]),
        _row([("Selrosgar B.", "Selrosgar, Beatriz")], ["0000-0000-0000-0002"])])
    assert c.top_authors(n=None)["author"].tolist() == ["Selrosgar B. (Bruno)", "Selrosgar B. (Beatriz)"]


def test_the_identifier_when_the_given_names_are_the_same(tmp_path):
    c = _corpus(tmp_path, [_row([("Zhang X.", "Zhang, Xin")], ["111111"]),
                           _row([("Zhang X.", "Zhang, Xin")], ["333333"])])
    assert sorted(c.top_authors(n=None)["author"]) == ["Zhang X. (111111)", "Zhang X. (333333)"]
