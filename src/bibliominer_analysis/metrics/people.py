"""Who an author is: one key per person, the same in every analysis.

The key is the Scopus identifier when the file gives one, otherwise the name
("name:Wenmormor F."); grouping by name would merge different people. Rankings,
networks, timelines and three-field plots all read this key.

The label shown is the person's most used name; two people with the same
name get their identifier beside it ("Wenmormor F. (57000000009)").
"""

from __future__ import annotations

from typing import Dict

import pandas as pd


def person_key(authors: pd.DataFrame) -> pd.Series:
    """The key of each row of the authors table."""
    return authors["scopus_id"].fillna("name:" + authors["name"].map(str))


def person_rows(corpus) -> pd.DataFrame:
    """One row per (document, person): eid, key, name, scopus_id, position."""
    a = corpus.authors
    a = a[a["name"].notna() & (a["name"].map(str).str.strip() != "")]
    if a.empty:
        return pd.DataFrame(columns=["eid", "key", "name", "scopus_id", "position"])
    a = a.assign(key=person_key(a))
    columns = ["eid", "key", "name", "scopus_id", "position", "full_name"]
    return a.drop_duplicates(["eid", "key"])[[c for c in columns if c in a.columns]]


def person_labels(rows: pd.DataFrame) -> Dict[str, str]:
    """key -> the name shown. Namesakes are told apart by their given name, from
    their most used full name ("Selrosgar B. (Bruno)", "Selrosgar B. (Beatriz)"); by
    their identifier when it is unknown or the same."""
    if rows.empty:
        return {}
    from ..io.reader import most_used_by
    names = most_used_by(rows["key"], rows["name"].map(str))
    shared = names[names.duplicated(keep=False)]
    labels = names.to_dict()
    given: Dict[str, str] = {}
    if len(shared) and "full_name" in rows.columns:
        f = rows[rows["key"].isin(shared.index) & rows["full_name"].notna()]
        f = f[f["full_name"].map(str).str.contains(",", regex=False)]
        if len(f):
            full = most_used_by(f["key"], f["full_name"].map(str))
            given = {k: f"{names[k]} ({v.split(',', 1)[1].strip()})"
                     for k, v in full.items() if v.split(",", 1)[1].strip()}
    told = pd.Series(given, dtype=object)
    clash = set(told[told.duplicated(keep=False)].index)
    for key in shared.index:
        if not str(key).startswith("name:"):
            labels[key] = given[key] if key in given and key not in clash \
                else f"{names[key]} ({key})"
    return labels


#: What `with_affiliations` adds to an author ranking: ``institution`` and ``country`` beside
#: the name, ``affiliations`` at the end.
AFFILIATION_COLUMNS = ["institution", "country", "affiliations"]


def author_affiliations(corpus, keys=None) -> pd.DataFrame:
    """Where each person signs from in the corpus, indexed by their key.

    ``institution``: the one they sign the most documents with, a document
    counting once per institution; a tie goes to the one of their latest
    document, then to alphabetical order. ``country``: that institution's
    country, the one most of those documents give. ``affiliations``: all their
    institutions with their documents, the most frequent first ("Tanta
    University (33); Delta University (10)"). An author whose affiliations name
    no institution gets the country they sign the most documents from.

    `keys`: only these people (the rows of a ranking already cut to its top).
    """
    empty = pd.DataFrame(columns=AFFILIATION_COLUMNS, index=pd.Index([], name="key"))
    link, aff = corpus.author_affiliations, corpus.affiliations
    if link.empty or aff.empty or corpus.authors.empty:
        return empty
    a = corpus.authors[["eid", "position", "name", "scopus_id"]]
    a = a[a["name"].notna() & (a["name"].map(str).str.strip() != "")]
    a = a.assign(key=person_key(a))
    if keys is not None:
        a = a[a["key"].isin(set(keys))]
    rows = (link[["eid", "position", "aff_pos"]]
            .merge(a[["eid", "position", "key"]], on=["eid", "position"], how="inner")
            .merge(aff[["eid", "aff_pos", "parent1", "country"]], on=["eid", "aff_pos"],
                   how="left"))
    if rows.empty:
        return empty
    years = pd.to_numeric(corpus.documents.set_index("eid")["year"], errors="coerce")
    rows["year"] = rows["eid"].map(years)
    rows["institution"] = rows["parent1"].map(_named)
    rows["country"] = rows["country"].map(_named)

    # Documents per (person, institution), the latest of them for the tie.
    named = rows[rows["institution"].notna()].drop_duplicates(["key", "eid", "institution"])
    per_inst = (named.groupby(["key", "institution"], sort=False)
                     .agg(n=("eid", "size"), latest=("year", "max")).reset_index())
    per_inst = per_inst.sort_values(["key", "n", "latest", "institution"],
                                    ascending=[True, False, False, True],
                                    na_position="last", kind="stable")
    main = per_inst.drop_duplicates("key").set_index("key")["institution"]
    listed = per_inst.assign(item=per_inst["institution"] + " (" + per_inst["n"].map(str) + ")")
    listed = listed.groupby("key", sort=False)["item"].agg("; ".join)

    # The country: of the main institution's documents, otherwise of all of them.
    placed = rows[rows["country"].notna()].drop_duplicates(["key", "eid", "country"])
    at_main = placed[placed["institution"] == placed["key"].map(main)]
    country = _most_documents(at_main).combine_first(_most_documents(placed))

    out = pd.DataFrame(index=pd.Index(sorted(set(rows["key"])), name="key"))
    out["institution"] = main.reindex(out.index)
    out["country"] = country.reindex(out.index)
    out["affiliations"] = listed.reindex(out.index)
    return _none_for_missing(out, AFFILIATION_COLUMNS)


def _none_for_missing(frame: pd.DataFrame, columns) -> pd.DataFrame:
    """None rather than NaN in these text columns: the tables go to JSON and Excel."""
    for col in columns:
        frame[col] = frame[col].astype(object).where(frame[col].notna(), None)
    return frame


def _named(value):
    """The text of a cell, None when empty."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return text or None


def _most_documents(rows: pd.DataFrame) -> pd.Series:
    """key -> the country of most of the person's documents, ties in alphabetical order."""
    if rows.empty:
        return pd.Series(dtype=object)
    counts = rows.groupby(["key", "country"], sort=False).size().reset_index(name="n")
    counts = counts.sort_values(["key", "n", "country"], ascending=[True, False, True],
                                kind="stable")
    return counts.drop_duplicates("key").set_index("key")["country"]


def with_affiliations(table: pd.DataFrame, corpus, after: str = "scopus_id") -> pd.DataFrame:
    """`table` (a ranking with a ``key`` column) with ``institution`` and ``country`` after
    `after` and ``affiliations`` at the end (`author_affiliations`); ``key`` is dropped."""
    found = author_affiliations(corpus, keys=table["key"].tolist())
    out = table.drop(columns="key").copy()
    at = list(out.columns).index(after) + 1 if after in out.columns else len(out.columns)
    for offset, col in enumerate(("institution", "country")):
        out.insert(at + offset, col, table["key"].map(found[col]).to_numpy())
    out["affiliations"] = table["key"].map(found["affiliations"]).to_numpy()
    return _none_for_missing(out, AFFILIATION_COLUMNS)


def authors_per_document(corpus) -> pd.Series:
    """eid -> number of distinct people signing it."""
    rows = person_rows(corpus)
    if rows.empty:
        return pd.Series(dtype=int)
    return rows.groupby("eid").size()
