"""Format contract between the cleaning (`bibliominer-cleaning`) and the
analysis.

Everything that describes the shape of the input file lives here: when the
cleaning changes a convention, only this file changes. `Corpus.from_csv`
refuses a raw export (`reader.check_cleaned`); the parsers still handle a
cell that does not follow the convention, and tables assembled in memory
(`Corpus.from_dataframe`).
"""

from __future__ import annotations

# Scopus export columns used by the analysis
COL_AUTHORS = "Authors"
COL_AUTHOR_FULL = "Author full names"
COL_AUTHOR_IDS = "Author(s) ID"
COL_AUTHORS_AFF = "Authors with affiliations"
COL_AFFILIATIONS = "Affiliations"
COL_TITLE = "Title"
COL_YEAR = "Year"
COL_SOURCE = "Source title"
COL_SOURCE_ABBR = "Abbreviated Source Title"
COL_CITED_BY = "Cited by"
#: Which database "Cited by" comes from, written by the cleaning for a combined Scopus and
#: Web of Science corpus; otherwise the export's "Source" column says it.
COL_CITED_BY_SOURCE = "Cited by source"
COL_DATABASE = "Source"
#: Where each document of a corpus combining Scopus and Web of Science comes
#: from: "Scopus", "Web of Science", or both ("Scopus; Web of Science").
COL_DATABASES = "Databases"
#: The databases whose "Source" value names where a count comes from.
CITATION_DATABASES = ("Scopus", "Web of Science")
COL_DOI = "DOI"
COL_LINK = "Link"
COL_ABSTRACT = "Abstract"
COL_AUTHOR_KW = "Author Keywords"
#: Assigned by the database (Scopus "Index Keywords", WoS "Keywords Plus"):
#: never read, the analysis keeps the keywords the authors wrote.
COL_INDEX_KW = "Index Keywords"
COL_REFERENCES = "References"
COL_DOC_TYPE = "Document Type"
COL_LANGUAGE = "Language of Original Document"
COL_OPEN_ACCESS = "Open Access"
COL_ISSN = "ISSN"
COL_ISBN = "ISBN"
COL_PUBLISHER = "Publisher"
COL_EID = "EID"
#: "Final" or "Article in press": an article in press is not yet in its
#: volume, and its year is often the next one.
COL_STAGE = "Publication Stage"
#: The corresponding author: "Z. Wang; School of..., City, Country; email: ...".
COL_CORRESPONDENCE = "Correspondence Address"
#: The funders as Scopus extracts them: "Name, ACRONYM; Name (grant)".
COL_FUNDING = "Funding Details"
#: The acknowledgement paragraph itself.
COL_FUNDING_TEXT = "Funding Texts"

#: Required column: a file without titles is not a bibliographic export.
REQUIRED_COLUMNS = (COL_TITLE,)

# Separators
#: Separates the items of a list in a Scopus cell.
LIST_SEP = ";"

#: Separates the fields inside a reconciled reference:
#:     ref1 | 10.1007/... | 2016 | Lane, Moss | A guided tour of tree ensembles
REF_FIELD_SEP = "|"
REF_FIELDS = ("ref_pos", "ref_doi", "ref_year", "ref_authors", "ref_title")

#: Author index prefix written by the cleaning: "3:Lindqvist A.".
AUTHOR_INDEX_PATTERN = r"^\s*(\d+)\s*:\s*"

#: Reading aid the cleaning writes before an author with several affiliations
#: ("[2 affiliations] Okafor M., subparent: ..."); not part of the name.
AWA_MULTI_AFFILIATION_PATTERN = r"^\s*\[(\d+)\s+affiliations\]\s*"

# Labelled affiliations
#: Labels written by the cleaning, in output order. Empty fields are omitted, so only the
#: labels can be trusted, never the position.
AFF_LABELS = {
    "subparent": "subparent",
    "parent 1": "parent1",
    "parent 2": "parent2",
    "city": "city",
    # "site: virtual": the affiliation has no single city, by decision.
    "site": "site",
    "region": "region",
    "country": "country",
}

#: Columns of the `affiliations` table, in the order the cleaning writes them
#: (the order is also used to split the author blocks).
AFF_COLUMNS = ("subparent", "parent1", "parent2", "city", "site", "region",
               "country")

#: Value of `site` for an affiliation without a single city.
VIRTUAL_SITE = "virtual"

#: Canonical label written by the cleaning for a researcher without affiliation.
INDEPENDENT_LABEL = "Independent researcher"
