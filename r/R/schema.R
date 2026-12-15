# Format contract between the Bibliominer cleaning and the analysis.
#
# Everything that describes the shape of the input file lives here: when the
# cleaning changes a convention, only this file changes.

COL_AUTHORS <- "Authors"
COL_AUTHOR_FULL <- "Author full names"
COL_AUTHOR_IDS <- "Author(s) ID"
COL_AUTHORS_AFF <- "Authors with affiliations"
COL_AFFILIATIONS <- "Affiliations"
COL_TITLE <- "Title"
COL_YEAR <- "Year"
COL_SOURCE <- "Source title"
COL_SOURCE_ABBR <- "Abbreviated Source Title"
COL_CITED_BY <- "Cited by"
# Which database "Cited by" comes from, written by the cleaning for a combined
# Scopus and Web of Science corpus; otherwise the export's "Source" column says it.
COL_CITED_BY_SOURCE <- "Cited by source"
COL_DATABASE <- "Source"
# Where each document of a combined corpus comes from: "Scopus",
# "Web of Science", or both ("Scopus; Web of Science").
COL_DATABASES <- "Databases"
CITATION_DATABASES <- c("Scopus", "Web of Science")
COL_DOI <- "DOI"
COL_LINK <- "Link"
COL_ABSTRACT <- "Abstract"
COL_AUTHOR_KW <- "Author Keywords"
# Assigned by the database (Scopus "Index Keywords", WoS "Keywords Plus"):
# never read, the analysis keeps the keywords the authors wrote.
COL_INDEX_KW <- "Index Keywords"
COL_REFERENCES <- "References"
COL_DOC_TYPE <- "Document Type"
COL_LANGUAGE <- "Language of Original Document"
COL_OPEN_ACCESS <- "Open Access"
COL_ISSN <- "ISSN"
COL_ISBN <- "ISBN"
COL_PUBLISHER <- "Publisher"
COL_EID <- "EID"
# "Final" or "Article in press": an article in press is not yet in its volume,
# and its year is often the next one.
COL_STAGE <- "Publication Stage"
# The corresponding author: "Z. Wang; School of..., City, Country; email: ...".
COL_CORRESPONDENCE <- "Correspondence Address"
# The funders as Scopus extracts them: "Name, ACRONYM; Name (grant)".
COL_FUNDING <- "Funding Details"
# The acknowledgement paragraph itself.
COL_FUNDING_TEXT <- "Funding Texts"

REQUIRED_COLUMNS <- c(COL_TITLE)

# Separates the items of a list in a Scopus cell.
LIST_SEP <- ";"
# Separates the fields inside a reconciled reference:
#   ref1 | 10.1007/... | 2016 | Lane, Moss | A guided tour of tree ensembles
REF_FIELD_SEP <- "|"

# Author index prefix written by the cleaning: "3:Lindqvist A.".
AUTHOR_INDEX_PATTERN <- "^\\s*(\\d+)\\s*:\\s*"
# Reading aid written before an author with several affiliations
# ("[2 affiliations] Okafor M., subparent: ..."); not part of the name.
AWA_MULTI_AFFILIATION_PATTERN <- "^\\s*\\[(\\d+)\\s+affiliations\\]\\s*"

# Labels written by the cleaning, in output order. Empty fields are omitted, so
# only the labels can be trusted, never the position.
AFF_LABELS <- c(
  "subparent" = "subparent",
  "parent 1" = "parent1",
  "parent 2" = "parent2",
  "city" = "city",
  # "site: virtual": "No single city" was ticked during cleaning.
  "site" = "site",
  "region" = "region",
  "country" = "country"
)

# Columns of the `affiliations` table, in the order the cleaning writes them.
AFF_COLUMNS <- c("subparent", "parent1", "parent2", "city", "site", "region",
                 "country")

# Value of `site` for an affiliation without a single city.
VIRTUAL_SITE <- "virtual"

# Canonical label written by the cleaning for a researcher without affiliation.
INDEPENDENT_LABEL <- "Independent researcher"

TABLE_NAMES <- c("documents", "authors", "affiliations",
                 "author_affiliations", "keywords", "references")
