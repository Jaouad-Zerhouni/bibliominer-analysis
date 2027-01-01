# The text a keyword analysis reads, in one language: English.
#
# Titles: Scopus writes the English title, then the original one in brackets;
# the English part is read, the original kept apart (`title_original`). Author
# keywords plainly in another language (another script, or none of their words
# in the English text of the corpus itself) are set aside, never mixed in, and
# counted. Index keywords are left out of every analysis.

ORIGINAL_TITLE_PATTERN <- "\\s*;\\s*\\[([^\\[\\]]+)\\]\\s*$"
UNKNOWN_LANGUAGES <- c("", "undefined", "unknown", "nan", "none")
SET_ASIDE <- "keywords_set_aside"

# English title and original title: "A; [B]" -> "A", "B".
split_title <- function(title) {
  text <- as.character(title)
  text[is.na(text)] <- ""
  loc <- stringi::stri_locate_first_regex(text, ORIGINAL_TITLE_PATTERN)
  m <- stringi::stri_match_first_regex(text, ORIGINAL_TITLE_PATTERN)
  english <- text
  original <- rep("", length(text))
  hit <- !is.na(loc[, 1])
  before <- ifelse(hit, stringi::stri_sub(text, 1L, loc[, 1] - 1L), "")
  hit <- hit & nzchar(py_strip(before))
  english[hit] <- py_strip(before[hit])
  original[hit] <- py_strip(m[hit, 2])
  list(english = english, original = original)
}

# The languages of one document ("English; Spanish" -> two).
languages_of <- function(cell) {
  if (is.null(cell) || length(cell) == 0 || is.na(cell)) return(character())
  parts <- py_strip(stringi::stri_split_fixed(as.character(cell), ";")[[1]])
  parts <- parts[!py_lower(parts) %in% UNKNOWN_LANGUAGES]
  unique(parts)
}

words_of <- function(text) {
  text <- as.character(text)
  text[is.na(text)] <- ""
  stringi::stri_extract_all_regex(text, WORD_PATTERN, omit_no_match = TRUE)
}

# The words of English text, folded, Latin and Greek only.
english_vocabulary <- function(texts) {
  words <- unique(unlist(words_of(texts), use.names = FALSE))
  if (!length(words)) return(character())
  unique(fold_word(words[latin_words(words)]))
}

judged_words <- function(words) {
  keep <- nchar(words) >= 3 & !py_isupper(words)
  fold_word(words[keep])
}

# FALSE only when the keyword is plainly in another language: a word in
# another script, or two words at least and none of them in the corpus's
# English text.
is_english <- function(keywords, vocabulary) {
  vapply(words_of(keywords), function(words) {
    if (any(!latin_words(words))) return(FALSE)
    judged <- judged_words(words)
    if (length(judged) < 2) return(TRUE)
    any(judged %in% vocabulary)
  }, logical(1))
}

# None of the keyword's words is in the corpus's English text.
unknown_words <- function(keywords, vocabulary) {
  vapply(words_of(keywords), function(words) {
    judged <- judged_words(words)
    length(judged) > 0 && !any(judged %in% vocabulary)
  }, logical(1))
}

# The tables an analysis reads: English titles, author keywords only, those in
# another language set aside. Done once: a corpus read back or filtered keeps
# what was decided on the whole.
english_only <- function(tables) {
  docs <- tables$documents
  if (is.null(docs) || SET_ASIDE %in% names(docs)) return(tables)
  docs <- data.table::copy(docs)
  if ("title" %in% names(docs)) {
    st <- split_title(docs$title)
    docs[, title := empty_na(st$english)]
    docs[, title_original := empty_na(st$original)]
  }
  kw <- tables$keywords
  aside <- rep(NA_character_, nrow(docs))
  if (!is.null(kw) && nrow(kw)) {
    kw <- kw[as.character(kw$kind) == "author"]
    langs <- lapply(docs$language, languages_of)
    english <- vapply(langs, function(l) !length(l) || identical(l, "English"), logical(1))
    english_doc <- docs$eid[english]
    if (length(setdiff(kw$eid, english_doc))) {
      in_en <- docs$eid %in% english_doc
      texts <- c(docs$title[in_en], if ("abstract" %in% names(docs)) docs$abstract[in_en],
                 kw$keyword[kw$eid %in% english_doc])
      texts[is.na(texts)] <- ""
      vocabulary <- english_vocabulary(texts)
      words <- kw$keyword
      words[is.na(words)] <- ""
      judged <- !kw$eid %in% english_doc
      foreign <- judged
      foreign[judged] <- !is_english(words[judged], vocabulary)
      # A document writing keywords in its own language writes its single
      # unknown words in it too; elsewhere a single unknown word stays.
      writes_foreign <- unique(kw$eid[foreign])
      extra <- judged & kw$eid %in% writes_foreign & !foreign
      if (any(extra)) foreign[extra] <- unknown_words(words[extra], vocabulary)
      if (any(foreign)) {
        lost <- split(as.character(kw$keyword[foreign]), kw$eid[foreign])
        hit <- match(names(lost), docs$eid)
        aside[hit] <- vapply(lost, paste, character(1), collapse = "; ")
      }
      kw <- kw[!foreign]
    }
    tables$keywords <- kw
  }
  docs[, (SET_ASIDE) := aside]
  tables$documents <- docs
  tables
}

# The keywords an analysis reads for `kind`: only the authors' keywords are
# read, "author" and "all" are the same set.
keyword_table <- function(keywords, kind = "author") {
  if (identical(kind, "index")) {
    stop("Index keywords are not read: the database assigns them, the authors ",
         "did not write them. Use kind = \"author\".", call. = FALSE)
  }
  if (!kind %in% c("author", "all")) {
    stop("Unknown keyword kind \"", kind, "\": use \"author\" or \"all\" (the same set: ",
         "only author keywords are read).", call. = FALSE)
  }
  if (!nrow(keywords)) return(keywords)
  keywords[as.character(keywords$kind) == "author"]
}
