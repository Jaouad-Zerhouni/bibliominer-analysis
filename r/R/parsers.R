# Parsers for the packed cells of the export. Each takes one cell and returns
# its items; an empty or malformed cell returns nothing, never an error.

# "Varela, Ana (0000-0002-1825-0097)": the identifier in brackets after a full name, of
# any kind the cleaning writes there (Scopus, ORCID, ResearcherID, OpenAlex).
FULLNAME_PATTERN <- paste0("^(.*?)\\s*\\((\\d{5,}|\\d{4}-\\d{4}-\\d{4}-\\d{3}[\\dX]",
                           "|[A-Z]{1,4}-\\d{4}-\\d{4}|A\\d{5,})\\)\\s*$")

# A Scopus list cell ("A; B; C") -> its non-empty items.
split_list <- function(value) {
  s <- py_cell(value)
  if (!length(s) || !nzchar(s)) return(character())
  p <- py_strip(stringi::stri_split_fixed(s, LIST_SEP)[[1]])
  p[nzchar(p)]
}

# "3:Lindqvist A." -> position 3, "Lindqvist A."; without a prefix, NA.
strip_index <- function(items) {
  items <- as.character(items)
  items[is.na(items)] <- ""
  m <- stringi::stri_match_first_regex(items, AUTHOR_INDEX_PATTERN)
  has <- !is.na(m[, 1])
  value <- py_strip(items)
  value[has] <- py_strip(stringi::stri_sub(items[has], nchar(m[has, 1]) + 1L))
  pos <- rep(NA_integer_, length(items))
  pos[has] <- suppressWarnings(as.integer(m[has, 2]))
  list(pos = pos, value = value)
}

# The final dot of a lone initial ("A.") distinguishes nobody.
surname_key <- function(text) {
  py_lower(py_strip(stringi::stri_replace_first_regex(py_strip(text), "\\.+$", "")))
}

# "El Tazari N." -> "el tazari": the short name without its initials.
surname_of_short <- function(names) {
  vapply(names, function(name) {
    tokens <- py_split_ws(name)
    while (length(tokens) > 1 && grepl(".", tokens[length(tokens)], fixed = TRUE)) {
      tokens <- tokens[-length(tokens)]
    }
    surname_key(paste(tokens, collapse = " "))
  }, character(1), USE.NAMES = FALSE)
}

# "El Tazari, Nora (59990000004)" -> "el tazari".
surname_of_full <- function(full) {
  surname_key(stringi::stri_replace_first_regex(full, ",.*$", ""))
}

# Author rank -> value of a parallel column, never guessed:
# by position when both columns are indexed, by rank when the lengths agree,
# and otherwise only what a surname attaches to one single author.
align_column <- function(pos, names, items, by_surname = NULL) {
  n <- length(names)
  out <- rep(NA_character_, n)
  if (!length(items)) return(out)
  si <- strip_index(items)
  if (!anyNA(si$pos) && !anyNA(pos)) {
    # The last item carrying a position wins.
    return(rev(si$value)[match(pos, rev(si$pos))])
  }
  if (length(items) == n) return(si$value)
  if (is.null(by_surname)) return(out)
  wanted <- surname_of_short(names)
  keys <- by_surname(si$value)
  for (j in seq_along(si$value)) {
    ranks <- which(wanted == keys[j])
    if (length(ranks) == 1L) out[ranks] <- si$value[j]
  }
  out
}

# The three author columns merged into an ordered list: position, name,
# full name, Scopus identifier.
parse_authors <- function(authors, full_names = NULL, author_ids = NULL) {
  si <- strip_index(split_list(authors))
  n <- length(si$value)
  if (!n) {
    return(list(position = integer(), name = character(),
                full_name = character(), scopus_id = character()))
  }
  fulls <- align_column(si$pos, si$value, split_list(full_names), surname_of_full)
  ids <- align_column(si$pos, si$value, split_list(author_ids), NULL)
  fulls[is.na(fulls)] <- ""
  ids[is.na(ids)] <- ""
  # The identifier in the full name's brackets wins over the dedicated column:
  # it is attached to the name, while the column can be shifted.
  m <- stringi::stri_match_first_regex(fulls, FULLNAME_PATTERN)
  hit <- nzchar(fulls) & !is.na(m[, 1])
  fulls[hit] <- py_strip(m[hit, 2])
  ids[hit] <- m[hit, 3]
  position <- si$pos
  position[is.na(position)] <- seq_len(n)[is.na(position)]
  # Scopus's placeholder for a document without authors is not an author.
  real <- py_lower(py_strip(si$value)) != NO_AUTHOR
  list(position = position[real], name = si$value[real],
       full_name = empty_na(fulls)[real], scopus_id = empty_na(ids)[real])
}

# What Scopus writes in place of the authors of a document without any.
NO_AUTHOR <- "[no author name available]"

# The label of a "label: value" segment, as a column of `affiliations`, or NA.
aff_label <- function(parts) {
  has <- grepl(":", parts, fixed = TRUE)
  label <- py_lower(py_strip(stringi::stri_replace_first_regex(parts, ":.*$", "")))
  out <- unname(AFF_LABELS[label])
  out[!has] <- NA_character_
  out
}

# An affiliation -> its components. Labelled (cleaned) affiliations are read by
# their labels, never by position; a raw Scopus one asserts only its country
# and city, when the last segment is a recognised country.
parse_affiliation <- function(segment) {
  rec <- stats::setNames(rep(NA_character_, length(AFF_COLUMNS)), AFF_COLUMNS)
  raw <- py_strip(if (is.na(segment)) "" else segment)
  if (!nzchar(raw)) return(list(rec = rec, raw = raw, labelled = NA))
  parts <- py_strip(stringi::stri_split_fixed(raw, ",")[[1]])
  parts <- parts[nzchar(parts)]
  if (!length(parts)) return(list(rec = rec, raw = raw, labelled = FALSE))
  keys <- aff_label(parts)
  labelled <- 0L
  current <- NA_character_
  for (j in seq_along(parts)) {
    key <- keys[j]
    if (!is.na(key)) {
      current <- key
      value <- py_strip(stringi::stri_replace_first_regex(parts[j], "^[^:]*:", ""))
      if (nzchar(value)) {
        rec[[key]] <- value
        labelled <- labelled + 1L
      }
    } else if (!is.na(current)) {
      # The rest of a value that contained a comma ("country: Korea, Republic of").
      rec[[current]] <- if (!is.na(rec[[current]]) && nzchar(rec[[current]])) {
        paste0(rec[[current]], ", ", parts[j])
      } else {
        parts[j]
      }
    }
  }
  if (labelled > 0L) return(list(rec = rec, raw = raw, labelled = TRUE))

  # A raw Scopus export.
  np <- length(parts)
  if (!is_country(parts[np])) {
    rec[["parent1"]] <- parts[np]
    if (np >= 2) rec[["subparent"]] <- parts[np - 1]
    return(list(rec = rec, raw = raw, labelled = FALSE))
  }
  rec[["country"]] <- parts[np]
  if (np >= 2) rec[["city"]] <- parts[np - 1]
  if (np >= 3) rec[["parent1"]] <- parts[np - 2]
  if (np >= 4) rec[["subparent"]] <- parts[np - 3]
  list(rec = rec, raw = raw, labelled = FALSE)
}

aff_key <- function(rec) {
  v <- rec[AFF_COLUMNS]
  v[is.na(v)] <- ""
  paste(py_lower(py_strip(v)), collapse = "\x1f")
}

# `parse_affiliation` plus the key of its components, each distinct segment
# read once: a corpus repeats the same affiliations from one document and one
# author to the next.
affiliation_reader <- function() {
  seen <- new.env(hash = TRUE, parent = emptyenv())
  function(segment) {
    name <- if (is.na(segment)) "\x01" else paste0("s", segment)
    hit <- seen[[name]]
    if (is.null(hit)) {
      hit <- parse_affiliation(segment)
      hit$key <- aff_key(hit$rec)
      assign(name, hit, envir = seen)
    }
    hit
  }
}

parse_affiliations <- function(cell, read = affiliation_reader()) lapply(split_list(cell), read)

# Segments of a labelled author block -> name and the text of each affiliation.
# A label that comes back, or goes back up in the writing order, opens the
# next affiliation.
labelled_blocks <- function(parts) {
  keys <- aff_label(parts)
  name_parts <- character()
  affs <- list()
  seen <- character()
  last_rank <- -1L
  for (j in seq_along(parts)) {
    key <- keys[j]
    if (is.na(key)) {
      if (length(affs)) {
        affs[[length(affs)]] <- c(affs[[length(affs)]], parts[j])
      } else {
        name_parts <- c(name_parts, parts[j])
      }
      next
    }
    rank <- match(key, AFF_COLUMNS) - 1L
    if (!length(affs) || key %in% seen || rank <= last_rank) {
      affs[[length(affs) + 1L]] <- character()
      seen <- character()
    }
    affs[[length(affs)]] <- c(affs[[length(affs)]], parts[j])
    seen <- c(seen, key)
    last_rank <- rank
  }
  list(name = paste(name_parts, collapse = ", "),
       affs = vapply(affs, paste, character(1), collapse = ", "))
}

# The affiliations of one author, read from their "Authors with affiliations"
# block: a list of (position in the Affiliations column, text). `doc_affs`
# come from `read`, an `affiliation_reader()`.
author_affiliation_positions <- function(block, doc_affs, read = affiliation_reader()) {
  text <- strip_index(block)$value
  text <- stringi::stri_replace_first_regex(text, AWA_MULTI_AFFILIATION_PATTERN, "")
  parts <- py_strip(stringi::stri_split_fixed(text, ",")[[1]])
  parts <- parts[nzchar(parts)]
  if (!length(parts)) return(list(pos = integer(), text = character()))
  labelled <- any(!is.na(aff_label(parts)))
  found <- if (labelled) {
    labelled_positions(parts, vapply(doc_affs, `[[`, character(1), "key"), read)
  } else {
    raw_positions(parts, doc_affs)
  }
  if (!length(found$pos)) {
    rest <- paste(parts[-1], collapse = ", ")
    return(list(pos = NA_integer_, text = if (nzchar(rest)) rest else text))
  }
  found
}

labelled_positions <- function(parts, keys, read) {
  texts <- labelled_blocks(parts)$affs
  pos <- vapply(texts, function(t) {
    m <- match(read(t)$key, keys)
    if (is.na(m)) NA_integer_ else m
  }, integer(1), USE.NAMES = FALSE)
  list(pos = pos, text = unname(texts))
}

# Raw export: the affiliations of the document whose text appears in the
# author's block, the longest first, and none that falls inside one kept.
raw_positions <- function(parts, doc_affs) {
  tail_ <- py_lower(paste(parts[-1], collapse = ", "))
  spans <- list()
  for (p in seq_along(doc_affs)) {
    raw <- doc_affs[[p]]$raw
    low <- py_lower(py_strip(if (is.na(raw)) "" else raw))
    if (!nzchar(low)) next
    at <- stringi::stri_locate_first_fixed(tail_, low)[1, 1]
    if (!is.na(at)) {
      spans[[length(spans) + 1L]] <- list(start = at - 1L, end = at - 1L + nchar(low),
                                          pos = p, raw = raw)
    }
  }
  if (!length(spans)) return(list(pos = integer(), text = character()))
  len <- vapply(spans, function(s) s$end - s$start, numeric(1))
  kept <- list()
  for (s in spans[py_order(-len)]) {
    inside <- any(vapply(kept, function(k) k$start <= s$start && s$end <= k$end, logical(1)))
    if (!inside) kept[[length(kept) + 1L]] <- s
  }
  o <- order(vapply(kept, `[[`, numeric(1), "start"),
             vapply(kept, `[[`, numeric(1), "end"),
             vapply(kept, `[[`, numeric(1), "pos"), method = "radix")
  kept <- kept[o]
  list(pos = vapply(kept, function(k) as.integer(k$pos), integer(1)),
       text = vapply(kept, `[[`, character(1), "raw"))
}

RECONCILED_REF_PATTERN <- "^\\s*ref\\d+\\s*\\|"
RAW_REF_END_PATTERN <- "(?<=\\(\\d{4}\\))\\s*;\\s*"
REF_YEAR_PATTERN <- "\\((\\d{4})\\)"
DOI_PATTERN <- "10\\.\\d{4,9}/[^\\s,;]+"
# An author as a raw reference writes it: "Gonzalez A.J.", "Santos Jr. E.".
REF_AUTHOR_PATTERN <- "^[^\\d,;()]+ [A-Z][a-z]?\\.(?:[ -]?[A-Z][a-z]?\\.)*$"

# A name followed by its initials ("Raza M.A."), or "et al.".
is_ref_author <- function(piece) {
  piece <- py_strip(piece)
  stringi::stri_detect_regex(piece, REF_AUTHOR_PATTERN) || py_lower(piece) %in% c("et al.", "et al")
}

# The raw references of a cell. A reference without "(year)" ("Dinh H.,
# Consistency of test case..., Proceedings of ICTAI 2004") also ends at the
# next ";" when its last part holds the title (a comma) and what follows is an
# author's name: otherwise it would swallow the next reference.
raw_ref_items <- function(s) {
  chunks <- if (stringi::stri_detect_regex(s, REF_YEAR_PATTERN)) {
    stringi::stri_split_regex(s, RAW_REF_END_PATTERN)[[1]]
  } else {
    stringi::stri_split_fixed(s, LIST_SEP)[[1]]
  }
  out <- character()
  for (chunk in chunks) {
    parts <- stringi::stri_split_fixed(chunk, ";")[[1]]
    start <- 1L
    for (k in seq_len(length(parts) - 1L)) {
      following <- stringi::stri_split_fixed(py_strip(parts[k + 1L]), ", ")[[1]][1]
      if (grepl(", ", parts[k], fixed = TRUE) &&
          stringi::stri_detect_regex(following, REF_AUTHOR_PATTERN)) {
        out <- c(out, paste(parts[start:k], collapse = ";"))
        start <- k + 1L
      }
    }
    out <- c(out, paste(parts[start:length(parts)], collapse = ";"))
  }
  out
}

# The references of a document, reconciled by the cleaning
# ("ref1 | 10.1007/... | 2016 | Lane, Moss | A guided tour...") or raw as
# Scopus exports them. A reference that cannot be read keeps its whole text in
# `ref_title`: information is never lost.
parse_references <- function(cell) {
  s <- py_cell(cell)
  if (!length(s) || !nzchar(s)) return(NULL)
  if (stringi::stri_detect_regex(s, RECONCILED_REF_PATTERN)) {
    items <- split_list(s)
    i <- seq_along(items)
    fields <- stringi::stri_split_fixed(items, REF_FIELD_SEP)
    ok <- lengths(fields) >= 5L
    f <- function(k) {
      v <- vapply(fields, function(x) if (length(x) >= k) x[[k]] else "", character(1))
      py_strip(v)
    }
    pos_raw <- f(1L)
    num <- suppressWarnings(as.integer(stringi::stri_extract_first_regex(pos_raw, "\\d+")))
    ref_pos <- ifelse(ok & !is.na(num), num, i)
    ref_doi <- ifelse(ok, empty_na(f(2L)), NA_character_)
    ref_year <- ifelse(ok, py_int(f(3L)), NA_integer_)
    ref_authors <- ifelse(ok, empty_na(f(4L)), NA_character_)
    ref_title <- ifelse(ok, empty_na(f(5L)), items)
    return(list(ref_pos = as.integer(ref_pos), ref_doi = ref_doi,
                ref_year = as.integer(ref_year), ref_authors = ref_authors,
                ref_title = ref_title, ref_raw = items))
  }
  items <- raw_ref_items(s)
  items <- py_strip(items[nzchar(py_strip(items))])
  n <- length(items)
  out <- list(ref_pos = seq_len(n), ref_doi = rep(NA_character_, n),
              ref_year = rep(NA_integer_, n), ref_authors = rep(NA_character_, n),
              ref_title = rep(NA_character_, n), ref_raw = items)
  for (k in seq_len(n)) {
    item <- items[k]
    years <- stringi::stri_match_all_regex(item, REF_YEAR_PATTERN)[[1]][, 2]
    years <- years[!is.na(years)]
    doi <- stringi::stri_extract_first_regex(item, DOI_PATTERN)
    parts <- py_strip(stringi::stri_split_fixed(item, ";")[[1]])
    # The authors end at the first part holding a comma; a ";" after it belongs
    # to the title.
    hit <- which(grepl(", ", parts, fixed = TRUE))
    if (!length(hit)) {
      authors <- parts[-length(parts)]
      authors <- authors[nzchar(authors)]
      rest <- ""
    } else {
      kk <- hit[1]
      pieces <- stringi::stri_split_fixed(parts[kk], ", ")[[1]]
      # Newer exports separate the authors by "," too: every leading piece shaped
      # as a name is an author. After authors written with ";", the first piece
      # is the last author whatever its shape.
      m <- if (kk > 1L) 1L else 0L
      while (m < length(pieces) - 1L && is_ref_author(pieces[m + 1L])) m <- m + 1L
      before <- parts[seq_len(kk - 1L)]
      authors <- c(before[nzchar(before)], pieces[seq_len(m)])
      rest <- paste(c(paste(pieces[(m + 1L):length(pieces)], collapse = ", "),
                      parts[-seq_len(kk)]), collapse = "; ")
    }
    title <- if (nzchar(rest)) py_strip(stringi::stri_split_fixed(rest, ", ")[[1]][1]) else item
    if (!is.na(doi)) out$ref_doi[k] <- py_lower(stringi::stri_replace_first_regex(doi, "\\.+$", ""))
    if (length(years)) out$ref_year[k] <- py_int(years[length(years)])
    out$ref_authors[k] <- empty_na(paste(authors, collapse = ", "))
    out$ref_title[k] <- empty_na(title)
  }
  out
}

# Keywords of a cell, deduplicated ignoring case but keeping the spelling.
parse_keywords <- function(cell) {
  items <- split_list(cell)
  items[!duplicated(py_lower(items))]
}
