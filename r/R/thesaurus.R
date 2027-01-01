# One name per concept: the keyword thesaurus.
#
# Two sources of merges, applied in this order:
#   1. the user's thesaurus (a named vector, a two-column table, or a two-column
#      file `label` / `replace by`), the only place for synonyms; an empty
#      replacement removes the keyword;
#   2. rules read from the corpus itself, never from a word list:
#      `spelling` (case, accents, hyphens, punctuation), `plural` (only when
#      the singular is a keyword of the corpus too) and `acronym` (only when
#      the corpus defines it, always the same way, at least twice, with three
#      letters or more).
# Every merge can be read before it is applied (`keyword_variants`).

THESAURUS_RULES <- c("spelling", "plural", "acronym")
LAST_WORD_PATTERN <- "^(.*?)([\\p{L}\\p{Nl}\\p{No}]+)$"
COMPOSITE_PATTERN <- "^(.+?)\\s*\\(([^()]+)\\)\\s*$"
PAREN_PATTERN <- "\\(\\s*([A-Za-z][A-Za-z0-9&\\-]{1,11})\\s*\\)"
STOP_START <- c("the", "a", "an", "of", "and", "or", "in", "on", "for", "to", "with", "by")
THESAURUS_HEADERS <- c("label", "keyword", "term", "variant", "from", "word")

# An acronym is merged when this share of its definitions agrees...
ACRONYM_AGREEMENT <- 0.8
# ... when the corpus defines it at least this many times...
ACRONYM_MIN_DEFINITIONS <- 2
# ... and only with at least this many letters: "AI", "ML" or "RF" mean too much...
ACRONYM_MIN_LETTERS <- 3
# ... unless a two-letter acronym has strong evidence: this many definitions,
# agreeing at this share.
ACRONYM_SHORT_MIN_DEFINITIONS <- 10
ACRONYM_SHORT_AGREEMENT <- 0.95

# A word character: letter, digit or underscore, in any script.
PY_WORD <- "[\\p{L}\\p{N}_]"

# The possible singulars of an English plural, the most specific first. A
# word written in capitals is an acronym: it only loses a lowercase "s".
singulars <- function(word) {
  n <- nchar(word)
  if (n > 2 && endsWith(word, "s") && py_isupper(substr(word, 1, n - 1))) {
    return(substr(word, 1, n - 1))
  }
  if (py_isupper(word)) return(character())
  w <- py_lower(word)
  nw <- nchar(w)
  out <- character()
  if (endsWith(w, "ies") && nw > 4) out <- c(out, paste0(substr(word, 1, n - 3), "y"))
  if (nw > 4 && grepl("(s|x|z|ch|sh)es$", w, perl = TRUE)) out <- c(out, substr(word, 1, n - 2))
  if (endsWith(w, "s") && nw > 3 && !grepl("(ss|us|is)$", w, perl = TRUE)) {
    out <- c(out, substr(word, 1, n - 1))
  }
  out
}

singular_forms <- function(term) {
  m <- stringi::stri_match_first_regex(py_strip(as.character(term)), LAST_WORD_PATTERN)
  if (is.na(m[1, 1])) return(character())
  s <- singulars(m[1, 3])
  if (!length(s)) return(character())
  paste0(m[1, 2], s)
}

#' Matching key of the thesaurus
#'
#' The key a user's term is matched on: the term up to case, accents, spaces,
#' hyphens and punctuation, in the singular, so that "SVM" also finds "SVMs"
#' and "support vector machine" finds "Support-vector machines".
#'
#' @param term A character vector.
#' @return A character vector of keys.
#' @examples
#' term_key(c("Neural Networks", "neural-network", "Data-Mining"))
#' @export
term_key <- function(term) {
  term <- as.character(term)
  u <- unique(term)
  keys <- vapply(u, function(t) {
    forms <- singular_forms(t)
    loose_key(if (length(forms)) forms[1] else t)
  }, character(1), USE.NAMES = FALSE)
  keys[match(term, u)]
}

# The delimiter among tab, comma and semicolon: the one found the same number
# of times on every line, comma first on a tie.
sniff_delimiter <- function(text) {
  sample <- substr(text, 1, 4096)
  lines <- strsplit(sample, "\r?\n")[[1]]
  if (nchar(text) > 4096 && length(lines) > 1) lines <- lines[-length(lines)]
  lines <- lines[nzchar(lines)]
  if (!length(lines)) return("\t")
  best <- NULL
  for (d in c(",", "\t", ";")) {
    counts <- lengths(regmatches(lines, gregexpr(d, lines, fixed = TRUE)))
    if (all(counts > 0) && length(unique(counts)) == 1) return(d)
    share <- mean(counts == as.integer(names(which.max(table(counts)))) & counts > 0)
    if (share > 0 && (is.null(best) || share > best$share)) best <- list(d = d, share = share)
  }
  if (is.null(best)) "\t" else best$d
}

# The (variant, replacement) pairs of a thesaurus, as written.
read_thesaurus_rows <- function(source) {
  if (is.null(source)) return(data.frame(variant = character(), replacement = character()))
  if (is.data.frame(source)) {
    if (ncol(source) < 2) {
      stop("A thesaurus table needs two columns: the variant and its replacement.",
           call. = FALSE)
    }
    variant <- source[[1]]
    replacement <- source[[2]]
  } else if ((is.list(source) || is.character(source)) && !is.null(names(source))) {
    variant <- names(source)
    replacement <- vapply(source, function(v) if (is.null(v) || is.na(v)) "" else as.character(v),
                          character(1), USE.NAMES = FALSE)
  } else {
    path <- as.character(source)
    text <- paste(readLines(path, encoding = "UTF-8", warn = FALSE), collapse = "\n")
    text <- sub("^\ufeff", "", text)
    delim <- sniff_delimiter(text)
    con <- textConnection(text)
    counts <- utils::count.fields(con, sep = delim, quote = "\"", comment.char = "",
                                  blank.lines.skip = TRUE)
    close(con)
    rows <- if (length(counts)) {
      utils::read.table(text = text, sep = delim, quote = "\"", header = FALSE,
                        colClasses = "character", fill = TRUE, comment.char = "",
                        col.names = paste0("V", seq_len(max(2L, counts))),
                        na.strings = character(), blank.lines.skip = TRUE,
                        strip.white = FALSE, encoding = "UTF-8")
    } else {
      data.frame(V1 = character(), V2 = character())
    }
    if (nrow(rows) && fold_text(rows[[1]][1]) %in% THESAURUS_HEADERS) {
      rows <- rows[-1, , drop = FALSE]
      counts <- counts[-1]
    }
    bad <- which(counts < 2)
    if (length(bad)) {
      stop(basename(path), ": line(s) [", paste(utils::head(bad, 5), collapse = ", "),
           "] have no replacement column (expected: variant, replacement).", call. = FALSE)
    }
    variant <- if (nrow(rows)) rows[[1]] else character()
    replacement <- if (nrow(rows)) rows[[2]] else character()
  }
  replacement <- as.character(replacement)
  replacement[is.na(replacement)] <- ""
  variant <- py_strip(as.character(variant))
  keep <- !is.na(variant) & nzchar(variant)
  data.frame(variant = variant[keep], replacement = py_strip(replacement[keep]),
             stringsAsFactors = FALSE)
}

#' Read a keyword thesaurus
#'
#' @param source A named character vector (`c(SVM = "support vector machines")`), a
#'   two-column table, or a two-column file (`label` and
#'   `replace by`, tab, comma or semicolon separated).
#' @return A named character vector: loose key of the variant -> replacement.
#'   An empty replacement removes the keyword; chains ("A" -> "B", "B" -> "C")
#'   are followed to their end.
#' @examples
#' read_thesaurus(c(SVM = "support vector machines",
#'                SDEE = "software development effort estimation"))
#' path <- tempfile(fileext = ".csv")
#' writeLines(c("keyword,replace_by", "ann,neural networks"), path)
#' read_thesaurus(path)
#' @export
read_thesaurus <- function(source) {
  rows <- read_thesaurus_rows(source)
  out <- character()
  keys <- loose_key(rows$variant)
  for (i in seq_len(nrow(rows))) {
    if (nzchar(keys[i])) out[keys[i]] <- rows$replacement[i]
  }
  for (key in names(out)) {
    seen <- key
    value <- out[[key]]
    while (nzchar(value) && loose_key(value) %in% names(out) && !loose_key(value) %in% seen) {
      seen <- c(seen, loose_key(value))
      value <- out[[loose_key(value)]]
    }
    out[[key]] <- value
  }
  out
}

# The acronym without its plural "s", if `text` is one: two capitals at least,
# no space ("SVM", "SVMs", "LSTM", "BERT"... not "Gas", not "pH").
acronym_core <- function(text) {
  t <- py_strip(text)
  if (is.na(t) || !nzchar(t) || grepl(" ", t, fixed = TRUE)) return(NA_character_)
  n <- nchar(t)
  core <- if (endsWith(t, "s") && py_isupper(substr(t, 1, n - 1))) substr(t, 1, n - 1) else t
  if (!nzchar(core)) return(NA_character_)
  if (stringi::stri_count_regex(core, "\\p{Uppercase}") < 2 ||
      !grepl("^\\p{L}", core, perl = TRUE)) {
    return(NA_character_)
  }
  if (stringi::stri_detect_regex(core, "\\p{Lowercase}")) return(NA_character_)
  core
}

split_hyphen_space <- function(x) stringi::stri_split_regex(x, "[\\s\\-]+")[[1]]

# The long form of `core` at the end of `before` (Schwartz & Hearst, 2003):
# the shortest run of words whose letters spell the acronym, in order, the
# first one at the start of a word.
long_form <- function(before, core, single_word = FALSE) {
  cc <- strsplit(core, "")[[1]]
  letters_ <- py_lower(cc[py_isalnum(cc)])
  nl <- length(letters_)
  if (nl < 2) return(NA_character_)
  words <- py_split_ws(before)
  limit <- min(nl + 5, 2 * nl)
  long <- paste(utils::tail(words, limit), collapse = " ")
  chars <- strsplit(long, "")[[1]]
  lower_chars <- py_lower(chars)
  alnum <- py_isalnum(chars)
  s <- nl
  i <- length(chars)
  while (s >= 1) {
    c_ <- letters_[s]
    while (i >= 1 && (lower_chars[i] != c_ || (s == 1 && i > 1 && alnum[i - 1]))) i <- i - 1
    if (i < 1) return(NA_character_)
    i <- i - 1
    s <- s - 1
  }
  # `long.rfind(" ", 0, i + 1) + 1`, in 1-based positions.
  spaces <- which(chars[seq_len(i)] == " ")
  start <- if (length(spaces)) max(spaces) + 1 else 1
  found <- paste(chars[start:length(chars)], collapse = "")
  if (start > length(chars)) found <- ""
  found <- stringi::stri_replace_all_regex(found, "^[ ,;:\\-]+|[ ,;:\\-]+$", "")
  fwords <- py_split_ws(found)
  pieces <- split_hyphen_space(found)
  if (nchar(found) <= nchar(core) || length(pieces) < (if (single_word) 1 else 2)) {
    return(NA_character_)
  }
  if (length(fwords) && py_lower(fwords[1]) %in% STOP_START) return(NA_character_)
  content <- pieces[!py_lower(pieces) %in% STOP_START]
  if (length(fwords) > nl + 2 || length(content) > nl + 1) return(NA_character_)
  if (loose_key(core) %in% loose_key(fwords)) return(NA_character_)
  found
}

# Keywords without the acronym they define in brackets: "machine unlearning
# (MU)" -> "machine unlearning", "SVM (support vector machine)" -> "support
# vector machine"; unchanged when the brackets hold anything else ("Effort
# estimation (COCOMO)").
without_own_acronym <- function(keywords) {
  out <- keywords
  todo <- which(!is.na(keywords) & grepl("(", keywords, fixed = TRUE))
  for (i in todo) {
    kw <- py_strip(keywords[i])
    m <- stringi::stri_match_first_regex(kw, COMPOSITE_PATTERN)
    if (is.na(m[1, 1])) next
    for (side in c(m[1, 3], m[1, 2])) {
      core <- acronym_core(side)
      if (is.na(core)) next
      found <- own_long_form(kw, core, whole = TRUE)
      if (!is.na(found) && nzchar(found)) {
        out[i] <- found
        break
      }
    }
  }
  out
}

# The long form a keyword gives its acronym: "Electrochromic (EC)" ->
# "Electrochromic"; NA when the brackets do not define `core`. `whole`: the
# keyword without its acronym, words before the long form included.
own_long_form <- function(keyword, core, whole = FALSE) {
  m <- stringi::stri_match_first_regex(as.character(keyword), COMPOSITE_PATTERN)
  if (is.na(m[1, 1])) return(NA_character_)
  outside <- py_strip(m[1, 2])
  inside <- py_strip(m[1, 3])
  if (identical(acronym_core(inside), core)) {
    found <- long_form(outside, core, single_word = TRUE)
    if (!is.na(found) && nzchar(found) && whole) {
      # A keyword class written before it ("A. Metal-matrix composites"), a connective
      # left by the list it was cut from ("And ...").
      named <- stringi::stri_replace_first_regex(outside, "^[A-Z]\\.\\s+", "")
      return(stringi::stri_replace_first_regex(
        named, "(?i)^(?:(?:and|or|of|the|with|for|in|on|by|to|&)\\s+)+", ""))
    }
    return(found)
  }
  if (identical(acronym_core(outside), core) &&
      identical(long_form(inside, core, single_word = TRUE), inside)) {
    return(inside)
  }
  NA_character_
}

counter_add <- function(env, core, long) {
  cur <- env[[core]] %||% integer()
  cur[long] <- if (is.na(cur[long])) 1L else cur[long] + 1L
  env[[core]] <- cur
}

# acronym -> counts of its long forms, every place the corpus defines it.
acronym_definitions <- function(keywords, texts) {
  defs <- new.env(hash = TRUE, parent = emptyenv())
  texts <- texts[!is.na(texts) & grepl("(", texts, fixed = TRUE)]
  locs <- stringi::stri_locate_all_regex(texts, PAREN_PATTERN)
  groups <- stringi::stri_match_all_regex(texts, PAREN_PATTERN)
  for (t in seq_along(texts)) {
    if (is.na(locs[[t]][1, 1])) next
    for (j in seq_len(nrow(locs[[t]]))) {
      core <- acronym_core(groups[[t]][j, 2])
      if (is.na(core)) next
      lf <- long_form(stringi::stri_sub(texts[t], 1L, locs[[t]][j, 1] - 1L), core)
      if (!is.na(lf) && nzchar(lf)) counter_add(defs, core, lf)
    }
  }
  for (kw in as.character(keywords)) {
    m <- stringi::stri_match_first_regex(kw, COMPOSITE_PATTERN)
    if (is.na(m[1, 1])) next
    for (side in c(m[1, 3], m[1, 2])) {
      core <- acronym_core(py_strip(side))
      own <- if (!is.na(core)) own_long_form(kw, core) else NA_character_
      if (!is.na(own) && nzchar(own)) {
        counter_add(defs, core, own)
        break
      }
    }
  }
  defs
}

# (long form, its definitions, all definitions) when the corpus agrees on one
# meaning, NULL otherwise.
dominant_long_form <- function(longs) {
  lk <- term_key(names(longs))
  by_key <- tapply(longs, lk, sum)
  keys <- names(by_key)
  o <- py_order(-as.numeric(by_key), keys)
  best <- keys[o[1]]
  n_best <- as.numeric(by_key[[best]])
  total <- sum(by_key)
  if (n_best / total < ACRONYM_AGREEMENT) return(NULL)
  cand <- longs[lk == best]
  o <- py_order(-as.numeric(cand), names(cand))
  list(long = names(cand)[o[1]], n_best = n_best, total = total)
}

# Union-find over keyword keys, remembering which rule joined what.
new_groups <- function() {
  g <- new.env(parent = emptyenv())
  g$parent <- new.env(hash = TRUE, parent = emptyenv())
  g$order <- character()
  g$links <- new.env(hash = TRUE, parent = emptyenv())
  g
}

groups_find <- function(g, k) {
  if (is.null(g$parent[[k]])) {
    g$parent[[k]] <- k
    g$order <- c(g$order, k)
  }
  while (g$parent[[k]] != k) {
    g$parent[[k]] <- g$parent[[g$parent[[k]]]]
    k <- g$parent[[k]]
  }
  k
}

groups_join <- function(g, a, b, rule, evidence = "") {
  g$links[[a]] <- c(g$links[[a]], list(c(b, rule, evidence)))
  g$links[[b]] <- c(g$links[[b]], list(c(a, rule, evidence)))
  ra <- groups_find(g, a)
  rb <- groups_find(g, b)
  if (ra != rb) {
    pair <- py_sort(c(ra, rb))
    g$parent[[pair[2]]] <- pair[1]
  }
}

# (rule, evidence) of the links from `start` to `goal`, breadth first.
groups_path <- function(g, start, goal) {
  if (start == goal) return(list())
  seen <- start
  queue <- list(list(node = start, trail = list()))
  while (length(queue)) {
    item <- queue[[1]]
    queue <- queue[-1]
    links <- g$links[[item$node]]
    if (length(links)) {
      m <- do.call(rbind, links)
      links <- links[py_order(m[, 1], m[, 2], m[, 3])]
    }
    for (l in links) {
      nxt <- l[1]
      if (nxt %in% seen) next
      trail <- c(item$trail, list(c(l[2], l[3])))
      if (nxt == goal) return(trail)
      seen <- c(seen, nxt)
      queue[[length(queue) + 1L]] <- list(node = nxt, trail = trail)
    }
  }
  list()
}

keyword_frame <- function(keywords) {
  k <- keywords[!is.na(keywords$keyword) & nzchar(py_strip(as.character(keywords$keyword)))]
  k <- data.table::copy(k)
  k[, keyword := py_strip(stringi::stri_replace_all_regex(as.character(keyword), "\\s+", " "))]
  k[, key := loose_key(keyword)]
  k[key != ""]
}

# One row per written form that a rule merges into another one.
variant_table <- function(tables, rules) {
  cols <- data.frame(keyword = character(), replace_by = character(), rule = character(),
                     documents = integer(), evidence = character(), stringsAsFactors = FALSE)
  unknown <- setdiff(rules, THESAURUS_RULES)
  if (length(unknown)) {
    stop("unknown rule(s) ", paste(py_sort(unknown), collapse = ", "),
         "; the rules are ", paste(THESAURUS_RULES, collapse = ", "), call. = FALSE)
  }
  k <- keyword_frame(tables$keywords)
  if (!nrow(k) || !length(rules)) return(cols)

  dk <- unique(k[, c("eid", "key")])[, list(n = data.table::uniqueN(eid)), by = "key"]
  data.table::setorderv(dk, "key")
  docs <- stats::setNames(dk$n, dk$key)

  k[, form := fold_text(keyword)]
  uniq <- k[!duplicated(k[, c("eid", "form")])]
  pair <- paste0(uniq$key, "|", uniq$form)
  written_by <- most_used_by(pair, uniq$keyword)
  forms <- uniq[, list(documents = data.table::uniqueN(eid)), by = c("key", "form")]
  forms[, written := unname(written_by[paste0(key, "|", form)])]
  data.table::setorderv(forms, c("key", "documents", "written"), c(1L, -1L, 1L))
  first <- forms[!duplicated(forms$key)]
  spelled <- stats::setNames(first$written, first$key)
  written_of <- split(forms$written, factor(forms$key, levels = unique(forms$key)))
  docs_of <- split(forms$documents, factor(forms$key, levels = unique(forms$key)))

  groups <- new_groups()
  for (key in names(docs)) groups_find(groups, key)
  virtual <- character()

  if ("plural" %in% rules) {
    for (key in py_sort(names(spelled))) {
      written <- spelled[[key]]
      for (single in singular_forms(written)) {
        other <- loose_key(single)
        if (other %in% names(docs) && other != key) {
          groups_join(groups, key, other, "plural", paste0(written, " / ", spelled[[other]]))
          break
        }
      }
    }
  }

  acronyms <- character()
  if ("acronym" %in% rules) {
    d <- tables$documents
    texts <- c(d$title, if ("abstract" %in% names(d)) d$abstract)
    texts[is.na(texts)] <- ""
    defs <- acronym_definitions(unname(spelled), texts)

    term_keys <- term_key(spelled[names(docs)])
    by_term <- split(names(docs), factor(term_keys, levels = unique(term_keys)))
    bare_of <- list()
    composite_of <- list()
    for (key in py_sort(names(written_of))) {
      cores <- character()
      inner <- character()
      for (w in written_of[[key]]) {
        core <- acronym_core(w)
        if (!is.na(core)) cores <- union(cores, core)
        m <- stringi::stri_match_first_regex(w, COMPOSITE_PATTERN)
        if (!is.na(m[1, 1])) {
          cs <- c(acronym_core(py_strip(m[1, 2])), acronym_core(py_strip(m[1, 3])))
          inner <- union(inner, cs[!is.na(cs)])
        }
      }
      for (core in cores) bare_of[[core]] <- c(bare_of[[core]], key)
      for (core in setdiff(inner, cores)) composite_of[[core]] <- c(composite_of[[core]], key)
    }

    anchor_for <- function(long_text, avoid) {
      want <- term_key(long_text)
      cand <- setdiff(by_term[[want]] %||% character(), avoid)
      if (length(cand)) return(cand[1])
      found <- paste0("long:", want)
      if (!found %in% names(virtual)) virtual[found] <<- long_text
      groups_find(groups, found)
      found
    }

    for (core in py_sort(ls(defs, all.names = TRUE))) {
      longs <- defs[[core]]
      bare <- bare_of[[core]] %||% character()
      for (key in composite_of[[core]] %||% character()) {
        own <- NA_character_
        for (w in written_of[[key]]) {
          o <- own_long_form(w, core, whole = TRUE)
          if (!is.na(o) && nzchar(o)) {
            own <- o
            break
          }
        }
        if (!is.na(own)) {
          acronyms[key] <- own
          groups_join(groups, key, anchor_for(own, key), "acronym",
                      sprintf("%s defines %s as \"%s\"", spelled[[key]], core, own))
        }
      }
      dom <- dominant_long_form(longs)
      if (is.null(dom) || !length(bare)) next
      letters <- sum(py_isalnum(strsplit(core, "")[[1]]))
      short_ok <- letters == 2L && dom$n_best >= ACRONYM_SHORT_MIN_DEFINITIONS &&
        dom$n_best / dom$total >= ACRONYM_SHORT_AGREEMENT
      if (dom$n_best < ACRONYM_MIN_DEFINITIONS ||
          (letters < ACRONYM_MIN_LETTERS && !short_ok)) {
        next
      }
      evidence <- sprintf("%s defined as \"%s\" %d time(s)", core, dom$long, as.integer(dom$n_best))
      if (dom$n_best < dom$total) evidence <- paste0(evidence, sprintf(" out of %d", as.integer(dom$total)))
      anchor <- anchor_for(dom$long, bare)
      for (key in bare) {
        acronyms[key] <- dom$long
        groups_join(groups, key, anchor, "acronym", evidence)
      }
    }
  }

  members <- list()
  for (key in groups$order) {
    root <- groups_find(groups, key)
    members[[root]] <- c(members[[root]], key)
  }

  rows <- list()
  for (root in names(members)) {
    keys <- members[[root]]
    real <- keys[keys %in% names(docs)]
    if (!length(real)) next
    named <- real[!real %in% names(acronyms)]
    if (!length(named)) named <- keys[keys %in% names(virtual)]
    if (length(named) && all(named %in% names(virtual))) {
      head_key <- named[1]
      head <- virtual[[head_key]]
    } else {
      pool <- if (length(named)) named else real
      o <- py_order(-as.numeric(docs[pool]), nchar(spelled[pool]), spelled[pool])
      head_key <- pool[o[1]]
      head <- spelled[[head_key]]
    }
    for (key in py_sort(real)) {
      ws <- written_of[[key]]
      ns <- docs_of[[key]]
      for (j in seq_along(ws)) {
        written <- ws[j]
        if (written == head) next
        if (key == head_key) {
          if (!"spelling" %in% rules) next
          rule <- "spelling"
          evidence <- ""
        } else {
          trail <- groups_path(groups, key, head_key)
          r <- unique(vapply(trail, `[`, character(1), 1))
          e <- vapply(trail, `[`, character(1), 2)
          rule <- if (length(r)) paste(r, collapse = " + ") else "spelling"
          evidence <- paste(unique(e[nzchar(e)]), collapse = "; ")
        }
        rows[[length(rows) + 1L]] <- list(keyword = written, replace_by = head, rule = rule,
                                          documents = as.integer(ns[j]), evidence = evidence)
      }
    }
  }
  if (!length(rows)) return(cols)
  out <- data.table::rbindlist(rows)
  out <- out[py_order(out$replace_by, -out$documents, out$keyword)]
  as_result(out[!duplicated(out$keyword)])
}

# The keywords table with every mapped keyword replaced (or removed), and a
# keyword written twice on one document kept once.
replace_keywords <- function(tables, mapping) {
  k <- tables$keywords
  if (!nrow(k) || !length(mapping)) return(tables)
  k <- data.table::copy(k)
  kw <- as.character(k$keyword)
  keys <- ifelse(is.na(kw), "", loose_key(kw))
  hit <- keys %in% names(mapping)
  kw[hit] <- unname(mapping[keys[hit]])
  k[, keyword := kw]
  k <- k[!(hit & !nzchar(py_strip(kw)))]
  kk <- ifelse(is.na(k$keyword), "", loose_key(k$keyword))
  k <- k[!duplicated(data.frame(k$eid, k$kind, kk))]
  tables$keywords <- k
  tables
}

thesaurus_tables <- function(tables, thesaurus = NULL, rules = THESAURUS_RULES) {
  tables <- replace_keywords(tables, read_thesaurus(thesaurus))
  if (length(rules)) {
    merged <- variant_table(tables, rules)
    tables <- replace_keywords(tables, stats::setNames(merged$replace_by,
                                                       loose_key(merged$keyword)))
  }
  tables
}

# A term ending in "*" matches every keyword starting with it.
wildcard_prefix <- function(term) {
  t <- py_strip(as.character(term))
  if (endsWith(t, "*") && nchar(t) > 1) loose_key(substr(t, 1, nchar(t) - 1)) else NA_character_
}

# Which keywords are one of `terms`, up to case, accents, punctuation and
# plural; "estimat*" matches every keyword starting with "estimat".
keyword_match <- function(keywords, terms) {
  terms <- as.character(terms)
  terms <- terms[nzchar(py_strip(terms))]
  prefixes <- vapply(terms, wildcard_prefix, character(1), USE.NAMES = FALSE)
  exact <- term_key(terms[is.na(prefixes)])
  prefixes <- prefixes[!is.na(prefixes) & nzchar(prefixes)]
  kw <- as.character(keywords)
  out <- rep(FALSE, length(kw))
  ok <- !is.na(kw)
  if (!any(ok)) return(out)
  hit <- term_key(kw[ok]) %in% exact
  if (length(prefixes)) {
    lk <- loose_key(kw[ok])
    hit <- hit | Reduce(`|`, lapply(prefixes, function(p) startsWith(lk, p)))
  }
  out[ok] <- hit
  out
}

regex_escape <- function(x) stringi::stri_replace_all_regex(x, "([^\\p{L}\\p{N}])", "\\\\$1")

# A term as a whole word or phrase: case, accents and the space or hyphen
# between words do not matter; a final "*" continues the last word.
term_pattern <- function(term) {
  t <- fold_text(term)
  star <- endsWith(t, "*")
  t <- py_strip(sub("\\*+$", "", t))
  words <- split_hyphen_space(t)
  words <- regex_escape(words[nzchar(words)])
  body <- paste(words, collapse = "[\\s\\-]+")
  paste0("(?<!", PY_WORD, ")", body, if (star) paste0(PY_WORD, "*") else paste0("(?!", PY_WORD, ")"))
}

# Which texts contain one of `terms`, as a whole word or phrase.
text_match <- function(texts, terms) {
  terms <- as.character(terms)
  terms <- terms[nzchar(gsub("^[* ]+|[* ]+$", "", terms))]
  texts <- as.character(texts)
  out <- rep(FALSE, length(texts))
  if (!length(terms)) return(out)
  regex <- paste(vapply(terms, term_pattern, character(1)), collapse = "|")
  ok <- !is.na(texts)
  out[ok] <- stringi::stri_detect_regex(fold_text(texts[ok]), regex)
  out
}

without_keywords_tables <- function(tables, terms) {
  k <- tables$keywords
  if (!nrow(k)) return(tables)
  tables$keywords <- k[!keyword_match(k$keyword, terms)]
  tables
}
