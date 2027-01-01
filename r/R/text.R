# Text mining: the terms of titles and abstracts.
#
# n-grams of 1, 2 or 3 words; stop words are removed, the vocabulary of
# scientific writing included, and an n-gram neither starts nor ends with a
# stop word. A term counts once per document. RAKE and YAKE instead give the
# best phrases of each document (`text_rake()`, `text_yake()`), as the Python
# package does.

#' Stop words of the text analyses
#'
#' English function words and abstract-writing words that name no subject
#' ("paper", "results"). Words a field can study ("performance", "model",
#' "data") are kept.
#'
#' @format A character vector.
#' @export
STOPWORDS <- strsplit(paste(
  "a about above after again against all also am an and any are as at be because",
  "been before being below between both but by can cannot could did do does doing",
  "down during each few for from further had has have having he her here hers",
  "herself him himself his how i if in into is it its itself just me more most my",
  "myself no nor not now of off on once only or other others ought our ours",
  "ourselves out over own same she should so some such than that the their theirs",
  "them themselves then there these they this those through to too under until up",
  "very was we were what when where which while who whom why will with would you",
  "your yours yourself yourselves may might must shall upon whereas whether",
  "although though yet since via per within without among across along toward",
  "towards around beyond hence thus therefore however moreover furthermore",
  "additionally finally overall respectively etc",
  "paper papers article articles study studies propose proposed proposes present",
  "presented presents result results show shows showed shown using use used uses",
  "based find finds found aim aims objective objectives introduction conclusion",
  "conclusions provide provides provided consider considered considering",
  "significant significantly different various several many much given due well",
  "one two three"), "\\s+")[[1]]

TEXT_TOKEN <- "[a-z][a-z0-9\\-]+"

text_tokens <- function(text) {
  t <- as.character(text)
  t[is.na(t)] <- ""
  stringi::stri_extract_all_regex(fold_lower(t), TEXT_TOKEN, omit_no_match = TRUE)
}

# n-grams whose first and last words are not stop words, two content words at
# least, no word shorter than three letters.
text_ngrams <- function(tokens, size, stop) {
  if (size == 1) return(tokens[!tokens %in% stop & nchar(tokens) > 2])
  n <- length(tokens)
  if (n < size) return(character())
  is_stop <- tokens %in% stop
  short <- nchar(tokens) < 3
  idx <- outer(seq_len(n - size + 1), 0:(size - 1), `+`)
  stops <- matrix(is_stop[idx], ncol = size)
  ok <- !stops[, 1] & !stops[, size] & rowSums(!stops) >= 2 &
    rowSums(matrix(short[idx], ncol = size)) == 0
  if (!any(ok)) return(character())
  do.call(paste, c(lapply(seq_len(size), function(j) tokens[idx[ok, j]]), sep = " "))
}

COPYRIGHT_PATTERN <- "(?:\\bcopyright\\s*)?[\u00a9\u24d2]"

# The publisher notice that ends almost every Scopus abstract, cut at its
# symbol rather than blacklisting "nature" or "science".
strip_copyright <- function(text) {
  t <- as.character(text)
  t[is.na(t)] <- ""
  loc <- stringi::stri_locate_first_regex(t, COPYRIGHT_PATTERN, case_insensitive = TRUE)[, 1]
  ifelse(is.na(loc), t, stringi::stri_sub(t, 1L, loc - 1L))
}

# A web address in a title or abstract ("https://github.com/x/y", "www.x.org",
# "github.com/x"): its pieces ("github", "com") are no terms.
URL_PATTERN <- "(?:https?://|www\\.)\\S+|\\b[\\w\\-]+(?:\\.[\\w\\-]+)*\\.(?:com|org|net|io|edu|ai)\\b(?:/\\S*)?"

strip_urls <- function(text) {
  stringi::stri_replace_all_regex(text, URL_PATTERN, " ", case_insensitive = TRUE)
}

text_of <- function(corpus, field) {
  d <- corpus$documents
  title <- strip_urls(ifelse(is.na(d$title), "", d$title))
  abstract <- strip_urls(strip_copyright(d$abstract))
  raw <- if (field == "title") title else if (field == "abstract") abstract else
    paste0(title, ". ", abstract)
  stats::setNames(raw, d$eid)
}

stop_list <- function(stopwords = NULL, extra_stopwords = NULL) {
  words <- function(v) {
    v <- py_lower(py_strip(as.character(unlist(v))))
    v[nzchar(v)]
  }
  stop <- if (!is.null(stopwords)) words(stopwords) else STOPWORDS
  if (length(extra_stopwords)) stop <- union(stop, words(extra_stopwords))
  unique(stop)
}

# The documents written in English alone, or of unknown language.
english_documents <- function(documents) {
  langs <- lapply(documents$language, languages_of)
  documents$eid[vapply(langs, function(l) !length(l) || identical(l, "English"), logical(1))]
}

TEXT_METHODS <- c("ngram", "rake", "yake")
PHRASES_PER_DOCUMENT <- 10L
TEXT_SENTENCE <- "(?<=[.!?])\\s+"
TEXT_CHUNK <- "[,;:()\\[\\]{}\"]"
TEXT_RAW_TOKEN <- "[A-Za-z0-9][A-Za-z0-9\\-]*"

# The sentences of a text: `word` (NA marks a break: punctuation, a number, a
# short word or one `keep` refuses) and `raw`, the word as written.
text_sentences <- function(text, stop, keep) {
  text <- if (is.na(text)) "" else text
  s <- strip_combining(stringi::stri_trans_nfkd(text))
  out <- list()
  for (sentence in stringi::stri_split_regex(s, TEXT_SENTENCE)[[1]]) {
    words <- character()
    raws <- character()
    for (chunk in stringi::stri_split_regex(sentence, TEXT_CHUNK)[[1]]) {
      raw <- stringi::stri_extract_all_regex(chunk, TEXT_RAW_TOKEN, omit_no_match = TRUE)[[1]]
      word <- tolower(raw)
      ok <- word %in% stop
      cand <- !ok & grepl("^[a-z][a-z0-9\\-]+$", word) & nchar(word) > 2
      if (any(cand)) ok[cand] <- vapply(word[cand], keep, logical(1))
      word[!ok] <- NA
      raw[!ok] <- NA
      words <- c(words, word, NA)
      raws <- c(raws, raw, NA)
    }
    if (any(!is.na(words))) out[[length(out) + 1L]] <- list(word = words, raw = raws)
  }
  out
}

text_best <- function(phrases, scores, decreasing) {
  o <- if (decreasing) py_order(-scores, phrases) else py_order(scores, phrases)
  utils::head(phrases[o], PHRASES_PER_DOCUMENT)
}

# RAKE: runs of content words between stop words and punctuation; a word
# scores its degree over its frequency in all the runs, a phrase the sum of
# its words. A run longer than `max_len` gives its window of `max_len` words
# whose words recur most in the document (the first one on a tie).
text_rake <- function(sentences, stop, max_len) {
  runs <- list()
  for (s in sentences) {
    run <- character()
    for (w in c(s$word, NA)) {
      if (is.na(w) || w %in% stop) {
        if (length(run)) runs[[length(runs) + 1L]] <- run
        run <- character()
      } else {
        run <- c(run, w)
      }
    }
  }
  if (!length(runs)) return(character())
  all_w <- unlist(runs, use.names = FALSE)
  u <- unique(all_w)
  at <- match(all_w, u)
  freq <- tabulate(at, length(u))
  span <- rep(lengths(runs), lengths(runs))
  degree <- vapply(seq_along(u), function(i) sum(span[at == i]), numeric(1))
  ratio <- degree / freq
  score <- function(words) signif(seq_sum(ratio[match(words, u)]), 12)
  phrases <- character(length(runs))
  scores <- numeric(length(runs))
  for (k in seq_along(runs)) {
    p <- runs[[k]]
    best <- p
    if (length(p) > max_len) {
      recur <- function(words) sum(freq[match(words, u)])
      best <- p[seq_len(max_len)]
      best_freq <- recur(best)
      for (i in seq_len(length(p) - max_len) + 1L) {
        window <- p[i:(i + max_len - 1L)]
        if (recur(window) > best_freq) {
          best <- window
          best_freq <- recur(window)
        }
      }
    }
    phrases[k] <- paste(best, collapse = " ")
    scores[k] <- score(best)
  }
  keep <- !duplicated(phrases)
  text_best(phrases[keep], scores[keep], TRUE)
}

# YAKE: each content word scored by its case, position, frequency, context and
# spread; a phrase by the product of its words over its frequency. Stop words
# may sit inside a phrase, not at its ends.
text_yake <- function(sentences, stop, max_len) {
  n_sent <- length(sentences)
  ow <- character()
  os <- integer()
  oup <- logical()
  oac <- logical()
  ol <- character()
  or_ <- character()
  for (si in seq_along(sentences)) {
    wv <- sentences[[si]]$word
    rv <- sentences[[si]]$raw
    first_at <- which(!is.na(wv))[1]
    for (i in which(!is.na(wv))) {
      if (wv[i] %in% stop) next
      raw <- rv[i]
      ac <- grepl("^[A-Z][A-Z0-9\\-]*$", raw) && nchar(raw) > 1
      ow <- c(ow, wv[i])
      os <- c(os, si - 1L)
      oac <- c(oac, ac)
      oup <- c(oup, !ac && grepl("^[A-Z]", raw) && i != first_at)
      ol <- c(ol, if (i > 1) wv[i - 1] else NA)
      or_ <- c(or_, if (i < length(wv)) wv[i + 1] else NA)
    }
  }
  if (!length(ow)) return(character())
  u <- unique(ow)
  tf <- tabulate(match(ow, u), length(u))
  mean_ <- sum(tf) / length(tf)
  std <- sqrt(seq_sum((tf - mean_)^2) / length(tf))
  max_tf <- max(tf)
  weight <- vapply(seq_along(u), function(k) {
    sel <- ow == u[k]
    where <- os[sel]
    left <- ol[sel][!is.na(ol[sel])]
    right <- or_[sel][!is.na(or_[sel])]
    t_case <- max(sum(oup[sel]), sum(oac[sel])) / (1 + log(tf[k]))
    t_pos <- log(log(3 + stats::median(where)))
    t_freq <- tf[k] / (mean_ + std)
    dl <- if (length(left)) length(unique(left)) / length(left) else 0
    dr <- if (length(right)) length(unique(right)) / length(right) else 0
    t_rel <- 1 + (dl + dr) * tf[k] / max_tf
    t_diff <- length(unique(where)) / n_sent
    t_rel * t_pos / (t_case + t_freq / t_rel + t_diff / t_rel)
  }, numeric(1))
  names(weight) <- u
  found <- character()
  for (s in sentences) {
    wv <- s$word
    for (i in seq_along(wv)) {
      for (size in seq_len(max_len)) {
        if (i + size - 1 > length(wv)) break
        window <- wv[i:(i + size - 1)]
        if (anyNA(window)) break
        if (window[1] %in% stop || window[size] %in% stop) next
        found <- c(found, paste(window, collapse = " "))
      }
    }
  }
  if (!length(found)) return(character())
  phrases <- unique(found)
  count <- tabulate(match(found, phrases), length(phrases))
  scores <- vapply(seq_along(phrases), function(k) {
    words <- strsplit(phrases[k], " ", fixed = TRUE)[[1]]
    w <- unname(weight[words[!words %in% stop]])
    prod_ <- 1
    for (x in w) prod_ <- prod_ * x
    signif(prod_ / (count[k] * (1 + seq_sum(w))), 12)
  }, numeric(1))
  text_best(phrases, scores, FALSE)
}

# eid -> the set of terms of each document.
terms_per_document <- function(corpus, field, ngram, extra_stopwords = NULL, stopwords = NULL,
                               method = "ngram") {
  if (!method %in% TEXT_METHODS) {
    stop("unknown method '", method, "': use ", paste(TEXT_METHODS, collapse = ", "), call. = FALSE)
  }
  stop <- stop_list(stopwords, extra_stopwords)
  d <- corpus$documents
  english <- english_documents(d)
  vocabulary <- character()
  if (length(english) < nrow(d)) {
    rows <- d$eid %in% english
    vocabulary <- english_vocabulary(c(ifelse(is.na(d$title[rows]), "", d$title[rows]),
                                       ifelse(is.na(d$abstract[rows]), "", d$abstract[rows])))
  }
  texts <- text_of(corpus, field)
  out <- list()
  if (method != "ngram") {
    in_vocabulary <- function(w) {
      parts <- strsplit(w, "[-0-9]+")[[1]]
      all(parts[nzchar(parts)] %in% vocabulary)
    }
    extract <- if (method == "rake") text_rake else text_yake
    for (i in seq_along(texts)) {
      eid <- names(texts)[i]
      filtered <- !eid %in% english && length(vocabulary)
      keep <- if (filtered) in_vocabulary else function(w) TRUE
      terms <- extract(text_sentences(texts[[i]], stop, keep), stop, max(1, ngram))
      if (length(terms)) out[[eid]] <- unique(terms)
    }
    return(out)
  }
  toks <- text_tokens(texts)
  out <- list()
  for (i in seq_along(texts)) {
    t <- toks[[i]]
    eid <- names(texts)[i]
    if (!eid %in% english && length(vocabulary)) {
      keep <- vapply(t, function(w) {
        if (w %in% stop) return(TRUE)
        parts <- strsplit(w, "[-0-9]+")[[1]]
        parts <- parts[nzchar(parts)]
        all(parts %in% vocabulary)
      }, logical(1))
      t <- t[keep]
    }
    terms <- text_ngrams(t, ngram, stop)
    if (length(terms)) out[[eid]] <- unique(terms)
  }
  out
}

term_counts <- function(per_doc) {
  all <- unlist(per_doc, use.names = FALSE)
  if (!length(all)) return(integer())
  u <- unique(all)
  stats::setNames(tabulate(match(all, u), length(u)), u)
}

#' Text mining
#'
#' `top_terms()`: the most frequent terms of titles or abstracts, counted in
#' documents. `text_co_occurrence()`: their co-occurrence network.
#' `text_trend()`: their position in time (median year and quartiles), the
#' most frequent of every median year shown.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param field "abstract", "title" or "both".
#' @param ngram Words per term: 1, 2 or 3.
#' @param n,top_n How many terms.
#' @param min_documents The fewest documents a term needs.
#' @param min_weight Smallest link weight.
#' @param extra_stopwords Words added to the stop list.
#' @param stopwords A stop list replacing [STOPWORDS].
#' @param method "ngram" (every n-gram of `ngram` words), "rake" (RAKE, Rose et al. 2010) or
#'   "yake" (YAKE, Campos et al. 2020). With RAKE and YAKE `ngram` is the longest phrase and a
#'   document gives its 10 best phrases; both are statistics on the document alone.
#' @return A data frame or a network.
#' @examples
#' corpus <- example_corpus()
#' top_terms(corpus, field = "title", ngram = 2, n = 10)
#' @export
top_terms <- function(corpus, field = "abstract", ngram = 1, n = 50, min_documents = 2,
                      extra_stopwords = NULL, stopwords = NULL, method = "ngram") {
  check_corpus(corpus)
  empty <- data.frame(term = character(), documents = integer(), share = numeric())
  per_doc <- terms_per_document(corpus, field, ngram, extra_stopwords, stopwords, method)
  if (!length(per_doc)) return(empty)
  counts <- term_counts(per_doc)
  counts <- counts[counts >= min_documents]
  if (!length(counts)) return(empty)
  total <- max(nrow(corpus$documents), 1)
  out <- data.frame(term = names(counts), documents = as.integer(counts),
                    share = py_round(100 * as.numeric(counts) / total, 1), stringsAsFactors = FALSE)
  out <- out[py_order(-out$documents, out$term), ]
  as_result(head_n(out, if (!is.null(n) && n == 0) NULL else n))
}

#' @rdname top_terms
#' @export
text_co_occurrence <- function(corpus, field = "abstract", ngram = 2, top_n = 50, min_weight = 2,
                               min_documents = 2, extra_stopwords = NULL, stopwords = NULL, method = "ngram") {
  check_corpus(corpus)
  per_doc <- terms_per_document(corpus, field, ngram, extra_stopwords, stopwords, method)
  if (!length(per_doc)) return(empty_graph())
  counts <- term_counts(per_doc)
  counts <- counts[counts >= min_documents]
  if (!length(counts)) return(empty_graph())
  keep <- top_keys(counts, top_n)
  eid <- rep(names(per_doc), lengths(per_doc))
  item <- unlist(per_doc, use.names = FALSE)
  to_graph(counts[keep], pair_counts(eid, item, keep), stats::setNames(keep, keep), min_weight)
}

# The terms of a "topics over time" chart: the most frequent of every median
# year in turn, `n` in all or `per_year` per year, in chronological order.
spread_over_years <- function(table, n, per_year = NULL, label = "keyword") {
  if (!nrow(table)) return(table)
  t <- data.table::as.data.table(table)
  o <- py_order(-t$documents, t[[label]])
  rank <- integer(nrow(t))
  rank[o] <- stats::ave(seq_along(o), t$year_median[o], FUN = seq_along) - 1L
  t[, .rank := rank]
  if (!is.null(per_year)) {
    t <- t[.rank < as.integer(per_year)]
  } else if (!is.null(n)) {
    t <- utils::head(t[py_order(.rank, -documents, t[[label]])], as.integer(n))
  }
  t[, .rank := NULL]
  as_result(t[py_order(year_median, -documents, t[[label]])])
}

# Quartiles of years (linear interpolation), rounded half to even.
year_quartiles <- function(years) {
  q <- stats::quantile(years, c(0.25, 0.5, 0.75), names = FALSE, type = 7)
  as.integer(round(q))
}

#' @rdname top_terms
#' @export
text_trend <- function(corpus, field = "abstract", ngram = 2, n = 20, min_documents = 2,
                       extra_stopwords = NULL, stopwords = NULL, method = "ngram") {
  check_corpus(corpus)
  empty <- data.frame(term = character(), documents = integer(), year_q1 = integer(),
                      year_median = integer(), year_q3 = integer())
  per_doc <- terms_per_document(corpus, field, ngram, extra_stopwords, stopwords, method)
  if (!length(per_doc)) return(empty)
  d <- corpus$documents
  year <- d$year[match(names(per_doc), d$eid)]
  keep <- !is.na(year)
  if (!any(keep)) return(empty)
  df <- data.table::data.table(term = unlist(per_doc[keep], use.names = FALSE),
                               year = rep(as.numeric(year[keep]), lengths(per_doc[keep])))
  g <- df[, {
    q <- year_quartiles(year)
    list(documents = .N, year_q1 = q[1], year_median = q[2], year_q3 = q[3])
  }, keyby = "term"]
  g <- g[documents >= min_documents]
  if (!nrow(g)) return(empty)
  spread_over_years(g, n, label = "term")
}
