NMF_EPS <- 1e-10
NMF_START <- 0.01

# Comparisons on 10 decimals: the last bits of a matrix product differ from one
# linear algebra library to another.
nmf_argmax <- function(values) {
  r <- py_round(values, 10)
  which(r == max(r))[1]
}

# Indices by value, largest first, ties in index order.
nmf_order <- function(values) py_order(-py_round(values, 10))

nmf_empty <- function(message) {
  list(topics = as_result(data.frame(topic = integer(), label = character(), terms = character(),
                                     documents = integer(), share = numeric(), weight = numeric(),
                                     mean_year = numeric(), stringsAsFactors = FALSE)),
       terms = as_result(data.frame(topic = integer(), term = character(), weight = numeric(),
                                    stringsAsFactors = FALSE)),
       documents = as_result(data.frame(topic = integer(), label = character(), title = character(),
                                        year = integer(), share = numeric(), stringsAsFactors = FALSE)),
       by_year = as_result(data.frame(topic = integer(), year = integer(), documents = integer())),
       n_documents = 0L, n_terms = 0L, message = message)
}

# Words of academic writing a topic should not be named by ("chapter",
# "discuss", "often"): added to the text stop list for the topic model only.
TOPIC_STOPWORDS <- c(
  "chapter", "chapters", "book", "books", "section", "sections", "volume", "edition",
  "review", "reviews", "discuss", "discusses", "discussed", "discussing", "discussion",
  "discussions", "describe", "describes", "described", "describing", "explore",
  "explores", "explored", "exploring", "examine", "examines", "examined", "examining",
  "investigate", "investigates", "investigated", "investigating", "address",
  "addresses", "addressed", "addressing", "highlight", "highlights", "highlighted",
  "focus", "focuses", "focused", "focusing", "outline", "outlines", "outlined",
  "intend", "intends", "intended", "intention", "aim", "aimed", "purpose", "purposes",
  "goal", "goals", "often", "usually", "typically", "generally", "frequently",
  "increasingly", "widely", "commonly", "particularly", "especially", "mainly",
  "mostly", "largely", "constantly", "continuously", "always", "never", "still",
  "even", "rather", "quite", "really", "simply", "recently", "currently", "first",
  "second", "third", "new", "novel", "recent", "current", "existing", "important",
  "key", "main", "major", "able", "become", "becomes", "became", "make", "makes",
  "made", "making", "allow", "allows", "allowed", "allowing", "enable", "enables",
  "enabled", "help", "helps", "helped", "including", "include", "includes", "included",
  "need", "needs", "needed", "way", "ways", "part", "parts", "aspect", "aspects",
  "issue", "issues", "kind", "kinds", "number", "numbers", "set", "sets", "type",
  "types", "like", "also", "yet", "thus", "however")

#' Topics by non-negative matrix factorisation
#'
#' The documents x terms matrix (a term counts once per document, weighted by
#' log(N / documents with the term), each row scaled to length 1) is factorised
#' into documents x topics and topics x terms. A topic is read from its heaviest
#' terms; a document belongs to the topic that takes the largest part of it.
#' Deterministic, with no random start: the first seed is the document with the
#' largest weight, each next one the document furthest from the seeds already
#' taken, then a fixed number of multiplicative updates (Lee and Seung, 2001).
#'
#' @param corpus A corpus from [read_corpus()].
#' @param k Number of topics, 2 or more.
#' @param field "abstract", "title" or "both".
#' @param n_terms Terms shown per topic.
#' @param min_documents A term is kept when at least this many documents use it...
#' @param max_share ...and at most this share (%) of them.
#' @param max_terms The most used terms kept, at most.
#' @param iterations Multiplicative updates.
#' @param extra_stopwords Words left out besides the default stop words.
#' @return A list: `topics` (label, heaviest terms, documents where the topic
#'   dominates, their share, its weight over the corpus, mean year), `terms`,
#'   `documents` (the five documents each topic takes the most of), `by_year`,
#'   `n_documents`, `n_terms`, `message`.
#' @examples
#' topic_model(example_corpus(), k = 4)$topics
#' @export
topic_model <- function(corpus, k = 6, field = "both", n_terms = 10, min_documents = 3,
                        max_share = 50, max_terms = 2000, iterations = 300,
                        extra_stopwords = NULL) {
  check_corpus(corpus)
  if (!field %in% c("abstract", "title", "both")) {
    stop("unknown field '", field, "': use abstract, title, both", call. = FALSE)
  }
  k <- as.integer(k)
  if (k < 2L) stop("k must be at least 2", call. = FALSE)
  per_doc <- terms_per_document(corpus, field, 1, c(TOPIC_STOPWORDS, extra_stopwords))
  eids <- py_sort(names(per_doc))
  all_terms <- unlist(per_doc[eids], use.names = FALSE)
  df <- table(all_terms)
  df <- stats::setNames(as.integer(df), names(df))
  n_all <- length(eids)
  ok <- df >= min_documents & 100 * df / max(n_all, 1) <= max_share
  kept <- names(df)[ok]
  kept <- kept[py_order(-df[kept], kept)]
  vocab <- py_sort(utils::head(kept, max_terms))
  rows <- eids[vapply(eids, function(e) any(per_doc[[e]] %in% vocab), logical(1))]
  n <- length(rows)
  m <- length(vocab)
  if (n < k || m < k) return(nmf_empty(sprintf("Too few documents or terms for %d topics.", k)))

  X <- matrix(0, n, m)
  for (i in seq_len(n)) {
    t <- per_doc[[rows[i]]]
    t <- t[t %in% vocab]
    X[i, match(t, vocab)] <- log(n / df[t])
  }
  X <- X / sqrt(rowSums(X * X))

  seeds <- nmf_argmax(rowSums(X))
  while (length(seeds) < k) {
    near <- apply(X %*% t(X[seeds, , drop = FALSE]), 1, max)
    dist <- 1 - near
    dist[seeds] <- -1
    seeds <- c(seeds, nmf_argmax(dist))
  }
  H <- X[seeds, , drop = FALSE] + NMF_START
  W <- X %*% t(H)
  for (it in seq_len(iterations)) {
    H <- H * crossprod(W, X) / (crossprod(W) %*% H + NMF_EPS)
    W <- W * (X %*% t(H)) / (W %*% (H %*% t(H)) + NMF_EPS)
  }
  scale <- rowSums(H)
  H <- H / scale
  W <- sweep(W, 2, scale, "*")
  P <- W / rowSums(W)

  weight <- colSums(P) / n
  ord <- nmf_order(weight)
  dominant <- vapply(seq_len(n), function(i) match(nmf_argmax(P[i, ]), ord), integer(1))

  d <- doc_frame(corpus)
  d[, label := short_labels(d)]
  at <- match(rows, d$eid)
  years <- as.integer(d$year[at])
  known <- years[!is.na(years)]
  span <- if (length(known)) seq(min(known), max(known)) else integer()

  topics <- list()
  terms <- list()
  top_docs <- list()
  by_year <- list()
  for (rank in seq_along(ord)) {
    tp <- ord[rank]
    heavy <- utils::head(nmf_order(H[tp, ]), n_terms)
    words <- vocab[heavy]
    members <- which(dominant == rank)
    my <- years[members]
    my <- my[!is.na(my)]
    topics[[rank]] <- data.frame(
      topic = rank, label = paste(utils::head(words, 3), collapse = " / "),
      terms = paste(words, collapse = "; "), documents = length(members),
      share = py_round(100 * length(members) / n, 1), weight = py_round(100 * weight[tp], 1),
      mean_year = if (length(my)) py_round(sum(my) / length(my), 2) else NA_real_,
      stringsAsFactors = FALSE)
    terms[[rank]] <- data.frame(topic = rank, term = words, weight = py_round(H[tp, heavy], 4),
                                stringsAsFactors = FALSE)
    best <- utils::head(nmf_order(P[, tp]), 5)
    top_docs[[rank]] <- data.frame(topic = rank, label = d$label[at[best]], title = d$title[at[best]],
                                   year = years[best], share = py_round(100 * P[best, tp], 1),
                                   stringsAsFactors = FALSE)
    if (length(span)) {
      by_year[[rank]] <- data.frame(topic = rank, year = span,
                                    documents = vapply(span, function(y) sum(years[members] == y, na.rm = TRUE),
                                                       integer(1)))
    }
  }
  empty <- nmf_empty(NULL)
  list(topics = as_result(do.call(rbind, topics)), terms = as_result(do.call(rbind, terms)),
       documents = as_result(do.call(rbind, top_docs)),
       by_year = if (length(by_year)) as_result(do.call(rbind, by_year)) else empty$by_year,
       n_documents = n, n_terms = m, message = NULL)
}
