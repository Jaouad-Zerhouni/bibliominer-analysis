# The figure catalogue: every figure of the interface. A figure's name is
# the file name the interface exports ("top-authors", "network-keywords"...);
# its default options are those of the screen.

AXIS_TITLES <- c(
  doc_type = "Document type", year = "Year", documents = "Documents", citations = "Citations",
  cumulative = "Cumulative documents", h_index = "h-index", local_citations = "Local citations",
  global_citations = "Global citations", self_rate = "Self-citation rate (%)",
  self_citations = "Self-citations", external_citations = "External citations",
  year_median = "Median year", rank = "Source rank (by documents)",
  documents_written = "Documents written per author", age = "Reference age (years)",
  period = "Period", authors = "Authors per document", affiliations = "Affiliations per document",
  label = "Document", author = "Author", source = "Source", institution = "Institution",
  city = "City", country = "Country", keyword = "Keyword", term = "Term", area = "Subject area",
  quartile = "SCImago quartile", scale = "Collaboration scale", group = "Authorship group",
  zone = "Bradford zone", price_index = "Price index (%)", references = "Cited references",
  deviation = "Deviation from the 5-year median", fitted = "Fitted documents",
  open_access = "Open access documents", share_observed = "Observed",
  share_fitted = "Fitted (power law)", share_lotka = "Lotka (exponent 2)", median_5 = "5-year median",
  cai_single = "Single-authored", cai_two = "Two authors", cai_three = "Three authors",
  cai_multi = "Four or more", rgr = "RGR", doubling_time = "Doubling time (years)",
  scp = "Single-country (SCP)", mcp = "Multi-country (MCP)",
  documents_fractional = "Documents (fractional counting)")

PAGE_SECTION <- c(
  "Overview" = "Corpus", "Compare periods" = "Corpus", "Compare groups" = "Corpus", "Production" = "Corpus", "Documents" = "Corpus", "Corpus profile" = "Corpus",
  "Quality" = "Corpus", "Authors" = "Actors", "Institutions" = "Actors", "Sources" = "Actors",
  "Cities" = "Actors", "Countries" = "Actors", "Local impact" = "Impact", "Spectroscopy" = "Impact",
  "Indicators" = "Impact", "Laws" = "Impact", "Themes" = "Concepts", "Text mining" = "Concepts",
  "Thematic map" = "Concepts", "Thematic evolution" = "Concepts", "Conceptual structure" = "Concepts",
  "Three fields" = "Concepts", "Networks" = "Networks", "Network lab" = "Networks",
  "Citation network" = "Networks", "Coupling clusters" = "Networks")

axis_title <- function(column) {
  if (column %in% names(AXIS_TITLES)) return(AXIS_TITLES[[column]])
  s <- gsub("_", " ", column)
  paste0(toupper(substr(s, 1, 1)), substr(s, 2, nchar(s)))
}

as_num <- function(v, keep_gaps = FALSE) {
  x <- suppressWarnings(as.numeric(v))
  if (!keep_gaps) x[is.na(x)] <- 0
  x
}

no_data <- function(table, ...) is.null(table) || !nrow(table) || !all(c(...) %in% names(table))

hbar <- function(table, label, values, n = NULL, value_label = "", sort = TRUE) {
  if (no_data(table, label, values[1])) return(NULL)
  t <- if (sort) table[py_order(-as.numeric(table[[values[1]]])), , drop = FALSE] else table
  if (!is.null(n) && n) t <- utils::head(t, n)
  values <- values[values %in% names(t)]
  new_figure_spec("bar", lapply(values, function(v) figure_series(axis_title(v), as_num(t[[v]]))),
                  categories = as.character(t[[label]]), orientation = "horizontal",
                  x_label = if (nzchar(value_label)) value_label else axis_title(values[1]),
                  y_label = axis_title(label),
                  # A page holds about 9 inches: a longer list would be unreadable.
                  height_in = min(9, max(3.6, 0.3 * nrow(t) * max(1, length(values) * 0.6) + 1.2)))
}

# The `n` values most present in the two periods or groups together: each
# period's top `n` makes up to twice as many rows.
# Two periods or groups side by side, the bars named after them and the rows after the field
# compared.
two_bars <- function(table, n, field, first, second) {
  t <- compared_top(table, n)
  if (!is.null(t) && nrow(t)) {
    names(t)[names(t) == "documents_first"] <- first
    names(t)[names(t) == "documents_second"] <- second
  }
  spec <- hbar(t, "value", c(first, second), sort = FALSE, value_label = "Documents")
  if (!is.null(spec)) spec$y_label <- axis_title(sub("s$", "", field))
  spec
}

period_name <- function(period) {
  p <- c(as.list(period), list(NULL, NULL))[1:2]
  lo <- p[[1]]
  hi <- p[[2]]
  if (is.null(lo) && is.null(hi)) return("All years")
  if (is.null(lo)) return(paste("Until", hi))
  if (is.null(hi)) return(paste("From", lo))
  if (lo == hi) as.character(lo) else paste0(lo, "-", hi)
}

# A specialisation compares several row values: with a single one, every index is 0 by
# definition and the figure would say nothing.
several_rows <- function(table, unit) {
  if (!is.null(table) && nrow(table) && data.table::uniqueN(table$row) < 2) {
    stop(sprintf("a specialisation compares several %s; this corpus has only one with enough documents (%s)",
                 unit, table$row[1]), call. = FALSE)
  }
  table
}

# A fitted curve below 0 is not drawn: a count cannot be negative.
not_negative <- function(table, columns) {
  if (is.null(table) || !nrow(table)) return(table)
  table <- as.data.frame(table)
  for (col in intersect(columns, names(table))) {
    v <- suppressWarnings(as.numeric(table[[col]]))
    v[!is.na(v) & v < 0] <- NA
    table[[col]] <- v
  }
  table
}

compared_top <- function(table, n) {
  if (is.null(table) || !nrow(table)) return(table)
  total <- as.numeric(table$documents_first) + as.numeric(table$documents_second)
  utils::head(table[py_order(-total), , drop = FALSE], n)
}

# On a year axis every year between the first and the last keeps its place: a
# year without data would otherwise vanish, and 2010 to 2013 look like one
# year. Missing counts are `fill` (0), missing rates a gap (NA).
every_year <- function(table, cat, fill) {
  if (cat != "year" || is.null(table) || !nrow(table) || !"year" %in% names(table)) return(table)
  years <- suppressWarnings(as.integer(table$year))
  if (anyNA(years) || anyDuplicated(years)) return(table)
  t <- as.data.frame(table)
  all <- seq(min(years), max(years))
  out <- t[match(all, years), , drop = FALSE]
  out$year <- all
  if (!is.na(fill)) {
    for (col in setdiff(names(out), "year")) {
      if (is.numeric(out[[col]])) out[[col]][is.na(out[[col]])] <- fill
    }
  }
  rownames(out) <- NULL
  out
}

# A quartile figure needs journals found in a SCImago list: with none, every
# document is "Not indexed" and the figure would only mislead.
ranked_journals <- function(table) {
  if (!is.null(table) && nrow(table) &&
      any(as.numeric(table$documents[table$quartile != "Not indexed"]) > 0)) {
    return(table)
  }
  stop("No quartiles without a SCImago list holding the corpus's journals: ",
       "install one with install_scimago(path).", call. = FALSE)
}

# SCP and MCP are the two parts of a country's documents: one after the other,
# on a single bar per country.
stacked_spec <- function(spec) {
  if (!is.null(spec)) {
    spec$stacked <- TRUE
    spec$height_in <- min(9, max(3.6, 0.3 * length(spec$categories) + 1.2))
  }
  spec
}

# RPYS without its long empty past: the axis starts at the year by which 1 %
# of the references are published (the table keeps every year).
cited_years <- function(table, share = 0.01) {
  if (is.null(table) || !nrow(table)) return(table)
  cum <- cumsum(as.numeric(table$references))
  start <- sum(cum < share * cum[length(cum)])
  table[(start + 1L):nrow(table), , drop = FALSE]
}

vbar <- function(table, cat, values, y_label = "") {
  table <- every_year(table, cat, 0)
  cols <- values[values %in% names(table)]
  if (no_data(table, cat) || !length(cols)) return(NULL)
  new_figure_spec("bar", lapply(cols, function(v) figure_series(axis_title(v), as_num(table[[v]]))),
                  categories = as.character(table[[cat]]), x_label = axis_title(cat),
                  y_label = if (nzchar(y_label)) y_label else axis_title(cols[1]))
}

lines_spec <- function(table, cat, values, y_label = "") {
  table <- every_year(table, cat, NA)
  cols <- values[values %in% names(table)]
  if (no_data(table, cat) || !length(cols)) return(NULL)
  new_figure_spec("line", lapply(cols, function(v) figure_series(axis_title(v), as_num(table[[v]], TRUE))),
                  categories = as.character(table[[cat]]), x_label = axis_title(cat),
                  y_label = if (nzchar(y_label)) y_label else axis_title(cols[1]))
}

mixed_spec <- function(table, cat, bars, trend, y_label = "") {
  if (no_data(table, cat)) return(NULL)
  series <- c(lapply(bars[bars %in% names(table)], function(b) figure_series(axis_title(b), as_num(table[[b]]), kind = "bar")),
              lapply(trend[trend %in% names(table)], function(t) figure_series(axis_title(t), as_num(table[[t]], TRUE), kind = "line")))
  if (!length(series)) return(NULL)
  new_figure_spec("bar", series, categories = as.character(table[[cat]]), x_label = axis_title(cat),
                  y_label = if (nzchar(y_label)) y_label else series[[1]]$name)
}

# A long table (entity, year, value) -> one line per leading entity.
# At most eight lines: the palette has eight hues, and a ninth would repeat one.
over_time <- function(table, entity, value = "documents", top = 8, y_label = "") {
  if (no_data(table, entity, "year", value)) return(NULL)
  top <- min(top, 8)
  sums <- tapply(as.numeric(table[[value]]), as.character(table[[entity]]), sum)
  keys <- names(sums)
  leaders <- utils::head(keys[py_order(-as.numeric(sums), keys)], top)
  years <- sort(unique(table$year))
  # Every year keeps its place on the axis, at 0 when nothing was published.
  if (is.numeric(years) && length(years)) years <- seq(min(years), max(years))
  series <- lapply(leaders, function(e) {
    sub <- table[table[[entity]] == e, ]
    v <- tapply(as.numeric(sub[[value]]), sub$year, sum)
    out <- as.numeric(v[as.character(years)])
    out[is.na(out)] <- 0
    figure_series(as.character(e), out)
  })
  new_figure_spec("line", series, categories = as.character(years), x_label = "Year",
                  y_label = if (nzchar(y_label)) y_label else axis_title(value))
}

# The Lorenz curve as a line, the diagonal of equality dashed, and the Gini
# coefficient in the legend.
lorenz_spec <- function(c, unit) {
  result <- concentration(c, unit)
  t <- result$lorenz
  if (is.null(t) || !nrow(t)) return(NULL)
  name <- paste0("Lorenz curve", if (!is.null(result$gini)) sprintf(" (Gini %s)", py_fixed(result$gini, 2)))
  new_figure_spec("scatter", list(
    figure_series(name, points = cbind(as_num(t$population_share), as_num(t$value_share)), kind = "line"),
    figure_series("Equality", points = rbind(c(0, 0), c(100, 100)), kind = "reference")),
    x_label = paste0("Cumulative share of ", unit, " (%)"),
    y_label = "Cumulative share of documents (%)")
}

points_spec <- function(groups, x, y, label = NULL, x_label = "", y_label = "", x_log = FALSE,
                        y_log = FALSE) {
  series <- list()
  for (name in names(groups)) {
    t <- groups[[name]]
    if (is.null(t) || !nrow(t) || !all(c(x, y) %in% names(t))) next
    t <- t[!is.na(t[[x]]) & !is.na(t[[y]]), , drop = FALSE]
    if (x_log) t <- t[t[[x]] > 0, , drop = FALSE]
    if (y_log) t <- t[t[[y]] > 0, , drop = FALSE]
    if (nrow(t)) {
      series[[length(series) + 1L]] <- figure_series(name, points = cbind(as_num(t[[x]]), as_num(t[[y]])),
                                                     labels = if (!is.null(label)) as.character(t[[label]]))
    }
  }
  if (!length(series)) return(NULL)
  new_figure_spec("scatter", series, x_label = if (nzchar(x_label)) x_label else axis_title(x),
                  y_label = if (nzchar(y_label)) y_label else axis_title(y), x_log = x_log, y_log = y_log)
}

renderer <- function(plot, width, height, network = NULL, directed = FALSE) {
  structure(list(plot = plot, width = width, height = height, network = network, directed = directed),
            class = "bibliominer_renderer")
}

network_renderer <- function(graph, title, size_by = "occurrences", label_top = 15, label_chars = 28,
                             directed = FALSE, chronological = FALSE) {
  if (is.null(graph$nodes) || !nrow(graph$nodes)) return(NULL)
  renderer(function() network_plot(graph, coords = if (chronological) chronological_layout(graph),
                                   size_by = size_by, label_top = label_top,
                                   label_chars = label_chars, title = title, directed = directed,
                                   year_axis = chronological), 9, 7,
           network = graph, directed = directed)
}

world_renderer <- function(values, label, links = NULL, scale = "linear", classes = 5) {
  if (!length(values)) return(NULL)
  renderer(function() world_map_plot(values, label, links, scale, classes), 11, 5.6)
}

without_kw <- function(c, exclude) if (length(exclude)) without_keywords(c, exclude) else c

catalog_env <- new.env(parent = emptyenv())

add_figure_entry <- function(name, title, page, build, source = "", options = list()) {
  catalog_env$entries[[name]] <- list(name = name, title = title, page = page, build = build,
                                      source = source, options = options)
}

NETWORK_LABEL_OPTIONS <- list(label_top = 15, label_chars = 28)

build_catalog <- function() {
  catalog_env$entries <- list()
  add <- add_figure_entry
  # Corpus
  add("document-types", "Document types", "Overview",
      function(c, o) hbar(document_types(c), "doc_type", "documents"), "document_types()")
  add("document-languages", "Languages", "Overview",
      function(c, o) hbar(document_languages(c), "language", "documents"), "document_languages()")
  add("documents-per-year", "Documents per year", "Production",
      function(c, o) vbar(production_by_year(c), "year", "documents"), "production_by_year()")
  add("citations-per-year", "Citations per year", "Production",
      function(c, o) lines_spec(production_by_year(c), "year", "citations"), "production_by_year()")
  add("production-per-country", "Most productive countries", "Production",
      function(c, o) hbar(production_by_country(c, o$n), "country", "documents"),
      "production_by_country(n)", list(n = 15))
  by_topic <- function(c, topics, by_year, fields) {
    if (!length(topics)) {
      stop("no data without topics: pass topics = c(\"term\", ...) or list(topic = c(\"term\", ...))",
           call. = FALSE)
    }
    production_by_topic(c, topics, by_year = by_year, fields = fields)
  }
  add("documents-by-topic", "Documents by topic", "Production",
      function(c, o) hbar(by_topic(c, o$topics, FALSE, o$fields), "topic", "documents"),
      "production_by_topic(topics, by_year = FALSE)", list(topics = NULL, fields = TEXT_FIELDS))
  add("topics-per-year", "Documents per year, by topic", "Production",
      function(c, o) over_time(by_topic(c, o$topics, TRUE, o$fields), "topic", o$value, top = 12,
                               y_label = if (o$value == "share") "Share of the year's documents (%)" else "Documents"),
      "production_by_topic(topics)", list(topics = NULL, value = "documents", fields = TEXT_FIELDS))
  add("prisma", "PRISMA flow diagram", "Overview", function(c, o) {
    flow <- prisma(c, o$steps %||% list(), o$records, o$duplicates)
    renderer(function() prisma_plot(flow), 10, 6)
  }, "prisma(steps, records, duplicates)", list(steps = NULL, records = NULL, duplicates = NULL))
  bursts_r <- function(c, field, o) {
    t <- bursts(c, field, o$n, o$min_documents, o$s, o$gamma, o$exclude)
    span <- year_range(c)
    if (!nrow(t) || is.null(span)) return(NULL)
    renderer(function() bursts_plot(t, span), 9.6, max(3, 0.3 * nrow(t) + 1.4))
  }
  burst_options <- list(n = 25, min_documents = 3, s = 2, gamma = 1)
  add("keyword-bursts", "Keywords with the strongest bursts", "Themes",
      function(c, o) bursts_r(c, "keywords", o), "bursts(\"keywords\", n, min_documents, s, gamma, exclude)",
      c(burst_options, list(exclude = NULL)))
  add("reference-bursts", "References with the strongest citation bursts", "Local impact",
      function(c, o) bursts_r(c, "references", o), "bursts(\"references\", n, min_documents, s, gamma)",
      burst_options)
  add("term-bursts", "Terms with the strongest bursts", "Text mining",
      function(c, o) bursts_r(c, "terms", o), "bursts(\"terms\", n, min_documents, s, gamma)", burst_options)
  add("price-index", "Price index by year", "Corpus profile",
      function(c, o) lines_spec(price_index_by_year(c, o$window), "year", "price_index"),
      "price_index_by_year(window)", list(window = 5))
  add("reference-ages", "Age of cited references", "Corpus profile",
      function(c, o) vbar(reference_age_distribution(c, o$max_age), "age", "references"),
      "reference_age_distribution(max_age)", list(max_age = 40))
  add("lorenz", "Lorenz curve", "Corpus profile",
      function(c, o) lorenz_spec(c, o$unit),
      "concentration(unit)", list(unit = "authors"))
  add("self-citation-authors", "Self-citations by author", "Corpus profile",
      function(c, o) hbar(authors_self_citation(c, o$n), "author", c("self_citations", "external_citations"),
                          value_label = "Citations"), "authors_self_citation(n)", list(n = 15))
  add("subject-areas", "Subject areas", "Corpus profile",
      function(c, o) hbar(subject_areas(c), "area", "documents"), "subject_areas()")
  add("open-access-over-time", "Open access over time", "Corpus profile",
      function(c, o) vbar(access_over_time(c), "year", c("documents", "open_access"), "Documents"),
      "access_over_time()")
  # Actors
  add("top-authors", "Authors ranked by h-index", "Authors",
      function(c, o) hbar(authors_impact(c, o$n), "author", "h_index"), "authors_impact(n)", list(n = 20))
  add("productive-authors", "Most productive authors", "Authors",
      function(c, o) hbar(top_authors(c, o$n, o$counting), "author",
                          if (o$counting == "full") "documents" else "documents_fractional"),
      "top_authors(n, counting)", list(n = 20, counting = "full"))
  add("productive-institutions", "Most productive institutions", "Institutions",
      function(c, o) hbar(top_institutions(c, o$n, o$level, o$counting), "institution",
                          if (o$counting == "full") "documents" else "documents_fractional"),
      "top_institutions(n, level, counting)", list(n = 20, level = "parent", counting = "full"))
  add("authorship-groups", "Authorship groups", "Authors",
      function(c, o) vbar(authorship_groups(c), "group", "documents"), "authorship_groups()")
  add("authors-over-time", "Authors' production over time", "Authors",
      function(c, o) over_time(authors_over_time(c, o$n), "author", top = o$n), "authors_over_time(n)",
      list(n = 10))
  for (lv in list(c("parent", "institutions"), c("subparent", "units"))) local({
    level <- lv[1]
    who <- lv[2]
    Who <- paste0(toupper(substr(who, 1, 1)), substr(who, 2, nchar(who)))
    add(paste0("top-", who), paste(Who, "ranked by h-index"), "Institutions",
        function(c, o) hbar(institutions_impact(c, o$n, level), "institution", "h_index"),
        "institutions_impact(n, level)", list(n = 20))
    add(paste0(who, "-over-time"), paste(Who, "over time"), "Institutions",
        function(c, o) over_time(institutions_over_time(c, o$n, level), "institution", o$value, top = o$n),
        "institutions_over_time(n, level)", list(n = 8, value = "cumulative"))
    add(paste0("collaboration-between-", who), paste("Collaboration between", who), "Institutions",
        function(c, o) network_renderer(network(c, "institutions", o$top_n, o$min_weight, level = level),
                                        paste("Collaboration between", who), label_top = o$label_top,
                                        label_chars = o$label_chars),
        "network(\"institutions\", top_n, min_weight, level = level)",
        c(list(top_n = 40, min_weight = 1), NETWORK_LABEL_OPTIONS))
  })
  add("documents-by-affiliation-count", "Documents by number of affiliations", "Institutions",
      function(c, o) vbar(documents_by_affiliation_count(c), "affiliations", "documents"),
      "documents_by_affiliation_count()")
  add("scimago-quartiles", "SCImago quartiles", "Sources",
      function(c, o) vbar(ranked_journals(quartile_distribution(c)), "quartile", "documents"),
      "quartile_distribution()")
  add("quartiles-over-time", "SCImago quartiles over time", "Sources",
      function(c, o) over_time(ranked_journals(quartile_over_time(c)), "quartile", top = 5),
      "quartile_over_time()")
  add("source-impact", "Sources ranked by h-index", "Sources",
      function(c, o) hbar(sources_impact(c, o$n), "source", "h_index"), "sources_impact(n)", list(n = 15))
  add("sources-over-time", "Sources over time", "Sources",
      function(c, o) over_time(sources_over_time(c, o$n), "source", top = o$n), "sources_over_time(n)",
      list(n = 6))
  add("local-cited-sources", "Most locally cited sources", "Sources",
      function(c, o) hbar(most_local_cited_sources(c, o$n), "source", "local_citations"),
      "most_local_cited_sources(n)", list(n = 15))
  add("collaboration-scale", "Collaboration scale", "Cities",
      function(c, o) vbar(collaboration_scale(c), "scale", "documents"), "collaboration_scale()")
  add("cities", "Most productive cities", "Cities",
      function(c, o) hbar(top_cities(c, o$n), "city", "documents"), "top_cities(n)", list(n = 15))
  add("cities-over-time", "Cities over time", "Cities",
      function(c, o) over_time(cities_over_time(c, o$n), "city", top = o$n), "cities_over_time(n)", list(n = 6))
  add("city-network", "Inter-city collaboration", "Cities",
      function(c, o) network_renderer(network(c, "cities", o$top_n, o$min_weight), "Inter-city collaboration",
                                      label_top = o$label_top, label_chars = o$label_chars),
      "network(\"cities\", top_n, min_weight)", c(list(top_n = 30, min_weight = 1), NETWORK_LABEL_OPTIONS))
  country_values <- function(c, column) {
    t <- country_map(c)
    if (!nrow(t)) return(numeric())
    stats::setNames(as_num(t[[column]]), t$country)
  }
  add("country-map", "Country map", "Countries",
      function(c, o) world_renderer(country_values(c, o$value), axis_title(o$value), scale = o$scale,
                                    classes = o$classes),
      "country_map()", list(value = "documents", scale = "log", classes = 5))
  add("collaboration-map", "International collaboration map", "Countries", function(c, o) {
    g <- co_country(c, o$top_n, o$min_weight)
    label <- stats::setNames(g$nodes$label, g$nodes$id)
    links <- data.frame(from = unname(label[g$edges$source]), to = unname(label[g$edges$target]),
                        weight = g$edges$weight, stringsAsFactors = FALSE)
    world_renderer(country_values(c, "documents"), "Documents", links = links)
  }, "country_map(), co_country(top_n, min_weight)", list(top_n = 60, min_weight = 1))
  add("scp-mcp", "First author's country: SCP / MCP", "Countries",
      function(c, o) stacked_spec(hbar(first_author_countries(c, o$n), "country", c("scp", "mcp"),
                                       value_label = "Documents")),
      "first_author_countries(n)", list(n = 20))
  add("corresponding-author-countries", "Corresponding author's country: SCP / MCP", "Countries",
      function(c, o) stacked_spec(hbar(corresponding_author_countries(c, o$n), "country", c("scp", "mcp"),
                                       value_label = "Documents")), "corresponding_author_countries(n)",
      list(n = 20))
  # Impact
  add("local-cited-documents", "Most locally cited documents", "Local impact",
      # Local citations only: the global ones, often ten times larger, would
      # flatten them on a shared axis.
      function(c, o) hbar(most_local_cited_documents(c, o$n), "label", "local_citations",
                          value_label = "Local citations"), "most_local_cited_documents(n)", list(n = 20))
  add("local-cited-authors", "Most locally cited authors", "Local impact",
      function(c, o) hbar(most_local_cited_authors(c, o$n), "author", "local_citations"),
      "most_local_cited_authors(n)", list(n = 15))
  add("historiograph", "Historiograph", "Local impact",
      function(c, o) network_renderer(historiograph(c, o$n), "Historiograph", size_by = "local_citations",
                                      label_top = o$label_top, label_chars = o$label_chars, directed = TRUE,
                                      chronological = TRUE),
      "historiograph(n)", c(list(n = 25), NETWORK_LABEL_OPTIONS))
  add("main-path", "Main path of the local citations", "Local impact",
      function(c, o) network_renderer(main_path(c), "Main path", size_by = "local_citations",
                                      label_top = o$label_top, label_chars = o$label_chars,
                                      directed = TRUE, chronological = TRUE),
      "main_path()", NETWORK_LABEL_OPTIONS)
  add("sleeping-beauties", "Sleeping beauties: beauty coefficient", "Local impact",
      function(c, o) hbar(sleeping_beauties(c, o$n, 3), "label", "beauty",
                          value_label = "Beauty coefficient"),
      "sleeping_beauties(n, 3)", list(n = 15))
  add("disruption", "Disruption index (CD)", "Local impact",
      function(c, o) hbar(disruption(c, o$n), "label", "disruption", value_label = "CD index"),
      "disruption(n)", list(n = 15))
  add("rpys-counts", "Reference publication year spectroscopy", "Spectroscopy",
      function(c, o) mixed_spec(cited_years(reference_spectroscopy(c)), "year", "references", "median_5"),
      "reference_spectroscopy()")
  add("rpys-deviation", "Deviation from the 5-year median", "Spectroscopy",
      function(c, o) vbar(cited_years(reference_spectroscopy(c)), "year", "deviation"), "reference_spectroscopy()")
  add("rgr", "Relative growth rate", "Indicators",
      function(c, o) lines_spec(rgr_doubling_time(c), "year", "rgr"), "rgr_doubling_time()")
  add("doubling-time", "Doubling time", "Indicators",
      function(c, o) lines_spec(rgr_doubling_time(c), "year", "doubling_time"), "rgr_doubling_time()")
  add("trend-and-projection", "Trend and projection", "Indicators",
      function(c, o) lines_spec(trend_forecast(c, o$horizon, o$model)$table, "year", c("documents", "fitted"),
                                "Documents"), "trend_forecast(horizon, model)", list(horizon = 5, model = "linear"))
  add("laws-of-growth", "Laws of growth fitted to the cumulative count", "Indicators",
      function(c, o) lines_spec(not_negative(growth_models(c)$table,
                                             c("linear", "exponential", "logistic", "gompertz")),
                                "year",
                                c("cumulative", "linear", "exponential", "logistic", "gompertz"),
                                "Cumulative documents"), "growth_models()")
  add("top-cited-share", "Share in the 10 % most cited of their year and type", "Documents",
      function(c, o) hbar(top_cited_share(c, o$unit),
                          c(authors = "author", institutions = "institution",
                            countries = "country", sources = "source")[[o$unit]],
                          "pp_top", value_label = "Documents in the top decile (%)"),
      "top_cited_share(unit)", list(unit = "countries"))
  add("authors-per-document-over-time", "Authors per document over time", "Indicators",
      function(c, o) lines_spec(collaboration_over_time(c), "year", "authors_per_document"),
      "collaboration_over_time()")
  add("international-collaboration-over-time", "International collaboration over time",
      "Indicators",
      function(c, o) lines_spec(collaboration_over_time(c), "year", "international_share",
                                "Documents from two countries or more (%)"),
      "collaboration_over_time()")
  add("topic-model", "Topics found by NMF in titles and abstracts", "Themes",
      function(c, o) {
        spec <- hbar(topic_model(c, o$k)$topics, "label", "documents", sort = FALSE,
                     value_label = "Documents where the topic dominates")
        if (!is.null(spec)) spec$y_label <- "Topic"
        spec
      },
      "topic_model(k)", list(k = 6))
  add("funders", "Main funders", "Indicators",
      function(c, o) hbar(funders(c), "funder", "documents", value_label = "Documents"), "funders()")
  add("funded-share-over-time", "Share of funded documents over time", "Indicators",
      function(c, o) lines_spec(funding_summary(c)$table, "year", "funded_share",
                                "Funded documents (%)"),
      "funding_summary()")
  add("authorship-pattern", "Documents by number of authors", "Indicators",
      function(c, o) vbar(authorship_pattern(c), "authors", "documents"), "authorship_pattern()")
  add("cai-by-period", "Co-authorship index (CAI) by period", "Indicators",
      function(c, o) lines_spec(cai(c, o$block_years), "period", c("cai_single", "cai_two", "cai_three", "cai_multi"),
                                "CAI"), "cai(block_years)", list(block_years = 5))
  add("lotka", "Lotka: author productivity", "Laws",
      function(c, o) mixed_spec(lotka(c)$table, "documents_written", "share_observed",
                                c("share_fitted", "share_lotka"), "Share of authors"), "lotka()")
  add("bradford", "Bradford: cumulative documents by source rank", "Laws",
      function(c, o) lines_spec(bradford(c)$table, "rank", "cumulative"), "bradford()")
  add("bradford-zones", "Bradford zones", "Laws", function(c, o) {
    z <- bradford(c)$zones
    if (!nrow(z)) return(NULL)
    new_figure_spec("bar", list(figure_series("Sources", as_num(z$sources), kind = "bar"),
                                figure_series("Cumulative documents", cumsum(as_num(z$documents)), kind = "line")),
                    categories = paste("Zone", z$zone), x_label = "Bradford zone", y_label = "Count")
  }, "bradford()")
  add("bradford-core-journals", "Bradford core journals (zone 1)", "Laws", function(c, o) {
    t <- bradford(c)$table
    hbar(t[t$zone == 1, , drop = FALSE], "source", "documents")
  }, "bradford()")
  add("zipf", "Zipf: term frequency (log-log)", "Laws", function(c, o) {
    t <- zipf(c, o$n)$table
    points_spec(list(Observed = data.frame(rank = t$rank, f = t$frequency),
                     Predicted = data.frame(rank = t$rank, f = t$predicted)),
                "rank", "f", x_label = "Rank", y_label = "Frequency", x_log = TRUE, y_log = TRUE)
  }, "zipf(n)", list(n = 60))
  # Concepts
  add("word-cloud", "Word cloud", "Themes", function(c, o) {
    t <- top_keywords(without_kw(c, o$exclude), o$n, o$kind)
    if (!nrow(t)) return(NULL)
    renderer(function() word_cloud_plot(t), 10, 6)
  }, "top_keywords(n, kind)", list(n = 120, kind = "author", exclude = NULL))
  add("keyword-treemap", "Keyword treemap", "Themes", function(c, o) {
    t <- top_keywords(without_kw(c, o$exclude), o$n, o$kind)
    if (!nrow(t)) return(NULL)
    renderer(function() treemap_plot(t), 10, 6)
  }, "top_keywords(n, kind)", list(n = 120, kind = "author", exclude = NULL))
  add("word-dynamics", "Keyword dynamics", "Themes",
      function(c, o) over_time(word_dynamics(without_kw(c, o$exclude), o$n, o$kind), "keyword", o$value,
                               top = o$n, y_label = if (o$value == "cumulative") "Cumulative occurrences" else "Occurrences"),
      "word_dynamics(n, kind)", list(n = 8, kind = "author", value = "cumulative", exclude = NULL))
  add("co-word-network", "Co-word network", "Themes",
      function(c, o) network_renderer(network(c, "keywords", o$top_n, o$min_weight, o$normalization, kind = o$kind,
                                              exclude = o$exclude, resolution = o$resolution),
                                      "Co-word network", label_top = o$label_top, label_chars = o$label_chars),
      "network(\"keywords\", top_n, min_weight, normalization, kind, exclude)",
      c(list(top_n = 50, min_weight = 2, kind = "author", exclude = NULL, normalization = "none",
             resolution = 1), NETWORK_LABEL_OPTIONS))
  add("text-terms", "Most frequent terms", "Text mining",
      function(c, o) hbar(top_terms(c, o$field, o$ngram, o$n, o$min_documents), "term", "documents"),
      "top_terms(field, ngram, n, min_documents)", list(field = "abstract", ngram = 2, n = 30, min_documents = 3))
  trend_r <- function(t, label) {
    if (is.null(t) || !nrow(t)) return(NULL)
    renderer(function() trend_topics_plot(t, label), 8.4, max(3.2, 0.3 * nrow(t) + 1.3))
  }
  add("text-trend", "Terms by median year", "Text mining",
      function(c, o) trend_r(text_trend(c, o$field, o$ngram, o$n), "term"), "text_trend(field, ngram, n)",
      list(field = "abstract", ngram = 2, n = 20))
  add("text-network", "Term co-occurrence network", "Text mining",
      function(c, o) network_renderer(term_network(c, o$field, o$ngram, o$top_n, o$min_weight,
                                                   normalization = o$normalization),
                                      "Term co-occurrence network", label_top = o$label_top,
                                      label_chars = o$label_chars),
      "term_network(field, ngram, top_n, min_weight, normalization)",
      c(list(field = "abstract", ngram = 2, top_n = 35, min_weight = 3, normalization = "association"),
        NETWORK_LABEL_OPTIONS))
  add("thematic-map", "Thematic map", "Thematic map", function(c, o) {
    r <- thematic_map(c, o$top_n, o$min_weight, kind = o$kind, exclude = o$exclude)
    if (!nrow(r$clusters)) return(NULL)
    renderer(function() thematic_map_plot(r, o$labels), 9, 7)
  }, "thematic_map(top_n, min_weight, kind, exclude)",
  list(top_n = 100, min_weight = 2, kind = "author", exclude = NULL, labels = 3))
  add("theme-timeline", "Themes of the thematic map over time", "Thematic map",
      function(c, o) over_time(theme_timeline(c, o$top_n, o$min_weight, kind = o$kind,
                                              exclude = o$exclude), "theme", "documents"),
      "theme_timeline(top_n, min_weight, kind, exclude)",
      list(top_n = 100, min_weight = 2, kind = "author", exclude = NULL))
  add("topics-over-time", "Topics over time", "Thematic map",
      function(c, o) trend_r(trend_topics(c, o$n, o$min_documents, o$kind, per_year = o$per_year,
                                          exclude = o$exclude), "keyword"),
      "trend_topics(n, min_documents, kind, per_year, exclude)",
      list(n = 25, per_year = NULL, min_documents = 2, kind = "author", exclude = NULL))
  add("thematic-evolution", "Thematic evolution", "Thematic evolution", function(c, o) {
    e <- thematic_evolution(c, cuts = o$cuts, n_periods = o$n_periods, top_n = o$top_n,
                            min_weight = o$min_weight, kind = o$kind, exclude = o$exclude)
    if (!length(e$nodes)) return(NULL)
    renderer(function() thematic_evolution_plot(e), 11, 7)
  }, "thematic_evolution(cuts, n_periods, top_n, min_weight, kind, exclude)",
  list(cuts = NULL, n_periods = 3, top_n = 60, min_weight = 2, kind = "author", exclude = NULL))
  add("conceptual-map", "Conceptual structure", "Conceptual structure", function(c, o) {
    t <- conceptual_structure(without_kw(c, o$exclude), o$method, o$kind, o$top_n)$terms
    if (!nrow(t)) return(NULL)
    groups <- split(t, t$cluster)
    names(groups) <- paste("Cluster", names(groups))
    points_spec(groups, "dim1", "dim2", "keyword", "Dimension 1", "Dimension 2")
  }, "conceptual_structure(method, kind, top_n)",
  list(method = "CA", kind = "author", top_n = 50, exclude = NULL))
  add("dendrogram", "Topic dendrogram", "Conceptual structure", function(c, o) {
    d <- topic_dendrogram(without_kw(c, o$exclude), o$kind, o$top_n, max_clusters = o$max_clusters)
    if (is.null(d$tree)) return(NULL)
    renderer(function() dendrogram_plot(d), 12, 6)
  }, "topic_dendrogram(kind, top_n, max_clusters)",
  list(kind = "author", top_n = 50, max_clusters = 5, exclude = NULL))
  three <- c(authors = "Authors", keywords = "Keywords", sources = "Sources", countries = "Countries",
             institutions = "Institutions", references = "References")
  add("three-fields", "Three-field plot", "Three fields", function(c, o) {
    t <- three_fields(c, o$left, o$middle, o$right, o$n)
    if (!nrow(t)) return(NULL)
    titles <- vapply(c(o$left, o$middle, o$right), function(x) if (x %in% names(three)) three[[x]] else axis_title(x),
                     character(1))
    renderer(function() three_fields_plot(t, titles), 11, 7)
  }, "three_fields(left, middle, right, n)",
  list(left = "authors", middle = "keywords", right = "sources", n = 10))
  heat <- function(t, value, unit = "", diverging = FALSE) {
    if (!nrow(t)) return(NULL)
    nr <- length(unique(t$row))
    nc <- length(unique(t$column))
    renderer(function() heatmap_plot(t, value, unit, diverging = diverging),
             max(6, 1.2 + 0.62 * nc), max(3.5, 1.4 + 0.42 * nr))
  }
  add("country-themes", "Countries by themes", "Countries", function(c, o) {
    heat(cross_table(c, "countries", "keywords", o$n_rows, o$n_columns), "share", "%")
  }, "cross_table('countries', 'keywords', n_rows, n_columns)", list(n_rows = 10, n_columns = 10))
  add("institution-themes", "Institutions by themes", "Institutions", function(c, o) {
    heat(cross_table(c, "institutions", "keywords", o$n_rows, o$n_columns), "share", "%")
  }, "cross_table('institutions', 'keywords', n_rows, n_columns)", list(n_rows = 10, n_columns = 10))
  add("country-specialization", "Countries' specialisation by theme (RSI)", "Countries",
      function(c, o) {
        heat(several_rows(specialization(c, "countries", "keywords", o$n_rows, o$n_columns,
                                         o$min_documents), "countries"), "rsi", diverging = TRUE)
      }, "specialization('countries', 'keywords', n_rows, n_columns, min_documents)",
      list(n_rows = 10, n_columns = 10, min_documents = 5))
  add("institution-specialization", "Institutions' specialisation by theme (RSI)",
      "Institutions", function(c, o) {
        heat(several_rows(specialization(c, "institutions", "keywords", o$n_rows, o$n_columns,
                                         o$min_documents), "institutions"), "rsi", diverging = TRUE)
      }, "specialization('institutions', 'keywords', n_rows, n_columns, min_documents)",
      list(n_rows = 10, n_columns = 10, min_documents = 5))
  for (u in list(c("countries", "Countries"), c("institutions", "Institutions"))) local({
    unit <- u[1]
    add(paste0("collaboration-matrix-", unit), paste0("Collaboration matrix: ", unit), u[2],
        function(c, o) heat(collaboration_matrix(c, unit, o$n), "documents"),
        sprintf("collaboration_matrix('%s', n)", unit), list(n = 15))
  })
  add("period-comparison", "Ranking in two periods", "Compare periods", function(c, o) {
    two_bars(compare_periods(c, o$first, o$second, o$field, o$n), o$n, o$field,
             period_name(o$first), period_name(o$second))
  }, "compare_periods(first, second, field, n)",
  list(first = c(2015, 2019), second = c(2020, 2024), field = "keywords", n = 20))
  add("group-comparison", "Ranking in two groups", "Compare groups", function(c, o) {
    two_bars(compare_groups(c, o$first, o$second, o$field, o$n), o$n, o$field,
             "First group", "Second group")
  }, "compare_groups(first, second, field, n)",
  list(first = list(doc_types = "Article"), second = list(doc_types = "Review"),
       field = "keywords", n = 20))
  # Networks
  for (u in list(c("authors", "authors", 1), c("institutions", "institutions", 1), c("countries", "countries", 1))) local({
    unit <- u[1]
    label <- u[2]
    add(paste0("collaboration-", label), paste0("Collaboration: ", label), "Networks",
        function(c, o) network_renderer(network(c, unit, o$top_n, o$min_weight), paste0("Collaboration: ", label),
                                        label_top = o$label_top, label_chars = o$label_chars),
        sprintf("network(\"%s\", top_n, min_weight)", unit),
        c(list(top_n = 50, min_weight = as.numeric(u[3])), NETWORK_LABEL_OPTIONS))
  })
  for (u in list(c("references", "references"), c("coupling", "coupling"), c("cited-authors", "cited authors"))) local({
    unit <- u[1]
    label <- u[2]
    add(paste0("co-citation-", gsub(" ", "-", label)), paste0("Co-citation: ", label), "Networks",
        function(c, o) network_renderer(network(c, unit, o$top_n, o$min_weight), paste0("Co-citation: ", label),
                                        label_top = o$label_top, label_chars = o$label_chars),
        sprintf("network(\"%s\", top_n, min_weight)", unit),
        c(list(top_n = 50, min_weight = 2), NETWORK_LABEL_OPTIONS))
  })
  lab_units <- c("authors", "keywords", "institutions", "countries", "references", "cited-authors", "coupling")
  for (unit in lab_units) local({
    u <- unit
    pretty_ <- gsub("-", " ", u)
    title <- paste0(toupper(substr(pretty_, 1, 1)), substr(pretty_, 2, nchar(pretty_)), " network")
    extra <- if (u == "keywords") list(exclude = NULL) else list()
    add(paste0("network-", u), paste0("Network lab: ", pretty_), "Network lab",
        function(c, o) network_renderer(network(c, u, o$top_n, o$min_weight, o$normalization,
                                                resolution = o$resolution, exclude = o$exclude),
                                        title, label_top = o$label_top, label_chars = o$label_chars),
        sprintf("network(\"%s\", top_n, min_weight, normalization, resolution)", u),
        c(list(top_n = 50, min_weight = 1, normalization = "association", resolution = 1),
          NETWORK_LABEL_OPTIONS, extra))
  })
  for (unit in lab_units) local({
    u <- unit
    pretty_ <- gsub("-", " ", u)
    extra <- if (u == "keywords") list(exclude = NULL) else list()
    add(paste0("density-", u), paste0("Density map: ", pretty_), "Network lab", function(c, o) {
      graph <- unit_graph(without_kw(c, o$exclude), u, o$top_n, o$min_weight, "author", "parent")
      if (is.null(graph$nodes) || !nrow(graph$nodes)) return(NULL)
      laid <- attach_layout(graph)
      grid <- network_density(graph)
      renderer(function() density_map_plot(grid, laid), 10, 7)
    }, sprintf("density_map(\"%s\", top_n, min_weight)", u), c(list(top_n = 50, min_weight = 1), extra))
  })
  for (unit in c("sources", "authors", "countries", "institutions", "documents")) local({
    u <- unit
    U <- paste0(toupper(substr(u, 1, 1)), substr(u, 2, nchar(u)))
    add(paste0("citation-network-", u), paste(U, "citing", u), "Citation network",
        function(c, o) network_renderer(citation_graph(c, u, o$top_n, o$min_weight), paste(U, "citing", u),
                                        label_top = o$label_top, label_chars = o$label_chars, directed = TRUE),
        sprintf("citation_graph(\"%s\", top_n, min_weight)", u),
        # Two documents cite each other at most once: between documents a link
        # always weighs 1, and a threshold of 2 would leave the map empty.
        c(list(top_n = 30, min_weight = if (u == "documents") 1 else 2), NETWORK_LABEL_OPTIONS))
  })
  add("coupling-map", "Coupling clusters", "Coupling clusters",
      function(c, o) points_spec(list(Clusters = clustering_by_coupling(c, o$top_n, o$min_weight, impact = o$impact)$clusters),
                                 "centrality", "impact", "label", "Centrality",
                                 sprintf("Impact (%s citations)", o$impact)),
      "clustering_by_coupling(top_n, min_weight, impact)", list(top_n = 100, min_weight = 3, impact = "local"))
  invisible(catalog_env$entries)
}

catalog_entries <- function() {
  if (is.null(catalog_env$entries)) build_catalog()
  catalog_env$entries
}

figure_entry <- function(name) {
  key <- gsub("_", "-", py_lower(py_strip(name)))
  entries <- catalog_entries()
  if (!key %in% names(entries)) {
    close <- utils::head(py_sort(names(entries)[grepl(strsplit(key, "-")[[1]][1], names(entries), fixed = TRUE)]), 8)
    stop(sprintf("no figure named '%s'.%s See figure_catalog().", name,
                 if (length(close)) paste0(" Close names: ", paste(close, collapse = ", "), ".") else ""),
         call. = FALSE)
  }
  entries[[key]]
}

build_figure <- function(corpus, name, options) {
  check_corpus(corpus)
  e <- figure_entry(name)
  unknown <- setdiff(names(options), names(e$options))
  if (length(unknown)) {
    stop(sprintf("%s: unknown option(s) %s; accepted: %s", e$name, paste(unknown, collapse = ", "),
                 if (length(e$options)) paste(py_sort(names(e$options)), collapse = ", ") else "none"),
         call. = FALSE)
  }
  o <- e$options
  for (k in names(options)) o[k] <- list(options[[k]])
  built <- e$build(corpus, o)
  if (is.null(built)) stop(e$name, ": no data to draw for this corpus and these options", call. = FALSE)
  list(entry = e, built = built)
}

format_option <- function(v) {
  if (is.null(v)) return("NULL")
  if (is.character(v)) return(if (length(v) == 1) sprintf("\"%s\"", v) else sprintf("c(%s)", paste(sprintf("\"%s\"", v), collapse = ", ")))
  if (length(v) > 1) return(sprintf("c(%s)", paste(v, collapse = ", ")))
  as.character(v)
}

#' The figures of the interface
#'
#' `figure_catalog()`: every figure, with its title, the page and section of
#' the interface, its options (with their on-screen value) and the function
#' that carries its data. `figure()`: a figure as an image (PNG, SVG, PDF or
#' JPG), written to `path` when given, the format from its extension; a
#' network figure asked as "graphml", "gexf" or "json" writes the network
#' file instead. `figure_plot()`: the same figure as a ggplot2
#' plot, to change before saving. `figure_spec()`: the description of a
#' simple figure (bars, lines, scatter), editable before [render_figure()].
#'
#' `style` dresses a simple figure as the interface's export dialog does:
#' `kind` ("bar", "lollipop", "line", "area", "pie", "donut"), `title`,
#' `show_title`, `subtitle`, `palette` ("series", "gradient", "category"),
#' `color`, `value_labels`, `x_label`, `y_label`, `width_in`, `height_in`,
#' `mode`, `orientation`.
#'
#' @param corpus A `bibliominer_corpus`.
#' @param figure_name A figure name from `figure_catalog()` (`top_authors` is
#'   accepted for `top-authors`).
#' @param fmt "png", "svg", "pdf", "jpg" (or "graphml", "gexf", "json" for a
#'   network); by default the extension of `path`, otherwise PNG.
#' @param path Where to write the image.
#' @param dpi Resolution of PNG and JPG files.
#' @param style A named list of style settings (simple figures only).
#' @param width "single" (90 mm), "double" (190 mm) or a width in millimetres,
#'   the journal's column: the figure is drawn at that width, its height in
#'   proportion, and the fonts keep their size in points. `NULL`: its own size.
#' @param ... The figure's options, those of `figure_catalog()`. The other
#'   arguments come after them and are matched by their full name only.
#' @return `figure()`: the file's bytes (a raw vector), invisibly when
#'   written. `figure_plot()`: a ggplot2 object. `figure_spec()`: a
#'   `bibliominer_figure_spec`. `figure_catalog()`: a data frame.
#' @examples
#' corpus <- example_corpus()
#' head(figure_catalog())
#' png <- figure(corpus, "documents-per-year")
#' p <- figure_plot(corpus, "top-authors", n = 10)
#' @export
figure_catalog <- function() {
  entries <- catalog_entries()
  data.frame(name = names(entries),
             title = vapply(entries, `[[`, character(1), "title"),
             page = vapply(entries, `[[`, character(1), "page"),
             section = vapply(entries, function(e) PAGE_SECTION[[e$page]] %||% "Other", character(1)),
             options = vapply(entries, function(e) {
               if (!length(e$options)) return("")
               paste(sprintf("%s = %s", names(e$options), vapply(e$options, format_option, character(1))),
                     collapse = ", ")
             }, character(1)),
             data = vapply(entries, function(e) if (nzchar(e$source)) paste0("corpus |> ", e$source) else "",
                           character(1)),
             row.names = NULL, stringsAsFactors = FALSE)
}

STYLE_FIELDS <- c("kind", "orientation", "title", "show_title", "subtitle", "palette", "color",
                  "value_labels", "x_label", "y_label", "width_in", "height_in", "mode")

styled_spec <- function(spec, style) {
  if (!length(style)) return(spec)
  unknown <- setdiff(names(style), STYLE_FIELDS)
  if (length(unknown)) {
    stop(sprintf("unknown style key(s) %s; accepted: %s", paste(py_sort(unknown), collapse = ", "),
                 paste(STYLE_FIELDS, collapse = ", ")), call. = FALSE)
  }
  for (k in names(style)) spec[[k]] <- style[[k]]
  spec
}

#' @rdname figure_catalog
#' @export
figure_spec <- function(corpus, figure_name, ...) {
  b <- build_figure(corpus, figure_name, list(...))
  if (!inherits(b$built, "bibliominer_figure_spec")) {
    stop(b$entry$name, " is drawn by a dedicated renderer (network, map...): use figure() to get the image",
         call. = FALSE)
  }
  spec <- b$built
  spec$title <- b$entry$title
  spec
}

#' @rdname figure_catalog
#' @export
figure_plot <- function(corpus, figure_name, ..., style = NULL) {
  b <- build_figure(corpus, figure_name, list(...))
  if (inherits(b$built, "bibliominer_figure_spec")) {
    spec <- b$built
    spec$title <- b$entry$title
    return(figure_plot_spec(styled_spec(spec, style)))
  }
  if (length(style)) stop(b$entry$name, " is drawn by a dedicated renderer: its style cannot be changed", call. = FALSE)
  b$built$plot()
}

#' @rdname figure_catalog
#' @export
figure <- function(corpus, figure_name, ..., fmt = NULL, path = NULL, dpi = 300, style = NULL,
                   width = NULL) {
  target <- figure_width_in(width)
  fmt <- py_lower(fmt %||% (if (!is.null(path)) tools::file_ext(path) else "") )
  if (!nzchar(fmt)) fmt <- "png"
  if (fmt == "jpeg") fmt <- "jpg"
  b <- build_figure(corpus, figure_name, list(...))
  built <- b$built
  if (inherits(built, "bibliominer_figure_spec")) {
    spec <- built
    spec$title <- b$entry$title
    spec$dpi <- dpi
    if (!is.null(target)) {
      d <- fitted_dims(spec$width_in, spec$height_in, target)
      spec$width_in <- d[1]
      spec$height_in <- d[2]
    }
    data <- render_figure(styled_spec(spec, style), fmt = fmt)
  } else {
    if (length(style)) stop(b$entry$name, " is drawn by a dedicated renderer: its style cannot be changed", call. = FALSE)
    if (fmt %in% NETWORK_FORMATS && !is.null(built$network)) {
      data <- network_bytes(built$network, fmt, directed = built$directed)
    } else {
      w <- built$width
      h <- built$height
      if (!is.null(target)) {
        d <- fitted_dims(w, h, target)
        w <- d[1]
        h <- d[2]
        old <- options(bibliominer.figure_width = target)
        on.exit(options(old), add = TRUE)
      }
      pl <- built$plot()
      data <- save_plot(pl, fmt = fmt, width = w, height = h * (attr(pl, "height_scale") %||% 1), dpi = dpi)
    }
  }
  if (!is.null(path)) {
    writeBin(data, path)
    return(invisible(data))
  }
  data
}

# Journal column widths, in millimetres.
FIGURE_WIDTHS <- c(single = 90, double = 190)

# A figure drawn at the target width: narrower, its height shrinks less than its
# width (the legend and the axis titles keep their size in points).
fitted_dims <- function(width, height, target) {
  c(target, height * if (target < width) sqrt(target / width) else target / width)
}

# "single", "double" or millimetres -> inches; NULL stays NULL.
figure_width_in <- function(width) {
  if (is.null(width)) return(NULL)
  mm <- if (is.character(width)) unname(FIGURE_WIDTHS[width]) else as.numeric(width)
  if (length(mm) != 1 || is.na(mm) || mm <= 0) {
    stop("width: 'single', 'double' or a number of millimetres", call. = FALSE)
  }
  # 3.5 is a width in inches read as millimetres: no figure is that narrow.
  if (mm < 30) {
    stop(sprintf("width %s is read in millimetres: at least 30 (a column is about 90; %s inches is %s mm)",
                 format(width), format(width), format(mm * 25.4)), call. = FALSE)
  }
  mm / 25.4
}
