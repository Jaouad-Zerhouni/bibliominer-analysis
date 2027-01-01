# The R side of `tools/make_fixtures.py`: the same calls, under the same names.

sorted_eids <- function(corpus) sort(corpus$documents$eid, method = "radix")

# The corpus with its first `n` documents in press: no corpus of the tests
# holds any.
with_press <- function(c, n = 4) {
  t <- corpus_tables(c)
  d <- as.data.frame(t$documents)
  d$stage[seq_len(min(n, nrow(d)))] <- "Article in Press"
  t$documents <- d
  corpus_from_tables(t)
}

# The input files of the calls that read one (`tools/make_option_inputs.py`).
inputs <- function(...) testthat::test_path("fixtures", "inputs", ...)

no_corpus <- function(flow) flow[names(flow) != "corpus"]

abs_dims <- function(result) {
  for (col in c("dim1", "dim2")) result$terms[[col]] <- abs(result$terms[[col]])
  result
}

tie_free <- function(df) {
  o <- do.call(order, c(unname(as.list(df)), list(method = "radix", na.last = TRUE)))
  out <- df[o, , drop = FALSE]
  rownames(out) <- NULL
  out
}

TOPIC_OPTIONS <- list("documents-by-topic" = list(topics = c("machine learning", "clustering")),
                      "topics-per-year" = list(topics = list(ML = "machine learning", Nets = "neural network*")))

# The R side of `figure_specs` in tools/make_fixtures.py.
figure_specs_plain <- function(c) {
  out <- list()
  for (name in setdiff(figure_catalog()$name, "conceptual-map")) {
    built <- tryCatch(bibliominerAnalysis:::build_figure(c, name, TOPIC_OPTIONS[[name]] %||% list())$built,
                      error = function(e) e)
    if (inherits(built, "error")) {
      out[[name]] <- list("__no_data__" = conditionMessage(built))
      next
    }
    if (!inherits(built, "bibliominer_figure_spec")) {
      out[[name]] <- "renderer"
      next
    }
    s <- do.call(figure_spec, c(list(c, name), TOPIC_OPTIONS[[name]]))
    out[[name]] <- list(kind = s$kind, title = s$title, x_label = s$x_label, y_label = s$y_label,
                        orientation = s$orientation, x_log = s$x_log, y_log = s$y_log,
                        height_in = s$height_in, categories = s$categories,
                        series = lapply(s$series, function(x) {
                          list(name = x$name, values = x$values,
                               points = if (is.null(x$points)) NULL else lapply(seq_len(nrow(x$points)), function(i) x$points[i, ]),
                               kind = x$kind, labels = x$labels)
                        }))
  }
  out
}

parity_calls <- function(c, csv = NULL) {
  f <- function(...) filter_corpus(c, ...)
  list(
    check_cleaned = function() {
      tryCatch({
        bibliominerAnalysis:::check_cleaned(bibliominerAnalysis:::read_export(csv))
        NULL
      }, NotCleanedError = function(e) conditionMessage(e))
    },
    tables = function() corpus_tables(c),
    summary = function() summary(c),
    n_authors = function() n_authors(c),
    n_institutions = function() n_institutions(c),
    filter_years_range = function() summary(f(years = c(2020, 2022))),
    filter_years_list = function() summary(f(years = list(2019, 2023))),
    filter_doc_types = function() summary(f(doc_types = "Article")),
    filter_countries = function() summary(f(countries = "Morocco")),
    filter_text = function() sorted_eids(f(text = c("machine learning", "neural network*"))),
    filter_keywords = function() sorted_eids(f(keywords = c("transfer learning", "cluster*"))),
    filter_authors = function() sorted_eids(f(authors = "57000000009")),
    filter_institutions = function() sorted_eids(f(institutions = "Royal University of Rabat")),
    filter_languages = function() summary(f(languages = "English")),
    filter_cities = function() sorted_eids(f(cities = c("Rabat", "Madrid"))),
    filter_exclude_cities = function() sorted_eids(f(exclude = list(cities = "Rabat"))),
    filter_min_citations = function() sorted_eids(f(min_citations = 10)),
    filter_databases_scopus = function() sorted_eids(f(databases = "Scopus")),
    filter_databases_both = function() sorted_eids(f(databases = "Scopus and Web of Science")),
    filter_databases_wos_only = function() sorted_eids(f(databases = "Web of Science only")),
    filter_open_access = function() sorted_eids(f(open_access = TRUE)),
    filter_not_open_access = function() sorted_eids(f(open_access = FALSE)),
    filter_no_in_press = function() sorted_eids(f(in_press = FALSE)),
    filter_quartiles = function() sorted_eids(f(quartiles = c("Q1", "Q2"))),
    filter_exclude = function() sorted_eids(f(exclude = list(countries = "Morocco",
                                                             doc_types = "Review"))),
    filter_exclude_text_languages = function() sorted_eids(f(
      exclude = list(text = "neural network*", languages = "French"))),
    keyword_variants = function() keyword_variants(c),
    apply_thesaurus = function() top_keywords(apply_thesaurus(c, c("neural networks" = "deep learning")), 40),
    without_keywords = function() top_keywords(without_keywords(c, "machine learning"), 40),
    production_by_topic = function() production_by_topic(
      c, list(ML = c("machine learning", "transfer learning"), Nets = "neural network*")),
    production_by_topic_total = function() production_by_topic(
      c, c("machine learning", "clustering"), by_year = FALSE),
    language_breakdown = function() as.list(language_breakdown(c)),
    keywords_set_aside = function() keywords_set_aside(c),
    documents_without_english_keywords = function() documents_without_english_keywords(c),
    production_by_year = function() production_by_year(c),
    production_by_country = function() production_by_country(c),
    production_by_country_fractional = function() production_by_country(c, 5, "fractional"),
    top_sources = function() top_sources(c),
    top_authors = function() top_authors(c),
    top_authors_fractional = function() top_authors(c, 10, "fractional"),
    top_institutions = function() top_institutions(c),
    top_institutions_sub = function() top_institutions(c, 15, "subparent", "fractional"),
    institutions_over_time = function() institutions_over_time(c),
    institutions_by_country = function() institutions_by_country(c),
    org_hierarchy = function() org_hierarchy(c, 40),
    top_keywords = function() top_keywords(c),
    document_types = function() document_types(c),
    document_languages = function() document_languages(c),
    cross_table = function() cross_table(c),
    specialization = function() specialization(c),
    specialization_institutions = function() specialization(c, "institutions", "keywords", 6, 8),
    specialization_sources = function() specialization(c, "sources", "countries", 5, 4),
    cross_table_institutions = function() cross_table(c, "institutions", "keywords", 6, 8),
    cross_table_sources_countries = function() cross_table(c, "sources", "countries", 5, 4),
    collaboration_matrix = function() collaboration_matrix(c),
    collaboration_matrix_institutions = function() collaboration_matrix(c, "institutions", 8),
    compare_groups = function() compare_groups(c, list(countries = "Morocco"),
                                               list(countries = "Spain"), "keywords", 10),
    compare_groups_sources = function() compare_groups(
      c, list(doc_types = "Article", years = c(2014, 2020)), list(min_citations = 5), "sources", 5),
    compare_periods = function() compare_periods(c, c(2015, 2019), c(2020, 2024)),
    compare_periods_authors = function() compare_periods(c, c(2014, 2018), c(2019, 2025), "authors", 8),
    compare_periods_countries = function() compare_periods(c, c(2016, 2020), c(2021, 2023), "countries", 5),
    impact = function() impact(c),
    authors_impact = function() authors_impact(c),
    authors_impact_all = function() authors_impact(c, NULL, 2),
    institutions_impact = function() institutions_impact(c),
    institutions_impact_sub = function() institutions_impact(c, 10, "subparent"),
    top_cited_countries = function() top_cited_share(c),
    top_cited_authors = function() top_cited_share(c, "authors", 0.1, NULL, 3),
    top_cited_institutions = function() top_cited_share(c, "institutions", 0.2),
    top_cited_sources = function() top_cited_share(c, "sources", 0.1, 10, 1),
    normalized_citations = function() normalized_citations(c),
    main_information = function() main_information(c),
    source_coverage = function() source_coverage(c),
    most_cited_documents = function() most_cited_documents(c),
    most_cited_references = function() most_cited_references(c),
    cagr = function() cagr(c),
    cagr_last = function() cagr(c, last_year = 2022),
    agr = function() agr(c),
    agr_press = function() agr(c, TRUE),
    rgr = function() rgr_doubling_time(c),
    growth_summary = function() growth_summary(c),
    growth_summary_last = function() growth_summary(c, last_year = 2021),
    trend_linear = function() trend_forecast(c),
    trend_exponential = function() trend_forecast(c, 3, "exponential"),
    trend_test = function() trend_test(c),
    trend_test_last = function() trend_test(c, last_year = 2021),
    growth_models = function() growth_models(c),
    cochran = function() cochran_sample_size(c),
    cochran_97 = function() cochran_sample_size(c, 0.97, 0.03, 0.4),
    collaboration_indicators = function() collaboration_indicators(c),
    collaboration_over_time = function() collaboration_over_time(c),
    funders = function() funders(c),
    funders_all = function() funders(c, NULL),
    funding_summary = function() funding_summary(c),
    topic_model = function() topic_model(c),
    topic_model_title = function() topic_model(c, 3, "title", 5, 2),
    authorship_pattern = function() authorship_pattern(c),
    cai = function() cai(c),
    cai_3 = function() cai(c, 3),
    price_law = function() price_law(c),
    authorship_groups = function() authorship_groups(c),
    lotka = function() lotka(c),
    bradford = function() bradford(c),
    bradford_4 = function() bradford(c, 4),
    zipf = function() zipf(c),
    zipf_all = function() zipf(c, NULL),
    three_fields = function() three_fields(c),
    three_fields_repeat = function() three_fields(c, "countries", "keywords", "countries", 5, 2),
    three_fields_institutions = function() three_fields(c, "institutions", "authors", "sources"),
    co_citation = function() co_citation(c),
    co_citation_small = function() co_citation(c, 20, 1),
    co_word = function() co_word(c),
    co_word_exclude = function() co_word(c, 30, 1, exclude = "machine learning"),
    co_citation_authors = function() co_citation_authors(c),
    co_authorship = function() co_authorship(c),
    co_institution = function() co_institution(c),
    co_institution_sub = function() co_institution(c, 30, 1, "subparent"),
    co_country = function() co_country(c),
    coupling = function() bibliographic_coupling(c),
    coupling_strength = function() bibliographic_coupling(c, 30, 1, "link_strength", TRUE),
    coupling_references = function() bibliographic_coupling(c, 40, 2, "references"),
    country_map = function() country_map(c),
    co_city = function() co_city(c),
    price_index = function() price_index(c),
    price_index_3 = function() price_index(c, 3),
    price_index_by_year = function() price_index_by_year(c),
    reference_age_distribution = function() reference_age_distribution(c),
    reference_age_distribution_10 = function() reference_age_distribution(c, 10),
    concentration_authors = function() concentration(c),
    concentration_sources = function() concentration(c, "sources"),
    concentration_summary = function() concentration_summary(c),
    citation_pairs = function() citation_pairs(c),
    local_citations = function() local_citations(c),
    most_local_cited_documents = function() most_local_cited_documents(c),
    most_local_cited_authors = function() most_local_cited_authors(c),
    most_local_cited_sources = function() most_local_cited_sources(c),
    historiograph = function() historiograph(c),
    sleeping_beauties = function() sleeping_beauties(c),
    sleeping_beauties_all = function() sleeping_beauties(c, NULL, 2),
    disruption = function() disruption(c),
    disruption_all = function() disruption(c, NULL, 1),
    main_path = function() main_path(c),
    citation_network_sources = function() citation_network(c),
    citation_network_documents = function() citation_network(c, "documents", 30),
    citation_network_authors = function() citation_network(c, "authors", 30),
    citation_network_countries = function() citation_network(c, "countries"),
    citation_network_units = function() citation_network(c, "institutions", 20, 1, "subparent"),
    self_citation_summary = function() self_citation_summary(c),
    authors_self_citation = function() authors_self_citation(c),
    sources_impact = function() sources_impact(c),
    sources_over_time = function() sources_over_time(c),
    authors_over_time = function() authors_over_time(c),
    word_dynamics = function() word_dynamics(c),
    average_citations_per_year = function() average_citations_per_year(c),
    reference_spectroscopy = function() reference_spectroscopy(c),
    scimago_sources = function() scimago_sources(c),
    quartile_distribution = function() quartile_distribution(c),
    quartile_over_time = function() quartile_over_time(c),
    scimago_coverage = function() scimago_coverage(c),
    subject_areas = function() subject_areas(c),
    subject_categories = function() subject_categories(c),
    interdisciplinarity = function() interdisciplinarity(c),
    journal_open_access = function() journal_open_access(c),
    access_status = function() access_status(c),
    access_routes = function() access_routes(c),
    access_over_time = function() access_over_time(c),
    access_summary = function() access_summary(c),
    field_completeness = function() field_completeness(c),
    table_completeness = function() table_completeness(c),
    duplicates = function() duplicates(c),
    anomalies = function() anomalies(c),
    indicator_readiness = function() indicator_readiness(c),
    quality_summary = function() quality_summary(c),
    top_cities = function() top_cities(c),
    cities_impact = function() cities_impact(c),
    collaboration_scale = function() collaboration_scale(c),
    cities_over_time = function() cities_over_time(c),
    city_hierarchy = function() city_hierarchy(c),
    first_author_countries = function() first_author_countries(c),
    corresponding_author_countries = function() corresponding_author_countries(c),
    countries_impact = function() countries_impact(c),
    documents_by_affiliation_count = function() documents_by_affiliation_count(c),
    authors_by_affiliation_count = function() authors_by_affiliation_count(c),
    affiliation_profile = function() affiliation_profile(c),
    normalize_association = function() normalize_network(co_word(c), "association"),
    normalize_jaccard = function() normalize_network(co_authorship(c), "jaccard"),
    normalize_salton = function() normalize_network(co_citation(c, 30, 1), "salton"),
    normalize_inclusion = function() normalize_network(co_country(c), "inclusion"),
    normalize_equivalence = function() normalize_network(co_word(c, 40, 1), "equivalence"),
    annotate_co_word = function() annotate(co_word(c)),
    annotate_co_word_assoc = function() annotate(normalize_network(co_word(c, 80, 1), "association")),
    annotate_co_word_res2 = function() annotate(co_word(c, 80, 1), resolution = 2),
    annotate_co_word_leiden = function() annotate(co_word(c, 80, 1), algorithm = "leiden"),
    annotate_co_word_walktrap = function() annotate(co_word(c, 80, 1), algorithm = "walktrap"),
    annotate_co_word_infomap = function() annotate(co_word(c, 80, 1), algorithm = "infomap"),
    annotate_co_authorship_leiden = function() annotate(co_authorship(c), algorithm = "leiden"),
    network_authors_overlay_citations = function() network(c, "authors", 30, 1, overlay = TRUE, overlay_score = "citations"),
    network_keywords_overlay_normalized = function() network(c, "keywords", 30, 1, "association", overlay = TRUE, overlay_score = "normalized_citations"),
    annotate_co_authorship_walktrap = function() annotate(co_authorship(c), algorithm = "walktrap"),
    annotate_co_authorship_infomap = function() annotate(co_authorship(c), algorithm = "infomap"),
    annotate_co_citation_infomap = function() annotate(co_citation(c, 60, 1), algorithm = "infomap"),
    annotate_co_authorship = function() annotate(co_authorship(c)),
    annotate_co_citation = function() annotate(co_citation(c, 60, 1)),
    annotate_institutions = function() annotate(co_institution(c)),
    annotate_coupling = function() annotate(bibliographic_coupling(c, 40, 1)),
    annotate_citation_network = function() annotate(citation_network(c, "documents", 40)),
    summary_co_word = function() network_summary(annotate(co_word(c))),
    summary_co_authorship = function() network_summary(co_authorship(c)),
    summary_co_citation = function() network_summary(annotate(co_citation(c, 60, 1))),
    overlay_keywords = function() as.list(overlay_years(c, "keywords")),
    overlay_authors = function() as.list(overlay_years(c, "authors")),
    overlay_institutions = function() as.list(overlay_years(c, "institutions", "subparent")),
    top_terms = function() top_terms(c),
    top_terms_bigram_title = function() top_terms(c, "title", 2, 30, 1),
    top_terms_both_extra = function() top_terms(c, "both", 1, 40, 2, extra_stopwords = "learning"),
    text_co_occurrence = function() text_co_occurrence(c),
    text_trend = function() text_trend(c),
    text_trend_unigram = function() text_trend(c, "both", 1, 15, 2),
    top_terms_rake = function() top_terms(c, "abstract", 3, 40, 2, method = "rake"),
    top_terms_yake = function() top_terms(c, "both", 3, 40, 2, method = "yake"),
    text_co_occurrence_rake = function() text_co_occurrence(c, "abstract", 3, method = "rake"),
    text_trend_yake = function() text_trend(c, "abstract", 3, method = "yake"),
    bursts_keywords = function() bursts(c),
    bursts_keywords_loose = function() bursts(c, "keywords", NULL, 2, 1.5, 0.5),
    bursts_references = function() bursts(c, "references", 20, 2),
    bursts_terms = function() bursts(c, "terms", 20, 3, ngram = 1),
    prisma = function() no_corpus(prisma(c, list(list("Published after 2022", list(years = c(2014, 2022))), list("Not an article", list(doc_types = "Article")), list("Off-topic", c$documents$eid[1:2], "eligibility")))),
    prisma_records = function() no_corpus(prisma(c, list(), records = list(Scopus = 300, "Web of Science" = 120))),
    conceptual_ca = function() abs_dims(conceptual_structure(c)),
    conceptual_mds = function() abs_dims(conceptual_structure(c, "MDS")),
    conceptual_ca_k4 = function() abs_dims(conceptual_structure(c, "CA", "author", 30, 2, 4)),
    conceptual_mca = function() abs_dims(conceptual_structure(c, "MCA")),
    topic_dendrogram = function() topic_dendrogram(c),
    topic_dendrogram_4 = function() topic_dendrogram(c, "author", 25, 2, 4),
    trend_topics = function() trend_topics(c),
    trend_topics_per_year = function() trend_topics(c, NULL, 2, "author", 2),
    thematic_map = function() thematic_map(c),
    thematic_map_small = function() thematic_map(c, 40, 1, exclude = "machine learning", resolution = 1.5),
    thematic_map_leiden = function() thematic_map(c, algorithm = "leiden"),
    thematic_evolution_infomap = function() thematic_evolution(c, algorithm = "infomap"),
    document_themes = function() document_themes(c),
    thematic_profile = function() thematic_profile(c),
    thematic_profile_authors = function() thematic_profile(c, "authors", NULL, 40, 1, resolution = 1.5),
    theme_leaders_walktrap = function() theme_leaders(c, "sources", 5, 60, 1, algorithm = "walktrap"),
    thematic_profile_countries = function() thematic_profile(c, "countries", 5, exclude = "machine learning"),
    theme_leaders = function() theme_leaders(c),
    theme_timeline = function() theme_timeline(c),
    theme_timeline_small = function() theme_timeline(c, 40, 2),
    theme_leaders_institutions = function() theme_leaders(c, "institutions", NULL),
    keyword_profile = function() keyword_profile(c),
    keyword_profile_authors = function() keyword_profile(c, "authors", NULL, NULL),
    thematic_evolution = function() thematic_evolution(c),
    thematic_evolution_cuts = function() thematic_evolution(c, cuts = c(2018, 2021), top_n = 40, min_weight = 1),
    clustering_by_coupling = function() clustering_by_coupling(c),
    clustering_by_coupling_global = function() clustering_by_coupling(c, 60, 1, impact = "global"),
    document_list = function() tie_free(document_list(c, NULL)),
    document_list_title = function() document_list(c, 30, "title"),
    most_normalized_documents = function() tie_free(most_normalized_documents(c, NULL)),
    network_keywords = function() network(c, "keywords", 40, 1, "association", TRUE),
    network_authors = function() network(c),
    network_keywords_fractional = function() network(c, "keywords", 40, 2, counting = "fractional"),
    network_authors_fractional = function() network(c, "authors", 30, 1, counting = "fractional"),
    network_countries_fractional = function() network(c, "countries", counting = "fractional"),
    network_references_fractional = function() network(c, "references", 30, 1, counting = "fractional"),
    network_coupling = function() network(c, "coupling", 30, 1, overlay = TRUE),
    network_institutions_sub = function() network(c, "institutions", 30, 1, "jaccard", TRUE, level = "subparent"),
    term_network = function() term_network(c),
    term_network_yake_leiden = function() term_network(c, "abstract", 3, 40, 2, 2, "association", method = "yake", algorithm = "leiden"),
    citation_graph = function() citation_graph(c),
    citation_graph_authors = function() citation_graph(c, "authors", 30),
    citation_balance = function() citation_balance(c),
    figure_catalog = function() figure_catalog()[, c("name", "title", "page", "section")],
    figure_specs = function() figure_specs_plain(c),
    # Options read from files and less common arguments.
    read_thesaurus_tab = function() as.list(read_thesaurus(inputs("thesaurus_tab.txt"))),
    read_thesaurus_semicolon = function() as.list(read_thesaurus(inputs("thesaurus_semicolon.csv"))),
    read_thesaurus_comma = function() as.list(read_thesaurus(inputs("thesaurus_comma.csv"))),
    thesaurus_file = function() top_keywords(apply_thesaurus(c, inputs("thesaurus_tab.txt"), rules = character()), 40),
    thesaurus_file_spelling = function() top_keywords(apply_thesaurus(c, inputs("thesaurus_comma.csv"), rules = "spelling"), 40),
    keyword_variants_spelling = function() keyword_variants(c, rules = "spelling"),
    keyword_variants_plural = function() keyword_variants(c, rules = "plural"),
    keyword_variants_acronym = function() keyword_variants(c, rules = "acronym"),
    document_quartiles_editions = function() document_quartiles(c, inputs("scimago_editions")),
    document_quartiles_dict = function() document_quartiles(c, list("2019" = inputs("scimago_editions", "scimagojr_2021.csv"))),
    quartiles_editions = function() quartile_distribution(c, editions = inputs("scimago_editions")),
    quartiles_over_time_editions = function() quartile_over_time(c, editions = inputs("scimago_editions")),
    prisma_function = function() no_corpus(prisma(c, list(
      list("No abstract", function(k) filter_corpus(k, eids = k$documents$eid[!is.na(k$documents$abstract)])),
      list("Published before 2016", list(years = c(2016, 2030)))))),
    cagr_press = function() list(cagr(with_press(c)), cagr(with_press(c), in_press = TRUE)),
    rgr_press = function() rgr_doubling_time(with_press(c), TRUE),
    growth_summary_press = function() list(growth_summary(with_press(c)),
                                           growth_summary(with_press(c), in_press = TRUE)),
    trend_press = function() trend_forecast(with_press(c), in_press = TRUE),
    filter_combined = function() summary(f(years = c(2016, 2024), doc_types = c("Article", "Review"),
                                           countries = c("Morocco", "Spain"),
                                           keywords = c("deep*", "machine learning"))),
    filter_sources_eids = function() sorted_eids(f(sources = utils::head(stats::na.omit(c$documents$source), 1),
                                                   eids = utils::head(c$documents$eid, 60))),
    filter_text_title = function() sorted_eids(f(text = "learning", text_fields = "title")),
    from_tables = function() summary(corpus_from_tables(corpus_tables(c)))
  )
}

# When the leading singular values of the correspondence analysis (or the
# eigenvalues of the MDS) are equal, the axes are any rotation of their plane:
# numpy and R each pick one, and the maps cannot be compared.
degenerate_axes <- function(c, method = "CA", top_n = 50, min_documents = 2) {
  inc <- bibliominerAnalysis:::keyword_incidence(c, "author", top_n, min_documents)
  if (is.null(inc)) return(FALSE)
  N <- inc$matrix
  values <- if (method == "MDS") {
    D2 <- bibliominerAnalysis:::salton_dissimilarity(N)^2
    J <- diag(nrow(D2)) - 1 / nrow(D2)
    eigen(-0.5 * J %*% D2 %*% J, symmetric = TRUE, only.values = TRUE)$values
  } else {
    P <- N / sum(N)
    r <- rowSums(P)
    k <- colSums(P)
    svd((P - outer(r, k)) / sqrt(outer(r, k)))$d
  }
  top <- values[1:3]
  any(abs(diff(top)) < 1e-9 * abs(top[1]))
}

parity_skips <- function(c) {
  list(conceptual_ca = function() degenerate_axes(c, "CA"),
       conceptual_mds = function() degenerate_axes(c, "MDS"),
       conceptual_ca_k4 = function() degenerate_axes(c, "CA", 30))
}

run_parity <- function(corpus, dir, csv) {
  calls <- parity_calls(corpus, csv)
  skips <- parity_skips(corpus)
  available <- sub("\\.json$", "", list.files(dir, pattern = "\\.json$"))
  # A call with no Python result would otherwise go untested without a word.
  testthat::test_that(paste("every call has a Python result in", basename(dir)), {
    testthat::expect_identical(setdiff(names(calls), available), character(0))
  })
  for (name in intersect(names(calls), available)) {
    testthat::test_that(paste("same result as Python:", name), {
      if (!is.null(skips[[name]]) && skips[[name]]()) {
        testthat::skip("equal leading singular values: the axes are arbitrary in both packages")
      }
      expect_parity(calls[[name]](), name, dir)
    })
  }
}
