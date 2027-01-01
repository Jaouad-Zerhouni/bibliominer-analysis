"""What the Python package computes on a corpus, written for the R parity tests.

Every entry of CALLS is one call of the Python package; `tests/testthat/test-parity.R`
makes the same call in R and compares the two results cell by cell.

    python tools/make_fixtures.py                     # the synthetic corpus
    python tools/make_fixtures.py corpus.csv out_dir  # another corpus, kept out of git
    python tools/make_fixtures.py edge.csv out_dir --no-check   # read without the check

Run it with the environment where `bibliominer_analysis` is installed.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

# SCImago's results are compared on the synthetic table (`make_option_inputs.py`), the one the
# R tests read too: no SCImago data in the package or its tests.
os.environ["BIBLIOMINER_SCIMAGO"] = str(Path(__file__).resolve().parent.parent / "tests"
                                        / "testthat" / "fixtures" / "inputs"
                                        / "scimago_synthetic.csv")

import numpy as np
import pandas as pd

from bibliominer_analysis import Corpus
from bibliominer_analysis.io import reader
from bibliominer_analysis.io.thesaurus import read_thesaurus
from bibliominer_analysis.networks import analysis as netan

_readable = netan._readable


def _readable_in_order(G, start):
    """`analysis._readable` on a component whose nodes are in sorted order.

    networkx visits the nodes of a subgraph smaller than half the network in
    the order of a Python set, which changes with every process (hash
    randomisation): the spring layout then sums its forces in another order,
    and the Python map moves by up to a few hundredths from one run to the
    next. The fixtures draw every component in sorted order, as the R
    package does, so that they are the same at every run."""
    import networkx as nx
    H = nx.Graph()
    H.add_nodes_from(sorted(G.nodes))
    H.add_edges_from(G.edges(data=True))
    return _readable(H, start)


netan._readable = _readable_in_order

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
SYNTHETIC = PACKAGE / "inst" / "extdata" / "synthetic_cleaned.csv"
INPUTS = PACKAGE / "tests" / "testthat" / "fixtures" / "inputs"
EDITIONS = INPUTS / "scimago_editions"


def plain(obj):
    """A JSON value: tables as {"__df__": columns, "data": {column: values}}."""
    if isinstance(obj, pd.DataFrame):
        return {"__df__": [str(c) for c in obj.columns],
                "data": {str(c): [plain(v) for v in obj[c].tolist()] for c in obj.columns}}
    if isinstance(obj, pd.Series):
        return {"__series__": True, "index": [plain(i) for i in obj.index.tolist()],
                "values": [plain(v) for v in obj.tolist()]}
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (set, frozenset)):
        return sorted(plain(v) for v in obj)
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [plain(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "Inf" if f > 0 else "-Inf"
        return f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if obj is None or obj is pd.NA or obj is pd.NaT:
        return None
    if isinstance(obj, (str, int, bool)):
        return obj
    if isinstance(obj, (bytes, Corpus)):
        return None
    return str(obj)


def no_corpus(flow):
    """A PRISMA flow without its corpus, which a fixture cannot hold."""
    return {k: v for k, v in flow.items() if k != "corpus"}


def abs_dims(result):
    """A factorial map with unsigned axes: each tool picks the sign of an axis."""
    terms = result["terms"].copy()
    for col in ("dim1", "dim2"):
        if col in terms:
            terms[col] = terms[col].abs()
    return dict(result, terms=terms)


def tie_free(df):
    """Rows in a full order: pandas' default sort leaves ties in no fixed order."""
    return df.sort_values(list(df.columns), na_position="last", kind="stable").reset_index(drop=True)


def packed(graph):
    """The layout before the discs are pulled apart (`analysis._declutter`)."""
    import networkx as nx
    G = netan._to_networkx(graph)
    for _, _, d in G.edges(data=True):
        d["distance"] = 1.0 / (float(d.get("weight", 1)) or 1e-9)
    comps = sorted((sorted(x) for x in nx.connected_components(G)), key=lambda x: (-len(x), x[0]))
    return netan._pack([netan._mds_component(G, nodes) for nodes in comps])


def packed_vos(graph):
    """The VOS layout before the discs are pulled apart."""
    import networkx as nx
    G = netan._to_networkx(graph)
    comps = sorted((sorted(x) for x in nx.connected_components(G)), key=lambda x: (-len(x), x[0]))
    return netan._pack([netan._vos_component(netan._co_occurrences(graph, nodes), nodes)
                        for nodes in comps])


def mds_starts(graph):
    """The MDS coordinates each component starts from (`analysis._mds_component`)."""
    import networkx as nx
    from bibliominer_analysis.metrics.factorial import _classical_mds
    G = netan._to_networkx(graph)
    for _, _, d in G.edges(data=True):
        d["distance"] = 1.0 / (float(d.get("weight", 1)) or 1e-9)
    out = {}
    for comp in nx.connected_components(G):
        nodes = sorted(comp)
        if len(nodes) < 3:
            continue
        index = {n: i for i, n in enumerate(nodes)}
        D = netan._shortest_paths(G.subgraph(nodes), index)
        coords, _ = _classical_mds((D + D.T) / 2.0, 2)
        out.update({n: [float(coords[i, 0]), float(coords[i, 1])] for n, i in index.items()})
    return out


TOPIC_OPTIONS = {"documents-by-topic": {"topics": ["machine learning", "clustering"]},
                 "topics-per-year": {"topics": {"ML": ["machine learning"], "Nets": ["neural network*"]}}}


def figure_specs(c):
    """name -> the data of each simple figure of the catalogue, "renderer" for
    the figures drawn by a dedicated renderer, the error when there is no data."""
    from bibliominer_analysis.figures.catalog import CATALOG, figure_spec
    out = {}
    for name in CATALOG:
        if name == "conceptual-map":       # axes signed by LAPACK: see the conceptual tests
            continue
        try:
            s = figure_spec(c, name, **TOPIC_OPTIONS.get(name, {}))
        except TypeError:
            out[name] = "renderer"
            continue
        except ValueError as exc:
            out[name] = {"__no_data__": str(exc)}
            continue
        out[name] = {"kind": s.kind, "title": s.title, "x_label": s.x_label, "y_label": s.y_label,
                     "orientation": s.orientation, "x_log": s.x_log, "y_log": s.y_log,
                     "height_in": s.height_in, "categories": s.categories,
                     "series": [{"name": x.name, "values": x.values,
                                 "points": [list(p) for p in x.points] if x.points else None,
                                 "kind": x.kind, "labels": x.labels} for x in s.series]}
    return out


def with_press(c: Corpus, n: int = 4) -> Corpus:
    """The corpus with its first `n` documents in press: no corpus of the
    tests holds any."""
    t = {k: v.copy() for k, v in c.tables().items()}
    t["documents"].loc[t["documents"].index[:n], "stage"] = "Article in Press"
    return Corpus.from_tables(t)


def calls(c: Corpus):
    """name -> the Python call; the R test makes the same call under the same name."""
    f = c.filter
    return {
        "tables": lambda: c.tables(),
        "summary": lambda: c.summary(),
        "n_authors": lambda: c.n_authors(),
        "n_institutions": lambda: c.n_institutions(),
        "filter_years_range": lambda: f(years=(2020, 2022)).summary(),
        "filter_years_list": lambda: f(years=[2019, 2023]).summary(),
        "filter_doc_types": lambda: f(doc_types=["Article"]).summary(),
        "filter_countries": lambda: f(countries=["Morocco"]).summary(),
        "filter_text": lambda: sorted(f(text=["machine learning", "neural network*"])
                                      .documents["eid"]),
        "filter_keywords": lambda: sorted(f(keywords=["transfer learning", "cluster*"])
                                          .documents["eid"]),
        "filter_authors": lambda: sorted(f(authors=["57000000009"]).documents["eid"]),
        "filter_institutions": lambda: sorted(f(institutions=["Royal University of Rabat"])
                                              .documents["eid"]),
        "filter_languages": lambda: f(languages=["English"]).summary(),
        "filter_cities": lambda: sorted(f(cities=["Rabat", "Madrid"]).documents["eid"]),
        "filter_exclude_cities": lambda: sorted(f(exclude={"cities": ["Rabat"]}).documents["eid"]),
        "filter_min_citations": lambda: sorted(f(min_citations=10).documents["eid"]),
        "filter_databases_scopus": lambda: sorted(f(databases=["Scopus"]).documents["eid"]),
        "filter_databases_both": lambda: sorted(
            f(databases=["Scopus and Web of Science"]).documents["eid"]),
        "filter_databases_wos_only": lambda: sorted(
            f(databases=["Web of Science only"]).documents["eid"]),
        "filter_open_access": lambda: sorted(f(open_access=True).documents["eid"]),
        "filter_not_open_access": lambda: sorted(f(open_access=False).documents["eid"]),
        "filter_no_in_press": lambda: sorted(f(in_press=False).documents["eid"]),
        "filter_quartiles": lambda: sorted(f(quartiles=["Q1", "Q2"]).documents["eid"]),
        "filter_exclude": lambda: sorted(f(exclude={"countries": ["Morocco"],
                                                    "doc_types": ["Review"]}).documents["eid"]),
        "filter_exclude_text_languages": lambda: sorted(f(
            exclude={"text": ["neural network*"], "languages": ["French"]}).documents["eid"]),
        "keyword_variants": lambda: c.keyword_variants(),
        "apply_thesaurus": lambda: c.apply_thesaurus({"neural networks": "deep learning"})
                                    .top_keywords(40),
        "without_keywords": lambda: c.without_keywords(["machine learning"]).top_keywords(40),
        "production_by_topic": lambda: c.production_by_topic(
            {"ML": ["machine learning", "transfer learning"], "Nets": ["neural network*"]}),
        "production_by_topic_total": lambda: c.production_by_topic(
            ["machine learning", "clustering"], by_year=False),
        "language_breakdown": lambda: c.language_breakdown(),
        "keywords_set_aside": lambda: c.keywords_set_aside(),
        "documents_without_english_keywords": lambda: c.documents_without_english_keywords(),
        "production_by_year": lambda: c.production_by_year(),
        "production_by_country": lambda: c.production_by_country(),
        "production_by_country_fractional": lambda: c.production_by_country(5, "fractional"),
        "top_sources": lambda: c.top_sources(),
        "top_authors": lambda: c.top_authors(),
        "top_authors_fractional": lambda: c.top_authors(10, "fractional"),
        "top_institutions": lambda: c.top_institutions(),
        "top_institutions_sub": lambda: c.top_institutions(15, "subparent", "fractional"),
        "institutions_over_time": lambda: c.institutions_over_time(),
        "institutions_by_country": lambda: c.institutions_by_country(),
        "org_hierarchy": lambda: c.org_hierarchy(40),
        "top_keywords": lambda: c.top_keywords(),
        "document_types": lambda: c.document_types(),
        "document_languages": lambda: c.document_languages(),
        "cross_table": lambda: c.cross_table(),
        "cross_table_institutions": lambda: c.cross_table("institutions", "keywords", 6, 8),
        "cross_table_sources_countries": lambda: c.cross_table("sources", "countries", 5, 4),
        "specialization": lambda: c.specialization(),
        "specialization_institutions": lambda: c.specialization("institutions", "keywords", 6, 8),
        "specialization_sources": lambda: c.specialization("sources", "countries", 5, 4),
        "collaboration_matrix": lambda: c.collaboration_matrix(),
        "collaboration_matrix_institutions": lambda: c.collaboration_matrix("institutions", 8),
        "compare_groups": lambda: c.compare_groups({"countries": ["Morocco"]},
                                                   {"countries": ["Spain"]}, "keywords", 10),
        "compare_groups_sources": lambda: c.compare_groups(
            {"doc_types": ["Article"], "years": (2014, 2020)}, {"min_citations": 5}, "sources", 5),
        "compare_periods": lambda: c.compare_periods((2015, 2019), (2020, 2024)),
        "compare_periods_authors": lambda: c.compare_periods((2014, 2018), (2019, 2025), "authors", 8),
        "compare_periods_countries": lambda: c.compare_periods((2016, 2020), (2021, 2023), "countries", 5),
        # Impact, overview, growth
        "impact": lambda: c.impact(),
        "authors_impact": lambda: c.authors_impact(),
        "authors_impact_all": lambda: c.authors_impact(None, 2),
        "institutions_impact": lambda: c.institutions_impact(),
        "institutions_impact_sub": lambda: c.institutions_impact(10, "subparent"),
        "top_cited_countries": lambda: c.top_cited_share(),
        "top_cited_authors": lambda: c.top_cited_share("authors", 0.1, None, 3),
        "top_cited_institutions": lambda: c.top_cited_share("institutions", 0.2),
        "top_cited_sources": lambda: c.top_cited_share("sources", 0.1, 10, 1),
        "normalized_citations": lambda: c.normalized_citations(),
        "main_information": lambda: c.main_information(),
        "source_coverage": lambda: c.source_coverage(),
        "most_cited_documents": lambda: c.most_cited_documents(),
        "most_cited_references": lambda: c.most_cited_references(),
        "cagr": lambda: c.cagr(),
        "cagr_last": lambda: c.cagr(last_year=2022),
        "agr": lambda: c.agr(),
        "agr_press": lambda: c.agr(True),
        "rgr": lambda: c.rgr_doubling_time(),
        "growth_summary": lambda: c.growth_summary(),
        "growth_summary_last": lambda: c.growth_summary(last_year=2021),
        "trend_linear": lambda: c.trend_forecast(),
        "trend_exponential": lambda: c.trend_forecast(3, "exponential"),
        "trend_test": lambda: c.trend_test(),
        "trend_test_last": lambda: c.trend_test(last_year=2021),
        "growth_models": lambda: c.growth_models(),
        "cochran": lambda: c.cochran_sample_size(),
        "cochran_97": lambda: c.cochran_sample_size(0.97, 0.03, 0.4),
        # Collaboration, laws, flows
        "collaboration_indicators": lambda: c.collaboration_indicators(),
        "collaboration_over_time": lambda: c.collaboration_over_time(),
        "funders": lambda: c.funders(),
        "funders_all": lambda: c.funders(None),
        "funding_summary": lambda: c.funding_summary(),
        "topic_model": lambda: c.topic_model(),
        "topic_model_title": lambda: c.topic_model(3, "title", 5, 2),
        "authorship_pattern": lambda: c.authorship_pattern(),
        "cai": lambda: c.cai(),
        "cai_3": lambda: c.cai(3),
        "price_law": lambda: c.price_law(),
        "authorship_groups": lambda: c.authorship_groups(),
        "lotka": lambda: c.lotka(),
        "bradford": lambda: c.bradford(),
        "bradford_4": lambda: c.bradford(4),
        "zipf": lambda: c.zipf(),
        "zipf_all": lambda: c.zipf(None),
        "three_fields": lambda: c.three_fields(),
        "three_fields_repeat": lambda: c.three_fields("countries", "keywords", "countries", 5, 2),
        "three_fields_institutions": lambda: c.three_fields("institutions", "authors", "sources"),
        # Networks
        "co_citation": lambda: c.co_citation(),
        "co_citation_small": lambda: c.co_citation(20, 1),
        "co_word": lambda: c.co_word(),
        "co_word_exclude": lambda: c.co_word(30, 1, exclude=["machine learning"]),
        "co_citation_authors": lambda: c.co_citation_authors(),
        "co_authorship": lambda: c.co_authorship(),
        "co_institution": lambda: c.co_institution(),
        "co_institution_sub": lambda: c.co_institution(30, 1, "subparent"),
        "co_country": lambda: c.co_country(),
        "coupling": lambda: c.bibliographic_coupling(),
        "coupling_strength": lambda: c.bibliographic_coupling(30, 1, "link_strength", True),
        "coupling_references": lambda: c.bibliographic_coupling(40, 2, "references"),
        "country_map": lambda: c.country_map(),
        "co_city": lambda: c.co_city(),
        # Corpus profile, local citations, journals, timelines
        "price_index": lambda: c.price_index(),
        "price_index_3": lambda: c.price_index(3),
        "price_index_by_year": lambda: c.price_index_by_year(),
        "reference_age_distribution": lambda: c.reference_age_distribution(),
        "reference_age_distribution_10": lambda: c.reference_age_distribution(10),
        "concentration_authors": lambda: c.concentration(),
        "concentration_sources": lambda: c.concentration("sources"),
        "concentration_summary": lambda: c.concentration_summary(),
        "citation_pairs": lambda: c.citation_pairs(),
        "local_citations": lambda: c.local_citations(),
        "most_local_cited_documents": lambda: c.most_local_cited_documents(),
        "most_local_cited_authors": lambda: c.most_local_cited_authors(),
        "most_local_cited_sources": lambda: c.most_local_cited_sources(),
        "historiograph": lambda: c.historiograph(),
        "sleeping_beauties": lambda: c.sleeping_beauties(),
        "sleeping_beauties_all": lambda: c.sleeping_beauties(None, 2),
        "disruption": lambda: c.disruption(),
        "disruption_all": lambda: c.disruption(None, 1),
        "main_path": lambda: c.main_path(),
        "citation_network_sources": lambda: c.citation_network(),
        "citation_network_documents": lambda: c.citation_network("documents", 30),
        "citation_network_authors": lambda: c.citation_network("authors", 30),
        "citation_network_countries": lambda: c.citation_network("countries"),
        "citation_network_units": lambda: c.citation_network("institutions", 20, 1, "subparent"),
        "self_citation_summary": lambda: c.self_citation_summary(),
        "authors_self_citation": lambda: c.authors_self_citation(),
        "sources_impact": lambda: c.sources_impact(),
        "sources_over_time": lambda: c.sources_over_time(),
        "authors_over_time": lambda: c.authors_over_time(),
        "word_dynamics": lambda: c.word_dynamics(),
        "average_citations_per_year": lambda: c.average_citations_per_year(),
        "reference_spectroscopy": lambda: c.reference_spectroscopy(),
        # SCImago, open access, quality, cities, countries, affiliations
        "scimago_sources": lambda: c.scimago_sources(),
        "quartile_distribution": lambda: c.quartile_distribution(),
        "quartile_over_time": lambda: c.quartile_over_time(),
        "scimago_coverage": lambda: c.scimago_coverage(),
        "subject_areas": lambda: c.subject_areas(),
        "subject_categories": lambda: c.subject_categories(),
        "interdisciplinarity": lambda: c.interdisciplinarity(),
        "journal_open_access": lambda: c.journal_open_access(),
        "access_status": lambda: c.access_status(),
        "access_routes": lambda: c.access_routes(),
        "access_over_time": lambda: c.access_over_time(),
        "access_summary": lambda: c.access_summary(),
        "field_completeness": lambda: c.field_completeness(),
        "table_completeness": lambda: c.table_completeness(),
        "duplicates": lambda: c.duplicates(),
        "anomalies": lambda: c.anomalies(),
        "indicator_readiness": lambda: c.indicator_readiness(),
        "quality_summary": lambda: c.quality_summary(),
        "top_cities": lambda: c.top_cities(),
        "cities_impact": lambda: c.cities_impact(),
        "collaboration_scale": lambda: c.collaboration_scale(),
        "cities_over_time": lambda: c.cities_over_time(),
        "city_hierarchy": lambda: c.city_hierarchy(),
        "first_author_countries": lambda: c.first_author_countries(),
        "corresponding_author_countries": lambda: c.corresponding_author_countries(),
        "countries_impact": lambda: c.countries_impact(),
        "documents_by_affiliation_count": lambda: c.documents_by_affiliation_count(),
        "authors_by_affiliation_count": lambda: c.authors_by_affiliation_count(),
        "affiliation_profile": lambda: c.affiliation_profile(),
        # Network measures
        "normalize_association": lambda: netan.normalize(c.co_word(), 'association'),
        "normalize_jaccard": lambda: netan.normalize(c.co_authorship(), 'jaccard'),
        "normalize_salton": lambda: netan.normalize(c.co_citation(30, 1), 'salton'),
        "normalize_inclusion": lambda: netan.normalize(c.co_country(), 'inclusion'),
        "normalize_equivalence": lambda: netan.normalize(c.co_word(40, 1), 'equivalence'),
        "annotate_co_word": lambda: c.network_metrics(c.co_word()),
        "annotate_co_word_assoc": lambda: c.network_metrics(netan.normalize(c.co_word(80, 1), 'association')),
        "annotate_co_word_res2": lambda: c.network_metrics(c.co_word(80, 1), resolution=2.0),
        "annotate_co_word_leiden": lambda: c.network_metrics(c.co_word(80, 1), algorithm='leiden'),
        "annotate_co_word_walktrap": lambda: c.network_metrics(c.co_word(80, 1), algorithm='walktrap'),
        "annotate_co_word_infomap": lambda: c.network_metrics(c.co_word(80, 1), algorithm='infomap'),
        "annotate_co_authorship_leiden": lambda: c.network_metrics(c.co_authorship(), algorithm='leiden'),
        "network_authors_overlay_citations": lambda: c.network('authors', 30, 1, overlay=True, overlay_score='citations'),
        "network_keywords_overlay_normalized": lambda: c.network('keywords', 30, 1, 'association', overlay=True, overlay_score='normalized_citations'),
        "annotate_co_authorship_walktrap": lambda: c.network_metrics(c.co_authorship(), algorithm='walktrap'),
        "annotate_co_authorship_infomap": lambda: c.network_metrics(c.co_authorship(), algorithm='infomap'),
        "annotate_co_citation_infomap": lambda: c.network_metrics(c.co_citation(60, 1), algorithm='infomap'),
        "annotate_co_authorship": lambda: c.network_metrics(c.co_authorship()),
        "annotate_co_citation": lambda: c.network_metrics(c.co_citation(60, 1)),
        "annotate_institutions": lambda: c.network_metrics(c.co_institution()),
        "annotate_coupling": lambda: c.network_metrics(c.bibliographic_coupling(40, 1)),
        "annotate_citation_network": lambda: c.network_metrics(c.citation_network('documents', 40)),
        "summary_co_word": lambda: Corpus.network_summary(c.network_metrics(c.co_word())),
        "summary_co_authorship": lambda: Corpus.network_summary(c.co_authorship()),
        "summary_co_citation": lambda: Corpus.network_summary(c.network_metrics(c.co_citation(60, 1))),
        "overlay_keywords": lambda: netan.overlay_years(c, 'keywords'),
        "overlay_authors": lambda: netan.overlay_years(c, 'authors'),
        "overlay_institutions": lambda: netan.overlay_years(c, 'institutions', 'subparent'),
        "layout_co_word": lambda: Corpus.network_layout(c.co_word()),
        "layout_co_authorship": lambda: Corpus.network_layout(c.co_authorship()),
        "layout_co_citation": lambda: Corpus.network_layout(c.co_citation(60, 1)),
        "layout_countries": lambda: Corpus.network_layout(c.co_country()),
        "attach_layout_institutions": lambda: Corpus.attach_layout(c.co_institution()),
        "density_co_word": lambda: Corpus.network_density(c.co_word(), size=20),
        "packed_co_word": lambda: packed(c.co_word()),
        "packed_co_authorship": lambda: packed(c.co_authorship()),
        "packed_co_citation": lambda: packed(c.co_citation(60, 1)),
        "packed_countries": lambda: packed(c.co_country()),
        "packed_institutions": lambda: packed(c.co_institution()),
        "packed_vos_co_word": lambda: packed_vos(c.co_word()),
        "packed_vos_co_authorship": lambda: packed_vos(c.co_authorship()),
        "packed_vos_keywords_assoc": lambda: packed_vos(c.network('keywords', 30, 1, 'association')),
        "packed_vos_institutions": lambda: packed_vos(c.co_institution()),
        "layout_vos_co_word": lambda: Corpus.network_layout(c.co_word(), 'vos'),
        "labels_vos_co_word": lambda: Corpus.label_layout(c.co_word(), Corpus.network_layout(c.co_word(), 'vos')),
        "labels_vos_co_authorship": lambda: Corpus.label_layout(c.co_authorship(), Corpus.network_layout(c.co_authorship(), 'vos'), 30, 20),
        "layout_vos_co_authorship": lambda: Corpus.network_layout(c.co_authorship(), 'vos'),
        "mds_co_word": lambda: mds_starts(c.co_word()),
        "mds_co_authorship": lambda: mds_starts(c.co_authorship()),
        "mds_co_citation": lambda: mds_starts(c.co_citation(60, 1)),
        "mds_countries": lambda: mds_starts(c.co_country()),
        "mds_institutions": lambda: mds_starts(c.co_institution()),
        # Text, bursts, PRISMA, themes, views
        "top_terms": lambda: c.top_terms(),
        "top_terms_bigram_title": lambda: c.top_terms('title', 2, 30, 1),
        "top_terms_both_extra": lambda: c.top_terms('both', 1, 40, 2, extra_stopwords=['learning']),
        "text_co_occurrence": lambda: c.text_co_occurrence(),
        "text_trend": lambda: c.text_trend(),
        "text_trend_unigram": lambda: c.text_trend('both', 1, 15, 2),
        "top_terms_rake": lambda: c.top_terms('abstract', 3, 40, 2, method='rake'),
        "top_terms_yake": lambda: c.top_terms('both', 3, 40, 2, method='yake'),
        "text_co_occurrence_rake": lambda: c.text_co_occurrence('abstract', 3, method='rake'),
        "text_trend_yake": lambda: c.text_trend('abstract', 3, method='yake'),
        "bursts_keywords": lambda: c.bursts(),
        "bursts_keywords_loose": lambda: c.bursts('keywords', None, 2, 1.5, 0.5),
        "bursts_references": lambda: c.bursts('references', 20, 2),
        "bursts_terms": lambda: c.bursts('terms', 20, 3, ngram=1),
        "prisma": lambda: no_corpus(c.prisma([('Published after 2022', {'years': (2014, 2022)}), ('Not an article', {'doc_types': ['Article']}), ('Off-topic', list(c.documents['eid'][:2]), 'eligibility')])),
        "prisma_records": lambda: no_corpus(c.prisma([], records={'Scopus': 300, 'Web of Science': 120})),
        "conceptual_ca": lambda: abs_dims(c.conceptual_structure()),
        "conceptual_mds": lambda: abs_dims(c.conceptual_structure('MDS')),
        "conceptual_ca_k4": lambda: abs_dims(c.conceptual_structure('CA', 'author', 30, 2, 4)),
        "conceptual_mca": lambda: abs_dims(c.conceptual_structure('MCA')),
        "topic_dendrogram": lambda: c.topic_dendrogram(),
        "topic_dendrogram_4": lambda: c.topic_dendrogram('author', 25, 2, 4),
        "trend_topics": lambda: c.trend_topics(),
        "trend_topics_per_year": lambda: c.trend_topics(None, 2, 'author', 2),
        "thematic_map": lambda: c.thematic_map(),
        "thematic_map_small": lambda: c.thematic_map(40, 1, exclude=['machine learning'], resolution=1.5),
        "thematic_map_leiden": lambda: c.thematic_map(algorithm='leiden'),
        "thematic_evolution_infomap": lambda: c.thematic_evolution(algorithm='infomap'),
        "document_themes": lambda: c.document_themes(),
        "thematic_profile": lambda: c.thematic_profile(),
        "thematic_profile_authors": lambda: c.thematic_profile('authors', None, 40, 1, resolution=1.5),
        "theme_leaders_walktrap": lambda: c.theme_leaders('sources', 5, 60, 1, algorithm='walktrap'),
        "thematic_profile_countries": lambda: c.thematic_profile('countries', 5, exclude=['machine learning']),
        "theme_leaders": lambda: c.theme_leaders(),
        "theme_timeline": lambda: c.theme_timeline(),
        "theme_timeline_small": lambda: c.theme_timeline(40, 2),
        "theme_leaders_institutions": lambda: c.theme_leaders('institutions', None),
        "keyword_profile": lambda: c.keyword_profile(),
        "keyword_profile_authors": lambda: c.keyword_profile('authors', None, None),
        "thematic_evolution": lambda: c.thematic_evolution(),
        "thematic_evolution_cuts": lambda: c.thematic_evolution(cuts=(2018, 2021), top_n=40, min_weight=1),
        "clustering_by_coupling": lambda: c.clustering_by_coupling(),
        "clustering_by_coupling_global": lambda: c.clustering_by_coupling(60, 1, 'global'),
        "document_list": lambda: tie_free(c.document_list(None)),
        "document_list_title": lambda: c.document_list(30, 'title'),
        "most_normalized_documents": lambda: tie_free(c.most_normalized_documents(None)),
        "network_keywords": lambda: c.network('keywords', 40, 1, 'association', True),
        "network_authors": lambda: c.network(),
        "network_keywords_fractional": lambda: c.network('keywords', 40, 2, counting='fractional'),
        "network_authors_fractional": lambda: c.network('authors', 30, 1, counting='fractional'),
        "network_countries_fractional": lambda: c.network('countries', counting='fractional'),
        "network_references_fractional": lambda: c.network('references', 30, 1, counting='fractional'),
        "network_coupling": lambda: c.network('coupling', 30, 1, overlay=True),
        "network_institutions_sub": lambda: c.network('institutions', 30, 1, 'jaccard', True, level='subparent'),
        "term_network": lambda: c.term_network(),
        "term_network_yake_leiden": lambda: c.term_network('abstract', 3, 40, 2, 2, 'association', method='yake', algorithm='leiden'),
        "citation_graph": lambda: c.citation_graph(),
        "citation_graph_authors": lambda: c.citation_graph('authors', 30),
        "citation_balance": lambda: c.citation_balance(),
        "figure_catalog": lambda: Corpus.figure_catalog()[["name", "title", "page", "section"]],
        "figure_specs": lambda: figure_specs(c),
        # Options read from files and less common arguments
        # (tests/testthat/fixtures/inputs, `tools/make_option_inputs.py`).
        "read_thesaurus_tab": lambda: read_thesaurus(INPUTS / "thesaurus_tab.txt"),
        "read_thesaurus_semicolon": lambda: read_thesaurus(INPUTS / "thesaurus_semicolon.csv"),
        "read_thesaurus_comma": lambda: read_thesaurus(INPUTS / "thesaurus_comma.csv"),
        "thesaurus_file": lambda: c.apply_thesaurus(INPUTS / "thesaurus_tab.txt", rules=())
                                   .top_keywords(40),
        "thesaurus_file_spelling": lambda: c.apply_thesaurus(INPUTS / "thesaurus_comma.csv",
                                                             rules=("spelling",)).top_keywords(40),
        "keyword_variants_spelling": lambda: c.keyword_variants(rules=("spelling",)),
        "keyword_variants_plural": lambda: c.keyword_variants(rules=("plural",)),
        "keyword_variants_acronym": lambda: c.keyword_variants(rules=("acronym",)),
        "document_quartiles_editions": lambda: c.document_quartiles(EDITIONS),
        "document_quartiles_dict": lambda: c.document_quartiles(
            {2019: EDITIONS / "scimagojr_2021.csv"}),
        "quartiles_editions": lambda: c.quartile_distribution(editions=EDITIONS),
        "quartiles_over_time_editions": lambda: c.quartile_over_time(editions=EDITIONS),
        "prisma_function": lambda: no_corpus(c.prisma([
            ("No abstract", lambda k: k.filter(
                eids=list(k.documents.loc[k.documents["abstract"].notna(), "eid"]))),
            ("Published before 2016", {"years": (2016, 2030)})])),
        "cagr_press": lambda: [with_press(c).cagr(), with_press(c).cagr(in_press=True)],
        "rgr_press": lambda: with_press(c).rgr_doubling_time(True),
        "growth_summary_press": lambda: [with_press(c).growth_summary(),
                                         with_press(c).growth_summary(in_press=True)],
        "trend_press": lambda: with_press(c).trend_forecast(in_press=True),
        "filter_combined": lambda: f(years=(2016, 2024), doc_types=["Article", "Review"],
                                     countries=["Morocco", "Spain"],
                                     keywords=["deep*", "machine learning"]).summary(),
        "filter_sources_eids": lambda: sorted(f(
            sources=list(c.documents["source"].dropna().head(1)),
            eids=list(c.documents["eid"].head(60))).documents["eid"]),
        "filter_text_title": lambda: sorted(f(text="learning", text_fields=["title"])
                                            .documents["eid"]),
        "from_tables": lambda: Corpus.from_tables(c.tables()).summary(),
    }


def main(argv):
    check = "--no-check" not in argv
    argv = [a for a in argv if a != "--no-check"]
    source = Path(argv[1]) if len(argv) > 1 else SYNTHETIC
    out = (Path(argv[2]) if len(argv) > 2
           else PACKAGE / "tests" / "testthat" / "fixtures" / "synthetic")
    out.mkdir(parents=True, exist_ok=True)
    raw = reader.read_csv(source)
    try:
        reader.check_cleaned(raw)
        refusal = None
    except reader.NotCleanedError as exc:
        refusal = str(exc)
    (out / "check_cleaned.json").write_text(json.dumps(refusal, ensure_ascii=False),
                                            encoding="utf-8")
    corpus = Corpus.from_csv(source) if check else Corpus.from_dataframe(raw)
    failed = []
    for name, call in calls(corpus).items():
        try:
            value = plain(call())
        except Exception as exc:  # noqa: BLE001 - the R test expects the same error
            value = {"__error__": type(exc).__name__, "message": str(exc)}
            failed.append(name)
        (out / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=None),
                                          encoding="utf-8")
    print(f"{len(calls(corpus))} fixtures written to {out}"
          + (f"; errors: {', '.join(failed)}" if failed else ""))


if __name__ == "__main__":
    main(sys.argv)
