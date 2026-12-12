"""Bibliometric analysis of a corpus cleaned with Bibliominer."""

# Before the imports: `report` copies the version into the report's README.
__version__ = "0.2.0"

from .model.corpus import Corpus  # noqa: E402
from .report import Report  # noqa: E402
from .io.reader import NotCleanedError  # noqa: E402
from .metrics.scimago import install_scimago  # noqa: E402
from .example import example_corpus, example_path  # noqa: E402

# The functions that work on plain values rather than on a corpus, the same set as the R
# package exports.
from .metrics.impact import e_index, g_index, h_index, i10_index, m_index  # noqa: E402
from .metrics.concentration import gini, lorenz  # noqa: E402
from .metrics.laws import kolmogorov_smirnov  # noqa: E402
from .metrics.scimago import load_scimago, normalize_issn  # noqa: E402
from .metrics.prisma import prisma_table  # noqa: E402
from .metrics.text import STOPWORDS  # noqa: E402
from .io.thesaurus import read_thesaurus, term_key  # noqa: E402
from .io.countries import atlas_name  # noqa: E402
from .networks.analysis import annotate, density_grid, overlay_values, overlay_years  # noqa: E402
from .networks.export import network_bytes, write_network  # noqa: E402
from .report import table_workbook  # noqa: E402

__all__ = ["Corpus", "NotCleanedError", "Report", "example_corpus", "example_path",
           "install_scimago", "__version__",
           "h_index", "g_index", "e_index", "m_index", "i10_index", "gini", "lorenz",
           "kolmogorov_smirnov", "load_scimago", "normalize_issn", "prisma_table", "STOPWORDS",
           "read_thesaurus", "term_key", "atlas_name", "annotate", "density_grid",
           "overlay_values", "overlay_years", "network_bytes", "write_network",
           "table_workbook"]
