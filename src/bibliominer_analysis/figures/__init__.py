"""Publication figures drawn with matplotlib, reproducible from the data.

`render_figure` is the entry point; the chart type picks the drawing
function.
"""

from .render import FigureError, render_figure
from .world import atlas_name, render_world_map
from .charts import (render_bursts, render_dendrogram, render_density_map, render_heatmap,
                     render_prisma, render_thematic_evolution, render_thematic_map,
                     render_three_fields, render_treemap, render_trend_topics,
                     render_word_cloud)
from .network import render_network

__all__ = ["render_figure", "FigureError", "render_network", "render_world_map",
           "atlas_name", "render_treemap", "render_word_cloud", "render_three_fields",
           "render_thematic_evolution", "render_dendrogram", "render_density_map",
           "render_trend_topics", "render_bursts", "render_prisma", "render_thematic_map",
           "render_heatmap"]
