# A network as a file: GraphML or GEXF, two open formats. Every node
# keeps its label,
# weight, community, centralities and its position on the package's map;
# every link its weight. GEXF also carries the drawing (positions, sizes,
# community colours).

NETWORK_FORMATS <- c("graphml", "gexf")
GEXF_SCALE <- 500

xml_escape <- function(x) {
  x <- gsub("&", "&amp;", as.character(x), fixed = TRUE)
  x <- gsub("<", "&lt;", x, fixed = TRUE)
  x <- gsub(">", "&gt;", x, fixed = TRUE)
  x <- gsub("\"", "&quot;", x, fixed = TRUE)
  gsub("[\x01-\x08\x0b\x0c\x0e-\x1f]", "", x, perl = TRUE)
}

# The network with communities and positions, those of its figure.
prepared_network <- function(graph) {
  nodes <- graph$nodes
  if (nrow(nodes) && (!"community" %in% names(nodes) || all(is.na(nodes$community)))) graph <- annotate(graph)
  if (nrow(graph$nodes) && !all(c("x", "y") %in% names(graph$nodes))) graph <- attach_layout(graph)
  graph
}

attr_type <- function(v, flavour = "graphml") {
  if (is.logical(v)) return("boolean")
  if (is.integer(v)) return("long")
  if (is.numeric(v)) return("double")
  "string"
}

attr_value <- function(v) {
  if (is.logical(v)) return(ifelse(v, "true", "false"))
  if (is.numeric(v)) return(ifelse(v == round(v) & abs(v) < 1e15, format(v, scientific = FALSE, trim = TRUE),
                                   formatC(v, digits = 17, format = "g")))
  as.character(v)
}

graphml_text <- function(graph, directed) {
  nodes <- graph$nodes
  edges <- graph$edges
  node_cols <- setdiff(names(nodes), "id")
  edge_cols <- setdiff(names(edges), c("source", "target"))
  keys <- c(sprintf("d%d", seq_along(node_cols) - 1), sprintf("d%d", seq_along(edge_cols) + length(node_cols) - 1))
  key_xml <- c(
    vapply(seq_along(node_cols), function(k) sprintf('  <key id="%s" for="node" attr.name="%s" attr.type="%s" />',
                                                     keys[k], node_cols[k], attr_type(nodes[[node_cols[k]]], "graphml")), character(1)),
    vapply(seq_along(edge_cols), function(k) sprintf('  <key id="%s" for="edge" attr.name="%s" attr.type="%s" />',
                                                     keys[length(node_cols) + k], edge_cols[k],
                                                     attr_type(edges[[edge_cols[k]]], "graphml")), character(1)))
  node_xml <- vapply(seq_len(nrow(nodes)), function(i) {
    data <- vapply(seq_along(node_cols), function(k) {
      v <- nodes[[node_cols[k]]][i]
      if (is.na(v)) "" else sprintf('\n      <data key="%s">%s</data>', keys[k], xml_escape(attr_value(v)))
    }, character(1))
    sprintf('    <node id="%s">%s\n    </node>', xml_escape(nodes$id[i]), paste(data, collapse = ""))
  }, character(1))
  edge_xml <- vapply(seq_len(nrow(edges)), function(i) {
    data <- vapply(seq_along(edge_cols), function(k) {
      v <- edges[[edge_cols[k]]][i]
      if (is.na(v)) "" else sprintf('\n      <data key="%s">%s</data>', keys[length(node_cols) + k], xml_escape(attr_value(v)))
    }, character(1))
    sprintf('    <edge source="%s" target="%s">%s\n    </edge>', xml_escape(edges$source[i]),
            xml_escape(edges$target[i]), paste(data, collapse = ""))
  }, character(1))
  # The normalisation of the weights, a graph attribute.
  graph_xml <- character()
  if (!is.null(graph$normalization) && !is.na(graph$normalization)) {
    key <- sprintf("d%d", length(keys))
    key_xml <- c(key_xml, sprintf('  <key id="%s" for="graph" attr.name="normalization" attr.type="string" />', key))
    graph_xml <- sprintf('    <data key="%s">%s</data>', key, xml_escape(graph$normalization))
  }
  paste0("<?xml version='1.0' encoding='utf-8'?>\n",
         '<graphml xmlns="http://graphml.graphdrawing.org/xmlns" ',
         'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" ',
         'xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns ',
         'http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">\n',
         paste(key_xml, collapse = "\n"), "\n",
         sprintf('  <graph edgedefault="%s">\n', if (directed) "directed" else "undirected"),
         paste(c(graph_xml, node_xml, edge_xml), collapse = "\n"), "\n  </graph>\n</graphml>\n")
}

gexf_text <- function(graph, directed) {
  nodes <- graph$nodes
  edges <- graph$edges
  node_cols <- setdiff(names(nodes), c("id", "label"))
  edge_cols <- setdiff(names(edges), c("source", "target", "weight"))
  areas <- node_areas(nodes, "weight")
  pal <- categorical("light")
  com <- if ("community" %in% names(nodes)) nodes$community else rep(NA, nrow(nodes))
  colour <- ifelse(!is.na(com) & com > 0, pal[(com %% length(pal)) + 1], NEUTRAL)
  rgb <- grDevices::col2rgb(colour)
  attrs <- function(cols, table, cls) {
    if (!length(cols)) return("")
    paste0(sprintf('      <attributes mode="static" class="%s">\n', cls),
           paste(sprintf('        <attribute id="%d" title="%s" type="%s" />', seq_along(cols) - 1, cols,
                         vapply(cols, function(c) attr_type(table[[c]], "gexf"), character(1))), collapse = "\n"),
           "\n      </attributes>\n")
  }
  values <- function(cols, table, i) {
    vals <- vapply(seq_along(cols), function(k) {
      v <- table[[cols[k]]][i]
      if (is.na(v)) "" else sprintf('<attvalue for="%d" value="%s" />', k - 1, xml_escape(attr_value(v)))
    }, character(1))
    vals <- vals[nzchar(vals)]
    if (length(vals)) paste0("<attvalues>", paste(vals, collapse = ""), "</attvalues>") else ""
  }
  label <- if ("label" %in% names(nodes)) nodes$label else nodes$id
  node_xml <- vapply(seq_len(nrow(nodes)), function(i) {
    pos <- if (all(c("x", "y") %in% names(nodes))) {
      sprintf('<viz:position x="%s" y="%s" z="0.0" />', attr_value(nodes$x[i] * GEXF_SCALE),
              attr_value(nodes$y[i] * GEXF_SCALE))
    } else ""
    sprintf('        <node id="%s" label="%s">%s<viz:size value="%s" />%s<viz:color r="%d" g="%d" b="%d" a="1.0" /></node>',
            xml_escape(nodes$id[i]), xml_escape(label[i]), values(node_cols, nodes, i),
            attr_value(py_round(sqrt(areas[i]), 2)), pos, rgb[1, i], rgb[2, i], rgb[3, i])
  }, character(1))
  w <- if ("weight" %in% names(edges)) edges$weight else rep(1, nrow(edges))
  edge_xml <- vapply(seq_len(nrow(edges)), function(i) {
    sprintf('        <edge source="%s" target="%s" id="%d" weight="%s">%s</edge>', xml_escape(edges$source[i]),
            xml_escape(edges$target[i]), i - 1, attr_value(w[i]), values(edge_cols, edges, i))
  }, character(1))
  paste0("<?xml version='1.0' encoding='utf-8'?>\n",
         '<gexf xmlns="http://www.gexf.net/1.2draft" xmlns:viz="http://www.gexf.net/1.2draft/viz" ',
         'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" ',
         'xsi:schemaLocation="http://www.gexf.net/1.2draft http://www.gexf.net/1.2draft/gexf.xsd" version="1.2">\n',
         '  <meta><creator>bibliominerAnalysis</creator></meta>\n',
         sprintf('  <graph defaultedgetype="%s" mode="static" name="">\n', if (directed) "directed" else "undirected"),
         attrs(node_cols, nodes, "node"), attrs(edge_cols, edges, "edge"),
         "    <nodes>\n", paste(node_xml, collapse = "\n"), "\n    </nodes>\n",
         "    <edges>\n", paste(edge_xml, collapse = "\n"), "\n    </edges>\n  </graph>\n</gexf>\n")
}

#' Write a network to a file
#'
#' `network_bytes()`: the file's bytes, GraphML or GEXF (with the drawing).
#' `write_network()`: written to `path`, the format from
#' its extension. `export_network()`: the "Network lab" network of a corpus
#' (same options as [network()]) written in one call. The communities and
#' positions of the package's figure are computed when the network does not
#' carry them yet.
#'
#' @param graph A network.
#' @param fmt "graphml" or "gexf".
#' @param directed Write a directed network; by default what the network says.
#' @param path The file.
#' @param corpus A `bibliominer_corpus`.
#' @param unit,top_n,min_weight,normalization,kind,level,resolution,exclude
#'   As for [network()].
#' @return The file's bytes (a raw vector), invisibly when written.
#' @examples
#' corpus <- example_corpus()
#' g <- network(corpus, unit = "countries", top_n = 20)
#' xml <- network_bytes(g, fmt = "graphml")
#' write_network(g, tempfile(fileext = ".gexf"))
#' @export
network_bytes <- function(graph, fmt = "graphml", directed = NULL) {
  fmt <- py_lower(sub("^\\.", "", fmt))
  if (!fmt %in% NETWORK_FORMATS) {
    stop(sprintf("unknown network format '%s': use %s", fmt, paste(NETWORK_FORMATS, collapse = ", ")), call. = FALSE)
  }
  if (is.null(graph$nodes) || !nrow(graph$nodes)) stop("empty network: nothing to write", call. = FALSE)
  if (is.null(directed)) directed <- isTRUE(graph$directed)
  graph <- prepared_network(graph)
  graph$nodes$id <- as.character(graph$nodes$id)
  text <- if (fmt == "gexf") {
    gexf_text(graph, directed)
  } else {
    graphml_text(graph, directed)
  }
  charToRaw(enc2utf8(text))
}

#' @rdname network_bytes
#' @export
write_network <- function(graph, path = NULL, fmt = NULL, directed = NULL) {
  if (is.null(fmt)) fmt <- if (!is.null(path)) tools::file_ext(path) else "graphml"
  data <- network_bytes(graph, fmt, directed)
  if (!is.null(path)) {
    writeBin(data, path)
    return(invisible(data))
  }
  data
}

#' @rdname network_bytes
#' @export
export_network <- function(corpus, path, unit = "keywords", top_n = 50, min_weight = 1,
                           normalization = "none", kind = "author", level = "parent", resolution = 1,
                           exclude = NULL, fmt = NULL) {
  graph <- network(corpus, unit, top_n, min_weight, normalization, kind = kind, level = level,
                   resolution = resolution, exclude = exclude)
  write_network(graph, path, fmt = fmt)
}
