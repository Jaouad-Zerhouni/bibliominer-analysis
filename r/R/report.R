# The report: the figures and tables of a study in one ZIP, as the
# interface's "Add to report" basket builds it.
#
#   README.txt                      every file, its title, the filters
#   all_tables.xlsx                 every table, one sheet each
#   1-corpus/figures/<name>.png     300 dpi
#   1-corpus/figures/<name>.svg     vector
#   1-corpus/corpus_tables.xlsx     the section's tables, after a Contents sheet
#   2-actors/...  3-impact/...  4-concepts/...  5-networks/...

REPORT_SECTIONS <- c("Corpus", "Actors", "Impact", "Concepts", "Networks")

slug <- function(text) {
  s <- gsub("[^a-z0-9]+", "-", py_lower(py_strip(as.character(text))))
  s <- gsub("^-+|-+$", "", s)
  ifelse(nzchar(s), s, "item")
}

#' Build a report
#'
#' `new_report()` starts a report; `report_table()`, `report_indicators()`,
#' `report_figure()` and `report_corpus_figure()` add to it and return it, so
#' that they chain with `|>`; `report_save()` writes the ZIP. A figure of the
#' catalogue is filed in its section under its title, in each of the report's
#' formats; an entry computed over a period carries it in its file or sheet
#' name (`period = "2010-2013"`).
#'
#' @param title The report's title, in its README.
#' @param filters The study's filters, copied into the README: a figure
#'   without its scope cannot be cited.
#' @param dpi Resolution of the PNG figures.
#' @param formats The formats of each figure.
#' @param report A report.
#' @param section One of "Corpus", "Actors", "Impact", "Concepts",
#'   "Networks" (another comes after them).
#' @param name The entry's name, its file or sheet name.
#' @param table A data frame, or a named list (one row).
#' @param values Indicators: a named list (nested values are left out).
#' @param definitions Definitions of the indicators.
#' @param figure A [new_figure_spec()], a function `fmt -> raw`, a named list
#'   of already rendered images (`list(png = ..., svg = ...)`) or a raw vector.
#' @param corpus A `bibliominer_corpus`.
#' @param figure_name A name from [figure_catalog()].
#' @param ... Options of the catalogue figure; `period` and `style` come
#'   after them, matched by their full name.
#' @param style Style of the catalogue figure.
#' @param note A note shown in the README.
#' @param entry_title The README title (`name` by default).
#' @param period The entry's period.
#' @param path Where to write the ZIP.
#' @return A report; `report_save()` returns the path, `report_bytes()` the
#'   ZIP's bytes.
#' @examples
#' corpus <- example_corpus()
#' report <- new_report(filters = list(years = "2014-2025")) |>
#'   report_table("Actors", "Top 10 authors", authors_impact(corpus, 10)) |>
#'   report_indicators("Impact", "Collaboration", collaboration_indicators(corpus))
#' zip <- tempfile(fileext = ".zip")
#' report_save(report, zip)
#' @export
new_report <- function(title = "Bibliometric report", filters = list(), dpi = 300,
                       formats = c("png", "svg")) {
  structure(list(title = title, filters = as.list(filters), dpi = as.integer(dpi),
                 formats = formats, items = list()), class = "bibliominer_report")
}

#' @export
print.bibliominer_report <- function(x, ...) {
  cat(sprintf("<report \"%s\": %d entries>\n", x$title, length(x$items)))
  invisible(x)
}

as_table <- function(table) {
  if (is.data.frame(table)) return(as_result(table))
  if (is.list(table) && !is.null(names(table))) {
    return(as.data.frame(lapply(table, function(v) if (is.null(v)) NA else v), stringsAsFactors = FALSE,
                         check.names = FALSE))
  }
  as.data.frame(table, stringsAsFactors = FALSE)
}

#' @rdname new_report
#' @export
report_table <- function(report, section, name, table, note = "", entry_title = "", period = "") {
  report$items[[length(report$items) + 1L]] <- list(type = "table", section = section, name = name,
                                                    frame = as_table(table), note = note,
                                                    title = entry_title, period = period)
  report
}

#' @rdname new_report
#' @export
report_indicators <- function(report, section, name, values, definitions = list(), period = "") {
  if (is.data.frame(values)) return(report_table(report, section, name, values, period = period))
  keep <- vapply(values, function(v) !is.null(v) && !is.list(v) && length(v) == 1, logical(1))
  values <- values[keep]
  rows <- data.frame(indicator = names(values),
                     value = vapply(values, function(v) as.character(v), character(1)),
                     stringsAsFactors = FALSE, row.names = NULL)
  defs <- vapply(names(values), function(k) definitions[[k]] %||% "", character(1), USE.NAMES = FALSE)
  if (any(nzchar(defs))) rows$definition <- defs
  report_table(report, section, name, rows, period = period)
}

image_format <- function(data) {
  head <- data[seq_len(min(64, length(data)))]
  start <- rawToChar(head[head != as.raw(0)])
  start <- sub("^\\s+", "", start)
  if (length(data) >= 4 && identical(data[1:4], as.raw(c(0x89, 0x50, 0x4e, 0x47)))) return("png")
  if (length(data) >= 2 && identical(data[1:2], as.raw(c(0xff, 0xd8)))) return("jpg")
  if (startsWith(start, "%PDF")) return("pdf")
  if (startsWith(start, "<?xml") || startsWith(start, "<svg")) return("svg")
  stop("unknown image format: expected PNG, JPEG, SVG or PDF bytes", call. = FALSE)
}

#' @rdname new_report
#' @export
report_figure <- function(report, section, name, figure, note = "", entry_title = "", period = "") {
  files <- if (inherits(figure, "bibliominer_figure_spec")) {
    figure$dpi <- max(as.integer(figure$dpi), report$dpi)
    stats::setNames(lapply(report$formats, function(f) render_figure(figure, fmt = f)), report$formats)
  } else if (is.function(figure)) {
    stats::setNames(lapply(report$formats, figure), report$formats)
  } else if (is.list(figure)) {
    stats::setNames(figure, py_lower(sub("^\\.", "", names(figure))))
  } else {
    stats::setNames(list(figure), image_format(figure))
  }
  if (!length(files)) stop(sprintf("'%s': no image to file", name), call. = FALSE)
  report$items[[length(report$items) + 1L]] <- list(type = "figure", section = section, name = name,
                                                    files = files, note = note, title = entry_title,
                                                    period = period)
  report
}

#' @rdname new_report
#' @export
report_corpus_figure <- function(report, corpus, figure_name, ..., period = "", style = NULL) {
  e <- figure_entry(figure_name)
  options <- list(...)
  draw <- function(fmt) do.call(figure, c(list(corpus, e$name, fmt = fmt, dpi = report$dpi, style = style), options))
  section <- PAGE_SECTION[[e$page]] %||% "Other"
  report_figure(report, section, e$name, draw, entry_title = e$title, period = period)
}

report_readme <- function(report, index) {
  when <- format(Sys.time(), "%Y-%m-%d %H:%M")
  lines <- c(report$title, strrep("=", nchar(report$title)), "",
             sprintf("Generated by bibliominerAnalysis %s on %s.", utils::packageVersion("bibliominerAnalysis"), when))
  f <- report$filters
  f <- f[vapply(f, function(v) !is.null(v) && length(v) && !all(v == ""), logical(1))]
  lines <- c(lines, if (length(report$filters)) {
    paste0("Filters: ", paste(sprintf("%s: %s", names(f), vapply(f, function(v) paste(v, collapse = ", "), character(1))),
                              collapse = "; "))
  } else {
    "Filters: none (the whole corpus)."
  })
  lines <- c(lines, "",
             sprintf(paste0("Figures: PNG at %d dpi (print quality) and SVG (vector: scales without loss, ",
                            "editable in Inkscape or Illustrator)."), report$dpi),
             paste0("Tables: Excel (.xlsx), one workbook per folder (its first sheet, Contents, lists the ",
                    "tables); all_tables.xlsx holds every table, one sheet each."), "")
  folder <- ""
  for (row in index) {
    top <- sub("/.*$", "", row$path)
    if (top != folder) {
      folder <- top
      lines <- c(lines, "", paste0(folder, "/"))
    }
    rest <- sub("^[^/]*/", "", row$path)
    lines <- c(lines, paste0("  ", formatC(rest, width = -48), " ", row$title,
                             if (nzchar(row$note)) sprintf(" (%s)", row$note) else ""))
  }
  paste0(paste(lines, collapse = "\n"), "\n")
}

#' @rdname new_report
#' @export
report_bytes <- function(report) {
  items <- report$items
  if (!length(items)) stop("the report is empty: add a table or a figure first", call. = FALSE)
  sections <- vapply(items, `[[`, character(1), "section")
  order_ <- c(REPORT_SECTIONS, setdiff(unique(sections), REPORT_SECTIONS))
  folders <- stats::setNames(sprintf("%d-%s", seq_along(order_), slug(order_)), order_)
  items <- items[py_order(match(sections, order_))]
  used <- character()
  index <- list()
  entries <- list()
  sheets <- list()
  section_sheets <- list()
  taken <- list()
  for (item in items) {
    base <- folders[[item$section]]
    shown <- if (nzchar(item$title)) item$title else item$name
    listed <- if (nzchar(item$period)) paste0(shown, ", ", item$period) else shown
    if (item$type == "table") {
      label <- if (nzchar(item$period)) sprintf("%s (%s)", shown, item$period) else shown
      if (is.null(taken[[item$section]])) {
        taken[[item$section]] <- new.env(parent = emptyenv())
        taken[[item$section]]$names <- "contents"
      }
      sheet <- sheet_name(py_strip(paste(shown, item$period)), taken[[item$section]])
      section_sheets[[item$section]] <- c(section_sheets[[item$section]],
                                          list(list(sheet = sheet, title = shown, period = item$period,
                                                    note = item$note, frame = item$frame)))
      sheets[[paste0(item$section, " - ", label)]] <- item$frame
      book <- paste0(gsub("-", "_", slug(item$section)), "_tables.xlsx")
      index[[length(index) + 1L]] <- list(path = sprintf("%s/%s > %s", base, book, sheet), title = listed,
                                          note = item$note)
    } else {
      stem <- paste0(base, "/figures/", if (nzchar(py_strip(item$period))) paste0(slug(item$name), "_", slug(item$period)) else slug(item$name))
      candidate <- stem
      n <- 2
      while (paste0(candidate, ".fig") %in% used) {
        candidate <- sprintf("%s-%d", stem, n)
        n <- n + 1
      }
      used <- c(used, paste0(candidate, ".fig"))
      for (ext in names(item$files)) {
        entries[[paste0(candidate, ".", ext)]] <- item$files[[ext]]
        used <- c(used, paste0(candidate, ".", ext))
      }
      exts <- py_sort(names(item$files))
      index[[length(index) + 1L]] <- list(path = if (length(exts) > 1) sprintf("%s.{%s}", candidate, paste(exts, collapse = ", "))
                                          else paste0(candidate, ".", exts), title = listed, note = item$note)
    }
  }
  for (section in names(section_sheets)) {
    rows <- section_sheets[[section]]
    contents <- data.frame(sheet = vapply(rows, `[[`, character(1), "sheet"),
                           table = vapply(rows, `[[`, character(1), "title"),
                           period = vapply(rows, `[[`, character(1), "period"),
                           filters = vapply(rows, `[[`, character(1), "note"),
                           rows = vapply(rows, function(r) nrow(r$frame), integer(1)), stringsAsFactors = FALSE)
    book <- c(list(Contents = contents), stats::setNames(lapply(rows, `[[`, "frame"), vapply(rows, `[[`, character(1), "sheet")))
    entries[[sprintf("%s/%s_tables.xlsx", folders[[section]], gsub("-", "_", slug(section)))]] <- write_workbook(book)
  }
  all <- list("README.txt" = charToRaw(enc2utf8(report_readme(report, index))))
  if (length(sheets)) all[["all_tables.xlsx"]] <- write_workbook(sheets)
  zip_bytes(c(all, entries))
}

#' @rdname new_report
#' @export
report_save <- function(report, path) {
  writeBin(report_bytes(report), path)
  invisible(path)
}
