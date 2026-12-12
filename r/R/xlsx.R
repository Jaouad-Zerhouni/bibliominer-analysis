# An Excel workbook (.xlsx) written without any dependency: a
# ZIP of a few XML parts, sheets with a bold frozen header row and readable
# column widths. Deterministic: two exports of the same tables give the same
# bytes.

XLSX_MAIN <- "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
XLSX_REL <- "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
XLSX_PKG <- "http://schemas.openxmlformats.org/package/2006/relationships"
XLSX_HEAD <- '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
# The characters XML 1.0 cannot carry (an ICU pattern).
XLSX_ILLEGAL <- "[\\x{01}-\\x{08}\\x{0b}\\x{0c}\\x{0e}-\\x{1f}\\x{fffe}\\x{ffff}]"

# A valid and unique sheet name: at most 31 characters, without []:*?/\,
# never the same twice (Excel ignores case). `taken` is an environment.
sheet_name <- function(name, taken) {
  base <- stringi::stri_replace_all_regex(as.character(name), XLSX_ILLEGAL, "")
  base <- py_strip(stringi::stri_replace_all_regex(base, "[\\[\\]:*?/\\\\]", " "))
  base <- gsub("^'+|'+$", "", base)
  if (!nzchar(base)) base <- "Sheet"
  base <- substr(base, 1, 31)
  candidate <- base
  n <- 2
  while (py_lower(candidate) %in% taken$names) {
    suffix <- sprintf(" (%d)", n)
    candidate <- paste0(substr(base, 1, 31 - nchar(suffix)), suffix)
    n <- n + 1
  }
  taken$names <- c(taken$names, py_lower(candidate))
  candidate
}

column_letters <- function(index) {
  letters_ <- ""
  index <- index + 1
  while (index > 0) {
    rest <- (index - 1) %% 26
    index <- (index - 1) %/% 26
    letters_ <- paste0(LETTERS[rest + 1], letters_)
  }
  letters_
}

xlsx_cell <- function(ref, value, style = 0) {
  if (is.null(value) || length(value) != 1 || is.na(value)) return("")
  s <- if (style) sprintf(' s="%d"', style) else ""
  if (is.logical(value)) return(sprintf('<c r="%s" t="b"%s><v>%d</v></c>', ref, s, as.integer(value)))
  if (is.numeric(value)) {
    if (is.infinite(value)) {
      value <- if (value > 0) "inf" else "-inf"
    } else {
      text <- if (value == round(value) && abs(value) < 1e15) format(value, scientific = FALSE, trim = TRUE) else
        formatC(value, digits = 17, format = "g")
      return(sprintf('<c r="%s"%s><v>%s</v></c>', ref, s, text))
    }
  }
  text <- substr(stringi::stri_replace_all_regex(as.character(value), XLSX_ILLEGAL, ""), 1, 32767)
  sprintf('<c r="%s" t="inlineStr"%s><is><t xml:space="preserve">%s</t></is></c>', ref, s,
          gsub("\"", "\"", xml_escape(text), fixed = TRUE))
}

sheet_xml <- function(frame) {
  frame <- as.data.frame(frame, stringsAsFactors = FALSE)
  columns <- names(frame)
  widths <- vapply(seq_along(columns), function(k) {
    v <- c(columns[k], utils::head(as.character(frame[[k]]), 500))
    v <- v[!is.na(v)]
    min(max(max(nchar(v), 0) + 2, 8), 60)
  }, numeric(1))
  out <- c(XLSX_HEAD, sprintf('<worksheet xmlns="%s">', XLSX_MAIN),
           paste0('<sheetViews><sheetView workbookViewId="0">',
                  '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>',
                  '</sheetView></sheetViews>'))
  if (length(columns)) {
    out <- c(out, paste0("<cols>", paste(sprintf('<col min="%d" max="%d" width="%s" customWidth="1"/>',
                                                 seq_along(columns), seq_along(columns),
                                                 format(widths, nsmall = 1, trim = TRUE)), collapse = ""), "</cols>"))
  }
  letters_ <- vapply(seq_along(columns) - 1, column_letters, character(1))
  out <- c(out, "<sheetData>",
           paste0('<row r="1">', paste(vapply(seq_along(columns), function(k) {
             xlsx_cell(paste0(letters_[k], 1), columns[k], 1)
           }, character(1)), collapse = ""), "</row>"))
  for (r in seq_len(nrow(frame))) {
    cells <- vapply(seq_along(columns), function(k) {
      v <- frame[[k]][r]
      if (is.factor(v)) v <- as.character(v)
      if (is.list(v)) v <- if (length(v[[1]]) == 1) v[[1]] else NA
      xlsx_cell(paste0(letters_[k], r + 1), v)
    }, character(1))
    out <- c(out, sprintf('<row r="%d">%s</row>', r + 1, paste(cells, collapse = "")))
  }
  paste(c(out, "</sheetData></worksheet>"), collapse = "")
}

XLSX_STYLES <- paste0(
  XLSX_HEAD, '<styleSheet xmlns="', XLSX_MAIN, '">',
  '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>',
  '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>',
  '<fills count="2"><fill><patternFill patternType="none"/></fill>',
  '<fill><patternFill patternType="gray125"/></fill></fills>',
  '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>',
  '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>',
  '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>',
  '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/></cellXfs>',
  '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>',
  '</styleSheet>')

#' Write an Excel workbook
#'
#' A workbook with one sheet per table, a bold frozen header row and readable
#' column widths, written by the package itself: no extra dependency.
#' `table_workbook()` is the interface's Excel export of a single table.
#'
#' @param sheets A named list of data frames, one sheet each, in order.
#' @param path Where to write the workbook; `NULL` to only return its bytes.
#' @param table A data frame.
#' @param name The sheet name.
#' @return The workbook's bytes (a raw vector), invisibly when written.
#' @examples
#' corpus <- example_corpus()
#' path <- tempfile(fileext = ".xlsx")
#' write_workbook(list(Years = production_by_year(corpus),
#'                     Countries = production_by_country(corpus, n = 10)), path)
#' @export
write_workbook <- function(sheets, path = NULL) {
  if (!length(sheets)) sheets <- list(Sheet = data.frame())
  taken <- new.env(parent = emptyenv())
  taken$names <- character()
  if (is.null(names(sheets))) names(sheets) <- paste("Sheet", seq_along(sheets))
  named <- vapply(names(sheets), sheet_name, character(1), taken = taken, USE.NAMES = FALSE)
  k <- seq_along(named)
  content_types <- paste0(
    XLSX_HEAD, '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
    '<Default Extension="xml" ContentType="application/xml"/>',
    '<Override PartName="/xl/workbook.xml" ContentType="application/',
    'vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
    '<Override PartName="/xl/styles.xml" ContentType="application/',
    'vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
    paste(sprintf(paste0('<Override PartName="/xl/worksheets/sheet%d.xml" ContentType="application/',
                         'vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'), k), collapse = ""),
    "</Types>")
  root_rels <- paste0(XLSX_HEAD, '<Relationships xmlns="', XLSX_PKG, '">',
                      '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/',
                      '2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
  workbook <- paste0(XLSX_HEAD, '<workbook xmlns="', XLSX_MAIN, '" xmlns:r="', XLSX_REL, '"><sheets>',
                     paste(sprintf('<sheet name="%s" sheetId="%d" r:id="rId%d"/>', xml_escape(named), k, k),
                           collapse = ""), "</sheets></workbook>")
  workbook_rels <- paste0(XLSX_HEAD, '<Relationships xmlns="', XLSX_PKG, '">',
                          paste(sprintf(paste0('<Relationship Id="rId%d" Type="http://schemas.openxmlformats.org/',
                                               'officeDocument/2006/relationships/worksheet" Target="worksheets/sheet%d.xml"/>'),
                                        k, k), collapse = ""),
                          sprintf(paste0('<Relationship Id="rId%d" Type="http://schemas.openxmlformats.org/',
                                         'officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>'),
                                  length(named) + 1))
  parts <- list("[Content_Types].xml" = content_types, "_rels/.rels" = root_rels,
                "xl/workbook.xml" = workbook, "xl/_rels/workbook.xml.rels" = workbook_rels,
                "xl/styles.xml" = XLSX_STYLES)
  for (i in k) parts[[sprintf("xl/worksheets/sheet%d.xml", i)]] <- sheet_xml(sheets[[i]])
  data <- zip_bytes(parts)
  if (!is.null(path)) {
    writeBin(data, path)
    return(invisible(data))
  }
  data
}

#' @rdname write_workbook
#' @export
table_workbook <- function(table, name = "Table", path = NULL) {
  write_workbook(stats::setNames(list(as.data.frame(table)), if (nzchar(name)) name else "Table"), path)
}
