# A ZIP archive written in R: the report
# and its Excel workbooks. `utils::zip` needs an external program, absent on
# most Windows machines; the format is simple enough to write directly.
# Deflated with zlib (`memCompress`), entries dated 1 January 1980: the same
# content gives the same bytes.

le_bytes <- function(value, n) {
  out <- raw(n)
  for (k in seq_len(n)) {
    out[k] <- as.raw(value %% 256)
    value <- value %/% 256
  }
  out
}

crc32_of <- function(data) {
  as.numeric(paste0("0x", digest::digest(data, algo = "crc32", serialize = FALSE)))
}

# Raw deflate: zlib's stream without its 2-byte header and 4-byte checksum.
deflate_raw <- function(data) {
  z <- memCompress(data, type = "gzip")
  z[3:(length(z) - 4)]
}

# A ZIP of `entries`, a named list: path -> raw vector.
zip_bytes <- function(entries) {
  dos_time <- 0
  dos_date <- (1980 - 1980) * 512 + 1 * 32 + 1
  local <- list()
  central <- list()
  offset <- 0
  for (path in names(entries)) {
    data <- entries[[path]]
    if (is.character(data)) data <- charToRaw(enc2utf8(data))
    name <- charToRaw(enc2utf8(path))
    crc <- crc32_of(data)
    packed <- if (length(data)) deflate_raw(data) else raw(0)
    method <- 8
    if (length(packed) >= length(data)) {
      packed <- data
      method <- 0
    }
    flag <- 2048  # file names in UTF-8
    head <- c(as.raw(c(0x50, 0x4b, 0x03, 0x04)), le_bytes(20, 2), le_bytes(flag, 2), le_bytes(method, 2),
              le_bytes(dos_time, 2), le_bytes(dos_date, 2), le_bytes(crc, 4), le_bytes(length(packed), 4),
              le_bytes(length(data), 4), le_bytes(length(name), 2), le_bytes(0, 2), name)
    local[[length(local) + 1L]] <- c(head, packed)
    central[[length(central) + 1L]] <- c(
      as.raw(c(0x50, 0x4b, 0x01, 0x02)), le_bytes(20, 2), le_bytes(20, 2), le_bytes(flag, 2),
      le_bytes(method, 2), le_bytes(dos_time, 2), le_bytes(dos_date, 2), le_bytes(crc, 4),
      le_bytes(length(packed), 4), le_bytes(length(data), 4), le_bytes(length(name), 2), le_bytes(0, 2),
      le_bytes(0, 2), le_bytes(0, 2), le_bytes(0, 2), le_bytes(0, 4), le_bytes(offset, 4), name)
    offset <- offset + length(head) + length(packed)
  }
  directory <- unlist(central)
  end <- c(as.raw(c(0x50, 0x4b, 0x05, 0x06)), le_bytes(0, 2), le_bytes(0, 2), le_bytes(length(entries), 2),
           le_bytes(length(entries), 2), le_bytes(length(directory), 4), le_bytes(offset, 4), le_bytes(0, 2))
  c(unlist(local), directory, end)
}
