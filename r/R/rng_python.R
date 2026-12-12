# The Mersenne Twister MT19937 seeded with `init_by_array` on the 32-bit
# words of the seed. Louvain shuffles the nodes with it, so the communities,
# the thematic map and its colours do not change between runs or between
# the package's two languages. R's own Mersenne Twister is seeded
# differently.
#
# 32-bit unsigned arithmetic on doubles: every value stays an exact integer
# below 2^53.

TWO16 <- 65536
TWO32 <- 4294967296

u32_xor <- function(a, b) {
  hi <- bitwXor(as.integer(a %/% TWO16), as.integer(b %/% TWO16))
  lo <- bitwXor(as.integer(a %% TWO16), as.integer(b %% TWO16))
  hi * TWO16 + lo
}

u32_and <- function(a, b) {
  hi <- bitwAnd(as.integer(a %/% TWO16), as.integer(b %/% TWO16))
  lo <- bitwAnd(as.integer(a %% TWO16), as.integer(b %% TWO16))
  hi * TWO16 + lo
}

u32_shr <- function(a, k) a %/% 2^k

u32_shl <- function(a, k) (a * 2^k) %% TWO32

# a * b mod 2^32, the product split so that no partial result exceeds 2^53.
u32_mul <- function(a, b) {
  b_hi <- b %/% TWO16
  b_lo <- b %% TWO16
  ((a * b_lo) + ((a * b_hi) %% TWO16) * TWO16) %% TWO32
}

MT_N <- 624
MT_M <- 397
MT_MATRIX_A <- 2567483615   # 0x9908b0df
MT_UPPER <- 2147483648      # 0x80000000
MT_LOWER <- 2147483647      # 0x7fffffff

py_random <- function(seed) {
  key <- abs(seed)
  words <- numeric()
  repeat {
    words <- c(words, key %% TWO32)
    key <- key %/% TWO32
    if (key == 0) break
  }
  mt <- numeric(MT_N)
  mt[1] <- 19650218
  for (i in 2:MT_N) {
    prev <- mt[i - 1]
    mt[i] <- (u32_mul(1812433253, u32_xor(prev, u32_shr(prev, 30))) + (i - 1)) %% TWO32
  }
  i <- 2L
  j <- 1L
  for (k in seq_len(max(MT_N, length(words)))) {
    prev <- mt[i - 1]
    mixed <- u32_xor(mt[i], u32_mul(u32_xor(prev, u32_shr(prev, 30)), 1664525))
    mt[i] <- (mixed + words[j] + (j - 1)) %% TWO32
    i <- i + 1L
    j <- j + 1L
    if (i > MT_N) {
      mt[1] <- mt[MT_N]
      i <- 2L
    }
    if (j > length(words)) j <- 1L
  }
  for (k in seq_len(MT_N - 1)) {
    prev <- mt[i - 1]
    mixed <- u32_xor(mt[i], u32_mul(u32_xor(prev, u32_shr(prev, 30)), 1566083941))
    mt[i] <- (mixed - (i - 1)) %% TWO32
    i <- i + 1L
    if (i > MT_N) {
      mt[1] <- mt[MT_N]
      i <- 2L
    }
  }
  mt[1] <- MT_UPPER
  state <- new.env(parent = emptyenv())
  state$mt <- mt
  state$out <- numeric()
  state$pos <- 1L
  state
}

# One twist of the whole state, then its 624 tempered outputs.
mt_twist <- function(state) {
  mt <- state$mt
  step <- function(cur, nxt, far) {
    y <- u32_and(cur, MT_UPPER) + u32_and(nxt, MT_LOWER)
    u32_xor(u32_xor(far, u32_shr(y, 1)), ifelse(y %% 2 == 1, MT_MATRIX_A, 0))
  }
  a <- 1:(MT_N - MT_M)
  mt[a] <- step(mt[a], mt[a + 1], mt[a + MT_M])
  b <- (MT_N - MT_M + 1):(2 * (MT_N - MT_M))
  mt[b] <- step(mt[b], mt[b + 1], mt[b - (MT_N - MT_M)])
  c <- (2 * (MT_N - MT_M) + 1):(MT_N - 1)
  mt[c] <- step(mt[c], mt[c + 1], mt[c - (MT_N - MT_M)])
  mt[MT_N] <- step(mt[MT_N], mt[1], mt[MT_M])
  state$mt <- mt
  y <- mt
  y <- u32_xor(y, u32_shr(y, 11))
  y <- u32_xor(y, u32_and(u32_shl(y, 7), 2636928640))    # 0x9d2c5680
  y <- u32_xor(y, u32_and(u32_shl(y, 15), 4022730752))   # 0xefc60000
  y <- u32_xor(y, u32_shr(y, 18))
  state$out <- y
  state$pos <- 1L
}

mt_uint32 <- function(state) {
  if (state$pos > length(state$out)) mt_twist(state)
  v <- state$out[state$pos]
  state$pos <- state$pos + 1L
  v
}

# k random bits (k <= 32), and an integer in [0, n) by rejection.
py_randbelow <- function(state, n) {
  k <- floor(log2(n)) + 1
  repeat {
    r <- u32_shr(mt_uint32(state), 32 - k)
    if (r < n) return(r)
  }
}

# Fisher-Yates shuffle with `randbelow`.
py_shuffle <- function(state, x) {
  if (length(x) < 2) return(x)
  for (i in (length(x) - 1):1) {
    j <- py_randbelow(state, i + 1)
    tmp <- x[i + 1]
    x[i + 1] <- x[j + 1]
    x[j + 1] <- tmp
  }
  x
}
