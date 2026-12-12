# A seeded PCG64 generator (SeedSequence seeding, XSL-RR output), with
# bounded integers (Lemire's method) and weighted choice. It draws the
# k-means++ centres of the conceptual structure, so that the groups do not
# change between runs or between the package's two languages.
#
# 128-bit arithmetic on vectors of eight 16-bit limbs, least significant first.

hex_limbs <- function(hex, n_limbs) {
  hex <- formatC(hex, width = n_limbs * 4, flag = "0")
  starts <- seq(nchar(hex) - 3, 1, by = -4)
  vapply(starts, function(s) strtoi(substr(hex, s, s + 3), 16L), numeric(1))
}

limbs_carry <- function(r, n) {
  carry <- 0
  for (k in seq_len(n)) {
    v <- r[k] + carry
    carry <- v %/% TWO16
    r[k] <- v %% TWO16
  }
  r[seq_len(n)]
}

u128_mul <- function(a, b) {
  r <- numeric(8)
  for (i in 1:8) {
    if (a[i] == 0) next
    j <- 1:(9 - i)
    r[i + j - 1] <- r[i + j - 1] + a[i] * b[j]
  }
  limbs_carry(r, 8)
}

u128_add <- function(a, b) limbs_carry(a + b, 8)

u32_to_limbs <- function(x) c(x %% TWO16, x %/% TWO16)

PCG_MULT <- hex_limbs("2360ED051FC65DA44385DF649FCCF645", 8)

limbs_to_bits <- function(l) as.integer(unlist(lapply(l, function(v) as.integer(intToBits(v))[1:16])))

bits_to_limbs <- function(bits) {
  vapply(0:(length(bits) / 16 - 1), function(k) sum(bits[k * 16 + 1:16] * 2^(0:15)), numeric(1))
}

pcg_step <- function(g) g$state <- u128_add(u128_mul(g$state, PCG_MULT), g$inc)

# XSL-RR: the two halves of the state xored, rotated right by the top six bits.
pcg_output <- function(state) {
  lo <- state[1:4]
  hi <- state[5:8]
  x <- bitwXor(as.integer(hi), as.integer(lo))
  rot <- hi[4] %/% 1024
  bits <- limbs_to_bits(x)
  if (rot > 0) bits <- c(bits[(rot + 1):64], bits[1:rot])
  bits_to_limbs(bits)
}

# SeedSequence hashing, 32-bit words.
SEED_INIT_A <- as.numeric("0x43b0d7e5")
SEED_MULT_A <- as.numeric("0x931e8875")
SEED_INIT_B <- as.numeric("0x8b51f9dd")
SEED_MULT_B <- as.numeric("0x58f38ded")
SEED_MIX_L <- as.numeric("0xca01f9dd")
SEED_MIX_R <- as.numeric("0x4973f715")

np_default_rng <- function(seed) {
  entropy <- numeric()
  key <- abs(seed)
  repeat {
    entropy <- c(entropy, key %% TWO32)
    key <- key %/% TWO32
    if (key == 0) break
  }
  h <- SEED_INIT_A
  hashmix <- function(value) {
    value <- u32_xor(value, h)
    h <<- u32_mul(h, SEED_MULT_A)
    value <- u32_mul(value, h)
    u32_xor(value, u32_shr(value, 16))
  }
  mix <- function(x, y) {
    r <- (u32_mul(SEED_MIX_L, x) - u32_mul(SEED_MIX_R, y)) %% TWO32
    u32_xor(r, u32_shr(r, 16))
  }
  pool <- numeric(4)
  for (i in 1:4) pool[i] <- hashmix(if (i <= length(entropy)) entropy[i] else 0)
  for (src in 1:4) for (dst in 1:4) if (src != dst) pool[dst] <- mix(pool[dst], hashmix(pool[src]))
  if (length(entropy) > 4) {
    for (src in 5:length(entropy)) for (dst in 1:4) pool[dst] <- mix(pool[dst], hashmix(entropy[src]))
  }
  hb <- SEED_INIT_B
  words <- numeric(8)
  for (i in 1:8) {
    v <- u32_xor(pool[(i - 1) %% 4 + 1], hb)
    hb <- u32_mul(hb, SEED_MULT_B)
    v <- u32_mul(v, hb)
    words[i] <- u32_xor(v, u32_shr(v, 16))
  }
  # Four 64-bit words (little-endian pairs); PCG64 takes (w0 << 64 | w1) as
  # the state and (w2 << 64 | w3) as the increment.
  u64 <- lapply(0:3, function(k) c(u32_to_limbs(words[2 * k + 1]), u32_to_limbs(words[2 * k + 2])))
  initstate <- c(u64[[2]], u64[[1]])
  initseq <- c(u64[[4]], u64[[3]])
  g <- new.env(parent = emptyenv())
  g$inc <- limbs_carry(u128_add(initseq, initseq) + c(1, numeric(7)), 8)
  g$state <- numeric(8)
  pcg_step(g)
  g$state <- u128_add(g$state, initstate)
  pcg_step(g)
  g$cached <- NULL
  g
}

np_next64 <- function(g) {
  pcg_step(g)
  pcg_output(g$state)
}

np_next32 <- function(g) {
  if (!is.null(g$cached)) {
    v <- g$cached
    g$cached <- NULL
    return(v)
  }
  x <- np_next64(g)
  g$cached <- x[3] + x[4] * TWO16
  x[1] + x[2] * TWO16
}

# A uniform double in [0, 1) from 53 random bits.
np_random <- function(g) {
  x <- np_next64(g)
  value <- (x[1] + x[2] * TWO16) %/% 2048 + x[3] * 2^21 + x[4] * 2^37
  value / 9007199254740992
}

# An integer in [0, n), Lemire's bounded method.
np_integers <- function(g, n) {
  rng <- n - 1
  if (rng == 0) return(0)
  excl <- rng + 1
  m <- np_next32(g) * excl
  leftover <- m %% TWO32
  if (leftover < excl) {
    threshold <- (TWO32 - 1 - rng) %% excl
    while (leftover < threshold) {
      m <- np_next32(g) * excl
      leftover <- m %% TWO32
    }
  }
  m %/% TWO32
}

# A weighted choice in [0, n): the cumulative distribution searched with one
# uniform draw.
np_choice <- function(g, probs) {
  cdf <- numeric(length(probs))
  s <- 0
  for (k in seq_along(probs)) {
    s <- s + probs[k]
    cdf[k] <- s
  }
  cdf <- cdf / cdf[length(cdf)]
  sum(cdf <= np_random(g))
}
