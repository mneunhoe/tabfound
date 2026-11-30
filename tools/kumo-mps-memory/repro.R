# Memory across repeated Kumo Tabular fits in one R process on "mps".
#
# Usage (from this directory, via run.sh so swap is watched):
#   ./run.sh <logname> <small|large> <none|gc|empty|gc_empty> <cols,cols,...> [n_estimators]
# e.g. ./run.sh small-none small none 19,47,29,57,57,57
#
# Each step builds a regressor, fits 4,145 synthetic rows (45 factor
# columns with 2-30 levels, 12 numeric, target in (0, 1)), predicts the
# mean and 103 quantiles for 2,070 rows, drops the model, optionally runs
# gc() and/or empties torch's MPS cache, and logs the process footprint
# (`footprint -p`, which counts Metal buffers), RSS (which does not), and
# -- if mpsshim.so is built -- the MPS allocator's live and driver bytes.
# SETTLE=<s> re-measures after a pause (Metal frees asynchronously);
# DETAIL=1 prints the top footprint categories; LIB=<dir> puts a library
# first on .libPaths(). Predictions are saved to preds-*.rds for comparison.
#
# Build the optional shim with:
#   L=$(Rscript -e 'cat(system.file("lib", package="torch"))')
#   PKG_LIBS="-L$L -ltorch_cpu -lc10 -Wl,-rpath,$L" R CMD SHLIB mpsshim.cpp
args <- commandArgs(TRUE)
size <- args[1]; between <- args[2]; seq_cols <- as.integer(strsplit(args[3], ",")[[1]])
n_est <- if (length(args) >= 4) as.integer(args[4]) else NULL
S <- Sys.getenv("SCRATCH", ".")
if (nzchar(Sys.getenv("LIB"))) .libPaths(c(Sys.getenv("LIB"), .libPaths()))
suppressPackageStartupMessages({ library(torch); library(tabfound) })
shim <- file.path(S, "mpsshim.so")
if (file.exists(shim)) dyn.load(shim)
mps_mem <- function() if (file.exists(shim)) .Call("mps_mem") else c(NA, NA)
if (nzchar(Sys.getenv("WITHIN"))) options(tabfound.mps_release_within = Sys.getenv("WITHIN"))
mb <- function(x) round(x / 2^20)
footprint <- function() {
  o <- system2("footprint", c("-p", Sys.getpid()), stdout = TRUE, stderr = TRUE)
  l <- grep("Footprint:", o, value = TRUE)[1]
  m <- regmatches(l, regexec("Footprint: ([0-9.]+) (KB|MB|GB)", l))[[1]]
  as.numeric(m[2]) * c(KB = 1/1024, MB = 1, GB = 1024)[[m[3]]]
}
rss <- function() as.numeric(system2("ps", c("-o", "rss=", "-p", Sys.getpid()), stdout = TRUE)) / 1024
swap <- function() { s <- system2("sysctl", "vm.swapusage", stdout = TRUE)
  as.numeric(sub("M", "", regmatches(s, regexpr("used = [0-9.]+M", s)) |> sub(pattern = "used = ", replacement = ""))) }
log <- function(step, p, secs) {
  mm <- mps_mem()
  cat(sprintf("%-8s p=%2d  %5.1fs  footprint=%6.0f MB  rss=%6.0f MB  mps_alloc=%6.0f MB  mps_driver=%6.0f MB  swap=%6.0f MB\n",
              step, p, secs, footprint(), rss(), mb(mm[1]), mb(mm[2]), swap()))
  if (nzchar(Sys.getenv("DETAIL"))) {
    o <- system2("footprint", c("-p", Sys.getpid()), stdout = TRUE, stderr = TRUE)
    i <- grep("Category", o)[1]; cat(paste0("    ", o[(i+2):(i+7)]), sep = "\n")
  }
}
set.seed(1)
n_tr <- 4145; n_te <- 2070; n <- n_tr + n_te
facs <- lapply(1:45, function(j) { k <- sample(2:30, 1)
  factor(sample(letters_k <- paste0("l", seq_len(k)), n, TRUE, prob = runif(k)), levels = letters_k) })
nums <- lapply(1:12, function(j) rnorm(n))
D <- as.data.frame(c(facs, nums)); names(D) <- c(paste0("f", 1:45), paste0("x", 1:12))
# interleave so every prefix has a mix of factors and numerics
ord <- c(rbind(matrix(paste0("f", 1:45)[1:36], 3), paste0("x", 1:12)), paste0("f", 37:45))
D <- D[, ord]
y <- plogis(0.5 * D$x1 - 0.3 * D$x2 + as.integer(D$f1) / 10 + rnorm(n, sd = 0.5))
probs <- seq(0.01, 0.99, length.out = 103)
id <- sprintf("kumo-tabular-%s-regressor", size)
log("start", 0, 0)
out <- list()
for (i in seq_along(seq_cols)) {
  if (swap() > 12000) { cat("swap above 12 GB, stopping\n"); break }
  p <- seq_cols[i]; t0 <- Sys.time()
  X <- D[seq_len(n_tr), seq_len(p), drop = FALSE]; Xt <- D[n_tr + seq_len(n_te), seq_len(p), drop = FALSE]
  cats <- names(X)[vapply(X, is.factor, logical(1))]
  m <- if (is.null(n_est)) tabular_regressor(id, device = "mps", categorical_features = cats) else
    tabular_regressor(id, device = "mps", categorical_features = cats, n_estimators = n_est)
  m <- tabfound::fit(m, X, y[seq_len(n_tr)])
  pr <- predict(m, Xt, type = "mean")
  q <- predict(m, Xt, type = "quantiles", quantiles = probs)
  out[[i]] <- list(p = p, pred = as.numeric(pr), q = unname(as.matrix(q)))
  rm(m, pr, q)
  if (between %in% c("gc", "gc_empty")) invisible(gc(full = TRUE))
  if (between %in% c("empty", "gc_empty")) invisible(.C(getNativeSymbolInfo("_ZNK2at3mps8MPSHooks10emptyCacheEv",
    dyn.load(file.path(torch::torch_install_path(), "lib", "libtorch_cpu.dylib")))))
  log(sprintf("fit%d", i), p, as.numeric(difftime(Sys.time(), t0, units = "secs")))
  if (nzchar(Sys.getenv("SETTLE"))) { Sys.sleep(as.numeric(Sys.getenv("SETTLE"))); log("  settled", p, 0) }
}
saveRDS(out, file.path(S, sprintf("preds-%s-%s-%s.rds", size, between, Sys.getenv("TAG", "base"))))
