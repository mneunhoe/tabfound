# Kumo's KV cache in int8: the ICL keys and values quantized per row and
# head, dequantized a layer at a time. Tiny random networks; the effect on
# the released weights is measured outside the tests (NEWS).

skip_if_not_installed("torch")

int8_inputs <- function(n_tr = 40L, n_te = 9L, p = 5L, seed = 4L) {
  torch::torch_manual_seed(seed)
  x <- torch::torch_randn(c(1L, n_tr + n_te, p))
  x[1, 3, 2] <- NaN
  list(x = x, x_tr = x[, 1:n_tr, ], x_te = x[, (n_tr + 1L):(n_tr + n_te), ],
       y = torch::torch_randint(0L, 3L, c(1L, n_tr), dtype = torch::torch_long()),
       mask = c(FALSE, TRUE, rep(FALSE, p - 2L)))
}

test_that("quantizing stores int8 with a scale per row and head, and round-trips closely", {
  net <- tiny_kumo()
  d <- int8_inputs()
  cache <- torch::with_no_grad(net$build_kv_cache(d$x_tr, d$y, d$mask))
  q <- kumo_kv_quantize(cache)
  expect_identical(q$kv_dtype, "int8")
  expect_identical(cache$kv_dtype, "float")
  for (j in seq_along(q$icl_kv)) {
    l <- q$icl_kv[[j]]; f <- cache$icl_kv[[j]]
    expect_true(l$key$dtype == torch::torch_int8())
    expect_true(l$value$dtype == torch::torch_int8())
    expect_identical(dim(l$key_scale), c(dim(f$key)[-length(dim(f$key))], 1L))
    back <- .kumo_kv_dequantize(l, torch::torch_float())
    for (k in c("key", "value")) {
      err <- as.array((back[[k]] - f[[k]])$abs())
      half_step <- as.array(l[[paste0(k, "_scale")]]$expand_as(f[[k]])) / 2
      expect_true(all(err <= half_step * (1 + 1e-5) + 1e-7))
    }
  }
  # Column summaries stay float, and a second call is a no-op.
  expect_identical(q$col_kv, cache$col_kv)
  expect_identical(kumo_kv_quantize(q), q)
  # A float layer passes through untouched.
  expect_identical(.kumo_kv_dequantize(cache$icl_kv[[1]], torch::torch_float()),
                   cache$icl_kv[[1]])
})

test_that("an int8 cache predicts close to the float cache, at a quarter of the ICL bytes", {
  net <- tiny_kumo()
  d <- int8_inputs()
  cache <- torch::with_no_grad(net$build_kv_cache(d$x_tr, d$y, d$mask))
  q <- kumo_kv_quantize(cache)
  a <- torch::with_no_grad(net(d$x_te, NULL, d$mask, kv_cache = cache))
  b <- torch::with_no_grad(net(d$x_te, NULL, d$mask, kv_cache = q))
  expect_false(isTRUE(all.equal(as.array(a), as.array(b), tolerance = 1e-7)))
  expect_lt(max(abs(as.array(a - b))) / max(1, max(abs(as.array(a)))), 0.05)
  ratio <- .tensor_bytes(q$icl_kv) / .tensor_bytes(cache$icl_kv)
  hd <- dim(cache$icl_kv[[1]]$key)[length(dim(cache$icl_kv[[1]]$key))]
  expect_equal(ratio, 1 / 4 + 1 / hd, tolerance = 1e-8)
})

test_that("kv_cache_dtype reaches every cache the predictors build, and survives save and load", {
  CHUNK <- 4L
  mat <- function(n, seed) { set.seed(seed); matrix(stats::rnorm(n * 4L), ncol = 4L) }
  X <- mat(30L, 41L); y <- factor(rep(c("a", "b", "c"), length.out = 30L))
  X_new <- mat(12L, 47L)
  spec <- function(...) kumo_classifier(fake_ctx(tiny_kumo(), config = list(num_classes = 10L)),
                                         n_estimators = 2L, predict_chunk_size = CHUNK, ...)
  f <- spec(); i8 <- spec(kv_cache_dtype = "int8")
  st <- f$fit(X, y)
  # kept caches
  caches <- i8$build_cache(st)
  expect_true(all(vapply(caches, function(c) identical(c$kv_dtype, "int8"), logical(1))))
  plain <- f$predict(st, X_new, type = "prob")
  st8 <- st; st8$kv_caches <- caches
  p8 <- i8$predict(st8, X_new, type = "prob")
  expect_lt(max(abs(p8 - plain)), 0.05)
  # per-call cache (kv_cache = TRUE) gives the same answer as the kept one
  pc <- spec(kv_cache = TRUE, kv_cache_dtype = "int8")
  expect_equal(pc$predict(st, X_new, type = "prob"), p8, tolerance = 1e-6)
  # save and load keep int8
  dir <- withr::local_tempdir()
  w <- .kv_write(caches, dir)
  back <- .kv_read(w$skeleton, file.path(dir, w$file))
  expect_true(back[[1]]$icl_kv[[1]]$key$dtype == torch::torch_int8())
  st8$kv_caches <- back
  expect_equal(i8$predict(st8, X_new, type = "prob"), p8, tolerance = 1e-6)
})

test_that("kv_cache_dtype is checked, and the memory estimate shrinks the cache", {
  expect_error(kumo_classifier(fake_ctx(tiny_kumo(), config = list(num_classes = 10L)),
                               kv_cache_dtype = "fp8"), "float.*int8")
  cfg <- list(cell_channels = 128L, icl_channels = 512L, num_readout_tokens = 4L,
              num_embedding_layers = 4L, num_icl_layers = 12L, num_inducing_points = 128L,
              num_icl_heads = 8L)
  pt <- function(dt) kumo_peak_terms(65536, 1024, 20,
                                     list(n_estimators = 8, kv_cache_kept = TRUE,
                                          kv_cache_dtype = dt), cfg)$persistent
  expect_lt(pt("int8") / pt("float"), 0.35)
  expect_gt(pt("int8") / pt("float"), 0.26)
})
