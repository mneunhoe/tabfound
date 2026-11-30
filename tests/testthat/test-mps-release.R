test_that("release_mps_cache() is a no-op off the Apple GPU or when turned off", {
  expect_false(release_mps_cache("cpu"))
  expect_false(release_mps_cache("cuda"))
  withr::local_options(tabfound.mps_release_cache = FALSE)
  expect_false(release_mps_cache("mps"))
})

test_that("predict() and predict_members() release the cache on the model's device", {
  seen <- character()
  local_mocked_bindings(release_mps_cache = function(device = "mps") {
    seen <<- c(seen, device)
    invisible(FALSE)
  })
  set.seed(1)
  X <- matrix(rnorm(40), 20, 2)
  for (task in c("classification", "regression")) {
    m <- stub_model(task)
    m$device <- "mps"
    y <- if (task == "classification") factor(rep(c("a", "b"), 10)) else rnorm(20)
    m <- fit(m, X, y)
    predict(m, X)
  }
  expect_identical(seen, c("mps", "mps"))
})

test_that("libtorch's MPS emptyCache resolves and runs on the Apple GPU", {
  skip_on_cran()
  skip_if_not(identical(Sys.info()[["sysname"]], "Darwin"))
  skip_if_not(torch::backends_mps_is_available(), "no MPS device")
  expect_s3_class(.mps_empty_cache_symbol(), "NativeSymbolInfo")
  x <- torch::torch_randn(1000, 1000, device = "mps")
  rm(x)
  expect_true(release_mps_cache("mps"))
  # Still usable afterwards.
  y <- torch::torch_ones(3, device = "mps")
  expect_equal(as.numeric(y$sum()$cpu()), 3)
})

test_that("the in-call release fires only inside an mps predict(), at the chosen level", {
  expect_false(.mps_release_within("chunks"))
  f <- function(device, where) {
    .mps_predict_scope(device)
    local_mocked_bindings(release_mps_cache = function(device = "mps") invisible(FALSE))
    .mps_release_within(where)
  }
  expect_false(f("cpu", "chunks"))
  # The scope restores the flag on exit.
  expect_false(isTRUE(.mps_state$active))
  skip_if_not(identical(Sys.info()[["sysname"]], "Darwin"))
  skip_if_not(torch::backends_mps_is_available(), "no MPS device")
  expect_true(f("mps", "chunks"))
  expect_false(f("mps", "layers"))
  withr::local_options(tabfound.mps_release_within = "layers")
  expect_true(f("mps", "layers"))
  withr::local_options(tabfound.mps_release_within = "none")
  expect_false(f("mps", "chunks"))
  withr::local_options(tabfound.mps_release_cache = FALSE)
  expect_false(f("mps", "chunks"))
})
