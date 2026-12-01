# tabfound sets a ceiling for torch's MPS allocator when it loads, so a
# forward's uncollected temporaries cannot grow past the machine's memory.

test_that("the MPS watermark is set only where nothing set one", {
  skip_on_os(c("windows", "linux", "solaris"))
  withr::local_envvar(PYTORCH_MPS_HIGH_WATERMARK_RATIO = NA,
                      PYTORCH_MPS_LOW_WATERMARK_RATIO = NA)
  withr::local_options(tabfound.mps_high_watermark = NULL)
  expect_true(.mps_set_watermark())
  expect_identical(Sys.getenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO"), "0.6")
  expect_identical(Sys.getenv("PYTORCH_MPS_LOW_WATERMARK_RATIO"), "0.48")
  # A value already in the environment is the user's: left alone.
  Sys.setenv(PYTORCH_MPS_HIGH_WATERMARK_RATIO = "0.9")
  expect_false(.mps_set_watermark())
  expect_identical(Sys.getenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO"), "0.9")
})

test_that("the MPS watermark follows the option, and FALSE turns it off", {
  skip_on_os(c("windows", "linux", "solaris"))
  withr::local_envvar(PYTORCH_MPS_HIGH_WATERMARK_RATIO = NA,
                      PYTORCH_MPS_LOW_WATERMARK_RATIO = NA)
  withr::with_options(list(tabfound.mps_high_watermark = FALSE), {
    expect_false(.mps_set_watermark())
    expect_identical(Sys.getenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO"), "")
  })
  withr::with_options(list(tabfound.mps_high_watermark = 0.4), {
    expect_true(.mps_set_watermark())
    expect_identical(Sys.getenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO"), "0.4")
    expect_identical(Sys.getenv("PYTORCH_MPS_LOW_WATERMARK_RATIO"), "0.32")
  })
})
