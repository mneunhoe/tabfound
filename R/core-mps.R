# Apple GPU ("mps") memory: hand torch's cached buffers back after a call.
#
# torch's MPS allocator keeps every buffer a call frees, in pools by size,
# for the next call to reuse. It lets go of them only when the process
# nears its high-water mark -- 1.4 to 1.7 times Metal's recommended working
# set, which on a 48 GB Mac is well past the memory there is. A table of a
# new shape needs buffers of new sizes, so each one adds a pool: measured
# on Kumo small (8 members, 4,145 context and 2,070 query rows), the
# process footprint went 11 -> 20 -> 20 -> 29 GB over 19, 47, 29 and 57
# columns while live tensors stayed under 1 GB, and stayed at 29 GB while
# the 57-column shape repeated. With Kumo large the same sequence filled
# swap. None of this shows in the resident set size `ps` or
# `/usr/bin/time` report; it is "Owned physical footprint (unmapped)
# (graphics)" in `footprint -p <pid>`.
#
# R torch (0.17) binds no `empty_cache()` for MPS, but libtorch exports
# `at::mps::MPSHooks::emptyCache() const`, whose body is
# `getIMPSAllocator()->emptyCache()` and never reads `this`. So `.C()` can
# call it with no compiled code of ours. A full collection first frees the
# R wrappers of the call's dead tensors, or their buffers would still be
# in use and stay. With both after every call the footprint returns to
# about 2 GB once Metal finishes releasing, call after call, and the
# calls take no longer.
#
# Within a call, the same cache fills with the buffers each member and
# each chunk of query rows frees. So while a `predict()` on "mps" runs,
# the collection `collect_between_chunks()` already makes between members
# and chunks is followed by an `emptyCache()` too. On Kumo large (8
# members, 4,145 x 57 context, 2,070 query rows) the call's peak footprint
# fell from 36.4 to 29.8 GB, for about 7% more time on a single call and
# none measurable over a run. What remains matches the estimator's
# transient (18.3 GB, the row interaction) plus weights and baseline, so
# it is working set, not cache. Emptying after every between-layer
# collection as well (`tabfound.mps_release_within = "layers"`) went only
# to 29.0 GB and took 55% longer, so it is not the default. Predictions
# are bit-identical at every level.
#
# `options(tabfound.mps_release_cache = FALSE)` turns all of it off;
# `tabfound.mps_release_within` is "chunks" (default), "layers" or "none".

.mps_state <- new.env(parent = emptyenv())

# The NativeSymbolInfo for MPSHooks::emptyCache, or NULL where there is
# none (not macOS, no libtorch found, symbol renamed). Looked up once.
# @keywords internal
.mps_empty_cache_symbol <- function() {
  if (!is.null(.mps_state$looked_up)) return(.mps_state$symbol)
  .mps_state$looked_up <- TRUE
  .mps_state$symbol <- tryCatch({
    if (!identical(Sys.info()[["sysname"]], "Darwin")) stop("not macOS")
    lib <- file.path(torch::torch_install_path(), "lib", "libtorch_cpu.dylib")
    if (!file.exists(lib)) stop("no libtorch_cpu")
    # Already in the process (torch loaded it); this only registers it
    # with R so the symbol can be resolved.
    dll <- dyn.load(lib, local = TRUE, now = FALSE)
    getNativeSymbolInfo("_ZNK2at3mps8MPSHooks10emptyCacheEv", dll)
  }, error = function(e) NULL)
  .mps_state$symbol
}

#' Release torch's cached Apple GPU buffers
#'
#' Runs a full R garbage collection, so tensors no longer referenced from
#' R are freed, then empties torch's MPS allocator cache, returning the
#' freed buffers to the system. A no-op on other devices, off macOS, or
#' when `options(tabfound.mps_release_cache = FALSE)`. `predict()` and
#' `predict_members()` call it on exit for models on `"mps"`, and while
#' they run, the cache is also emptied after each collection between
#' ensemble members and chunks of query rows
#' (`options(tabfound.mps_release_within = )`: `"chunks"`, the default;
#' `"layers"` to add the collections between network layers, slower; or
#' `"none"`).
#'
#' @param device The model's device.
#' @return Invisibly, whether the cache was emptied.
#' @keywords internal
release_mps_cache <- function(device = "mps") {
  if (!identical(device, "mps") ||
      !isTRUE(getOption("tabfound.mps_release_cache", TRUE))) {
    return(invisible(FALSE))
  }
  sym <- .mps_empty_cache_symbol()
  if (is.null(sym)) return(invisible(FALSE))
  gc(full = TRUE)
  .C(sym)
  invisible(TRUE)
}

# Inside a `predict()` on "mps": empty the cache after the collections the
# loops already make. `where` is "chunks" (between members and chunks) or
# "layers" (between network layers); `tabfound.mps_release_within` picks
# which of them do ("none", "chunks" or "layers", the last meaning both).
# @keywords internal
.mps_release_within <- function(where) {
  if (!isTRUE(.mps_state$active)) return(invisible(FALSE))
  lvl <- getOption("tabfound.mps_release_within", "chunks")
  if (identical(lvl, "none") || (where == "layers" && !identical(lvl, "layers"))) {
    return(invisible(FALSE))
  }
  sym <- .mps_empty_cache_symbol()
  if (is.null(sym)) return(invisible(FALSE))
  .C(sym)
  invisible(TRUE)
}

# Between the stages of one forward pass on "mps": collect, then empty the
# cache. Each stage works in buffers of its own sizes (cells, a column
# block's context pass, chunks of rows, the ICL stack's score tensors),
# and the allocator keeps a stage's freed buffers while the next stage
# allocates its own beside them, so the footprint is the sum of the
# stages' pools unless they are handed back in between. A handful of
# calls per forward; off with `tabfound.mps_release_within = "none"`, and
# a no-op outside a `predict()` on "mps".
# @keywords internal
.mps_release_stage <- function() {
  if (!isTRUE(.mps_state$active) ||
      identical(getOption("tabfound.mps_release_within", "chunks"), "none")) {
    return(invisible(FALSE))
  }
  gc(full = FALSE)
  .mps_release_within("chunks")
}

# Mark a `predict()` on `device` as running, for `.mps_release_within()`,
# and release the cache when the caller's frame exits.
# @keywords internal
.mps_predict_scope <- function(device, envir = parent.frame()) {
  on_mps <- identical(device, "mps") &&
    isTRUE(getOption("tabfound.mps_release_cache", TRUE))
  was <- .mps_state$active
  .mps_state$active <- on_mps
  do.call(on.exit, list(bquote({
    .mps_state$active <- .(was)
    release_mps_cache(.(device))
  }), add = TRUE), envir = envir)
  invisible(on_mps)
}


# ---------------------------------------------------------------------------
# A ceiling for the MPS allocator
# ---------------------------------------------------------------------------

# R frees a tensor only when its wrapper is collected, so a forward pass
# leaves its temporaries allocated until R next collects. Within a call
# nothing makes it collect until an allocation fails -- R torch then runs
# the collector and retries -- and the MPS allocator lets allocations grow
# to its high watermark first: 1.7 times Metal's recommended working set
# by default, past the physical memory of the Mac. Kumo small at 65,536
# context rows on a 48 GB M4 Max filled about 90 GB of swap that way,
# with a working set of about 6 GiB. Under a lower ceiling the same run
# completes at the same speed: the footprint settles at the ceiling, the
# collector frees the garbage, and nothing swaps.
#
# So when tabfound loads it sets `PYTORCH_MPS_HIGH_WATERMARK_RATIO` (and
# the low watermark below it) unless the environment already has one.
# torch reads them when the MPS allocator starts, at the first tensor on
# "mps", so this has no effect in a process that used MPS before loading
# tabfound. `options(tabfound.mps_high_watermark = <ratio>)` set before
# loading picks another ratio; `FALSE` leaves torch's defaults.
.MPS_HIGH_WATERMARK <- 0.6

# @keywords internal
.mps_set_watermark <- function() {
  if (!identical(Sys.info()[["sysname"]], "Darwin")) return(invisible(FALSE))
  ratio <- getOption("tabfound.mps_high_watermark", .MPS_HIGH_WATERMARK)
  if (isFALSE(ratio) || is.null(ratio)) return(invisible(FALSE))
  ratio <- suppressWarnings(as.numeric(ratio))
  if (length(ratio) != 1L || is.na(ratio) || ratio <= 0) return(invisible(FALSE))
  if (nzchar(Sys.getenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO"))) return(invisible(FALSE))
  Sys.setenv(PYTORCH_MPS_HIGH_WATERMARK_RATIO = format(ratio))
  # The low watermark must not exceed the high one (torch refuses to start
  # the allocator otherwise), and its default (1.4) does.
  if (!nzchar(Sys.getenv("PYTORCH_MPS_LOW_WATERMARK_RATIO"))) {
    Sys.setenv(PYTORCH_MPS_LOW_WATERMARK_RATIO = format(0.8 * ratio))
  }
  invisible(TRUE)
}
