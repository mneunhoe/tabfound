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
# `options(tabfound.mps_release_cache = FALSE)` turns it off.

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
#' `predict_members()` call it on exit for models on `"mps"`.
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
