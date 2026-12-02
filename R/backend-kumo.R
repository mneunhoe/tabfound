# NVIDIA Kumo Tabular backend.
#
# A port of `sdm.models.KumoTabular` from NVIDIA's
# `structured-data-models` 0.2.1 (Apache-2.0); weights from
# `nvidia/Kumo-Tabular` (OpenMDW-1.1), converted by
# `inst/python/kumo_convert_ckpt.py`. One architecture in three sizes:
#
#   cells  [..., R, C]         -> Fourier cell embedding  [..., R, C, D]
#   + target embedding on the context rows' cells, K readout tokens per row
#   L x { column block: inducing points summarise each column's context
#         rows, every row reads the summary;
#         row block:    self-attention over the K + C tokens of a row }
#   readout tokens -> RMSNorm -> [..., R, K*D] -> row_project -> [..., R, E]
#   ICL: + target embedding on context rows; every row attends to the
#        context rows; the last layer computes query rows only
#   head(RMSNorm(x_query)) -> 10 logits or 999 quantiles
#
# The blocks live in `R/backend-kumo-layers.R`. Module names equal the
# checkpoint keys.


#' Kumo row embedding
#'
#' @param config A converted Kumo config.
#' @keywords internal
kumo_row_embedding <- torch::nn_module(
  "KumoRowEmbedding",

  initialize = function(config) {
    D <- as.integer(config$cell_channels)
    H <- as.integer(config$num_embedding_heads)
    L <- as.integer(config$num_embedding_layers)
    K <- as.integer(config$num_readout_tokens)
    self$K <- K
    self$is_classifier <- as.integer(config$num_classes %||% 0L) > 0L

    self$cell_embedding <- kumo_cell_embedding(
      D, as.integer(config$group_size), as.integer(config$num_frequencies)
    )
    if (self$is_classifier) {
      self$y_emb <- torch::nn_embedding(as.integer(config$num_classes), D)
    } else {
      self$y_lin <- torch::nn_linear(1L, D, bias = FALSE)
    }
    self$readout_token <- torch::nn_parameter(torch::torch_zeros(K, D))
    self$col_blocks <- torch::nn_module_list(lapply(seq_len(L), function(i) {
      kumo_induced_block(D, H, as.integer(config$num_inducing_points))
    }))
    hidden <- as.integer(config$gate_hidden %||% 64L)
    self$row_blocks <- torch::nn_module_list(lapply(seq_len(L), function(i) {
      kumo_block(D, H,
                 query_scaling = kumo_gated_log_scale(D %/% H, H, hidden),
                 rope = TRUE)
    }))
    self$norm <- kumo_rms_norm(D)
  },

  # The target's embedding for the context rows, `[..., Rt, D]`. `y` is
  # 0-based class codes (long) for the classifier, standardized values
  # for the regressor.
  target_embedding = function(y) {
    if (self$is_classifier) self$y_emb(y + 1L)
    else self$y_lin(y$unsqueeze(-1L))
  },

  # @param x `[..., R, C]`, NaN for missing; the first `length(y)` rows
  #   are context.
  # @param y `[..., Rt]`, or `NULL` when every row is a query row and
  #   `cache` stands in for the context.
  # @param categorical_mask `[..., C]` boolean tensor.
  # @param cache A [kumo_kv_cache()]: the context's column means and each
  #   column block's projected inducing summary.
  # @param record Return those for the rows given (which must all be
  #   context) alongside the output: `list(reps, col_kv, impute_mean)`.
  # @param rows,factor Row chunking of the steps whose keys are fixed --
  #   each column block's output step (keys: the inducing summary) and
  #   each row block (a row attends only to itself). `rows` is a chunk
  #   size, `factor` a number of chunks; the smaller chunk wins.
  # @param cols Columns per pass through each column block. Columns are
  #   that block's batch axis, so slicing them changes nothing but the
  #   float32 rounding a different batch size brings. `NULL` picks a size
  #   from the table's shape; see [.kumo_auto_cols()].
  # @return `[..., R, K * D]`.
  forward = function(x, y, categorical_mask, cache = NULL, record = FALSE,
                     rows = NULL, factor = NULL, cols = NULL) {
    Rt <- if (is.null(y)) 0L else y$size(y$dim())
    K <- self$K
    nd <- x$dim()

    R <- x$size(nd - 1L)
    C <- x$size(nd)
    none <- function(parts) NULL
    old_opt <- .kumo_sdpa_budget()
    on.exit(options(old_opt), add = TRUE)

    # One `[..., R, K + C, D]` buffer holds the token sequence for the whole
    # stage, as the reference's no-grad path has it (`out=`): the cells are
    # embedded into it a chunk of rows at a time, and every block below
    # writes its result back over its own input. Each `torch_cat()` this
    # replaces was another whole-table tensor waiting for R's collector.
    mu <- cache$impute_mean %||% self$cell_embedding$impute_mean(x, Rt)
    y_emb <- if (Rt > 0L) self$target_embedding(y)$unsqueeze(-2L)
    # The buffer is one tensor unless it would pass the size MPS can view
    # (see [.kumo_shard_sizes()]); then it is a few row shards, each a
    # whole number of row chunks, and every step below walks them. With
    # one shard these are the calls a single buffer makes.
    s_len <- .kumo_chunk_len(R, rows, factor)
    rs <- if (is.na(s_len)) NULL else s_len
    sizes <- NULL; offsets <- NULL; shards <- NULL
    .kumo_split_apply(function(xs, a, n) {
      cells <- self$cell_embedding(xs, categorical_mask, impute_mean = mu)
      if (a == 1L && n == R) dump_if_enabled("kumo_cells", cells)
      if (is.null(shards)) {
        lead <- x$shape[seq_len(nd - 2L)]
        D <- cells$size(nd + 1L)
        sizes <<- .kumo_shard_sizes(R, if (is.na(s_len)) R else s_len,
                                    prod(as.numeric(lead)) * (K + C) * D)
        offsets <<- cumsum(c(0L, sizes))[seq_along(sizes)]
        shards <<- lapply(sizes, function(m) {
          t <- torch::torch_empty(c(lead, m, K + C, D),
                                  dtype = cells$dtype, device = cells$device)
          t$narrow(nd, 1L, K)$copy_(self$readout_token$to(dtype = cells$dtype))
          t
        })
      }
      n_ctx <- min(a + n - 1L, Rt) - a + 1L
      if (n_ctx > 0L) {
        cells$narrow(nd - 1L, 1L, n_ctx)$add_(
          y_emb$narrow(nd - 1L, a, n_ctx)$to(dtype = cells$dtype)
        )
      }
      j <- findInterval(a - 1L, offsets)
      shards[[j]]$narrow(nd - 1L, a - offsets[j], n)$narrow(nd, K + 1L, C)$copy_(cells)
      NULL
    }, x, nd - 1L, rows, factor, combine = none)
    .mps_release_stage()
    one <- length(shards) == 1L
    D <- shards[[1]]$size(nd + 1L)
    # Context rows in each shard.
    n_ctx <- pmax(0L, pmin(sizes, Rt - offsets))

    # Columns are the column blocks' batch axis. Unless the caller fixed a
    # size, take as many per pass as keep one `[cols, rows, D]` tensor of
    # the pass under a budget. `rows` is the longest row axis a pass
    # holds: a chunk of rows in the output step, and in the inducing step
    # the context rows, or one streamed chunk of them once they are
    # streamed (see `induce()` in [kumo_induced_block]).
    if (is.null(cols)) {
      ind_rows <- if (is.null(cache)) min(Rt, .kumo_induce_row_chunk()) else 0L
      cols <- .kumo_auto_cols(C, max(ind_rows, s_len, 1L, na.rm = TRUE), D)
    }

    L <- length(self$row_blocks)
    col_kv <- vector("list", L)
    for (i in seq_len(L)) {
      blk <- self$col_blocks[[i]]
      # [..., C, R_j, D] views, one per shard.
      cs <- lapply(shards, function(t) t$narrow(nd, K + 1L, C)$transpose(-2L, -3L))
      kv_i <- cache$col_kv[[i]]
      res <- .kumo_split_apply(function(sl, c0, n) {
        if (is.null(kv_i) && is.null(rows) && is.null(factor) && !isTRUE(record)) {
          # The reference's own call: inducing step and output step in
          # one, from the context rows of this very tensor. Unchunked
          # rows are always one shard.
          sl$copy_(blk(sl, sl$narrow(nd, 1L, Rt)))
          return(list(kv = NULL))
        }
        sls <- if (one) list(sl) else lapply(cs, function(t) t$narrow(nd - 1L, c0, n))
        kv <- if (is.null(kv_i)) {
          ob <- blk$output_block
          ctx <- if (one) sl$narrow(nd, 1L, Rt) else {
            lapply(which(n_ctx > 0L), function(j) sls[[j]]$narrow(nd, 1L, n_ctx[j]))
          }
          ob$attn$project_kv(ob$key_value_norm(blk$induce(ctx)))
        } else {
          lapply(kv_i, function(t) t$narrow(nd - 1L, c0, n))
        }
        # A row reads only the summary, so each chunk of rows can replace
        # itself once the summary exists.
        for (sj in sls) {
          .kumo_split_apply(function(q, ...) {
            q$copy_(blk$output_block(q, kv))
            NULL
          }, sj, nd, rs, NULL, combine = none)
        }
        list(kv = if (isTRUE(record)) kv)
      }, cs[[1]], nd - 1L, cols, NULL, combine = function(parts) {
        list(kv = if (is.null(parts[[1]]$kv)) NULL else
               lapply(c(key = "key", value = "value"), function(k) {
                 torch::torch_cat(lapply(parts, function(p) p$kv[[k]]), dim = nd - 1L)
               }))
      })
      col_kv[[i]] <- res$kv
      if (one) dump_if_enabled(sprintf("kumo_col%d", i - 1L), cs[[1]])
      rm(cs)
      rb <- self$row_blocks[[i]]
      if (i < L) {
        # A row attends only to itself: in place, a chunk of rows at a time.
        for (sh in shards) {
          .kumo_split_apply(function(sq, ...) {
            sq$copy_(rb(sq, sq))
            NULL
          }, sh, nd - 1L, rs, NULL, combine = none)
        }
        if (one) dump_if_enabled(sprintf("kumo_row%d", i - 1L), shards[[1]])
        # A column block and a row block leave their intermediates for R's
        # collector; see [collect_between_layers()].
        collect_between_layers(shards[[1]])
      } else {
        # The last row block keeps only the readout tokens, `[..., R, K, D]`.
        parts <- lapply(shards, function(sh) {
          .kumo_split_apply(function(sq, ...) rb(sq$narrow(nd, 1L, K), sq),
                            sh, nd - 1L, rs, NULL)
        })
        rm(shards)
        seq <- if (one) parts[[1]] else torch::torch_cat(parts, dim = nd - 1L)
        rm(parts)
        dump_if_enabled(sprintf("kumo_row%d", i - 1L), seq)
        collect_between_layers(seq)
      }
    }
    reps <- self$norm(seq)$flatten(start_dim = -2L)
    if (!isTRUE(record)) return(reps)
    list(reps = reps, col_kv = col_kv, impute_mean = mu)
  }
)

# Apply `f` to slices of `x` along `axis` and stitch the results. `size`
# is a slice length, `factor` a number of slices; with neither, or with
# slices no smaller than `x`, it is one call on `x` itself -- the same
# call, so a chunking that does nothing changes nothing. `f` receives the
# slice, its 1-based start and its length.
# @keywords internal
.kumo_split_apply <- function(f, x, axis, size = NULL, factor = NULL,
                              combine = NULL) {
  n <- x$size(axis)
  s <- .kumo_chunk_len(n, size, factor)
  if (is.na(s) || s >= n) return(f(x, 1L, n))
  starts <- seq(1L, n, by = s)
  # A chunk's temporaries are R-side tensor wrappers, freed only when R
  # collects -- so without a collection between chunks every chunk's
  # garbage stays allocated until one is forced. On MPS nothing forces it
  # until the allocator's high watermark, well above the machine's memory:
  # Kumo small at 16,384 rows reached a 21 GB footprint under a 22 GiB
  # cap (9 GB with this), and at 64k rows it filled swap.
  collect <- getOption("tabfound.collect_chunks", TRUE)
  parts <- lapply(starts, function(a) {
    len <- min(s, n - a + 1L)
    out <- f(x$narrow(axis, a, len), a, len)
    if (isTRUE(collect) && a + len <= n) gc(full = FALSE)
    out
  })
  if (is.null(combine)) torch::torch_cat(parts, dim = axis) else combine(parts)
}

# On MPS an attention call materialises its score tensor, and `sdpa()`
# splits the queries to keep one under `tabfound.sdpa_max_elems`. Once the
# row embedding works in place, those score tensors (the inducing step's
# and the ICL stack's) are most of what is left of Kumo's footprint.
# `tabfound.kumo_sdpa_elems` caps them for Kumo alone. Its default is the
# general budget, 2^28 elements (1 GiB): a quarter of that (2^26) saved
# 1.9-2.1 GB at 65,536 and 131,072 rows on Kumo small, but at 131,072 rows
# it split each 2,048-row chunk into 32 query pieces per layer and took
# 216 instead of 144 s. Returns the old options, for
# `on.exit(options(old))`.
# @keywords internal
.kumo_sdpa_budget <- function() {
  budget <- min(as.numeric(getOption("tabfound.sdpa_max_elems", 2^28)),
                as.numeric(getOption("tabfound.kumo_sdpa_elems", 2^28)))
  options(tabfound.sdpa_max_elems = budget)
}

# Columns per pass through a column block when the caller named none:
# as many as keep `cols * rows * D` elements under
# `getOption("tabfound.kumo_col_chunk_elems")` (default 2^26, a 256 MB
# float32 tensor), or `NULL` -- one pass -- when every column fits. `rows`
# is the longest row axis a pass sees: the context rows the inducing step
# reads, or a chunk of rows in the output step. Small tables are left
# alone, so their arithmetic does not change; `Inf` turns it off.
# @keywords internal
.kumo_auto_cols <- function(n_cols, rows, channels) {
  budget <- as.numeric(getOption("tabfound.kumo_col_chunk_elems", 2^26))
  if (!is.finite(budget) || is.na(budget)) return(NULL)
  per <- max(1, floor(budget / (as.numeric(rows) * as.numeric(channels))))
  if (per >= n_cols) NULL else as.integer(per)
}

# Rows per shard of the row embedding's buffer. MPS cannot take a strided
# view of a tensor with more than INT_MAX elements -- it aborts the
# process, "NDArray dimension length > INT_MAX", whatever the view's own
# size -- and the column blocks read the buffer through transposed views.
# With Kumo small's 128 channels that is ~700k rows at 20 columns and
# ~66k rows at 250. So past `getOption("tabfound.kumo_shard_max_elems")`
# elements (default 2^30 - 1, just under 4 GiB of float32, which also
# keeps every byte offset within 32 bits) the buffer is held as row
# shards, each a whole number of row chunks, so the chunks fall where
# they would in one tensor. Below it: one shard, the buffer itself.
# Rows that are not chunked (`s = R`) are never sharded.
# @param R Rows; `s` rows per chunk.
# @param per_row Elements one row holds (leading dims x tokens x channels).
# @return Rows per shard, summing to `R`.
# @keywords internal
.kumo_shard_sizes <- function(R, s, per_row) {
  cap <- suppressWarnings(as.numeric(getOption("tabfound.kumo_shard_max_elems", 2^30 - 1)))
  if (length(cap) != 1L || is.na(cap)) cap <- 2^30 - 1
  if (R * per_row <= cap) return(as.integer(R))
  rows <- max(s, floor(cap / per_row / s) * s)
  if (R <= rows) return(as.integer(R))
  n <- ceiling(R / rows)
  as.integer(c(rep(rows, n - 1L), R - rows * (n - 1L)))
}

.kumo_chunk_len <- function(n, size = NULL, factor = NULL) {
  cand <- c(if (!is.null(size)) as.integer(size),
            if (!is.null(factor)) as.integer(ceiling(n / as.integer(factor))))
  cand <- cand[!is.na(cand) & cand >= 1L]
  if (!length(cand) || n == 0L) NA_integer_ else min(cand)
}


#' Kumo in-context-learning block
#'
#' @param config A converted Kumo config.
#' @keywords internal
kumo_icl_block <- torch::nn_module(
  "KumoICLBlock",

  initialize = function(config) {
    E <- as.integer(config$icl_channels)
    He <- as.integer(config$num_icl_heads)
    n_out <- as.integer(config$num_classes %||% 0L)
    self$is_classifier <- n_out > 0L
    if (!self$is_classifier) n_out <- as.integer(config$num_quantiles)
    # Medium and large let the query rows attend with only the first few
    # key/value heads (grouped-query attention); the context rows always
    # use all of them. Not derivable from the weights -- the converter
    # copies it from the reference's size table.
    kvh <- config$num_icl_key_value_heads_for_query
    self$kv_heads <- if (is.null(kvh) || is.list(kvh) || !length(kvh)) NULL
                     else as.integer(kvh)

    if (self$is_classifier) {
      self$y_emb <- torch::nn_embedding(n_out, E)
    } else {
      self$y_lin <- torch::nn_linear(1L, E, bias = FALSE)
    }
    self$layers <- torch::nn_module_list(lapply(
      seq_len(as.integer(config$num_icl_layers)),
      function(j) kumo_block(E, He, query_scaling = kumo_log_scale(He))
    ))
    self$norm <- kumo_rms_norm(E)
    self$head <- torch::nn_sequential(
      torch::nn_linear(E, 2L * E),
      torch::nn_gelu(),
      torch::nn_linear(2L * E, n_out)
    )
  },

  # @param x `[..., R, E]`, context rows first.
  # @param y `[..., Rt]`, as for [kumo_row_embedding]; `NULL` with
  #   `icl_kv`, when every row is a query row.
  # @param icl_kv Per layer, the context's key/value projections (already
  #   cut to the query heads).
  # @param record Every row is context: return those projections instead
  #   of predicting.
  # @param rows,factor Row chunking of the passes whose keys are fixed.
  # @return `[..., R - Rt, n_out]`, or with `record` the per-layer list.
  forward = function(x, y, icl_kv = NULL, record = FALSE, rows = NULL,
                     factor = NULL) {
    Rt <- if (is.null(y)) 0L else y$size(y$dim())
    nd <- x$dim()
    R <- x$size(nd - 1L)
    ax <- nd - 1L
    old_opt <- .kumo_sdpa_budget()
    on.exit(options(old_opt), add = TRUE)
    if (Rt > 0L) {
      emb <- if (self$is_classifier) self$y_emb(y + 1L)
             else self$y_lin(y$unsqueeze(-1L))
      x <- torch::torch_cat(list(x$narrow(ax, 1L, Rt) + emb$to(dtype = x$dtype),
                                 x$narrow(ax, Rt + 1L, R - Rt)), dim = ax)
    }
    L <- length(self$layers)
    against <- function(layer, kv) {
      force(layer); force(kv)
      function(q, ...) layer(q, kv)
    }
    cut <- function(kv) {
      if (is.null(self$kv_heads)) return(kv)
      lapply(kv, function(t) t$narrow(t$dim() - 1L, 1L, self$kv_heads)$contiguous())
    }

    if (!is.null(icl_kv)) {
      for (j in seq_len(L)) {
        # An int8 cache comes back to floats one layer at a time.
        x <- .kumo_split_apply(against(self$layers[[j]],
                                       .kumo_kv_dequantize(icl_kv[[j]], x$dtype)),
                               x, ax, rows, factor)
        collect_between_layers(x)
      }
      return(self$head(self$norm(x)))
    }

    if (isTRUE(record)) {
      out <- vector("list", L)
      for (j in seq_len(L)) {
        layer <- self$layers[[j]]
        kv <- layer$attn$project_kv(layer$key_value_norm(x))
        out[[j]] <- cut(kv)
        if (j < L) x <- .kumo_split_apply(against(layer, kv), x, ax, rows, factor)
        collect_between_layers(x)
      }
      return(out)
    }

    # Only a chunking that actually splits something leaves the
    # reference's one-call path: `factor = 1` is the plain forward.
    s_ <- .kumo_chunk_len(R - Rt, rows, factor)
    chunked <- !is.na(s_) && s_ < R - Rt
    for (j in seq_len(L)) {
      layer <- self$layers[[j]]
      last <- j == L
      ctx <- x$narrow(ax, 1L, Rt)
      qry <- x$narrow(ax, Rt + 1L, R - Rt)
      if (is.null(self$kv_heads) && !chunked) {
        # One call over every row, as the reference makes it: the same
        # call shapes are what keep the rounding the same.
        x <- layer(if (last) qry else x, ctx)
        collect_between_layers(x)
        next
      }
      # Context rows attend with every head; query rows with the first
      # `kv_heads` of the same projections (all of them on small).
      kv <- layer$attn$project_kv(layer$key_value_norm(ctx))
      xq <- .kumo_split_apply(against(layer, cut(kv)), qry, ax, rows, factor)
      x <- if (last) xq else torch::torch_cat(
        list(.kumo_split_apply(against(layer, kv), ctx, ax, rows, factor), xq),
        dim = ax)
      collect_between_layers(x)
    }
    self$head(self$norm(x))
  }
)


#' Kumo Tabular network
#'
#' @param config A converted Kumo config (`arch = "kumo_tabular"`).
#' @keywords internal
kumo_model <- torch::nn_module(
  "KumoTabular",

  initialize = function(config) {
    self$config <- config
    self$row_embedding <- kumo_row_embedding(config)
    kd <- as.integer(config$num_readout_tokens) * as.integer(config$cell_channels)
    E <- as.integer(config$icl_channels)
    self$row_project <- if (kd != E) torch::nn_linear(kd, E) else torch::nn_identity()
    self$icl_block <- kumo_icl_block(config)
    # Read by the predictors and the cache machinery.
    self$supports_kv_cache <- TRUE
    self$supports_stage_chunking <- TRUE
    self$supports_chunked_eval <- TRUE
    self$kv_cache_is_exact <- TRUE
  },

  .prepare = function(x, y, categorical_mask) {
    if (!inherits(categorical_mask, "torch_tensor")) {
      # A vector for one member, or a `[B, C]` matrix for several stacked
      # on the leading axis; `as.logical()` would drop the matrix's shape.
      storage.mode(categorical_mask) <- "logical"
      categorical_mask <- torch::torch_tensor(categorical_mask,
                                              dtype = torch::torch_bool(),
                                              device = x$device)
    }
    nd <- x$dim()
    mask <- categorical_mask$to(dtype = torch::torch_bool())$expand(
      c(x$shape[seq_len(nd - 2L)], x$size(nd))
    )
    if (!is.null(y)) {
      y <- if (self$row_embedding$is_classifier) y$to(dtype = torch::torch_long())
           else y$to(dtype = x$dtype)
    }
    list(y = y, mask = mask)
  },

  # @param x `[..., R, C]` float, NaN for missing, context rows first.
  # @param y `[..., Rt]`: 0-based class codes for the classifier,
  #   standardized targets for the regressor. Its length is the number
  #   of context rows.
  # @param categorical_mask Logical vector of length `C`, or a boolean
  #   tensor broadcastable to `[..., C]`.
  # @param kv_cache A [kumo_kv_cache()]; then every row of `x` is a query
  #   row and `y` is ignored.
  # @param row_chunk_size Rows per pass. Set below the row count, the
  #   context is encoded on its own into a cache and the query rows then
  #   stream through against it, so only one chunk of them is in flight.
  # @param save_peak_memory_factor Split every step whose keys are fixed
  #   into this many chunks of rows.
  # @param col_chunk_size Columns per pass through each column block.
  # @return `[..., R - Rt, 10]` logits or `[..., R - Rt, 999]` quantiles.
  forward = function(x, y, categorical_mask, kv_cache = NULL,
                     row_chunk_size = NULL, save_peak_memory_factor = NULL,
                     col_chunk_size = NULL) {
    if (!is.null(kv_cache)) {
      return(self$forward_cached(x, kv_cache, row_chunk_size,
                                 save_peak_memory_factor, col_chunk_size))
    }
    p <- self$.prepare(x, y, categorical_mask)
    nd <- x$dim()
    R <- x$size(nd - 1L)
    Rt <- p$y$size(p$y$dim())
    if (!is.na(.kumo_chunk_len(R, row_chunk_size)) && row_chunk_size < R) {
      # Row-chunked, one pass: every step whose keys are fixed runs a chunk
      # of rows at a time, and the ICL stack goes layer by layer, holding
      # one layer's context keys and values. (This used to build a full
      # cache first -- every layer's keys and values at once, 3.2 GB at
      # 64k rows -- which only pays when the same context serves several
      # chunks of queries; `kv_cache` and `chunk_cache` do that.)
      reps <- self$row_embedding(x, p$y, p$mask, rows = row_chunk_size,
                                 factor = save_peak_memory_factor,
                                 cols = col_chunk_size)
      .mps_release_stage()
      return(self$icl_block(self$row_project(reps), p$y, rows = row_chunk_size,
                            factor = save_peak_memory_factor))
    }
    reps <- self$row_embedding(x, p$y, p$mask, factor = save_peak_memory_factor,
                               cols = col_chunk_size)
    dump_if_enabled("kumo_reps", reps)
    .mps_release_stage()
    out <- self$icl_block(self$row_project(reps), p$y,
                          factor = save_peak_memory_factor)
    dump_if_enabled("kumo_logits", out)
    out
  },

  # Everything the context rows contribute to a prediction.
  #
  # @param x `[..., Rt, C]`, the context rows only.
  # @return A [kumo_kv_cache()].
  build_kv_cache = function(x, y, categorical_mask, row_chunk_size = NULL,
                            save_peak_memory_factor = NULL,
                            col_chunk_size = NULL) {
    p <- self$.prepare(x, y, categorical_mask)
    enc <- self$row_embedding(x, p$y, p$mask, record = TRUE,
                              rows = row_chunk_size,
                              factor = save_peak_memory_factor,
                              cols = col_chunk_size)
    icl_kv <- self$icl_block(self$row_project(enc$reps), p$y, record = TRUE,
                             rows = row_chunk_size,
                             factor = save_peak_memory_factor)
    # One member's flags are one row however many sub-tasks it runs; a
    # group of members stacked on the leading axis (`.kumo_group_out()`)
    # keeps a row per batch entry.
    flags <- as.matrix(p$mask$reshape(c(-1L, x$size(x$dim())))$cpu())
    if (nrow(flags) > 1L && any(flags != flags[rep(1L, nrow(flags)), , drop = FALSE])) {
      storage.mode(flags) <- "logical"
    } else {
      flags <- as.logical(flags[1, ])
    }
    kumo_kv_cache(enc$impute_mean, enc$col_kv, icl_kv,
                  n_train = x$size(x$dim() - 1L), n_features = x$size(x$dim()),
                  categorical_mask = flags)
  },

  # Predict query rows against a [kumo_kv_cache()].
  forward_cached = function(x, kv_cache, row_chunk_size = NULL,
                            save_peak_memory_factor = NULL,
                            col_chunk_size = NULL) {
    nd <- x$dim()
    if (x$size(nd) != kv_cache$n_features) {
      cli::cli_abort(
        "This cache was built for {kv_cache$n_features} feature{?s}; \\
         got {x$size(nd)}."
      )
    }
    p <- self$.prepare(x, NULL, kv_cache$categorical_mask)
    # Query rows see only the context, never each other, so they can go
    # through a chunk at a time with nothing but the cache in common.
    .kumo_split_apply(function(xq, a, n) {
      reps <- self$row_embedding(xq, NULL, p$mask, cache = kv_cache,
                                 factor = save_peak_memory_factor,
                                 cols = col_chunk_size)
      self$icl_block(self$row_project(reps), NULL, icl_kv = kv_cache$icl_kv,
                     factor = save_peak_memory_factor)
    }, x, nd - 1L, row_chunk_size)
  }
)


# ---------------------------------------------------------------------------
# KV cache
# ---------------------------------------------------------------------------

#' Everything the context rows contribute to a Kumo Tabular prediction
#'
#' Context rows never attend to query rows anywhere in the network: the
#' cell embedding imputes from context means, each column block's inducing
#' points read the context rows only, a row block is attention within one
#' row, and in the ICL stack only context rows are keys. So the context
#' half of the forward pass is a function of the context alone, and this
#' is it -- what `sdm`'s `fit()` records and its `predict()` replays:
#'
#' * `impute_mean` -- the context column means, `[..., 1, C]`;
#' * `col_kv` -- per column block, the output step's key/value projection
#'   of the `M` inducing vectors, `[..., C, M, H, hd]` (fixed size,
#'   however many context rows);
#' * `icl_kv` -- per ICL layer, the context rows' keys and values, cut to
#'   the heads the query rows use (two on medium and large).
#'
#' Predicting against it differs from the one-shot forward only by the
#' float32 rounding that a different batch shape brings (the reference's
#' own two paths differ by up to 2.4e-6 on the parity fixtures).
#'
#' `icl_kv` is all but a sliver of the cache, and it grows with the
#' context. [kumo_kv_quantize()] stores it as int8, at about 27 percent
#' of its float32 size.
#'
#' @param impute_mean,col_kv,icl_kv See above.
#' @param n_train Context rows it was built from.
#' @param n_features Columns it was built for.
#' @param categorical_mask The member's categorical flags: a logical
#'   vector, or a logical matrix with a row per leading batch entry when
#'   several members with different flags were encoded together.
#' @param kv_dtype `"float"`, or `"int8"` once [kumo_kv_quantize()] has
#'   run.
#' @keywords internal
kumo_kv_cache <- function(impute_mean, col_kv, icl_kv, n_train, n_features,
                          categorical_mask, kv_dtype = "float") {
  structure(
    list(impute_mean = impute_mean, col_kv = col_kv, icl_kv = icl_kv,
         n_train = as.integer(n_train), n_features = as.integer(n_features),
         categorical_mask = if (is.matrix(categorical_mask)) categorical_mask
                            else as.logical(categorical_mask),
         kv_dtype = kv_dtype),
    class = "kumo_kv_cache"
  )
}

#' Store a Kumo KV cache's ICL keys and values as int8
#'
#' Each context row's key (and value) vector of each head is scaled by its
#' own largest absolute entry onto -127..127 and rounded: an int8 tensor
#' and a float32 scale per row and head, so a 64-channel head costs 68
#' bytes instead of 256. That is the scheme TabPFN-4's local package uses
#' for its cache (symmetric, per-token absmax). Predictions dequantize
#' one layer at a time, so the floats of only one layer are ever alive.
#'
#' Only `icl_kv` is quantized. The column blocks' summaries (`col_kv`) are
#' a fixed `M` rows whatever the context, and are left as they are.
#'
#' @param cache A [kumo_kv_cache()].
#' @return The same cache with `icl_kv[[j]]` holding int8 `key` and
#'   `value` plus float `key_scale` and `value_scale`, and `kv_dtype`
#'   `"int8"`. A cache already in int8 comes back unchanged.
#' @keywords internal
kumo_kv_quantize <- function(cache) {
  if (identical(cache$kv_dtype, "int8")) return(cache)
  q8 <- function(t) {
    s <- t$abs()$amax(dim = -1L, keepdim = TRUE)$clamp(min = 1e-30) / 127
    list(q = (t / s)$round_()$to(dtype = torch::torch_int8()), s = s)
  }
  cache$icl_kv <- lapply(cache$icl_kv, function(kv) {
    k <- q8(kv$key); v <- q8(kv$value)
    list(key = k$q, value = v$q, key_scale = k$s, value_scale = v$s)
  })
  cache$kv_dtype <- "int8"
  cache
}

# One layer's cached keys and values as `dtype`, whatever they are stored
# as: an int8 layer (`key_scale` present) times its scales, a float one
# as it is.
# @keywords internal
.kumo_kv_dequantize <- function(kv, dtype) {
  if (is.null(kv$key_scale)) return(kv)
  list(key = kv$key$to(dtype = dtype)$mul_(kv$key_scale),
       value = kv$value$to(dtype = dtype)$mul_(kv$value_scale))
}

#' @export
print.kumo_kv_cache <- function(x, ...) {
  n_bytes <- .tensor_bytes(x$impute_mean) + .tensor_bytes(x$col_kv) +
    .tensor_bytes(x$icl_kv)
  cli::cli_text("{.strong Kumo Tabular KV cache}")
  cli::cli_bullets(c(
    "*" = "built from {.val {x$n_train}} context row{?s}, \\
           {.val {x$n_features}} column{?s}",
    "*" = "{length(x$col_kv)} column block{?s}, \\
           {length(x$icl_kv)} ICL layer{?s} \\
           ({x$kv_dtype %||% 'float'}), {round(n_bytes / 1e6, 1)} MB"
  ))
  invisible(x)
}


# ---------------------------------------------------------------------------
# Predictors
# ---------------------------------------------------------------------------

# One member's network output for the query rows. Without a cache the
# context rows and the chunk are transformed together (every transform is
# row-wise once fitted) and go through one forward pass, as `sdm`'s
# `KumoTabular.forward()` makes it. With one, the member's context is
# encoded once per store -- what the reference's `fit()` records -- and
# the chunk alone runs against it.
#
# With more classes than the network separates, the member's codebook
# turns one task into `T`: the rows are repeated along a leading task
# axis, each task sees its own relabelled context, and the `T` logit sets
# are folded back into `K` class scores by [.kumo_ecoc_scores()]. The
# cache then carries the task axis too.
#
# `soft` is for a cache `predict()` builds on its own initiative
# (`chunk_cache`): a build that fails is recorded in the store as `FALSE`,
# so the member runs uncached on every chunk -- which raises any real
# error itself -- rather than failing the call or retrying the build.
# @keywords internal
.kumo_member_out <- function(net, dev, rec, X_train, y_train, X_query, m,
                             cache_store = NULL, chunks = list(),
                             soft = FALSE) {
  run <- function(...) .kumo_run_net(net, chunks, ...)
  book <- rec$target$codebooks[[m]]
  tasks <- if (is.null(book)) 1L else nrow(book)
  lead <- function(x) x$to(device = dev)$unsqueeze(1L)$expand(c(tasks, -1L, -1L))
  target <- function() .kumo_member_target(rec, y_train, m, dev)
  fold <- function(out) .kumo_member_fold(out, book)
  build <- function() {
    mem <- kumo_recipe_member(rec, X_train, m)
    cache <- torch::with_no_grad(net$build_kv_cache(
      lead(mem$x), target(), mem$categorical_mask, chunks$row_chunk_size,
      chunks$save_peak_memory_factor, chunks$col_chunk_size
    ))
    if (identical(chunks$kv_cache_dtype, "int8")) {
      cache <- torch::with_no_grad(kumo_kv_quantize(cache))
    }
    cache
  }
  cache <- member_cache(cache_store, m, if (!soft) build else function() {
    tryCatch(build(), error = function(e) FALSE)
  })
  if (is.null(cache) || isFALSE(cache)) {
    mem <- kumo_recipe_member(rec, rbind(X_train, X_query), m)
    out <- torch::with_no_grad(run(lead(mem$x), target(), mem$categorical_mask))
    return(fold(out))
  }
  mem <- kumo_recipe_member(rec, X_query, m)
  out <- torch::with_no_grad(run(lead(mem$x), NULL, mem$categorical_mask,
                                 kv_cache = cache))
  fold(out)
}

# The network call every member makes, with the predictor's chunking.
# @keywords internal
.kumo_run_net <- function(net, chunks, ...) {
  do.call(net, c(list(...), list(row_chunk_size = chunks$row_chunk_size,
                                 save_peak_memory_factor = chunks$save_peak_memory_factor,
                                 col_chunk_size = chunks$col_chunk_size)))
}

# Member `m`'s context target on the device, `[T, Rt]`: one row, or one
# per error-correcting sub-task, each relabelled by the member's codebook.
# @keywords internal
.kumo_member_target <- function(rec, y_train, m, dev) {
  book <- rec$target$codebooks[[m]]
  yt <- kumo_recipe_target(rec, y_train, m)
  if (is.null(book)) return(yt$to(device = dev)$unsqueeze(1L))
  code <- as.integer(yt)
  torch::torch_tensor(book[, code + 1L, drop = FALSE], dtype = torch::torch_long(),
                      device = dev)
}

# A member's `[T, n, out]` network output as its `[n, out]` answer on the
# CPU: the one task's, or the sub-tasks folded into class scores.
# @keywords internal
.kumo_member_fold <- function(out, book) {
  if (is.null(book)) out[1, , ]$cpu() else .kumo_ecoc_scores(out, book)$cpu()
}

# Several members' uncached outputs from one forward pass.
#
# Every member is `[R, C]` -- the recipe cuts each to the same column
# count -- and they differ only in their values, their target and their
# categorical flags, all of which stack. So the members of `ms` go through
# the network together on its leading axis: their rows (each repeated
# over its error-correcting sub-tasks, if it has any) are stacked into
# `[sum(T), R, C]`, their targets into `[sum(T), Rt]` and their flags
# into a `[sum(T), C]` mask, and the output is split back into members
# before each is folded. A member's answer moves only by the float32
# rounding a different batch shape brings. One member is
# [.kumo_member_out()] itself, unchanged.
#
# Returns the members' answers, in the order of `ms`.
# @keywords internal
.kumo_group_out <- function(net, dev, rec, X_train, y_train, X_query, ms,
                            chunks = list()) {
  if (length(ms) == 1L) {
    return(list(.kumo_member_out(net, dev, rec, X_train, y_train, X_query,
                                 ms, chunks = chunks)))
  }
  X_all <- rbind(X_train, X_query)
  mems <- lapply(ms, function(m) kumo_recipe_member(rec, X_all, m))
  # Every member has the recipe's column count; a group that did not would
  # not stack, and runs a member at a time instead.
  if (length(unique(lapply(mems, function(mm) mm$x$shape))) > 1L) {
    rm(mems)
    return(lapply(ms, function(m) .kumo_member_out(net, dev, rec, X_train, y_train,
                                                   X_query, m, chunks = chunks)))
  }
  books <- lapply(ms, function(m) rec$target$codebooks[[m]])
  tasks <- vapply(books, function(b) if (is.null(b)) 1L else nrow(b), integer(1))
  x <- torch::torch_cat(lapply(seq_along(ms), function(j) {
    mems[[j]]$x$to(device = dev)$unsqueeze(1L)$expand(c(tasks[[j]], -1L, -1L))
  }), dim = 1L)
  y <- torch::torch_cat(lapply(ms, function(m) {
    .kumo_member_target(rec, y_train, m, dev)
  }), dim = 1L)
  mask <- do.call(rbind, lapply(seq_along(ms), function(j) {
    matrix(as.logical(mems[[j]]$categorical_mask), nrow = tasks[[j]],
           ncol = length(mems[[j]]$categorical_mask), byrow = TRUE)
  }))
  mask <- torch::torch_tensor(mask, dtype = torch::torch_bool(), device = dev)
  rm(mems)
  out <- torch::with_no_grad(.kumo_run_net(net, chunks, x, y, mask))
  rm(x, y, mask)
  ends <- cumsum(tasks)
  lapply(seq_along(ms), function(j) {
    .kumo_member_fold(out$narrow(1L, ends[[j]] - tasks[[j]] + 1L, tasks[[j]]),
                      books[[j]])
  })
}


#' Fold error-correcting sub-task logits into class scores
#'
#' `sdm.models.ECOC.forward()`'s last step: each sub-task's logits become
#' log-probabilities, class `k` reads its own symbol's in every task, and
#' the score is their mean over the tasks in which `k` is not merged into
#' the rest symbol.
#'
#' @param logits `[T, n, max_classes]`.
#' @param book Integer codebook `[T, K]`, 0-based.
#' @return `[n, K]`.
#' @keywords internal
.kumo_ecoc_scores <- function(logits, book) {
  rest <- logits$size(3L) - 1L
  idx <- torch::torch_tensor(array(book, c(nrow(book), 1L, ncol(book))),
                             dtype = torch::torch_long(), device = logits$device)
  scores <- torch::nnf_log_softmax(logits, dim = -1L)$gather(
    -1L, (idx + 1L)$expand(c(logits$size(1L), logits$size(2L), ncol(book)))
  )
  active <- idx != rest
  scores$masked_fill(active$logical_not(), 0)$sum(dim = 1L) / active$sum(dim = 1L)
}

# 1-based declared column indices -> one logical per column.
# @keywords internal
.kumo_categorical <- function(categorical_features, p) {
  idx <- as.integer(categorical_features %||% integer())
  if (any(idx < 1L | idx > p)) {
    cli::cli_abort("{.arg categorical_features} names columns outside the {p} predictors.")
  }
  seq_len(p) %in% idx
}

#' Build the Kumo Tabular classifier predictor
#'
#' Reproduces `sdm.models.KumoTabular(task = "classification")` called
#' with `num_estimators = n_estimators` and a generator seeded at `seed`:
#' the default recipe builds `n_estimators` members (see
#' [kumo_recipe_fit()]), each runs through the network, and the member
#' logits are averaged in class order and passed through a softmax.
#'
#' The library's own default is one member; the model card and NVIDIA's
#' benchmark wrappers use 8, which is the default here.
#'
#' Classes that do not occur in the training rows cannot be predicted --
#' the recipe drops them, as the reference's does -- and come back with
#' probability zero. Above 10 classes the network's 10 outputs are not
#' enough, and each member runs error-correcting output codes as the
#' reference does: its own random codebook splits the task into `T`
#' ten-way sub-tasks (8 for 15 or 20 classes, 28 for 250), which run as one
#' batch, and each class is scored by its mean log-probability over the
#' sub-tasks that give it a symbol of its own. Memory and time grow by
#' `T`.
#'
#' Columns are categorical only when declared: `sdm`'s type inference
#' keeps numeric columns numerical. [tabfound()] declares a frame's
#' factor columns for you.
#'
#' @param ctx Loaded-model context from [load_backend_model()].
#' @param n_estimators Ensemble members.
#' @param seed Seed for the recipe's generator. Draws are libtorch's own
#'   stream, so on the same platform they are the reference's.
#' @param predict_chunk_size Max query rows per forward pass. Query rows
#'   attend only to context rows, so chunking changes nothing but float32
#'   rounding.
#' @param kv_cache Encode each member's context once per `predict()` call
#'   and run every chunk against it, rather than re-encoding it with each
#'   chunk -- what the reference's `fit()` / `predict()` split does.
#'   [tabfound_cache()] keeps it across calls and sessions. Off by
#'   default; the answer moves only by float32 rounding (see
#'   [kumo_kv_cache()]). A cache built for one call is built a member at a
#'   time, run over every chunk and dropped before the next member's is
#'   built, so the call holds one member's cache rather than all of them.
#'   Off means no cache is *kept*; a call spanning several chunks may
#'   still build one for itself, see `chunk_cache`.
#' @param chunk_cache When no cache is asked for (`kv_cache = FALSE`, and
#'   none kept by [tabfound_cache()]) and a `predict()` call spans two or
#'   more `predict_chunk_size` chunks, encode each member's context once
#'   for that call and run every chunk against it, instead of re-encoding
#'   the whole context with every chunk -- 1.6 to 2.9 times faster with
#'   8 members over 4 chunks on the released weights, more with more
#'   chunks and a larger training set, at a lower peak memory. Nothing is
#'   kept: each member's cache is built, used on every chunk and dropped
#'   within the call. The answer moves by float32 rounding only, as with
#'   `kv_cache`. A cached pass never holds the context and a chunk at
#'   once, so it lowers the peak rather than adding to it; the cache is
#'   skipped only when [estimate_peak_memory()] finds that it would not
#'   leave the call comfortable room *and* would not lower the call's
#'   estimated peak. A member whose cache cannot be built runs uncached. A single-chunk call never builds one.
#'   `TRUE` by default; `FALSE` re-encodes the context for every chunk, as
#'   before.
#' @param kv_cache_dtype How a cache stores the context rows' keys and
#'   values in the in-context-learning layers, nearly all of its size:
#'   `"float"` (the default) as computed, or `"int8"`, quantized per row
#'   and head (see [kumo_kv_quantize()]) at about 27 percent of the
#'   memory. Applies to every cache this predictor builds: `kv_cache`,
#'   `chunk_cache` and [tabfound_cache()]'s, which holds one per member and
#'   so gains the most. Unlike chunking, this changes the answer by more
#'   than rounding.
#' @param save_peak_memory_factor Split every step whose keys are fixed
#'   (each column block's output step, each row block, the query rows of
#'   the ICL stack) into this many chunks of rows.
#' @param row_chunk_size Rows in flight per pass: the context is encoded
#'   on its own with its row-independent steps a chunk at a time, then the
#'   query rows stream through against it. `2048` by default, the size
#'   TabPFN v3 uses for its own stage chunking, so a table of up to 2,048
#'   rows (context plus one chunk of query rows) still takes the one-pass
#'   path, unchanged. Above that, a pass holds one chunk of rows' block
#'   work rather than all of it, which is what bounds Kumo's peak: the
#'   column and row blocks' temporaries, not the in-context attention.
#'   With one member, 20 columns and 512 query rows on the small
#'   regressor, the CPU's peak resident memory falls from 11.4 to 6.8 GB
#'   at 16,384 context rows and from 18.9 to 7.8 GB at 32,768, for 20 to
#'   30 percent more time; on Apple's GPU (`"mps"`) the call is about
#'   twice as fast at 16,384 rows. The output moves by float32 rounding
#'   only (at most 5e-6 of sd(y) there). `NULL` runs every row in one
#'   pass, the default before.
#' @param col_chunk_size Columns per pass through each column block.
#' @param categorical_features 1-based indices of categorical columns.
#' @param member_weights Optional non-negative weight per member, in the
#'   order the recipe builds them (`n_estimators` of them). The members
#'   are combined with a weighted mean instead of the plain one, and a
#'   member weighted zero is never run. For the regressor this replaces
#'   the trimmed mean with a weighted mean: trimming drops members by
#'   rank, which has no weighted counterpart in the reference. `NULL` (the
#'   default) is the reference's combine, unchanged.
#' @param member_batch_size Members per forward pass when no cache is in
#'   use. Every member is the same `[rows, columns]` shape, so several can
#'   share one forward on the network's leading axis, as the
#'   error-correcting sub-tasks already do; that is faster, most of all at
#'   small contexts, but a group's peak memory grows with its size. `NULL`
#'   (the default) stacks members only where one member's pass is small
#'   -- context rows plus one chunk of query rows, times the sub-tasks
#'   above 10 classes, at most 4,000 -- since a larger pass already keeps
#'   the CPU busy and gains nothing from company (1.2 to 1.6 times as fast
#'   at 500 to 2,000 context rows with 8 members on the small regressor,
#'   no faster at 4,000). There it takes the largest group whose estimated
#'   peak (see [estimate_peak_memory()]) leaves comfortable room in the
#'   memory available now, and one member at a time -- the behaviour
#'   before this argument existed -- when no larger group does, or when
#'   there is no estimate to go on (a device without calibrated
#'   constants, which today is every device but the CPU). A whole
#'   number forces that group size, capped at the members run; `1` is one
#'   member at a time. A member's answer moves only by float32 rounding.
#'   A call that uses a cache (`kv_cache`, `chunk_cache`, or one kept by
#'   [tabfound_cache()]) runs one member at a time whatever this says.
#' @keywords internal
kumo_classifier <- function(ctx, n_estimators = 8L, seed = 42L,
                            predict_chunk_size = 1024L, kv_cache = FALSE,
                            chunk_cache = TRUE, kv_cache_dtype = "float",
                            save_peak_memory_factor = NULL,
                            row_chunk_size = 2048L, col_chunk_size = NULL,
                            categorical_features = NULL,
                            member_weights = NULL,
                            member_batch_size = NULL) {
  net <- ctx$net; dev <- ctx$device
  .check_chunk_cache(chunk_cache)
  member_batch_size <- .check_member_batch_size(member_batch_size)
  member_weights <- .check_member_weights(member_weights, as.integer(n_estimators))
  max_classes <- as.integer(ctx$config$num_classes)
  chunks <- list(row_chunk_size = row_chunk_size, col_chunk_size = col_chunk_size,
                 save_peak_memory_factor = save_peak_memory_factor,
                 kv_cache_dtype = .check_kv_cache_dtype(kv_cache_dtype))

  fit_fn <- function(X, y) {
    if (length(y) != nrow(X)) cli::cli_abort("length(y) must equal nrow(X).")
    if (is.factor(y)) {
      levels_ <- levels(y); y_int <- as.integer(y) - 1L
    } else {
      levels_ <- sort(unique(y)); y_int <- match(y, levels_) - 1L
    }
    if (anyNA(y_int)) cli::cli_abort("{.arg y} has missing values.")
    categorical <- .kumo_categorical(categorical_features, ncol(X))
    rec <- kumo_recipe_fit(X, y_int, TRUE, categorical = categorical,
                           n_members = n_estimators, seed = seed,
                           max_classes = max_classes)
    list(X_train = X, y_train_int = y_int, class_levels = levels_,
         n_train = nrow(X), categorical = categorical, recipe = rec)
  }

  # Member `m`'s class scores for one chunk, in class order.
  .one <- function(state, X_query, m, caches, soft = FALSE) {
    rec <- state$recipe
    K <- length(rec$target$classes)
    o <- .kumo_member_out(net, dev, rec, state$X_train, state$y_train_int,
                          X_query, m, caches, chunks, soft = soft)
    kumo_recipe_unshift(rec, o[, 1:K, drop = FALSE], m)
  }

  # The class scores of members `ms` from one forward pass, uncached.
  .group <- function(state, X_query, ms) {
    rec <- state$recipe
    K <- length(rec$target$classes)
    os <- .kumo_group_out(net, dev, rec, state$X_train, state$y_train_int,
                          X_query, ms, chunks)
    Map(function(o, m) kumo_recipe_unshift(rec, o[, 1:K, drop = FALSE], m), os, ms)
  }

  # One chunk's answer from its members' scores, in `run` order.
  .finish <- function(state, X_query, outs, return_members = FALSE) {
    rec <- state$recipe
    run <- .members_to_run(rec$n_members, member_weights)
    if (return_members) {
      # Classes absent from the training rows cannot be predicted; as
      # logits they are -Inf, which a softmax turns into the zero the
      # combined prediction gives them.
      return(lapply(outs, function(o) {
        full <- matrix(-Inf, nrow(X_query), length(state$class_levels))
        full[, rec$target$classes + 1L] <- as.matrix(o)
        full
      }))
    }
    p <- as.matrix(kumo_recipe_reduce(
      outs, TRUE, weights = if (!is.null(member_weights)) member_weights[run]))
    full <- matrix(0, nrow(X_query), length(state$class_levels))
    full[, rec$target$classes + 1L] <- p
    full
  }

  # Per-chunk results, in row order.
  .run <- function(state, X, return_members = FALSE) {
    opts <- .kumo_guard_opts(n_estimators, predict_chunk_size, chunks,
                             length(state$class_levels))
    src <- .kumo_store(state, kv_cache, chunk_cache, ctx, "classification",
                       nrow(X), opts)
    run <- .members_to_run(state$recipe$n_members, member_weights)
    batch <- if (is.null(src$store)) {
      .kumo_member_batch(member_batch_size, ctx, "classification",
                         state$n_train %||% nrow(state$X_train), nrow(X),
                         ncol(state$X_train), opts, length(run))
    } else 1L
    .kumo_run_chunks(X, predict_chunk_size, run,
                     function(chunk, m, store, soft) .one(state, chunk, m, store, soft),
                     function(chunk, outs) .finish(state, chunk, outs, return_members),
                     src,
                     group = function(chunk, ms) .group(state, chunk, ms),
                     batch = batch)
  }

  predict_fn <- function(state, newdata, type = "class", ...) {
    X <- as.matrix(newdata)
    probs <- .stack_chunks(.run(state, X), nrow(X))
    colnames(probs) <- as.character(state$class_levels)
    if (type == "prob") return(probs)
    state$class_levels[max.col(probs, ties.method = "first")]
  }

  # Each member's class scores in class order: logits, or above 10
  # classes the folded ECOC scores, which the ensemble treats the same
  # way. Kumo applies no temperature. See [predict_members()].
  predict_members_fn <- function(state, newdata) {
    logits <- .stack_member_chunks(.run(state, as.matrix(newdata),
                                        return_members = TRUE))
    .classifier_members(logits, state$class_levels,
                        .members_to_run(state$recipe$n_members, member_weights),
                        member_weights, 1, "softmax_of_mean_logits")
  }

  list(fit = fit_fn, predict = predict_fn,
       predict_members = predict_members_fn,
       build_cache = function(state) .kumo_build_all(state, function(st, one, store) {
         run <- .members_to_run(st$recipe$n_members, member_weights)
         .finish(st, one, lapply(run, function(m) .one(st, one, m, store)))
       }))
}

# Where a `predict()` call's member caches come from: `store` is a
# [member_cache_store()], or NULL to run uncached; `per_call` says it was
# made for this call alone, so each member's entry is dropped once that
# member has run every chunk; `soft` that `predict()` built it on its own
# initiative, so a failed build leaves its member uncached.
#
# In order: a cache carried on the fitted state was built once, possibly
# in another session, and is read as it is; `kv_cache = TRUE` builds one
# per call, as asked; and `chunk_cache` builds one for a call of two or
# more chunks -- where re-encoding the context per chunk is the cost --
# when the memory estimate says it fits, or says it lowers the peak (see
# `.chunk_cache_fits()`'s `or_lower`): a Kumo cache shrinks every pass.
# @keywords internal
.kumo_store <- function(state, kv_cache, chunk_cache = FALSE, ctx = NULL,
                        task = NULL, n_rows = 0L, opts = list()) {
  kept <- member_cache_store_from(state$kv_caches)
  if (!is.null(kept)) return(list(store = kept, per_call = FALSE, soft = FALSE))
  if (isTRUE(kv_cache)) {
    return(list(store = member_cache_store(), per_call = TRUE, soft = FALSE))
  }
  if (isTRUE(chunk_cache) && isTRUE(ctx$net$supports_kv_cache) &&
      n_rows > as.integer(opts$predict_chunk_size) &&
      .chunk_cache_fits(ctx, task, state$n_train %||% nrow(state$X_train),
                        n_rows, ncol(state$X_train), opts, or_lower = TRUE)) {
    return(list(store = member_cache_store(), per_call = TRUE, soft = TRUE))
  }
  list(store = NULL, per_call = FALSE, soft = FALSE)
}

# The predictor's own knobs, as `estimate_peak_memory()` takes them.
# @keywords internal
.kumo_guard_opts <- function(n_estimators, predict_chunk_size, chunks,
                             n_classes = NULL) {
  c(list(n_estimators = n_estimators, predict_chunk_size = predict_chunk_size),
    Filter(Negate(is.null), chunks),
    if (!is.null(n_classes)) list(n_classes = n_classes))
}

# `kv_cache_dtype`: "float" or "int8".
# @keywords internal
.check_kv_cache_dtype <- function(kv_cache_dtype) {
  if (!is.character(kv_cache_dtype) || length(kv_cache_dtype) != 1L ||
      !kv_cache_dtype %in% c("float", "int8")) {
    cli::cli_abort("{.arg kv_cache_dtype} must be {.val float} or {.val int8}.")
  }
  kv_cache_dtype
}

# `member_batch_size`: NULL, or one whole number of at least 1.
# @keywords internal
.check_member_batch_size <- function(member_batch_size) {
  if (is.null(member_batch_size)) return(NULL)
  v <- member_batch_size
  if (!is.numeric(v) || length(v) != 1L || is.na(v) || !is.finite(v) ||
      v < 1 || v != round(v)) {
    cli::cli_abort("{.arg member_batch_size} must be {.code NULL} or a whole \\
                    number of at least 1.")
  }
  as.integer(v)
}

# `n` members in groups of at most `batch`, as evenly as that allows:
# eight members at five a group run as 4 + 4, not 5 + 3, so no group is
# larger than it needs to be. Indices into the members run.
# @keywords internal
.kumo_member_groups <- function(n, batch) {
  batch <- max(1L, min(as.integer(batch), n))
  if (n < 1L) return(list())
  k <- ceiling(n / batch)
  unname(split(seq_len(n), sort(rep(seq_len(k), length.out = n))))
}

# Error-correcting sub-tasks per member for `n_classes` classes, as
# `.kumo_ecoc_codebook()` counts them; 1 at or below the network's own
# `num_classes`.
# @keywords internal
.kumo_task_count <- function(n_classes, num_classes) {
  K  <- suppressWarnings(as.numeric(n_classes %||% NA))
  Kn <- as.numeric(num_classes %||% 0)
  if (Kn > 0 && isTRUE(K > Kn)) {
    max(ceiling(K / (Kn - 1)), 4 * ceiling(log(K) / log(Kn)))
  } else 1
}

# Rows in one member's pass (sub-tasks counted) past which `NULL` stops
# stacking members. Stacking pays where a single pass is too small to keep
# the threads busy, and the gain falls with the pass: with 8 members of
# the small regressor, 1,024 query rows and p = 10 on a 12-thread M4 Max,
# the best group ran 1.39x as fast at 500 context rows, 1.55x at 1,000 and
# 1.23x at 2,000, but 0.94-1.06x at 4,000 -- while a group of three there
# still took the peak from 5.2 GB to 8.5 GB. Between 3,024 and 5,024 rows
# a pass, then; a forced `member_batch_size` is not held to it.
.kumo_batch_rows_max <- 4000

# How many members an uncached `predict()` call runs per forward pass.
#
# `size` given is used as it is, capped at the members run. NULL stacks
# nothing where one member's pass is already large enough not to gain
# (`.kumo_batch_rows_max`), and otherwise asks the memory estimate: the
# largest group whose estimated peak leaves the call
# comfortable room (verdict "ok") on what is available now. A group of one
# is always possible and is the answer whenever the estimate cannot judge
# -- a device with no constants, a machine it cannot probe -- or no larger
# group fits, so batching never raises the risk of running out.
# @keywords internal
.kumo_member_batch <- function(size, ctx, task, n_context, n_query, n_features,
                               opts, n_run) {
  n_run <- as.integer(n_run)
  if (n_run <= 1L) return(1L)
  if (!is.null(size)) return(min(as.integer(size), n_run))
  rows <- n_context + min(n_query, as.numeric(opts$predict_chunk_size %||% Inf))
  tasks <- .kumo_task_count(opts$n_classes, ctx$config$num_classes)
  if (!isTRUE(tasks * rows <= .kumo_batch_rows_max)) return(1L)
  est <- function(g, available = NULL) tryCatch(
    do.call(estimate_peak_memory,
            c(list(ctx$config, n_context = n_context, n_query = n_query,
                   n_features = n_features, backend = ctx$backend$name,
                   device = ctx$device, task = task, kv_cache = FALSE,
                   member_batch_size = g, available = available),
              opts)),
    error = function(e) NULL,
    warning = function(w) NULL
  )
  # Probe the machine once; every candidate is judged against that.
  first <- est(n_run)
  if (is.null(first) || !isTRUE(is.finite(first$system_avail_bytes))) return(1L)
  if (identical(first$verdict, "ok")) return(n_run)
  avail <- first$system_avail_bytes
  # Only the group sizes that change the grouping: 8 members at 7, 6 or 5
  # a group all run as two groups of four.
  sizes <- unique(vapply(seq_len(n_run - 1L), function(g) {
    max(lengths(.kumo_member_groups(n_run, g)))
  }, integer(1)))
  for (g in sort(setdiff(sizes, c(1L, n_run)), decreasing = TRUE)) {
    e <- est(g, avail)
    if (!is.null(e) && identical(e$verdict, "ok")) return(g)
  }
  1L
}

# Every member over every chunk of `X`. Returns `finish(chunk, outs)` per
# chunk, in row order, where `outs` holds `one(chunk, m, store, soft)` for
# the members in `run`, in that order.
#
# With no cache, or one kept on the model, chunks are outer and members
# inner, as they always were. A cache built for this call turns the loop
# inside out, as `run_members_outer()` does for TabPFN: each member's
# cache is built on its first chunk, used on every chunk and dropped from
# the store before the next member's exists, so one is alive at a time
# rather than one per member. Each chunk still combines the same member
# outputs in the same order, so the order changes no arithmetic; what it
# costs is holding every chunk's member outputs until the last member is
# through.
#
# With no cache at all, `group(chunk, ms)` -- the answers of the members
# `ms` from one forward pass, see `.kumo_group_out()` -- runs the members
# `batch` at a time. A cache keeps the member-at-a-time loop: a group
# would hold `batch` members' caches at once.
# @keywords internal
.kumo_run_chunks <- function(X, chunk_size, run, one, finish, src,
                             group = NULL, batch = 1L) {
  n <- nrow(X)
  chunk_size <- as.integer(chunk_size)
  starts <- if (n <= chunk_size) 1L else seq(1L, n, by = chunk_size)
  slice <- function(k) {
    if (length(starts) == 1L) return(X)
    s <- starts[[k]]
    X[s:min(s + chunk_size - 1L, n), , drop = FALSE]
  }
  store <- src$store
  if (!isTRUE(src$per_call)) {
    groups <- if (is.null(store) && is.function(group)) {
      .kumo_member_groups(length(run), batch)
    }
    return(lapply(seq_along(starts), function(k) {
      # A chunk's transients are torch allocations R's collector cannot
      # see; see `chunk_apply()`.
      if (k > 1L) collect_between_chunks()
      chunk <- slice(k)
      outs <- if (length(groups) && length(groups) < length(run)) {
        unlist(lapply(seq_along(groups), function(g) {
          if (g > 1L) collect_between_chunks()
          group(chunk, run[groups[[g]]])
        }), recursive = FALSE)
      } else {
        lapply(seq_along(run), function(j) {
          if (j > 1L) collect_between_chunks()
          one(chunk, run[[j]], store, src$soft)
        })
      }
      finish(chunk, outs)
    }))
  }
  outs <- rep(list(vector("list", length(run))), length(starts))
  for (j in seq_along(run)) {
    # The last member's cache was dropped below, but R's collector cannot
    # see the torch allocation behind it, and the next build would
    # otherwise allocate beside it.
    if (j > 1L) collect_between_chunks()
    for (k in seq_along(starts)) {
      if (k > 1L) collect_between_chunks()
      outs[[k]][j] <- list(one(slice(k), run[[j]], store, src$soft))
    }
    key <- as.character(run[[j]])
    if (exists(key, envir = store, inherits = FALSE)) rm(list = key, envir = store)
  }
  res <- vector("list", length(starts))
  for (k in seq_along(starts)) {
    res[[k]] <- finish(slice(k), outs[[k]])
    outs[k] <- list(NULL)
  }
  res
}

# Building every member's cache is what one prediction over a single
# query row does, so ask for that: the store comes back full, and the
# row's own answer is thrown away.
# @keywords internal
.kumo_build_all <- function(state, chunk_fn) {
  store <- member_cache_store()
  one <- state$X_train[1, , drop = FALSE]
  chunk_fn(state, one, store)
  member_cache_list(store)
}

#' Build the Kumo Tabular regressor predictor
#'
#' Reproduces `sdm.models.KumoTabular(task = "regression")`: each member
#' predicts 999 quantiles (levels 0.001 to 0.999) of its standardized,
#' randomly signed target; the sign and the scaling are undone, each
#' member's grid is sorted, and the members are combined by a trimmed mean
#' that drops `floor(0.2 * n_estimators)` from each tail, level by level.
#' `type = "mean"` is the mean of that grid -- the point estimate NVIDIA's
#' AutoGluon wrapper reports; `"median"` and `"quantiles"` interpolate it.
#'
#' @inheritParams kumo_classifier
#' @keywords internal
kumo_regressor <- function(ctx, n_estimators = 8L, seed = 42L,
                           predict_chunk_size = 1024L, kv_cache = FALSE,
                           chunk_cache = TRUE, kv_cache_dtype = "float",
                           save_peak_memory_factor = NULL,
                           row_chunk_size = 2048L, col_chunk_size = NULL,
                           categorical_features = NULL,
                           member_weights = NULL,
                           member_batch_size = NULL) {
  net <- ctx$net; dev <- ctx$device
  .check_chunk_cache(chunk_cache)
  member_batch_size <- .check_member_batch_size(member_batch_size)
  member_weights <- .check_member_weights(member_weights, as.integer(n_estimators))
  n_q <- as.integer(ctx$config$num_quantiles)
  chunks <- list(row_chunk_size = row_chunk_size, col_chunk_size = col_chunk_size,
                 save_peak_memory_factor = save_peak_memory_factor,
                 kv_cache_dtype = .check_kv_cache_dtype(kv_cache_dtype))
  levels_ <- seq_len(n_q) / (n_q + 1)

  fit_fn <- function(X, y) {
    if (length(y) != nrow(X)) cli::cli_abort("length(y) must equal nrow(X).")
    y <- as.numeric(y)
    if (anyNA(y)) cli::cli_abort("{.arg y} has missing values.")
    categorical <- .kumo_categorical(categorical_features, ncol(X))
    rec <- kumo_recipe_fit(X, y, FALSE, categorical = categorical,
                           n_members = n_estimators, seed = seed)
    list(X_train = X, y_train = y, n_train = nrow(X),
         y_mean = rec$target$mean, y_std = rec$target$scale,
         categorical = categorical, recipe = rec)
  }

  # Member `m`'s quantile grid for one chunk, on the raw y scale.
  .one <- function(state, X_query, m, caches, soft = FALSE) {
    rec <- state$recipe
    o <- .kumo_member_out(net, dev, rec, state$X_train, state$y_train,
                          X_query, m, caches, chunks, soft = soft)
    kumo_recipe_inverse(rec, o, m)
  }

  # The quantile grids of members `ms` from one forward pass, uncached.
  .group <- function(state, X_query, ms) {
    rec <- state$recipe
    os <- .kumo_group_out(net, dev, rec, state$X_train, state$y_train,
                          X_query, ms, chunks)
    Map(function(o, m) kumo_recipe_inverse(rec, o, m), os, ms)
  }

  # One chunk's combined grid from its members' grids, in `run` order.
  .grid <- function(state, outs, return_members = FALSE) {
    run <- .members_to_run(state$recipe$n_members, member_weights)
    if (return_members) return(lapply(outs, as.matrix))
    as.matrix(kumo_recipe_reduce(
      outs, FALSE, weights = if (!is.null(member_weights)) member_weights[run]))
  }

  # Per-chunk results of `finish(grid)`, in row order.
  .run <- function(state, X, finish, return_members = FALSE) {
    opts <- .kumo_guard_opts(n_estimators, predict_chunk_size, chunks)
    src <- .kumo_store(state, kv_cache, chunk_cache, ctx, "regression",
                       nrow(X), opts)
    run <- .members_to_run(state$recipe$n_members, member_weights)
    batch <- if (is.null(src$store)) {
      .kumo_member_batch(member_batch_size, ctx, "regression",
                         state$n_train %||% nrow(state$X_train), nrow(X),
                         ncol(state$X_train), opts, length(run))
    } else 1L
    .kumo_run_chunks(X, predict_chunk_size, run,
                     function(chunk, m, store, soft) .one(state, chunk, m, store, soft),
                     function(chunk, outs) finish(.grid(state, outs, return_members)),
                     src,
                     group = function(chunk, ms) .group(state, chunk, ms),
                     batch = batch)
  }

  predict_fn <- function(state, newdata, type = "mean",
                         quantiles = c(0.1, 0.5, 0.9), ...) {
    if (identical(type, "grid")) type <- "raw_quantiles"
    X <- as.matrix(newdata)
    res <- .stack_chunks(.run(state, X, function(g) {
      quantile_dist_stat(g, levels_, type, quantiles)
    }), nrow(X))
    if (type %in% c("mean", "median")) return(as.numeric(res))
    if (type == "raw_quantiles") return(res)
    colnames(res) <- .quantile_colnames(quantiles)
    res
  }

  # Each member's sorted quantile grid on the raw y scale. The ensemble
  # combines the grids level by level (a trimmed mean, or a weighted mean
  # with weights) and summarises the result. See [predict_members()].
  predict_members_fn <- function(state, newdata) {
    grids <- .stack_member_chunks(.run(state, as.matrix(newdata), identity,
                                       return_members = TRUE))
    index <- .members_to_run(state$recipe$n_members, member_weights)
    list(grids = grids, quantile_levels = levels_, member_index = index,
         member_weights = if (is.null(member_weights)) NULL else member_weights[index],
         combine = if (is.null(member_weights)) "trimmed_mean_grid" else "mean_grid")
  }

  list(fit = fit_fn, predict = predict_fn,
       predict_members = predict_members_fn,
       build_cache = function(state) .kumo_build_all(state, function(st, one, store) {
         run <- .members_to_run(st$recipe$n_members, member_weights)
         .grid(st, lapply(run, function(m) .one(st, one, m, store)))
       }),
       types = c("mean", "median", "quantiles", "grid"),
       quantile_levels = levels_)
}


# ---------------------------------------------------------------------------
# Architecture description
# ---------------------------------------------------------------------------

#' @keywords internal
# The children of one Kumo transformer block, in the order it runs them:
# keys/values and then queries are normed apart, then attention, then the
# MLP, whose own RMSNorm is its first layer. Both sit inside residual
# connections.
# @keywords internal
kumo_block_children <- function(pfx, id, label, axis, attn, ffn) {
  p <- function(x) paste0(pfx, ".", x)
  list(
    arch_residual(
      arch_stage(paste0(id, "_nkv"), "RMSNorm, keys and values", kind = "norm",
                 prefix = p("key_value_norm")),
      arch_stage(paste0(id, "_nq"), "RMSNorm, queries", kind = "norm",
                 prefix = p("query_norm")),
      arch_stage(id, label, kind = "attention", axis = axis, attn = attn,
                 prefix = p("attn"))
    ),
    arch_residual(
      arch_stage(paste0(id, "_n2"), "RMSNorm", kind = "norm", prefix = p("mlp.0")),
      arch_stage(paste0(id, "_mlp"), "MLP, GELU", kind = "ffn", ffn = ffn,
                 prefix = p(c("mlp.1", "mlp.3")))
    )
  )
}

# @keywords internal
kumo_col_children <- function(ffn, pfx = "row_embedding.col_blocks.0") {
  c(
    list(arch_stage("iv", "Learned inducing points", kind = "embed",
                    role = "input", feeds = "ind",
                    prefix = paste0(pfx, ".inducing_points"))),
    kumo_block_children(paste0(pfx, ".inducing_block"), "ind",
                        "Inducing points attend to the context rows",
                        axis = "rows",
                        attn = arch_attn("context rows", qk_norm = TRUE,
                                         scaling = "log-n"),
                        ffn = ffn),
    kumo_block_children(paste0(pfx, ".output_block"), "back",
                        "Rows attend to the inducing summary",
                        axis = "inducing",
                        attn = arch_attn("inducing points", qk_norm = TRUE),
                        ffn = ffn)
  )
}

# A repeated stack of blocks, then the norm it ends with.
# @keywords internal
kumo_stack_children <- function(pfx, id, label, axis, final_norm, attn, ffn) {
  c(
    kumo_block_children(pfx, id, label, axis, attn, ffn),
    list(arch_stage("onorm", "RMSNorm, after the stack", kind = "norm",
                    role = "final", prefix = final_norm))
  )
}

kumo_describe <- function(config, task) {
  D   <- as.integer(config$cell_channels)
  E   <- as.integer(config$icl_channels)
  K   <- as.integer(config$num_readout_tokens)
  H   <- as.integer(config$num_embedding_heads)
  He  <- as.integer(config$num_icl_heads)
  L   <- as.integer(config$num_embedding_layers)
  Li  <- as.integer(config$num_icl_layers)
  M   <- as.integer(config$num_inducing_points)
  G   <- as.integer(config$group_size %||% 3L)
  Fq  <- as.integer(config$num_frequencies %||% 32L)
  clf <- as.integer(config$num_classes %||% 0L) > 0L
  n_out <- if (clf) as.integer(config$num_classes) else as.integer(config$num_quantiles)
  kvh <- config$num_icl_key_value_heads_for_query
  kvh <- if (is.null(kvh) || is.list(kvh) || !length(kvh)) NULL else as.integer(kvh)
  proj <- K * D != E
  yname <- if (clf) "y_emb" else "y_lin"

  stages <- list(
    arch_input_stage(detail = "numeric matrix with NaN kept; categoricals as codes plus a per-column flag"),
    arch_stage(
      "cells", "Cell embedding", kind = "embed", group = "Row embedding",
      detail = sprintf("each cell with two neighbours (offsets 0, 1, 3, wrapping): sin/cos of %d frequencies per slot, numerical or categorical; context-mean imputation plus a projection of the missingness",
                       Fq),
      shape = sprintf("(R, C, %d)", D), prefix = "row_embedding.cell_embedding"),
    arch_stage(
      "row_y", "Target embedding (cells)", kind = "embed", group = "Row embedding",
      detail = "added to every cell of the context rows",
      join = "add", join_rows = "context rows",
      prefix = paste0("row_embedding.", yname)),
    arch_stage(
      "readout", "Readout tokens", kind = "embed", group = "Row embedding",
      detail = sprintf("%d learned tokens prepended to every row; the column blocks skip them", K),
      join = "prepend",
      prefix = "row_embedding.readout_token"),
    arch_stage(
      "col", "Column block", kind = "attention", group = "Row embedding",
      repeats = L, axis = "rows", interleave = "embedding",
      detail = sprintf("induced attention over a column's cell tokens: %d inducing points read the context rows (log-n query scaling), every row reads them back; %d heads",
                       M, H),
      shape = sprintf("(C, R, %d)", D), prefix = "row_embedding.col_blocks",
      children = kumo_col_children(arch_ffn(D, 2L * D))),
    arch_stage(
      "row", "Row block", kind = "attention", group = "Row embedding",
      repeats = L, axis = "columns", interleave = "embedding",
      detail = sprintf("self-attention over a row's %d readout + C cell tokens; RoPE, gated log-n query scaling; the last block queries from the readout tokens only; %d heads",
                       K, H),
      shape = sprintf("(R, %d + C, %d)", K, D),
      # Without a projection (small), the in-context stack reads the
      # flattened readout tokens straight out of the last row block.
      collapses = !proj,
      prefix = c("row_embedding.row_blocks", "row_embedding.norm"),
      children = kumo_stack_children("row_embedding.row_blocks.0", "rattn", "Attention over a row's tokens", "columns", "row_embedding.norm",
                                     attn = arch_attn("all", queries = "readout tokens",
                                                      qk_norm = TRUE,
                                                      scaling = "gated log-n"),
                                     ffn = arch_ffn(D, 2L * D))),
    if (proj) arch_stage(
      "proj", "Row projection", kind = "embed", group = "In-context",
      detail = sprintf("Linear(%d -> %d) from the flattened readout tokens", K * D, E),
      prefix = "row_project", collapses = TRUE),
    arch_stage(
      "icl_y", "Target embedding (rows)", kind = "embed", group = "In-context",
      detail = "added to the context rows",
      join = "add", join_rows = "context rows",
      prefix = paste0("icl_block.", yname)),
    arch_stage(
      "icl", "In-context learning block", kind = "attention", group = "In-context",
      repeats = Li, axis = "rows",
      detail = sprintf("every row attends to the context rows, log-n query scaling; %d heads of %d%s",
                       He, E %/% He,
                       if (is.null(kvh)) "" else
                         sprintf("; query rows use %d of the key/value heads", kvh)),
      shape = sprintf("(R, %d)", E), prefix = c("icl_block.layers", "icl_block.norm"),
      children = kumo_stack_children("icl_block.layers.0", "iattn", "Attention over context rows", "rows", "icl_block.norm",
                                     attn = arch_attn("context rows", queries = "query rows",
                                                      qk_norm = TRUE, scaling = "log-n",
                                                      kv_heads_test = kvh),
                                     ffn = arch_ffn(E, 2L * E))),
    arch_stage(
      "head", "Decoder MLP", kind = "decode", group = "Decode",
      detail = sprintf("%d -> %d -> %d, GELU", E, 2L * E, n_out),
      shape = sprintf("(n_test, %d)", n_out), prefix = "icl_block.head"),
    if (clf)
      arch_output_stage("Class logits",
                        detail = sprintf("%d slots; error-correcting codes above %d classes", n_out, n_out))
    else
      arch_output_stage("Quantile levels",
                        detail = sprintf("%d quantiles of the standardized target", n_out))
  )

  list(
    title = sprintf("Kumo Tabular %s - %s", config$size %||% "",
                    if (clf) "classifier" else "regressor"),
    subtitle = "NVIDIA  -  cell embedding -> column/row blocks -> in-context stack",
    facts = c(
      # One column block and one row block per embedding layer.
      "Column-stage blocks" = L,
      "Row-stage blocks" = L,
      "ICL layers"       = Li,
      "Embedding width"  = D,
      "ICL width"        = if (proj) sprintf("%d (projected from %d x %d)", E, K, D)
                           else sprintf("%d (%d readout x %d)", E, K, D),
      "ICL heads"        = sprintf("%d x %d", He, E %/% He),
      "Embedding heads"  = H,
      "Query KV heads"   = if (is.null(kvh)) "all" else kvh,
      "Inducing points"  = M,
      "Features per group" = G,
      "Fourier frequencies" = Fq,
      "Output width"     = n_out,
      "Missing values"   = "handled by the network"
    ),
    symbols = c(arch_default_symbols(), R = "rows", C = "columns"),
    stages = Filter(Negate(is.null), stages)
  )
}


# ---------------------------------------------------------------------------
# Memory scaling
# ---------------------------------------------------------------------------

# Elements of a row-chunked pass's whole-table tensor (2.1 GB of float32)
# past which the estimate adds one copy instead of `res_copies`. Fitted:
# see the buffer's entry in [kumo_peak_terms()].
KUMO_RES_ELEMS <- 2^29

#' Kumo Tabular's peak-memory shapes
#'
#' The same three stages as TabICL -- a column stage kept linear in rows
#' by inducing points, a row stage over the `C + K` tokens of a row, an
#' in-context stage over rows -- under the same stage names, so the shared
#' assembly ([.peak_from_terms()]) and the calibration harness read them
#' unchanged. One token per column (no grouping), and the in-context
#' width is `icl_channels`, which on medium is not `K * D`.
#'
#' Where Kumo differs from the shared formula is what row chunking keeps:
#'
#' * Unchunked, one forward holds every row: `n_context` plus one
#'   `predict_chunk_size` of query rows.
#' * With `row_chunk_size` below that, the context is encoded on its own
#'   and the query rows stream against it. The row tensor
#'   `[n_context, C + K, D]` is not chunked -- only each block's work on
#'   it is -- so it is a whole-table `res` term, as is the in-context
#'   stack's `[n_context, E]`. The inducing step still reads the context
#'   rows of each column slice (the pre-pass) -- all of them at once up to
#'   `tabfound.kumo_induce_row_chunk` rows (16,384), a chunk at a time
#'   past it -- and the context's
#'   cache -- per ICL layer the keys and values of every context row --
#'   lives until the query rows are through, so one member's cache is
#'   persistent even with `kv_cache = FALSE`.
#' * The row tensor is one buffer the blocks work in place on, and what
#'   `res_copies` charges beyond it is the garbage and allocator arenas
#'   chunked passes over it leave behind. Measured on CPU, those grow with
#'   the buffer only up to about 2 GB: from 65,536 to 98,304 rows at 100
#'   columns the peak rises by 1.6 GB and the buffer by 1.7 GB. So elements
#'   up to `KUMO_RES_ELEMS` are `res`, and the rest are `whole`, one copy
#'   each (`inst/memory/measurements/kumo-large.json`).
#' * `col_chunk_size` slices the column axis of every column block,
#'   chunked or not.
#' * With a cache, the context is encoded on its own and each chunk of
#'   query rows runs against it, so a pass holds `max(n_context, chunk)`
#'   rows rather than their sum. A cache built for one `predict()` call
#'   (`kv_cache = TRUE`, or the predictors' `chunk_cache`) is built, used
#'   on every chunk and dropped a member at a time, so one member's is
#'   persistent; one kept on the model by [tabfound_cache()]
#'   (`opts$kv_cache_kept`) holds every member's.
#'
#' * Past 10 classes (`opts$n_classes`), every member runs its `T`
#'   error-correcting sub-tasks as one batch, so every term -- the cache
#'   included -- is `T` times as large.
#' * Uncached, `opts$member_batch_size` members share a forward pass on
#'   the same leading axis, so every term of a pass is that many times as
#'   large again (a row-chunked pass's own cache included). The predictors
#'   pick the largest group this keeps comfortable; a cached call runs one
#'   member at a time and is not multiplied.
#'
#' Columns are capped at the recipe's 500; categorical count columns,
#' which can add up to one per categorical, are not known here.
#'
#' @inheritParams tabicl_peak_terms
#' @keywords internal
kumo_peak_terms <- function(n_context, n_query, n_features, opts, config) {
  n_est <- max(1, as.numeric(opts$n_estimators %||% 1))
  D  <- as.numeric(config$cell_channels)
  E  <- as.numeric(config$icl_channels %||% (4 * D))
  K  <- as.numeric(config$num_readout_tokens %||% 4)
  L  <- as.numeric(config$num_embedding_layers %||% 4)
  Li <- as.numeric(config$num_icl_layers %||% 12)
  M  <- as.numeric(config$num_inducing_points %||% 128)
  He <- as.numeric(config$num_icl_heads %||% 8)
  kvh <- config$num_icl_key_value_heads_for_query
  kvh <- if (is.null(kvh) || is.list(kvh) || !length(kvh)) He else as.numeric(kvh)

  tok <- max(1, min(n_features, 500))
  hc  <- tok + K
  n_q <- .resident_query(n_query, opts)
  # With a cache, the context is encoded on its own and the query rows run
  # against it afterwards, so no pass holds both: the larger of the two is
  # resident, not their sum. This is why a cache lowers Kumo's peak.
  cached <- isTRUE(opts$kv_cache) || isTRUE(opts$kv_cache_kept)
  n   <- if (cached) max(n_context, n_q) else n_context + n_q
  # Kumo has no checkpoint default for either knob: absent is off.
  rows <- .stage_row_chunk(opts, list(inference_row_chunk_size = Inf))
  chunked <- is.finite(rows) && rows < n
  rc <- if (chunked) rows else n
  # Columns per column-block pass: the caller's `col_chunk_size`, or else
  # what the forward picks for itself from the table's shape
  # ([.kumo_auto_cols()]) -- the longest row axis a pass holds is a chunk
  # of rows (output step) or the context rows the inducing step reads at
  # once: all of them, or one streamed chunk past
  # `tabfound.kumo_induce_row_chunk` rows.
  ind <- min(n_context, .kumo_induce_row_chunk())
  cc_given <- suppressWarnings(as.numeric(opts$col_chunk_size %||% NA))
  cc <- if (isTRUE(is.finite(cc_given)) && cc_given >= 1) min(tok, cc_given)
        else min(tok, .kumo_auto_cols(tok, max(ind, rc), D) %||% tok)

  # Per member: the inducing summaries' keys and values per column block,
  # the context means, and the context rows' keys and values per ICL
  # layer, cut to the heads the query rows use.
  # In int8 (`opts$kv_cache_dtype`), the ICL part is a byte per entry plus
  # a float scale per row and head: 1/4 + 1/head_dim of its float size.
  icl <- Li * 2 * n_context * E * kvh / He
  if (identical(opts$kv_cache_dtype, "int8")) icl <- icl * (1 / 4 + 1 / (E / He))
  cache <- L * tok * M * D * 2 + tok + icl

  T_ <- .kumo_task_count(opts$n_classes, config$num_classes)
  cache <- T_ * cache

  # Uncached, the members run `member_batch_size` to a forward pass,
  # stacked on the leading axis like the sub-tasks (`.kumo_group_out()`),
  # so every term of a pass -- and a row-chunked pass's own cache -- holds
  # that many members. A cache keeps the member-at-a-time loop.
  G <- suppressWarnings(as.numeric(opts$member_batch_size %||% 1))
  G <- if (cached || !isTRUE(is.finite(G))) 1 else max(1, min(G, n_est))
  B <- T_ * G

  # Whole-table tensors of a row-chunked pass: charged `res_copies` up to
  # `KUMO_RES_ELEMS` elements and once past it.
  buf <- if (chunked) B * n_context * hc * D else 0
  icl_in <- if (chunked) B * n_context * E else 0
  lo <- function(elems) min(elems, KUMO_RES_ELEMS)
  stages <- list(
    list(name = "column summaries", act = 0, res = 0, att = 0,
         prepass = if (chunked) B * ind * cc * D else 0),
    list(name = "column embedding", act = B * rc * cc * D,
         res = lo(buf), whole = buf - lo(buf), att = 0),
    list(name = "row interaction", act = B * rc * hc * D,
         res = lo(buf), whole = buf - lo(buf), att = 0),
    list(name = "in-context learning", act = B * rc * E,
         res = lo(icl_in), whole = icl_in - lo(icl_in), att = 0,
         copies = "icl")
  )
  # A cache kept on the model holds every member; one built for a single
  # call (`kv_cache = TRUE`, or `chunk_cache`) is built, used and dropped
  # a member at a time, so one is alive -- as with row chunking, where a
  # group of members shares one forward and so one cache of `G` members.
  # A row-chunked pass without a cache streams the ICL stack layer by
  # layer: alongside the column summaries it holds one layer's context
  # keys and values (every head, in float), not all of them.
  stream <- T_ * (L * tok * M * D * 2 + tok + 2 * n_context * E)
  persistent <- if (isTRUE(opts$kv_cache_kept)) n_est * cache
                else if (isTRUE(opts$kv_cache)) cache
                else if (chunked) G * stream else 0
  # The ensemble envelope is the allocator's growth over successive
  # forward passes, and a group is one pass: eight members at four a
  # group are two passes, not eight. The live set is linear in `G` --
  # measured on the small regressor at 1,000 context rows, four members
  # stacked need a factor of at least 3.7 (exponent 0.94) to stay under
  # the estimate -- so `G` multiplies the terms as it stands.
  list(stages = stages, persistent = persistent, n_estimators = n_est,
       n_passes = ceiling(n_est / G))
}


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

#' @keywords internal
kumo_build <- function(config, task) {
  cli::cli_alert_info(
    "Building Kumo Tabular {.val {config$size}} ({.val {config$head}}, \\
     D={config$cell_channels}, E={config$icl_channels}, \\
     {config$num_icl_layers} ICL layers)..."
  )
  kumo_model(config)
}

#' @keywords internal
kumo_detect <- function(config) identical(config$arch, "kumo_tabular")

#' @keywords internal
kumo_task_of <- function(config) {
  switch(config$head %||% "",
         classifier = "classification",
         regressor  = "regression",
         NULL)
}

register_kumo_backend <- function() {
  register_backend(
    name          = "kumo",
    build         = kumo_build,
    detect        = kumo_detect,
    task_of       = kumo_task_of,
    classifier    = kumo_classifier,
    regressor     = kumo_regressor,
    describe      = kumo_describe,
    peak_terms    = kumo_peak_terms,
    # The network conditions on missingness itself: context-mean
    # imputation inside the cell embedding plus a learned projection of
    # the missingness pattern.
    kv_cache_capable   = TRUE,
    handles_missing    = TRUE,
    imputes_internally = FALSE,
    description   = "NVIDIA Kumo Tabular (small/medium/large) cell/row/ICL transformer",
    parity        = "structured-data-models 0.2.1 (PyPI)"
  )
}
