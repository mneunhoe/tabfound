# TabPFN v2 backend (Prior-Labs).
#
# Registers the `per_feature_transformer` architecture with the core:
# how to build it from a config, how checkpoint keys map onto R module
# paths, and how the classifier / regressor predictors work.
#
# Checkpoints are published as PyTorch Lightning pickles. Convert them
# once, offline, with `inst/python/tabpfn_convert_ckpt.py`; nothing in
# this file touches Python.

# ---------------------------------------------------------------------------
# Checkpoint key translation
# ---------------------------------------------------------------------------

# R torch's `nn_module_list` adds a `steps` component where PyTorch's
# `nn.Sequential` has none, so three prefixes need rewriting. Everything
# else -- `transformer_encoder.layers.<i>.*`, the attention `_w_qkv` /
# `_w_out`, `add_thinking_tokens.row_token_values`,
# `feature_positional_embedding_embeddings.*`, the regressor's
# `criterion.*` buffers -- is an identity mapping.
#
#   encoder.<i>.<rest>                -> encoder.steps.<i>.<rest>
#   y_encoder.<i>.<rest>              -> y_encoder.steps.<i>.<rest>
#   decoder_dict.standard.<i>.<rest>  -> decoder_dict.standard.steps.<i>.<rest>

#' Translate a TabPFN checkpoint key to its R module path
#' @keywords internal
tabpfn_translate_key <- function(key) {
  if (grepl("^encoder\\.", key)) {
    return(sub("^encoder\\.", "encoder.steps.", key))
  }
  if (grepl("^y_encoder\\.", key)) {
    return(sub("^y_encoder\\.", "y_encoder.steps.", key))
  }
  if (grepl("^decoder_dict\\.standard\\.", key)) {
    return(sub("^decoder_dict\\.standard\\.",
               "decoder_dict.standard.steps.", key))
  }
  key
}


# ---------------------------------------------------------------------------
# Pre-generated column embeddings
# ---------------------------------------------------------------------------

#' Load the 2000 x 48 pre-generated column embeddings bundled with the package
#'
#' TabPFN's "subspace" feature positional embedding draws a per-feature
#' 48-dim vector from a seeded generator. The reference implementation
#' overwrites the first 2000 rows with a fixed buffer for determinism;
#' that buffer ships in `inst/extdata/`.
#' @keywords internal
load_column_embeddings <- function(device = "cpu") {
  require_suggested("safetensors")
  path <- tabfound_file("extdata", "tabpfn_col_embedding.safetensors")
  if (!nzchar(path)) {
    cli::cli_abort(
      "Cannot locate {.file tabpfn_col_embedding.safetensors}; \\
       install the package or run from the repo root."
    )
  }
  obj <- safetensors::safe_load_file(path, framework = "torch")
  obj$column_embeddings$to(device = device)
}


# ---------------------------------------------------------------------------
# Backend hooks
# ---------------------------------------------------------------------------

#' @keywords internal
tabpfn_build <- function(config, task) {
  cli::cli_alert_info(
    "Building per_feature_transformer ({.val {config$head}}, \\
     {config$n_layers} layers, emb={config$embedding_dim})..."
  )
  per_feature_transformer(config)
}

#' @keywords internal
tabpfn_detect <- function(config) {
  identical(config$arch, "per_feature_transformer")
}

#' @keywords internal
tabpfn_task_of <- function(config) {
  switch(config$head %||% "",
         classifier = "classification",
         regressor  = "regression",
         NULL)
}


# ---------------------------------------------------------------------------
# Capability guard
# ---------------------------------------------------------------------------

# The predictors here serve all three TabPFN generations, and each one
# added a memory path the ones before it do not have. Asking an older
# network for a newer path has to fail rather than be silently dropped --
# a caller who set `kv_cache = TRUE` for the speed, or a chunk size to
# survive a large table, would otherwise never learn they did not get it.
#
# `NA` is not "asked for": it is the default, meaning "whatever the
# checkpoint says", and on a backend without stage chunking that is
# nothing.
# @keywords internal
.require_kv_cache_support <- function(ctx, kv_cache, save_peak_memory_factor,
                                      row_chunk_size = NA_integer_,
                                      col_chunk_size = NA_integer_) {
  asked <- function(x) !is.null(x) && !(length(x) == 1L && is.na(x))
  missing <- c(
    if (isTRUE(kv_cache) && !isTRUE(ctx$net$supports_kv_cache)) "kv_cache",
    if (!is.null(save_peak_memory_factor) &&
        !isTRUE(ctx$net$supports_chunked_eval)) "save_peak_memory_factor",
    if ((asked(row_chunk_size) || asked(col_chunk_size)) &&
        !isTRUE(ctx$net$supports_stage_chunking))
      c(if (asked(row_chunk_size)) "row_chunk_size",
        if (asked(col_chunk_size)) "col_chunk_size")
  )
  if (!length(missing)) return(invisible(TRUE))
  cli::cli_abort(c(
    "The {.val {ctx$backend$name}} backend does not support {.arg {missing}}.",
    i = "{.arg kv_cache} and {.arg save_peak_memory_factor} need \\
         TabPFN v2.5 or newer; {.arg row_chunk_size} and \\
         {.arg col_chunk_size} need v3."
  ))
  invisible(TRUE)
}


# @keywords internal
.check_chunk_cache <- function(chunk_cache) {
  if (isTRUE(chunk_cache) || isFALSE(chunk_cache)) return(invisible(TRUE))
  cli::cli_abort("{.arg chunk_cache} must be {.code TRUE} or {.code FALSE}.")
}

# Where a `predict()` call's member caches come from: `get(i)` returns
# member `i`'s, or NULL to run it uncached, and `exact` says whether a
# cache may only be used where it gives the uncached answer.
#
# In order: a cache kept on the model is read, every member's at once, as
# it was built; `kv_cache = TRUE` builds one per member for the call, used
# as asked; and `chunk_cache` builds one for a call of two or more chunks
# -- the case where re-encoding the context per chunk is the cost -- when
# the memory estimate says it fits. That last one is `predict()`'s own
# initiative, so it must never be why a call fails: a cache that cannot
# be built leaves its member uncached, which raises any real error itself.
# @keywords internal
.cache_source <- function(state, n_rows, build, how) {
  if (!is.null(state$kv_caches)) {
    return(list(get = function(i) state$kv_caches[[i]], exact = FALSE))
  }
  if (isTRUE(how$kv_cache)) return(list(get = build, exact = FALSE))
  chunk <- as.integer(how$opts$predict_chunk_size)
  if (isTRUE(how$chunk_cache) && isTRUE(how$ctx$net$supports_kv_cache) &&
      n_rows > chunk &&
      .chunk_cache_fits(how$ctx, how$task, state$n_train %||% nrow(state$X_train),
                        n_rows, ncol(state$X_train), how$opts)) {
    return(list(get = function(i) tryCatch(build(i), error = function(e) NULL),
                exact = TRUE))
  }
  list(get = function(i) NULL, exact = FALSE)
}

# The single pass's half of `.pick_cache()`: the cache, or NULL where it
# has to give the uncached answer and would not.
# @keywords internal
.single_pass_cache <- function(net, cache, X_train, X_test, device,
                               exact_cache_only) {
  if (is.null(cache) || !isTRUE(exact_cache_only) ||
      !isTRUE(net$cache_needs_check)) {
    return(cache)
  }
  x_tr <- as_float_tensor(X_train, device = device)$unsqueeze(1L)
  x_te <- as_float_tensor(as.matrix(X_test), device = device)$unsqueeze(1L)
  if (tabpfn_cache_matches(net, cache, x_tr, x_te)) cache else NULL
}


# The ensemble a predictor runs, from whichever of the two sources the
# caller used, with its weights. Members weighted zero are dropped here,
# once, so neither their pipelines nor their caches are ever built.
# `weights` stays NULL for an unweighted ensemble: that is what keeps the
# combine on the uniform path, bit for bit. `index` is where the survivors
# sat in the ensemble the caller passed, which is what `predict_members()`
# reports: renumbering them would point a caller's weights at the wrong
# members.
# @keywords internal
.resolve_ensemble <- function(ensemble_configs_dir, ensemble_configs,
                              member_weights) {
  if (!is.null(ensemble_configs_dir) && !is.null(ensemble_configs)) {
    cli::cli_abort("Pass {.arg ensemble_configs_dir} or \\
                    {.arg ensemble_configs}, not both.")
  }
  configs <- if (!is.null(ensemble_configs_dir)) {
    load_ensemble_configs_from_dump(ensemble_configs_dir)
  } else {
    ensemble_configs
  }
  if (!is.null(configs) && (!is.list(configs) || !length(configs))) {
    cli::cli_abort("{.arg ensemble_configs} must be a non-empty list of \\
                    member configs, as {.fn generate_ensemble_configs_native} \\
                    returns.")
  }
  if (is.null(member_weights)) {
    return(list(configs = configs, weights = NULL,
                index = if (!is.null(configs)) seq_along(configs)))
  }
  if (is.null(configs)) {
    cli::cli_abort("{.arg member_weights} needs an ensemble: pass \\
                    {.arg ensemble_configs} or {.arg ensemble_configs_dir}.")
  }
  w <- as.numeric(member_weights)
  if (length(w) != length(configs) || anyNA(w) || any(!is.finite(w)) ||
      any(w < 0) || sum(w) <= 0) {
    cli::cli_abort(c(
      "{.arg member_weights} must be {length(configs)} finite, \\
       non-negative number{?s} with a positive sum, one per member.",
      x = "Got {length(w)}."
    ))
  }
  keep <- w > 0
  list(configs = configs[keep], weights = w[keep], index = which(keep))
}

# The categorical columns a fit uses.
#
# Configs from `generate_ensemble_configs_native()` record the set they
# were generated for, and every member's width and code mappings follow
# from it. Inference counts distinct values, so a column that is numeric
# on the whole table can look categorical on a fold or a time window of
# it; re-inferring on the fitted rows would then hand the members a schema
# they were not sized for. So a fit with such configs uses the recorded
# set, and checks only what the caller said explicitly against it: a
# column declared categorical that the configs treat as numeric, or an
# empty declaration the configs do not share. Columns the configs treat
# as categorical beyond a declaration are fine -- the generator may have
# inferred them. Configs that record nothing (a Python dump, or a single
# pass with no configs at all) infer as before.
# @keywords internal
.fit_categoricals <- function(X_train, categorical_features, configs) {
  recorded <- .recorded_categoricals(configs)
  if (is.null(recorded)) {
    return(detect_categorical_features(X_train, categorical_features))
  }
  p <- ncol(X_train)
  if (!is.null(recorded$n_features) && recorded$n_features != p) {
    cli::cli_abort(c(
      "The ensemble configs were generated for {recorded$n_features} \\
       predictor{?s}, but {.fn fit} got {p}.",
      i = "Generate them on a matrix with the same columns as the one you \\
           fit on."
    ))
  }
  cat_ix <- recorded$cat_ix
  if (is.null(categorical_features)) return(cat_ix)

  label <- function(j) {
    nm <- colnames(X_train)[j]
    if (is.null(nm)) as.character(j) else paste0(nm, " (", j, ")")
  }
  hint <- c(i = "Pass the model and {.fn generate_ensemble_configs_native} \\
                 the same {.arg categorical_features}.")
  if (!length(categorical_features)) {
    if (length(cat_ix)) {
      cols <- label(cat_ix)
      cli::cli_abort(c(
        "The model declares no categorical columns, but its ensemble \\
         configs were generated treating {.field {cols}} as categorical.",
        hint
      ))
    }
    return(cat_ix)
  }
  # As the declaration resolves on these rows: a declared column past the
  # cardinality ceiling is not categorical here either.
  declared <- intersect(
    detect_categorical_features(X_train, categorical_features),
    as.integer(categorical_features))
  numeric_in_configs <- setdiff(declared, cat_ix)
  if (length(numeric_in_configs)) {
    cols <- label(numeric_in_configs)
    cli::cli_abort(c(
      "{.field {cols}} {?is/are} declared categorical, but the ensemble \\
       configs were generated treating {?it/them} as numeric.",
      hint
    ))
  }
  cat_ix
}

# The schema the configs agree on, or NULL when none records one.
# @keywords internal
.recorded_categoricals <- function(configs) {
  if (is.null(configs)) return(NULL)
  sets <- lapply(configs, function(cfg) cfg$categorical_features)
  has <- !vapply(sets, is.null, logical(1))
  if (!any(has)) return(NULL)
  widths <- lapply(configs, function(cfg) cfg$n_features_in)
  if (!all(has) || length(unique(lapply(sets, sort))) > 1L ||
      length(unique(widths)) > 1L) {
    cli::cli_abort(c(
      "The ensemble's members were generated for different columns.",
      i = "Every member has to come from one call to \\
           {.fn generate_ensemble_configs_native}, or from calls on the \\
           same matrix with the same {.arg categorical_features}."
    ))
  }
  list(cat_ix = sort(as.integer(sets[[1L]])), n_features = widths[[1L]])
}

# @keywords internal
.require_ensemble_for_members <- function(configs) {
  if (!is.null(configs)) return(invisible(TRUE))
  cli::cli_abort(c(
    "{.fn predict_members} needs an ensemble.",
    i = "Build the model with {.arg ensemble_configs} or \\
         {.arg ensemble_configs_dir}; a single forward pass has no members."
  ))
}


# The pre-generated column embedding table, or NULL for a network that
# does not use one. v3 replaced it with RoPE over the feature axis, and
# loading a 2000 x 48 buffer it will never read would be both wasteful and
# misleading about what the model does.
# @keywords internal
.column_embeddings_for <- function(net, device) {
  if (!isTRUE(net$needs_column_embeddings)) return(NULL)
  load_column_embeddings(device = device)
}

# The bar-distribution borders, wherever this generation keeps them. v2
# and v2.6 hang them off a `criterion` submodule; v3 registers them
# directly as `regression_borders`, on both heads.
# @keywords internal
.regression_borders_of <- function(net) {
  b <- net$criterion$borders %||% net$regression_borders
  if (is.null(b)) {
    cli::cli_abort("This network carries no bar-distribution borders.")
  }
  b
}


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

#' Build the TabPFN classifier predictor
#'
#' @param ctx Loaded-model context from [load_backend_model()].
#' @param ensemble_configs_dir Optional path to a directory produced by
#'   `inst/python/tabpfn_dump_ensemble.py --head classifier`. When
#'   supplied, `$predict_proba()` averages over all members; otherwise a
#'   single forward pass is used.
#' @param predict_chunk_size Integer. Max test rows per forward pass.
#' @param softmax_temperature Numeric. Decoder logits are divided by this
#'   before the softmax. Defaults to `0.9`, matching the reference
#'   `TabPFNClassifier` / `TabPFNRegressor` default; set to `1` for the
#'   untempered distribution.
#' @param trace_dir Optional directory. When set, each ensemble member's
#'   post-preprocessing inputs and raw logits are written there in the
#'   same layout the Python parity harness produces, so the two can be
#'   diffed file-for-file. See `inst/parity/`.
#' @param categorical_features Integer vector of 1-based column indices to
#'   treat as categorical, `integer()` to declare none (and infer none), or
#'   `NULL` to infer. Only the ensemble path uses it: a single forward pass
#'   hands the matrix to the network unchanged. See
#'   [detect_categorical_features()] for what inference will and will not
#'   pick up on its own. Configs from [generate_ensemble_configs_native()]
#'   record the set they were generated for, and a fit uses that set; a
#'   declaration here must agree with it.
#' @param kv_cache Condition on the training rows once per `predict()`
#'   call and reuse that across every prediction chunk and ensemble
#'   member, instead of rebuilding the whole context per chunk. Cuts the
#'   cost of predicting many rows from `n_members * n_chunks` passes over
#'   the training set to `n_members`. An ensemble builds one member's
#'   cache at a time, runs it over every chunk and drops it before
#'   building the next, so the call holds one cache rather than one per
#'   member; [tabfound_cache()] is what keeps every member's, on the model.
#'   Off by default, which means no cache is *kept*; a call spanning
#'   several chunks may still build one for itself, see `chunk_cache`.
#'
#'   How close a cached pass is to an uncached one depends on the
#'   generation. On `tabpfn` (v2.5) it is bit-identical. On `tabpfn3` and
#'   `tabpfn35` every statistic comes from the training rows alone, so it
#'   answers the same question, but it is not the same computation: the
#'   test rows reach the network without the training rows beside them, so
#'   every matmul sees a different batch shape and agreement is promised
#'   only up to float32 rounding (a few 1e-7 on the logits where it has
#'   been seen; bit-identical on the released weights in every case
#'   measured on CPU). On `tabpfn26` it can
#'   be a different answer: that generation fits its constant-column and
#'   informative-feature masks over train and test together, and a cache
#'   fits them on train alone -- see [tabpfn26_kv_cache()]. With
#'   `kv_cache = TRUE` the cache is used regardless, as the reference does.
#'   Supported by the `tabpfn` (v2.5), `tabpfn26`, `tabpfn3` and
#'   `tabpfn35` backends.
#' @param chunk_cache When the cache is off (`kv_cache = FALSE`, and none
#'   kept by [tabfound_cache()]) and a `predict()` call spans two or more
#'   `predict_chunk_size` chunks, condition on the training rows once for
#'   that call and reuse it across the chunks, instead of re-encoding the
#'   whole context for every chunk -- typically 1.5 to 3 times faster,
#'   more with more chunks and a larger training set. Nothing is kept: each member's cache is built, used and
#'   dropped within the call. It is used only where it gives the uncached
#'   answer -- bit for bit on `tabpfn`, within the float32 rounding
#'   `kv_cache` describes on `tabpfn3` and `tabpfn35`, and on `tabpfn26`
#'   only for chunks whose masks over train and that chunk equal the
#'   train-only ones; any other chunk runs uncached. It is also skipped
#'   when [estimate_peak_memory()] finds that the cache would not leave the
#'   call comfortable room. `TRUE` by default; `FALSE` re-encodes the
#'   context for every chunk, as before. `kv_cache = TRUE` overrides both
#'   checks.
#' @param save_peak_memory_factor Integer, or `NULL` (default) to disable.
#'   Splits each sublayer's work into this many chunks, shrinking the
#'   attention score matrix each one materialises. Bit-identical output,
#'   lower peak memory, slightly more overhead. Supported by the
#'   `tabpfn26` and `tabpfn3` backends.
#' @param row_chunk_size,col_chunk_size Stage-0-2 chunking, `tabpfn3`
#'   only. The first drives the cell embedding, distribution embedder and
#'   column aggregator a chunk of rows at a time, so the
#'   `(rows, columns, embedding)` tensor is never resident whole; the
#'   second bounds the column-wise pre-pass that builds the distribution
#'   embedder's inducing summaries. Left alone, both take the checkpoint's
#'   own values -- 2048 and 4, which is what the Python reference does by
#'   default on this architecture. `NULL` runs every row in one pass,
#'   which is what this package did before the chunking landed.
#'
#'   Unlike `save_peak_memory_factor` this is not bit-identical: it
#'   changes the batch shapes the attention kernel sees, and on the
#'   package's large fixture it moves the logits by 1.4e-5 of their own
#'   scale -- less than the reference's own chunked pass moves them.
#' @param ensemble_configs The ensemble as a list of member configs, in
#'   place of `ensemble_configs_dir`: what
#'   [generate_ensemble_configs_native()] returns, or any subset of it.
#'   Pass one or the other, not both.
#' @param member_weights Optional non-negative weight per member, in the
#'   order of the configs. The ensemble's probabilities become the
#'   weighted mean of the members' instead of the plain one; weights are
#'   normalised, and a member weighted zero is never run. `NULL` (the
#'   default) is the reference's unweighted mean, unchanged.
#' @keywords internal
tabpfn_classifier <- function(ctx,
                              ensemble_configs_dir = NULL,
                              predict_chunk_size = 1024L,
                              softmax_temperature = 0.9,
                              trace_dir = NULL,
                              categorical_features = NULL,
                              kv_cache = FALSE,
                              chunk_cache = TRUE,
                              save_peak_memory_factor = NULL,
                              row_chunk_size = NA_integer_,
                              col_chunk_size = NA_integer_,
                              ensemble_configs = NULL,
                              member_weights = NULL) {
  .require_kv_cache_support(ctx, kv_cache, save_peak_memory_factor,
                            row_chunk_size, col_chunk_size)
  .check_chunk_cache(chunk_cache)
  net     <- ctx$net
  dev     <- ctx$device
  col_emb <- .column_embeddings_for(net, dev)

  ens <- .resolve_ensemble(ensemble_configs_dir, ensemble_configs,
                           member_weights)
  ensemble_configs <- ens$configs
  member_weights   <- ens$weights
  member_index     <- ens$index
  # The decoder's width, read the way both generations' networks read it.
  n_out_classes    <- as.integer(ctx$config$n_out_classes %||% 10L)

  fit_fn <- function(X, y) {
    if (length(y) != nrow(X)) {
      cli::cli_abort("length(y) must equal nrow(X).")
    }
    X_train <- as.matrix(X); storage.mode(X_train) <- "double"
    if (is.factor(y)) {
      levels_ <- levels(y)
      y_int   <- as.integer(y) - 1L
    } else {
      levels_ <- sort(unique(y))
      y_int   <- match(y, levels_) - 1L
    }
    # Refused here, as TabICL and Mitra do: past the head's width v2.5
    # fails only at predict, on a dimnames mismatch, and v2.6 only once
    # the forward pass sees the labels.
    if (length(levels_) > n_out_classes) {
      cli::cli_abort(c(
        "Target out of range for a {n_out_classes}-class head.",
        x = "{.arg y} has {length(levels_)} classes."
      ))
    }
    # Plain data only: this is what gets copied on fit and written by
    # `tabfound_save()`. The categorical schema is decided here, on the
    # training data, and reused at predict time -- inferring it again from
    # a test batch could disagree with itself.
    list(X_train = X_train, y_train_int = y_int, class_levels = levels_,
         n_train = nrow(X_train),
         categorical_features = .fit_categoricals(
           X_train, categorical_features, ensemble_configs))
  }

  .single_pass_chunk <- function(state, X_test_chunk, cache) {
    x_te <- as_float_tensor(as.matrix(X_test_chunk), device = dev)$unsqueeze(1L)
    out <- if (is.null(cache)) {
      x_tr <- as_float_tensor(state$X_train, device = dev)$unsqueeze(1L)
      y_tr <- as_float_tensor(
        matrix(as.numeric(state$y_train_int), ncol = 1L), device = dev
      )$squeeze(-1L)$unsqueeze(1L)
      torch::with_no_grad(tabpfn_forward(
        net, x_tr, y_tr, x_te, col_emb,
        save_peak_memory_factor = save_peak_memory_factor,
        row_chunk_size = row_chunk_size, col_chunk_size = col_chunk_size))
    } else {
      torch::with_no_grad(tabpfn_forward(
        net, NULL, NULL, x_te, col_emb, kv_cache = cache,
        save_peak_memory_factor = save_peak_memory_factor,
        row_chunk_size = row_chunk_size, col_chunk_size = col_chunk_size))
    }
    logits <- out$logits[1, , 1:length(state$class_levels)]
    if (softmax_temperature != 1) logits <- logits / softmax_temperature
    as.matrix(torch::nnf_softmax(logits, dim = -1L)$cpu())
  }

  # What `run_members_outer()` runs: one member over one chunk, added into
  # that chunk's accumulator. A single forward pass is an ensemble of one.
  .steps <- function(state, pipelines, return_members = FALSE,
                     exact_cache_only = FALSE) {
    if (is.null(ensemble_configs)) {
      return(list(
        start  = function(X) list(X = X, out = NULL),
        add    = function(st, i, cache) {
          cache <- .single_pass_cache(net, cache, state$X_train, st$X, dev,
                                      exact_cache_only)
          st$out <- .single_pass_chunk(state, st$X, cache)
          st
        },
        finish = function(st) st$out
      ))
    }
    ensemble_steps_classifier(
      net = net, col_emb = col_emb,
      X_train = state$X_train, y_train = state$y_train_int,
      configs = ensemble_configs,
      n_classes = length(state$class_levels), device = dev,
      softmax_temperature = softmax_temperature, trace_dir = trace_dir,
      categorical_features = state$categorical_features %||% integer(),
      save_peak_memory_factor = save_peak_memory_factor,
      row_chunk_size = row_chunk_size, col_chunk_size = col_chunk_size,
      pipelines = pipelines, member_weights = member_weights,
      return_members = return_members, exact_cache_only = exact_cache_only
    )
  }

  # Each member's preprocessing is fitted on the training rows, so it is
  # built once per `predict()` and shared by every chunk -- and by the
  # cache builder, which fits the same pipelines.
  .build_pipelines <- function(state) {
    if (is.null(ensemble_configs)) return(NULL)
    member_pipeline_store(state$X_train, ensemble_configs,
                          state$categorical_features %||% integer())
  }

  # Member `i`'s cache, or the single pass's, from the training rows.
  .build_cache_for <- function(state, pipelines, i) {
    if (is.null(ensemble_configs)) {
      x_tr <- as_float_tensor(state$X_train, device = dev)$unsqueeze(1L)
      y_tr <- as_float_tensor(
        matrix(as.numeric(state$y_train_int), ncol = 1L), device = dev
      )$squeeze(-1L)$unsqueeze(1L)
      no_rows <- torch::torch_zeros(c(1L, 0L, x_tr$size(3)), device = dev)
      return(torch::with_no_grad(tabpfn_forward(
        net, x_tr, y_tr, no_rows, col_emb, return_kv_cache = TRUE,
        save_peak_memory_factor = save_peak_memory_factor,
        row_chunk_size = row_chunk_size, col_chunk_size = col_chunk_size
      ))$kv_cache)
    }
    build_member_kv_cache(
      net, col_emb, i, state$y_train_int, ensemble_configs,
      member_y = function(cfg, y) cfg$class_perm[as.integer(y) + 1L],
      pipelines = pipelines, device = dev,
      save_peak_memory_factor = save_peak_memory_factor,
      row_chunk_size = row_chunk_size, col_chunk_size = col_chunk_size
    )
  }

  # Every member's cache at once, for `tabfound_cache()` to keep.
  # Deliberately not built by `fit()`: it is derived from the fitted
  # state, `tabfound_save()` writes it separately, and a torch object
  # outliving its session comes back as a dangling pointer.
  .build_caches <- function(state, pipelines) {
    # A cache carried on the fitted state was built once and, via
    # `tabfound_save()`, possibly in another session. It is what
    # `kv_cache = TRUE` buys, kept.
    if (!is.null(state$kv_caches)) return(state$kv_caches)
    lapply(seq_len(max(1L, length(ensemble_configs))),
           function(i) .build_cache_for(state, pipelines, i))
  }

  # Where each member's cache comes from in one `predict()` call. A kept
  # cache holds every member by design, and is simply read. One built for
  # this call alone -- because `kv_cache = TRUE` asked, or because
  # `chunk_cache` judged it worth it -- is built a member at a time:
  # `run_members_outer()` uses it on every chunk and drops it before the
  # next member's exists, so one cache is alive rather than one per member.
  .member_cache <- function(state, pipelines, n_rows) {
    .cache_source(state, n_rows, function(i) .build_cache_for(state, pipelines, i),
                  list(ctx = ctx, task = "classification", kv_cache = kv_cache,
                       chunk_cache = chunk_cache,
                       opts = list(n_estimators = max(1L, length(ensemble_configs)),
                                   predict_chunk_size = predict_chunk_size,
                                   save_peak_memory_factor = save_peak_memory_factor,
                                   row_chunk_size = row_chunk_size,
                                   col_chunk_size = col_chunk_size)))
  }

  # Per-chunk results, in row order.
  .run <- function(state, X_te, return_members = FALSE) {
    pipelines <- .build_pipelines(state)
    src <- .member_cache(state, pipelines, nrow(X_te))
    run_members_outer(X_te, predict_chunk_size,
                      max(1L, length(ensemble_configs)),
                      .steps(state, pipelines, return_members,
                             exact_cache_only = src$exact),
                      src$get)
  }

  predict_fn <- function(state, newdata, type = "class", ...) {
    X_te <- as.matrix(newdata)
    probs <- .stack_chunks(.run(state, X_te), nrow(X_te))
    colnames(probs) <- as.character(state$class_levels)
    if (type == "prob") return(probs)
    state$class_levels[max.col(probs, ties.method = "first")]
  }

  # Each member's raw logits, untempered and in the original class order,
  # so a caller can weight and temper them however it likes. See
  # [predict_members()].
  predict_members_fn <- function(state, newdata) {
    .require_ensemble_for_members(ensemble_configs)
    parts <- .run(state, as.matrix(newdata), return_members = TRUE)
    members <- .stack_member_chunks(lapply(parts, `[[`, "members"))
    # Zero-weight members were dropped with their configs, so every
    # remaining one runs and `member_weights` is already aligned with
    # them; `member_index` says where they sat in the full ensemble.
    out <- .classifier_members(members, state$class_levels, seq_along(members),
                               member_weights, softmax_temperature,
                               "mean_of_softmax")
    out$member_index <- member_index
    out
  }

  list(fit = fit_fn, predict = predict_fn,
       predict_members = predict_members_fn,
       build_cache = function(state) {
         .build_caches(state, .build_pipelines(state))
       },
       ensemble_configs = ensemble_configs)
}


# ---------------------------------------------------------------------------
# Regressor
# ---------------------------------------------------------------------------

#' Build the TabPFN regressor predictor
#'
#' @inheritParams tabpfn_classifier
#' @keywords internal
tabpfn_regressor <- function(ctx,
                             ensemble_configs_dir = NULL,
                             predict_chunk_size = 1024L,
                             softmax_temperature = 0.9,
                             trace_dir = NULL,
                             categorical_features = NULL,
                             kv_cache = FALSE,
                             chunk_cache = TRUE,
                             save_peak_memory_factor = NULL,
                             row_chunk_size = NA_integer_,
                             col_chunk_size = NA_integer_,
                             ensemble_configs = NULL,
                             member_weights = NULL) {
  .require_kv_cache_support(ctx, kv_cache, save_peak_memory_factor,
                            row_chunk_size, col_chunk_size)
  .check_chunk_cache(chunk_cache)
  net     <- ctx$net
  dev     <- ctx$device
  col_emb <- .column_embeddings_for(net, dev)
  borders <- .regression_borders_of(net)$to(device = dev)

  ens <- .resolve_ensemble(ensemble_configs_dir, ensemble_configs,
                           member_weights)
  ensemble_configs <- ens$configs
  member_weights   <- ens$weights
  member_index     <- ens$index

  fit_fn <- function(X, y) {
    if (length(y) != nrow(X)) {
      cli::cli_abort("length(y) must equal nrow(X).")
    }
    X_train <- as.matrix(X); storage.mode(X_train) <- "double"
    y <- as.numeric(y)
    # The bar-distribution borders live in z-normalized target space:
    # the reference standardizes y before the forward pass and
    # un-standardizes predictions. Population std (ddof = 0) + eps.
    y_mean <- mean(y)
    y_std  <- sqrt(mean((y - y_mean) ^ 2)) + 1e-20
    list(X_train = X_train, y_train = y, y_mean = y_mean, y_std = y_std,
         n_train = nrow(X_train),
         categorical_features = .fit_categoricals(
           X_train, categorical_features, ensemble_configs))
  }

  # The tempered logits of one chunk of test rows, `(rows, n_bins)`. The
  # temperature applies to all three output types alike: a draw has to come
  # from the distribution the mean and the quantiles beside it describe.
  .single_pass_logits <- function(state, X_test_chunk, cache) {
    x_te <- as_float_tensor(as.matrix(X_test_chunk), device = dev)$unsqueeze(1L)
    out <- if (is.null(cache)) {
      x_tr <- as_float_tensor(state$X_train, device = dev)$unsqueeze(1L)
      y_z  <- (state$y_train - state$y_mean) / state$y_std
      y_tr <- as_float_tensor(matrix(y_z, ncol = 1L),
                              device = dev)$squeeze(-1L)$unsqueeze(1L)
      torch::with_no_grad(tabpfn_forward(
        net, x_tr, y_tr, x_te, col_emb,
        save_peak_memory_factor = save_peak_memory_factor,
        row_chunk_size = row_chunk_size, col_chunk_size = col_chunk_size))
    } else {
      torch::with_no_grad(tabpfn_forward(
        net, NULL, NULL, x_te, col_emb, kv_cache = cache,
        save_peak_memory_factor = save_peak_memory_factor,
        row_chunk_size = row_chunk_size, col_chunk_size = col_chunk_size))
    }
    logits <- out$logits[1, , ]
    if (softmax_temperature != 1) logits <- logits / softmax_temperature
    logits
  }

  .single_pass_chunk <- function(state, X_test_chunk, quantiles, cache,
                                 pipelines = NULL) {
    logits <- .single_pass_logits(state, X_test_chunk, cache)
    list(
      mean      = as.numeric(bar_logits_to_mean(logits, borders)$cpu()) *
                    state$y_std + state$y_mean,
      quantiles = as.matrix(bar_logits_to_quantiles(logits, borders, quantiles)$cpu()) *
                    state$y_std + state$y_mean
    )
  }

  # See the classifier's `.steps()`.
  .steps <- function(state, pipelines, quantiles, return_members = FALSE,
                     exact_cache_only = FALSE, want_logits = FALSE) {
    if (is.null(ensemble_configs)) {
      return(list(
        start  = function(X) list(X = X, out = NULL),
        add    = function(st, i, cache) {
          cache <- .single_pass_cache(net, cache, state$X_train, st$X, dev,
                                      exact_cache_only)
          st$out <- .single_pass_chunk(state, st$X, quantiles, cache)
          st
        },
        finish = function(st) st$out
      ))
    }
    ensemble_steps_regressor(
      net, col_emb, state$X_train, state$y_train,
      configs = ensemble_configs, borders = borders,
      quantiles = quantiles, device = dev,
      softmax_temperature = softmax_temperature, trace_dir = trace_dir,
      categorical_features = state$categorical_features %||% integer(),
      save_peak_memory_factor = save_peak_memory_factor,
      row_chunk_size = row_chunk_size, col_chunk_size = col_chunk_size,
      pipelines = pipelines, member_weights = member_weights,
      return_members = return_members, exact_cache_only = exact_cache_only,
      want_logits = want_logits
    )
  }

  # One fit per member per `predict()`; see the classifier.
  .build_pipelines <- function(state) {
    if (is.null(ensemble_configs)) return(NULL)
    member_pipeline_store(state$X_train, ensemble_configs,
                          state$categorical_features %||% integer())
  }

  # See the classifier's `.build_cache_for()`. The per-member target is
  # the z-standardised one, put through that member's target transform
  # where it has one.
  .build_cache_for <- function(state, pipelines, i) {
    y_z <- (state$y_train - state$y_mean) / state$y_std
    if (is.null(ensemble_configs)) {
      x_tr <- as_float_tensor(state$X_train, device = dev)$unsqueeze(1L)
      y_tr <- as_float_tensor(matrix(y_z, ncol = 1L),
                              device = dev)$squeeze(-1L)$unsqueeze(1L)
      no_rows <- torch::torch_zeros(c(1L, 0L, x_tr$size(3)), device = dev)
      return(torch::with_no_grad(tabpfn_forward(
        net, x_tr, y_tr, no_rows, col_emb, return_kv_cache = TRUE,
        save_peak_memory_factor = save_peak_memory_factor,
        row_chunk_size = row_chunk_size, col_chunk_size = col_chunk_size
      ))$kv_cache)
    }
    build_member_kv_cache(
      net, col_emb, i, y_z, ensemble_configs,
      member_y = function(cfg, y) {
        if (is.null(cfg$target_transform_lambda)) return(y)
        apply_target_transform(
          y, fit_target_transform_state(y, cfg$target_transform_lambda[1]))
      },
      pipelines = pipelines, device = dev,
      save_peak_memory_factor = save_peak_memory_factor,
      row_chunk_size = row_chunk_size, col_chunk_size = col_chunk_size
    )
  }

  # See the classifier's `.build_caches()` and `.member_cache()`.
  .build_caches <- function(state, pipelines) {
    if (!is.null(state$kv_caches)) return(state$kv_caches)
    lapply(seq_len(max(1L, length(ensemble_configs))),
           function(i) .build_cache_for(state, pipelines, i))
  }

  .member_cache <- function(state, pipelines, n_rows) {
    .cache_source(state, n_rows, function(i) .build_cache_for(state, pipelines, i),
                  list(ctx = ctx, task = "regression", kv_cache = kv_cache,
                       chunk_cache = chunk_cache,
                       opts = list(n_estimators = max(1L, length(ensemble_configs)),
                                   predict_chunk_size = predict_chunk_size,
                                   save_peak_memory_factor = save_peak_memory_factor,
                                   row_chunk_size = row_chunk_size,
                                   col_chunk_size = col_chunk_size)))
  }

  .run <- function(state, X_te, quantiles, return_members = FALSE,
                   want_logits = FALSE) {
    pipelines <- .build_pipelines(state)
    src <- .member_cache(state, pipelines, nrow(X_te))
    run_members_outer(X_te, predict_chunk_size,
                      max(1L, length(ensemble_configs)),
                      .steps(state, pipelines, quantiles, return_members,
                             exact_cache_only = src$exact,
                             want_logits = want_logits),
                      src$get)
  }

  .common <- function(state, newdata, quantiles) {
    parts <- .run(state, as.matrix(newdata), quantiles)
    if (length(parts) == 1L) return(parts[[1L]])
    list(mean      = unlist(lapply(parts, `[[`, "mean")),
         quantiles = do.call(rbind, lapply(parts, `[[`, "quantiles")))
  }

  predict_fn <- function(state, newdata, type = "mean",
                         quantiles = c(0.1, 0.5, 0.9),
                         n_samples = 100L, seed = NULL, ...) {
    if (type == "mean") {
      return(.common(state, newdata, quantiles = 0.5)$mean)
    }
    if (type == "quantiles") {
      q <- .common(state, newdata, quantiles = quantiles)$quantiles
      colnames(q) <- .quantile_colnames(quantiles)
      return(q)
    }
    # type == "sample".
    #
    # With an ensemble, sampling goes through the same object the mean
    # and the quantiles do: the members' bucket probabilities, translated
    # onto shared borders and averaged, are the ensemble's predictive
    # distribution. The reference already takes its log and hands that to
    # the head as pseudo-logits for `mean()` and `icdf()`; drawing from
    # the same pseudo-logits is the ensemble's sampler, and it is what
    # makes a draw agree with the quantiles reported beside it. (This
    # used to warn and quietly use one unensembled forward pass.)
    if (!is.null(ensemble_configs)) {
      # Drawn on the z-scale borders and rescaled in double, like the mean
      # and the quantiles: see `apply_ensemble_predict_regressor()`. Each
      # chunk's pseudo-logits stay a tensor and are decoded in turn, from
      # uniforms drawn once for every row, so the seed fixes the draw
      # whatever the chunking.
      X_te <- as.matrix(newdata)
      parts <- .run(state, X_te, quantiles = 0.5, want_logits = TRUE)
      chunk <- as.integer(predict_chunk_size)
      return(.bar_samples_over_chunks(
        nrow(X_te), chunk,
        function(s, e) parts[[(s - 1L) %/% chunk + 1L]]$pseudo_logits,
        borders, n_samples = n_samples, seed = seed) *
          state$y_std + state$y_mean)
    }
    # The same chunked, cache-aware forward the mean and the quantiles
    # run. This used to be one uncached pass over all of `newdata`, so
    # its peak grew with the test set and `kv_cache = TRUE` did nothing
    # for it.
    # The cache comes from where the mean's does, so `kv_cache`,
    # `chunk_cache` and the per-chunk exactness check apply alike.
    X_te <- as.matrix(newdata)
    src <- .member_cache(state, NULL, nrow(X_te))
    cache <- src$get(1L)
    .bar_samples_over_chunks(
      nrow(X_te), predict_chunk_size,
      function(s, e) {
        X_chunk <- X_te[s:e, , drop = FALSE]
        .single_pass_logits(state, X_chunk,
                            .single_pass_cache(net, cache, state$X_train,
                                               X_chunk, dev, src$exact))
      },
      borders, n_samples = n_samples, seed = seed) *
      state$y_std + state$y_mean
  }

  # Each member's bucket probabilities, tempered and translated onto the
  # shared grid -- the exact objects the ensemble averages -- with that
  # grid's borders on the raw y scale. See [predict_members()].
  predict_members_fn <- function(state, newdata) {
    .require_ensemble_for_members(ensemble_configs)
    parts <- .run(state, as.matrix(newdata), quantiles = 0.5,
                  return_members = TRUE)
    members <- .stack_member_chunks(lapply(parts, `[[`, "members"))
    list(probs = members,
         borders = as.numeric(borders$cpu()) * state$y_std + state$y_mean,
         member_index = member_index,
         member_weights = member_weights,
         softmax_temperature = softmax_temperature,
         combine = "bar_mixture")
  }

  list(fit = fit_fn, predict = predict_fn,
       predict_members = predict_members_fn,
       build_cache = function(state) {
         .build_caches(state, .build_pipelines(state))
       },
       types = c("mean", "quantiles", "sample"),
       borders = as.numeric(borders$cpu()),
       ensemble_configs = ensemble_configs)
}


# ---------------------------------------------------------------------------
# Architecture description
# ---------------------------------------------------------------------------

#' Stage list for the TabPFN v2.5 diagram
#'
#' One embedding pass, then 24 identical layers that each attend twice --
#' across a row's feature groups, then down each feature's column -- and
#' a two-layer decoder. The two attentions are the architecture: nothing
#' else in the stack mixes information between rows or between columns.
#'
#' @param config The checkpoint's parsed `config.json`.
#' @param task `"classification"` or `"regression"`.
#' @keywords internal
tabpfn_describe <- function(config, task) {
  E   <- as.integer(config$embedding_dim)
  H   <- as.integer(config$n_heads %||% 3L)
  L   <- as.integer(config$n_layers)
  ff  <- as.integer(config$mlp_hidden_dim %||% (2L * E))
  grp <- as.integer(config$features_per_group %||% 3L)
  clf <- identical(config$head, "classifier")
  n_out <- if (clf) as.integer(config$n_out_classes %||% 10L)
           else as.integer(config$n_bar_bins %||% 5000L)
  ver <- config$tabpfn_version %||% "2"
  lyr <- "transformer_encoder.layers.0"
  # The regressor's encoder is an MLP; its width is set the way the
  # network sets it.
  enc_hidden <- as.integer(config$encoder_mlp_hidden_dim %||%
                             config$mlp_hidden_dim %||% 1024L)

  stages <- list(
    arch_input_stage(),
    arch_stage(
      "encoder", "Feature-group encoder", kind = "embed", group = "Embed",
      detail = if (clf)
        sprintf("Linear(%d -> %d), no bias: %d values + %d NaN flags",
                2L * grp, E, grp, grp)
      else sprintf("MLP(%d -> %d -> %d), no bias: %d values + %d NaN flags",
                   2L * grp, enc_hidden, E, grp, grp),
      shape = "(B, n, F, E)", prefix = "encoder"),
    arch_stage(
      "y_encoder", "Target encoder", kind = "embed", group = "Embed",
      detail = "Linear(2 -> E); joins as an extra column on every row (test rows embed a missing value)",
      join = "concat",
      prefix = "y_encoder"),
    arch_stage(
      "pos", "Feature positional embedding", kind = "embed", group = "Embed",
      detail = sprintf("subspace: fixed 48-d per column, Linear(48 -> %d)", E),
      join = "add",
      prefix = "feature_positional_embedding_embeddings"),
    arch_stage(
      "think", "Thinking rows", kind = "embed", group = "Embed",
      detail = "64 learned rows prepended to the context",
      join = "prepend",
      shape = "(B, 64 + n, F + 1, E)",
      prefix = "add_thinking_tokens"),
    arch_stage(
      "layers", "Per-feature encoder layer", kind = "attention",
      group = "Transformer", repeats = L,
      detail = sprintf("post-norm; %d heads of %d; MLP %d -> %d", H,
                       as.integer(E / H), E, ff),
      shape = "(B, 64 + n, F + 1, E)", prefix = "transformer_encoder",
      # Post-norm: each norm runs after its residual add, outside it.
      children = list(
        arch_residual(arch_stage(
          "a_feat", "Attention between features", kind = "attention",
          axis = "features", attn = arch_attn("all"),
          prefix = paste0(lyr, ".self_attn_between_features"))),
        arch_stage("ln1", "LayerNorm", kind = "norm",
                   prefix = paste0(lyr, ".layer_norms.0")),
        # Keys are the context rows (thinking and training); test rows
        # read the first head's keys and values only.
        arch_residual(arch_stage(
          "a_item", "Attention between items", kind = "attention",
          axis = "rows", attn = arch_attn("context rows", kv_heads_test = 1L),
          prefix = paste0(lyr, ".self_attn_between_items"))),
        arch_stage("ln2", "LayerNorm", kind = "norm",
                   prefix = paste0(lyr, ".layer_norms.1")),
        arch_residual(arch_stage("mlp", "MLP, GELU", kind = "ffn",
                                 ffn = arch_ffn(E, ff, bias = FALSE),
                                 prefix = paste0(lyr, ".mlp"))),
        arch_stage("ln3", "LayerNorm", kind = "norm",
                   prefix = paste0(lyr, ".layer_norms.2"))
      )),
    arch_stage(
      "decoder", "Decoder MLP", kind = "decode", group = "Decode",
      detail = sprintf("target column only: %d -> 384 -> %d, GELU", E, n_out),
      shape = sprintf("(n_test, %d)", n_out),
      prefix = "decoder_dict"),
    if (clf)
      arch_output_stage("Class logits",
                        detail = sprintf("%d slots; softmax over the classes seen", n_out))
    else
      arch_output_stage("Bar distribution",
                        detail = sprintf("%d bins over the scaled target", n_out))
  )

  list(
    title = sprintf("TabPFN v%s - %s", ver,
                    if (clf) "classifier" else "regressor"),
    subtitle = "Prior-Labs  -  per-feature transformer, two-way attention",
    facts = c(
      "Layers"              = L,
      "Embedding width"     = E,
      "Attention heads"     = sprintf("%d x %d", H, as.integer(E / H)),
      "Feed-forward"        = arch_ff_fact(ff, E),
      "Features per group"  = grp,
      "Thinking rows"       = 64L,
      "Attention per layer" = "2 (features, rows)",
      "Output width"        = n_out,
      "Normalisation"       = "LayerNorm, post, affine-free",
      "KV cache"            = "exact"
    ),
    stages = Filter(Negate(is.null), stages)
  )
}


# ---------------------------------------------------------------------------
# Memory scaling
# ---------------------------------------------------------------------------

# Pull a dimension out of the config's recorded parameter shapes, which
# the converted checkpoints carry precisely so questions like "how wide
# is a head?" can be answered without the weights.
# @keywords internal
.shape_dim <- function(config, key, index, default) {
  s <- config$state_dict_shapes[[key]]
  if (is.null(s) || length(s) < index) return(default)
  as.numeric(unlist(s)[index])
}

#' TabPFN v2's peak-memory shapes
#'
#' A per-feature transformer: the state is `rows x feature-groups x
#' embedding_dim`, with three columns to a group and the target riding
#' along as one more group. Every layer attends twice -- across rows for
#' each feature group, then across feature groups for each row -- so the
#' two sublayers are separate stages with quite different score shapes.
#'
#' Both v2.5 and v2.6 use this; `save_peak_memory_factor`, which v2.6
#' honours, is applied by the core rather than here, since it divides
#' whatever the stages turn out to be.
#'
#' @inheritParams mitra_peak_terms
#' @keywords internal
tabpfn_peak_terms <- function(n_context, n_query, n_features, opts, config) {
  e <- as.numeric(config$embedding_dim)
  h <- as.numeric(config$n_heads)
  l <- as.numeric(config$n_layers)
  gs <- as.numeric(config$features_per_group %||% 3)
  cap <- as.numeric(config$max_num_features %||% Inf)
  p <- min(n_features, if (is.finite(cap)) cap else n_features)
  # Feature groups, plus one for the target's own token.
  fg <- max(1, ceiling(p / gs)) + 1
  think <- .shape_dim(config, "add_thinking_tokens.row_token_values", 1L, 0)
  hd <- .shape_dim(config,
                   "transformer_encoder.layers.0.self_attn_between_items._w_qkv",
                   3L, e / max(h, 1))

  nq <- .resident_query(n_query, opts)
  n  <- n_context + nq + think
  # The ensemble is one pass per stored config; without a dump loaded
  # there is exactly one member.
  n_est <- max(1, as.numeric(opts$n_estimators %||% 1))

  list(
    stages = list(
      list(name = "attention between items",
           act = n * fg * e,
           # No mask, so torch's fused SDPA takes a memory-efficient
           # kernel and the `(n, n)` scores are never materialised. See
           # the note in `.icl_family_terms()` for the measurement.
           att = 0),
      list(name = "attention between features",
           act = n * fg * e,
           # Unmasked as well, and over the feature axis rather than the
           # row axis, so its scores would be `fg x fg` even if they were
           # materialised. They are not.
           att = 0)
    ),
    # The cache keeps head 0's keys and values only -- the test-row branch
    # broadcasts one head across all of them -- which is why this is
    # `head_dim` and not `embedding_dim` wide. One member's at a time
    # unless the cache is kept on the model.
    persistent = .tabpfn_live_caches(opts, n_est) * l * 2 * fg * n_context * hd,
    n_estimators = n_est
  )
}


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

#' @keywords internal
register_tabpfn_backend <- function() {
  register_backend(
    name          = "tabpfn",
    build         = tabpfn_build,
    translate_key = tabpfn_translate_key,
    detect        = tabpfn_detect,
    task_of       = tabpfn_task_of,
    classifier    = tabpfn_classifier,
    regressor     = tabpfn_regressor,
    describe      = tabpfn_describe,
    peak_terms    = tabpfn_peak_terms,
    # NaN is a first-class input: the encoder appends an is-missing
    # indicator channel alongside the zero-filled value.
    kv_cache_capable = TRUE,
    handles_missing = TRUE,
    description   = "TabPFN v2 per-feature transformer (Prior-Labs)",
    parity        = "tabpfn (PyPI)"
  )
}
