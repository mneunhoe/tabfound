# Memory across repeated Kumo fits on `"mps"`

Measured 30 Nov 2026 on an M-series Mac with 48 GB, Homebrew R 4.6.2,
torch 0.17.0 (libtorch 2.8). Each step: `tabular_regressor(..., device = "mps")`,
`fit()` on 4,145 synthetic rows, `predict(type = "mean")` and
`predict(type = "quantiles", 103 probs)` on 2,070 rows, 8 members (the
default). "footprint" is `footprint -p` right after the step;
"settled" is the same a few seconds later (Metal releases asynchronously).
"driver" is the MPS allocator's driver-allocated bytes, live plus cached.

## Cause

The memory is torch's MPS caching allocator, not tabfound tensors. Live
MPS tensors stayed under 1 GB throughout. The allocator keeps every freed
buffer in size pools and returns them only near its high-water mark, which
is 1.4–1.7 times Metal's recommended working set and so above physical
memory on this Mac. Each new table shape needs buffers of new sizes, so it
adds pools. A repeated shape reuses them, and memory stays flat.

RSS (`ps`, `/usr/bin/time`'s "maximum resident set size") does not count
these buffers. They appear as "Owned physical footprint (unmapped)
(graphics)" in `footprint`, and as "peak memory footprint" in
`/usr/bin/time -l`.

## Kumo small, origin/main (no release)

| step | p  | footprint | driver  |
|------|----|-----------|---------|
| 1    | 19 | 11.0 GB   | 9.7 GB  |
| 2    | 47 | 20.0 GB   | 18.1 GB |
| 3    | 29 | 20.0 GB   | 17.9 GB |
| 4    | 57 | 28.0 GB   | 25.3 GB |
| 5–7  | 57 | 28.0 GB   | 25.3 GB |

- `gc()` between fits: no change (29 GB). The buffers are already free;
  they are cached.
- MPS `emptyCache()` alone: 16–17 GB right after each step, driver back to
  2–9 GB.
- `gc()` and `emptyCache()`: 1.1–1.9 GB settled after every step.
- `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.2` (no code): capped at 11 GB, about
  20% slower (more system time).

## With this branch (release on exit from `predict()`)

Kumo small, 19/47/29/57/57/57: settled 1.2, 1.9, 2.1, 2.5, 2.4, 3.1 GB.
Fit times were unchanged (12–21 s against 11–18 s). Predictions were
bit-identical to `origin/main` for every step.

Kumo large, 19/47/29/57/57: every fit completes (43, 62, 48, 68, 65 s).
Settled footprint was 2.3, 3.1, 3.5, 3.8, 4.0 GB. On `origin/main` the
same sequence held 45 GB and filled swap at the 57-column fit. The
57-column predictions are bit-identical to a fresh process's.

## The peak within one call

One 57-column Kumo large fit in a fresh process (`WITHIN=<level>
./run.sh ... large none 57`):

| in-call release (`tabfound.mps_release_within`) | peak footprint | time |
|---|---|---|
| none (end of call only)                        | 36.4 GB | 57 s |
| chunks: between members and query chunks (default) | 29.8 GB | 61 s |
| layers: also between network layers            | 29.0 GB | 88 s |
| for comparison: `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.25` | 26.9 GB | 71 s |

`estimate_peak_memory()` gives 18.3 GB of transient memory for this call,
largest in the row interaction stage. Add weights and process baseline,
and that matches what is left at "chunks", so the rest is working set.
To lower it, use the existing knobs (`save_peak_memory_factor`, a smaller
`row_chunk_size`). Predictions are bit-identical at every level.

The whole large 19/47/29/57/57 run, with release at chunks and at the end
of each call: peak 32.1 GB against 37.6 GB with release at the end only.
Fit times were 39, 54, 44, 62 and 62 s, and memory settled at 2.3–4.1 GB.
Predictions are bit-identical to the end-of-call-only run.

## Note for R torch upstream

R torch 0.17 binds `cuda_empty_cache()` but has no MPS equivalent of
PyTorch's `torch.mps.empty_cache()`. tabfound calls libtorch's
`at::mps::MPSHooks::emptyCache() const` through `.C()`. That works
because the function never reads `this`, but a proper binding would be
better.
