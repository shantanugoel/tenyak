<!-- historical snapshot: moved from docs/DESIGN.md §4 (issue #266); dated measurements stay in bench/ and release notes -->
# Performance model (historical detail)

* **Decode** is weight-bandwidth bound: ~6.6 GB/token as stored at 233 GB/s is a
  28.3 ms floor (BF16). The coded dense weights (#60) read 0.86 GB less, so the floor
  to hold a token against is the bytes-actually-read one (24.84 ms BF16 / 20.56 ms FP8 at 8k at
  `dad706b`, `tools/prof/floor.py --coded-log`), and the engine runs at 1.14× of it (28.22 / 23.44 ms,
  the same commit). #71's coded hyper-connection weights take another 0.16 GB off that floor (19.89 ms
  FP8 at 8k), where the step measures 22.61 ms — 1.137× of the new floor. Kernels use
  programmatic dependent launch, so small kernels hide under the next GEMV's
  weight prefetch, and decode graphs are replayed up to 64 rows: a pass is captured
  on its key's second sighting, once the weights are resident and the coded copy
  has settled, and the cache holds 64 graphs and is flushed whole when
  full (`tenyak:graph_*` in `crates/tenyak-serve/README.md` measures this policy).
  One driver, `Runtime::graph_pass` (`runner/graph.rs`), does this for every model:
  a runner supplies its key, its exclusions and `capture_ready`.
  The graph key is `(t, ngroups, gdn_chunked, nrows, rec, mrope)`: per-group
  lengths reach kernels as device data, so batches with the same row count, group
  count and DeltaNet branch reuse one graph.
* **Speculative decoding** reads dense weights once per step for several
  tokens, but each extra verify row costs ~5–8 ms of distinct expert reads,
  which caps the gain at ~1.3× (MTP) to ~1.7× (DFlash2) at one stream. Every
  verify-path kernel computes row i exactly as a one-row forward would, so
  speculative output is **bit-identical** to plain decoding.  The accept and
  settle loop exists once, in `spec.rs`; a model supplies the precheck,
  snapshot, rollback and sync hooks (`arch/qwen4/verify.rs`,
  `arch/inkling2/verify.rs`).
* **Batching** shares dense reads and overlapping expert reads: 32 real
  streams touch 56–64 of 256 experts per layer.
* **Prefill** touches every expert per chunk (a 128-token chunk already hits
  ~98%), so larger chunks amortise the 60 GiB of experts: the default chunk
  is 16384 rows, ~5,300 tok/s, ~1.45× above the GEMM roofs. At long context
  the indexer grows: 9.5% of prefill at 128k, 30% at 512k, 48% at 1M.
* **Cold boot** is disk-bound: 67.7 GiB (72.7 GB) at 10.8 GB/s is ~6.7 s.
