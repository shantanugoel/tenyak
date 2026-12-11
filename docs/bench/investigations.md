# Investigations (Qwen4-35B-A3B)

One-line results of the experiments run to settle design questions. Each row
gives the answer and the number that decided it. The full write-ups, with
commands, profiles and the reasoning, are in the pre-split file:
[`docs/BENCH.md` at `v0.8.0`](https://github.com/shantanugoel/tenyak/blob/v0.8.0/docs/BENCH.md).
Use `git show v0.8.0:docs/BENCH.md` locally.

## Kept: wins

| topic | result |
|---|---|
| QSA attention and indexer rewrite (flash-decoding, query-tiled scoring) | decode at 64k: 76.7 → 50.8 ms. Attention 37× faster, indexer 3.3× |
| n-gram table: `MADV_RANDOM`, 8-thread gather, next-chunk `WILLNEED` | prefill per 2k chunk at 64k: 6.3 → 2.06 s (I/O amplification had been 200×) |
| parallel weight promotion (12 threads) | cold 2k-prompt first token: 100 → 27 s, then per-expert partial residency: about 2.4 s |
| prefill chunk 16384 | +6.6% at 32k over 8192. 32768 is slower |
| narrow MoE tile, T = 17..255 | +1.4% at 32 streams. Bit-identical. The +7.5% first reported was a profiler artefact |
| FP8 drafter (`TENYAK_DFLASH_FP8`) with the FP8 `lm_head` slice | −8.0% ms/token at 1 stream, acceptance unchanged. No gain at 4 streams |
| FP8 skinny GEMM at the drafter's shapes | 1.88–1.93×, exactly the byte ratio. Bit-identical |
| hyper-connection small kernels up to 16 rows | made speculation exact (3+ row verifies had flipped near-ties) |
| tensor-core vision attention | 2.0–3.1× faster encode |

## Rejected: measured losses or no gain

| idea | result |
|---|---|
| `O_DIRECT` reads for the n-gram table | −6.5% decode. Frees no page cache: prefill's `WILLNEED` fills it anyway |
| same, under memory pressure (8 × 128k) | the page cache still wins by 3.3%: it is a free adaptive hot-row cache (about 22% hits) |
| prefetching n-gram rows for draft tokens | −3.7%: about 144 syscalls to hide a 0.154 ms gather |
| n-gram gather fan-out (rows/8) | −2.5% decode when the table is warm. The default stays rows/64 |
| blocking CUDA sync / CPU affinity | blocking sync −2%. Pinning to the fast cores: no change |
| two-stream MoE + GDN overlap in prefill (ISO) | 4.5–5.3%, not 10–20%. The two kernels cannot share an SM (shared memory) |
| W8A8 FP8 MMA for MoE prefill | no ceiling to raise: the MoE runs at 15–33 of 103 TFLOP/s, latency-bound |
| slab allocator for small tensors | would save about 13 MiB, not GiB |
| MTP before the rollback and verify work | 0.92× at k=1 on real text. Random-id prompts showed a fake 1.64× |

## Corrections to earlier claims

| claim | measured |
|---|---|
| FP8 decode GEMV at 160–200 GB/s | 207–224 GB/s (BF16: 223–234). Widening the loads is worth 0.26–0.55 ms/token at most |
| MoE BM=64 prefill tile 12% slower | void: the knob never changed the kernel. Still untested |
| uniform-router expert count at B=32 (163/layer) | real routing touches 56–64 experts/layer |
| 16 n-gram rows/token | 13.47 on real prose. Page residency is still about 1.8× below the model's prediction |
| the indexer is minor in prefill | 9.5% at 128k, 30% at 512k, 48% at 1M. Slab-streaming would remove about 42% of its traffic |
| QSA tie-break decides most selections | only 0.01–0.02% of rows have a real tie |
| `memplan`: 4 × 512k fits with BF16 weights | it does not (129.2 of 121.7 GiB). It now counts the n-gram table and `MemAvailable` |

## Quality gates and their limits

| gate | floor | what it catches |
|---|---|---|
| `nllcheck` argmax + NLL shift | 92.1–92.7% agreement (chunk 1024 vs 2048) | gross errors. Large-T fast paths sit inside the floor (92.32%) |
| `nllcheck` KLD | 2.8e-2 mean, 2.4e-1 p99 | format changes: nvfp4 without block scales scores 44× the floor. It misses a 1.1× scale bug |
| `kvqcheck` | bit-exact against a host reference | quantiser bugs that KLD misses |
