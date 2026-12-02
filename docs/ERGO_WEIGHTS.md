# Amazon Ergo: loading the released weights, and the v2 MoE kernel

Results of 2 Dec 2026. The loader and the v2 kernel pass their CPU tests (14 existing Ergo tests and 24 new ones). The
v2 kernel compiles for trn2 with no spills, and one decode layer runs 28 to 37 percent faster with v2 than with v1 on a
trn2.48xlarge (tables below). Timings are for one decode layer with random weights at Ergo's shapes.

## The released checkpoint

Read from the Hugging Face index and the headers of shards 1 to 3 of `Amazon-FMR/Ergo` (MXFP4, 626 GB, 65 files).

| Fact | Value |
|---|---|
| Tensors | 1,275 (3 global, 12 for layer 0, 20 for each of layers 1 to 63) |
| Where a layer lives | Layer `L` is wholly in file `L + 2`. File 1 holds the embedding, the output head and the final norm |
| Routed experts | `up_proj` U8 `[256, 4096, 4096]`, `up_proj_scale` U8 `[256, 4096, 256]`, `down_proj` U8 `[256, 8192, 2048]`, `down_proj_scale` U8 `[256, 8192, 128]` |
| Everything else in a layer | BF16 weights, F32 norms and gates (`attention.wqkv.weight` is `[10240, 8192]`) |
| Embedding and head | `tok_embeddings.weight` F32 `[262144, 8192]` (8 GiB), `output.weight` BF16 (4 GiB) |

The shapes match what [`trnrt/models/ergo.py`](../trnrt/models/ergo.py) already expects.

## Cutting it for 64 ranks

[`trnrt/models/ergo_weights.py`](../trnrt/models/ergo_weights.py) reads the checkpoint and cuts one layer for one rank
or for all ranks. [`tools/pack_ergo_tp64.py`](../tools/pack_ergo_tp64.py) writes the result to disk.

| Part | Rank `r` gets |
|---|---|
| Attention | query head `r`, key and value head `r // 8`, the matching `wo` columns |
| Routed experts | intermediate rows `64 r` to `64 r + 63` of every expert (up), the matching 32 bytes of each down row |
| Shared expert, dense layer 0 | `1/64` of the intermediate dimension |
| Embedding and head | `1/64` of the vocabulary rows (the model file does not define this cut) |
| Norms, residual gates, router | a full copy |

```bash
python tools/pack_ergo_tp64.py --checkpoint /data/Ergo --validate-only     # names, dtypes, shapes; reads no weights
python tools/pack_ergo_tp64.py --checkpoint /data/Ergo --out /data/ergo-tp64 --layout v2 --vocab
```

The tool reads one layer at a time (about 10 GB in memory) and skips files that exist. The output is the checkpoint's
size, because bytes are rearranged and never re-quantised. One MoE layer is 136 MiB of packed experts per rank, so the
experts take about 8.4 GiB per logical core.

## The v2 MoE kernel

[`trnrt/kernels/ergo_moe_mxfp4_v2.py`](../trnrt/kernels/ergo_moe_mxfp4_v2.py) computes the same numbers as the v1
kernel in [ERGO_GATE2.md](ERGO_GATE2.md) with fewer, wider instructions. The up scales are stored half-major
(`pack_rank_mxfp4_weights_v2`): the same bytes, in the order the wide decode reads them.

| Step | v1 | v2 |
|---|---|---|
| Up projection | 64 tiles, about 12 small instructions each | 8 blocks of 8 tiles, one lookup and one scale broadcast per block |
| Up accumulation | one SBUF add per tile and half | one PSUM accumulation over all 64 tiles |
| Down projection | 64 tiles of 128 columns | 16 chunks of 512 columns, activation stationary |
| Instructions per (token, expert) pair | about 1,800 (count of the loops) | about 650 (count of the loops) |

### Compiler instruction count

One decode layer (attention and MoE, TP=64, synthetic weights at Ergo's shapes): the compiler's "instructions in the
largest block" per core, `bench_ergo_gate1_trn2.py --mode cpu-compile`, SDK 2.32 container, CPU host. The v1 column
reproduces the 9,267 and 148,167 of [ERGO_GATE2.md](ERGO_GATE2.md).

| Users | v1 | v2 | Fewer |
|---|---|---|---|
| 1 | 9,267 | 2,394 | 3.9x |
| 4 | 37,047 | 9,558 | 3.9x |
| 16 | 148,167 | 38,214 | 3.9x |

The counts are the same at 512 and at 8,192 tokens of cache, with no register spills. The compiler rejects a tuple as a
`for` loop target, so the two nibble halves are written out in the kernel.

### Device timing

One decode layer, 64 ranks (TP=64, LNC 2) on one trn2.48xlarge, random weights at Ergo's shapes, the method of
[ERGO_GATE2.md](ERGO_GATE2.md) (3 warm-up and 10 timed calls, slowest rank). "Chained" is 8 layers back to back, per
layer. The v1 rows reproduce that report (for example 29.9 ms at 16 users and 512 cache, 3.97 ms at 1 user).

| Users | Cache | v1 single call | v2 single call | v1 chained | v2 chained | Chained change |
|---|---|---|---|---|---|---|
| 1 | 512 | 3.97 ms | 3.36 ms | 1.97 ms | 1.37 ms | -31% |
| 1 | 8,192 | 4.09 ms | 3.46 ms | 2.11 ms | 1.51 ms | -28% |
| 4 | 512 | 8.46 ms | 6.10 ms | 6.47 ms | 4.08 ms | -37% |
| 4 | 8,192 | 8.74 ms | 6.32 ms | 6.74 ms | 4.37 ms | -35% |
| 16 | 512 | 30.0 ms | 19.6 ms | 28.0 ms | 17.7 ms | -37% |
| 16 | 8,192 | 31.0 ms | 20.7 ms | 29.3 ms | 18.8 ms | -36% |

Decode step projected from these (48 sliding layers at 512 cache plus 16 global layers at 8,192, chained; it covers
the layers' attention and MoE, not the dense layer, the cache writes, the output head or prefill):

| Users | v1 | v2 | v2 tokens/s per user |
|---|---|---|---|
| 1 | 128.3 ms | 89.7 ms | 11.1 (v1: 7.8) |
| 16 | 1,810 ms | 1,150 ms | 0.87 (v1: 0.55) |

The compiler's 3.9x cut in instructions became 1.4 to 1.6x in time.

### v1 and v2 outputs on the device

Layer outputs (rank 0) are bit-identical between v1 and v2 at 4 and 16 users. At 1 user they are bit-identical when the
experts are the same:

| Run at 1 user | Result |
|---|---|
| Each variant run twice | Each repeats exactly |
| Layer also returns the chosen expert ids | v1 and v2 pick the same 8 experts; outputs bit-identical |
| Experts fixed to the same 8 (router bypassed), 1 and 4 users | outputs bit-identical |
| The plain layer graph | v1 and v2 differ by 56 and 64 percent at 512 and 8,192 cache; a copy between the kernel and the all-reduce changes nothing |

The difference in the plain 1-user graph is consistent with one of the 8 routed experts being chosen differently there
(swapping one of eight experts changes this layer's output by about this much).

## Checks

| Check | Where | Runs on |
|---|---|---|
| Loader equals the model file's own TP=64 cut, for ranks 0, 7, 8, 63 | `tests/test_ergo_weights.py` | CPU, on a small checkpoint in the real format |
| Packing is a pure reordering of the v1 bytes | `tests/test_ergo_moe_v2.py` | CPU |
| Reference on v2 data equals a plain dequantise-and-multiply | `tests/test_ergo_moe_v2.py` | CPU |
| v2 kernel equals the v1 reference, 4 shapes | `tests/test_ergo_moe_v2.py` | NKI simulator (needs `nki`) |

The v2 kernel's simulator output equals the v1 reference exactly (largest difference 0.0) at hidden sizes 256, 1,024
and 8,192 (the real 64 tiles), and a control with scrambled scales is off by 35 to 61 percent, so the comparison
catches a wrong layout. The block sizes are the `up_block` and `dn_chunk` arguments.
