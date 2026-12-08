# Ergo on Trainium2

Status of porting Amazon Ergo (1.1T MoE, MXFP4) to `trn2.48xlarge`, 8 Dec 2026.

The starting point is the Ergo implementation in [sglang-neuron PR #28](https://github.com/sgl-project/sglang-neuron/pull/28)
(branch `pr/ergo`, head `3bff88e`), written for Trainium3. The port runs it on `trn2.48xlarge` at LNC1: 128 ranks
(16 chips x 8 NeuronCores), MoE as EP16 x TP8, attention as CP16 x TP8, MXFP4 routed experts.

The code is [`sglang-neuron-ergo-trn2.patch`](sglang-neuron-ergo-trn2.patch), a diff against `3bff88e`. The same code
is on the `trn2-port` branch of [debjyotictr-sudo/sglang-neuron](https://github.com/debjyotictr-sudo/sglang-neuron/tree/trn2-port)
(commits `b368991`, `5fdf041`, `d5c1ca3`, `a35b12d` and `dc48200`).

## Status

| Item | Status |
|---|---|
| Compile, every serving program, for trn2 | Done |
| Collectives of every serving program within the trn2 runtime's limits | Done (audit on CPU, two fixes) |
| Routed experts (prefill and decode) on trn2 hardware | Correct, 128 ranks |
| Prefill layer (dense, local, global) on trn2 hardware | Correct, 128 ranks |
| Prefill segment, 16K tokens, 4 layers, on trn2 hardware | Runs, 128 ranks; correct on clear-routing rows |
| Decode layer (local, global) on trn2 hardware | Correct, 128 ranks |
| Real weights served through sglang, 4 slots x 32K, 128 ranks | Runs with the trn2 defaults; both test prompts answered correctly |
| Decode step, 64 layers, on hardware | Runs inside serving (real weights); not checked against a reference |
| HBM a rank with real weights, measured | 11.28 of 12 GiB at 4 x 32K (0.72 free; the budget predicts 0.49) |
| 8K/1K fixed length (InferenceX's client), c1 to c16 | Done, 310 / 310 requests: 3.9 to 25.1 tokens/s a chip, 7.1 to 2.9 tokens/s a user; see [8K/1K fixed length](#8k1k-fixed-length) |
| AgentX | Not runnable at 32K: no trace fits (a request averages 219K tokens); see [AgentX](#agentx) |

With random weights, a token whose router scores for its 8th and 9th expert nearly tie can pick a different expert on
the device than in the reference (about 0.2 relative error on that row). The checks report those rows apart and judge
each rank on the rest; see [Router near-ties](#router-near-ties).

## What changed for trn2

trn2 (NeuronCore-v3) lacks three Trainium3 instructions that the PR uses: `nc_matmul_mx`, `quantize_mx` and
`nisa.exponential`, and its collective runtime accepts less than trn3's. The port switches on the platform target and
leaves trn3 behaviour unchanged.

- Routed experts, prefill and decode: the MXFP4 words are decoded to bf16 on the Vector engine (E2M1 lookup, E8M0 scale)
  and fed to the ordinary matmul. The hidden slots between the up and down projections move between ranks as bf16.
- Softmax exponentials stay on the Scalar engine.
- Two trn3 speed options are off on trn2: the fixed-offset prefill page loop (its tiles do not fit trn2 SBUF) and the
  pipelined MoE finalize (it does not compile for trn2).
- The cross-device MoE combine all_to_all runs as chunks of at most 16 MiB (`kernels/layer.py`).
- The decode QKV and o_proj all_gathers send from HBM, not SBUF (`decode/proj.py`).
- The HBM budget uses 12 GiB a rank (trn3: 18 GiB). The MXFP4 weights take about 8.8 GiB a rank, which leaves about
  3.2 GiB for caches, runtime, scratchpad and programs.
- The scratchpad page is 1408 MiB on trn2 (trn3: 1152 MiB), and the budget bills the scratchpad in whole pages; see
  [Scratchpad on trn2](#scratchpad-on-trn2) (`models/ergo/launch.py`).

## Results

### Compile

One rank, `neuronx-cc` for trn2, at the per-rank shapes of the 128-rank layout (each rank runs the same program on its
slice). Neuron SDK 2.33.1, nki 0.7.0.

| Program | Compile time | NEFF |
|---|---|---|
| Prefill segment, 16K tokens, with dense layer 0 | 466 s | 8.2 MB |
| Prefill segment, 16K tokens, MoE layers | 706 s | 10.8 MB |
| Small prefill segment, 8K tokens | 115 s | 10.4 MB |
| Resume segment, 4K tokens | 75 s | 7.2 MB |
| First token (head, argmax) | 58 s | 47 KB |
| Decode step, 64 layers + head | 282 s | 8.4 MB |

### Collective audit

Every serving program traced on CPU with each collective recorded: op, group and bytes a rank
(`tools/kernels/ergo_cc_audit.py`).

| Program | Collective calls | Largest a rank | Beyond a size run on hardware |
|---|---|---|---|
| Prefill segment 16K, first chunk | 48 | 32.5 MiB | none |
| Prefill segment 16K, later chunk | 58 | 32.5 MiB | none |
| Prefill segment 8K | 52 | 16.5 MiB | none |
| Resume segment 4K | 51 | 8.5 MiB | none |
| First token | 3 | 0.5 MiB | none |
| Decode step, 64 layers | 782 | 0.25 MiB | none |

The cross-device all_to_all is at most 16 MiB everywhere with the chunking fix. The 32.5 MiB in-device all_gather of
the 16K segments ran on hardware in the layer and segment checks below. The audit checks sizes only; the decode SBUF
all_gathers (fixed, see below) surfaced on hardware.

### Hardware

`trn2.48xlarge`, all 128 ranks, seeded random MXFP4 weights, run under the nki-library collective test harness
(commit `ad2f1b9`). Every rank's output is compared with an independent reference: numpy for the expert checks, and
for the layers the forward of `modeling_ergo.ErgoDecoderLayer` written out in torch, on the full weights rebuilt from
the same seeds.

#### Routed experts

Fixed routing. Tolerance 2e-2.

| Check | Bad ranks | Worst relative L2 | NaN / Inf |
|---|---|---|---|
| Decode routed experts, 4 rows | 0 / 128 | 2.3e-4 | 0 |
| Prefill routed experts, 2048 tokens | 0 / 128 | 2.0e-4 | 0 |

Before hardware: in the NKI simulator the MXFP4 dequantize tiles match the reference bit for bit, and a one-rank expert
MLP is within 2e-2 of a dense numpy reference.

#### Prefill layer and segment

Chunk 0 of a 16384-token prompt, 128 rows a rank. Tolerance 3e-2 relative L2 a rank, MoE ranks judged on their
clear-routing rows (cutoff in the table).

| Program | Bad ranks | Clear rows | Clear rows, max row error | Clear rows, 99th percentile | Rows > 5e-2 that are near ties | NaN / Inf |
|---|---|---|---|---|---|---|
| Dense layer (local attention, dense FFN) | 0 / 128 | all 16384 | 4.4e-3 | (worst rank 4.0e-3) | none off | 0 |
| Local MoE layer (window 512, RoPE) | 0 / 128 | 11076 (cutoff 3e-3) | 4.9e-3 | 4.7e-3 | 448 of 448 | 0 |
| Global MoE layer (full causal) | 0 / 128 | 11128 (cutoff 3e-3) | 5.1e-3 | 4.9e-3 | 417 of 417 | 0 |
| Segment: 4 layers (dense local, 2 local MoE, global MoE) | 0 / 128 | 1978 (cutoff 5e-3) | 2.8e-2 | 1.3e-2 | 2762 of 2762 | 0 |

The segment is the serving prefill program (`ergo_segment`, layers 0 to 3, at the serving MoE capacity). Its errors
compound over 4 layers (median row error 8.5e-3 against 4.5e-3 for one layer), and a row counts as a near tie when any
of its three MoE layers nearly ties, so 88% of its rows do at 5e-3. Its strict check covers the remaining 1978 rows.

#### Decode layer

One decode layer, 4 requests at positions 700, 5000, 20000 and 33000, one new token each, with K / V caches laid out
as the serving step keeps them: the global layer's paged store spread over the 16 devices (3 pages a request), the
local layer's ring on the device that owns the request's slot. Every device returns every row: 64 results a layer.

| Layer | Bad (of 64) | Worst relative L2 | 16 device copies of a row | NaN / Inf |
|---|---|---|---|---|
| Local (window 511, RoPE) | 0 | 4.2e-3 | bit-identical | 0 |
| Global (paged store, merge over 16 devices) | 0 | 4.2e-3 | bit-identical | 0 |

In the global layer the request at 20000 differs by 0.2: its router margin is 4.5e-4, a near tie (flagged by the
reference before the run). The other rows are within 4.2e-3.

### Real weights, served

The real checkpoint (`Amazon-FMR/Ergo`, MXFP4) packed for 128 ranks and served by the public SGLang-Neuron image
(sglang `0.5.24.dev413`, the PR's commit) with the port on top, on one `trn2.48xlarge`:
`examples/ergo/run_server.sh --max-running-requests 4 --context-length 32768`.

| Step | Result |
|---|---|
| Server start to healthy, compile included | 14 min |
| "What is 17 * 23?" (63 prompt tokens, 43 out) | 391, in 7.4 s |
| Needle in a 21,793-token log | `7319-KESTREL-42` (the planted code) |
| Both prompts | 31.4 s |
| HBM a rank | 11.28 of 12 GiB (neuron-monitor, 7 Dec) |

Both answers open with a short reasoning preamble before the answer.

The first run (4 Dec) stated the page and extent as environment variables. A second run (5 Dec) at `dc48200` set
neither: the server took the 1408 MiB page on its own, became healthy in 18 min (the compile cache reused) and gave
the same answers in the same times (391 in 7.4 s; the needle; 31.4 s for both). The driver's per-core counters
(`/sys/devices/virtual/neuron_device/*/neuron_core*/stats/memory_usage/device_mem`) showed the shared scratchpad at
1.375 GiB on all 128 cores, one 1408 MiB page, and the KV caches logged 0.26 GiB a rank, both as the budget has them.
The weights and caches are in neither the per-core nor the device-level driver counters. `neuron-monitor`
(`/opt/aws/neuron/bin`) measured the total on 7 Dec, after a cold start of 14 min: 11.28 GiB on every one of the 128
ranks at 4 x 32K (0.72 GiB free), and 11.20-11.21 GiB at 4 x 16K. The budget predicts 11.51 GiB at 4 x 32K, so it is
about 0.23 GiB conservative.

**Compile cache stamp.** A compile cache built before `dc48200` is refused at launch: the server stamps each cache
root with a digest of the NKI kernel sources (`KERNEL_SOURCES`), and that digest covers `models/ergo/launch.py`
(the model catalog imports it, and kernel code imports the catalog). `dc48200` changes only the page defaults there,
and the page is in each compiled program's own cache key, so such a cache is still valid; restamp it with
`python -m sglang_neuron.backend.compile_cache stamp <cache>/neff <cache>/hlo` from the `dc48200` checkout.

### 8K/1K fixed length

InferenceX's fixed_seq client at commit `47cdc9d0`, with the arguments of `benchmarks/fixed_seq/client.sh` (8,192 /
1,024 tokens, range ratio 0.8, 10 x C prompts, 2 x C warmups, EOS ignored), against the served checkpoint on one
`trn2.48xlarge` (7 Dec, `dc48200`, Neuron SDK 2.33.1 DLAMI, the public SGLang-Neuron image). The client ran on 48 CPUs
of the same host; the score is over 16 chips (the whole instance), not the 8 of a GLM engine.

An aggregated Ergo server compiles one decode batch, its slot count, so every decode step runs at that batch: c1, c2
and c4 ran on a 4-slot server (16K context), c8 and c16 on a 16-slot one. 32 slots at 16K do not fit a rank's HBM.

| Point | Server (decode batch) | Requests | Time to first token, p50 / p90 | Time per output token, p50 / p90 | Tokens / s a user (p90) | Total tokens / s a chip | Output tokens / s a chip |
|---|---|---|---|---|---|---|---|
| c1 | 4 slots | 10 / 10 | 3.60 / 3.75 s | 139.6 / 141.8 ms | 7.05 | 3.91 | 0.44 |
| c2 | 4 slots | 20 / 20 | 3.85 / 4.33 s | 161.2 / 163.1 ms | 6.13 | 6.73 | 0.76 |
| c4 | 4 slots | 40 / 40 | 10.65 / 32.37 s | 185.3 / 188.7 ms | 5.30 | 10.66 | 1.19 |
| c8 | 16 slots | 80 / 80 | 3.96 / 7.47 s | 262.4 / 268.1 ms | 3.73 | 16.47 | 1.85 |
| c16 | 16 slots | 160 / 160 | 10.43 / 32.33 s | 329.9 / 341.5 ms | 2.93 | 25.09 | 2.78 |

Inputs averaged 7,310 to 7,399 tokens and outputs 915 to 935. Tokens / s a user is 1,000 / the p90 time per output
token. Every point's decode runs its server's one batch (4 or 16), so c1 and c2 pay for the batch-4 step and c8 for the
batch-16 one. The time to the first token jumps where every slot is busy (c4 on the 4-slot server, c16 on the 16-slot
one): a new 7K-token prompt waits for a slot and its prefill runs between the other requests' decode steps. HBM a rank:
11.20 GiB on the 4-slot server, 11.44 GiB on the 16-slot one. At SemiAnalysis's $0.58 a chip-hour that is 0.024 (c1) to
0.156 (c16) million tokens a dollar. Nothing is tuned yet.

#### Against the GLM-5.3-Flash baseline

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="ergo-vs-glm-8k1k-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="ergo-vs-glm-8k1k-light.png">
    <img alt="8K/1K fixed length, total tokens per dollar against P90 interactivity at AWS Capacity Block prices: Ergo on 16 trn2 chips against the GLM-5.3-Flash trn2 baseline on 8 chips" src="ergo-vs-glm-8k1k-light.png" width="788">
  </picture>
</p>

Both curves use the same recipe and price: InferenceX's 8K/1K client with MTP off, at AWS's Capacity Block rate of
$2.235 a chip-hour. GLM's points are the published `fixed-off-*` ones ([docs/RESULTS.md](../docs/RESULTS.md#8k1k-fixed-length-mtp-off-on-every-system),
8 chips an engine). Tokens per dollar is per chip-hour, so the 8- and 16-chip engines compare directly. The y axis is
log scale.

| Users | GLM: tokens / s a user (p90), tokens per $ | Ergo: tokens / s a user (p90), tokens per $ | Ergo against GLM |
|---|---|---|---|
| c1 | 39.9, 69K | 7.05, 6.3K | 5.7x slower a user, 11x fewer tokens per $ |
| c2 | 37.1, 129K | 6.13, 10.8K | 6.1x slower, 12x fewer |
| c4 | 33.5, 233K | 5.30, 17.2K | 6.3x slower, 13.5x fewer |
| c8 | 27.6, 393K | 3.73, 26.5K | 7.4x slower, 15x fewer |
| c16 | 17.2, 497K | 2.93, 40.4K | 5.9x slower, 12x fewer |

Ergo is a 1.1T model against GLM's 320B, served untuned at LNC1, so this is a baseline, not a like-for-like engine
comparison. The curve has GLM's shape, lower and to the left; decode speed ([Next](#next)) is what moves it.

### AgentX

AgentX replays coding-agent traces: 393 traces, 98,827 requests, 21.6 billion input tokens (219K a request on average),
the largest trace peaking at 996,579 tokens. With `--max-context-length 30000` the harness kept none of the 393 and
stopped before its first request (7 Dec, c1 and c4). The HBM budget bounds a request's context on trn2:

| Slots x context | Caches | Programs | Free (budget) | Launches |
|---|---|---|---|---|
| 4 x 32K | 0.26 | 0.37 | 0.49 (0.72 measured) | Yes |
| 1 x 64K | 0.18 | 0.60 | 0.34 | Yes |
| 2 x 64K | 0.26 | 0.60 | 0.26 | Yes |
| 1 x 128K | 0.26 | 0.83 | 0.03 | No |
| 1 x 256K | 0.42 | 0.83 | -0.13 | No |
| 16 x 16K | 0.42 | 0.37 | 0.33 | Yes |

GiB a rank; weights 8.83, runtime 0.60 and scratchpad 1.45 in every row, and a launch keeps 0.25 GiB free. The caches
are small (20 MiB a rank a 16K page); what grows with the context is the prefill programs, two more of 0.115 GiB for
each context tier. Even the harness's 256K variant of the traces needs HBM back from the scratchpad or the programs.

### Scratchpad on trn2

The first real-weight launch at 4 x 32K loaded its weights and its first program, then failed loading the next:

```
TDRV:log_dev_mem  Failed to allocate 1.125GB (alignment: 4.000MB, usage: shared scratchpad) on ND 6:NC 7
TDRV:tdrv_scratchpad_reserve  Failed to allocate virtual scratchpad!
```

The runtime reserves one scratchpad a rank, the largest loaded program's intermediate tensors rounded up to whole
pages. The PR sizes the page (1152 MiB) for the trn3 programs, which need 1089 MiB. The trn2 programs need more,
because the dequantize path keeps the hidden slots and the gathered rows in bf16 (measured from the compiled NEFFs,
largest `def.json` virtual-buffer extent):

| Program | Scratchpad extent |
|---|---|
| Prefill segment 16K, first chunk | 1286 MiB |
| Prefill segment 16K, later chunk | 1380 MiB |
| First token | 8 MiB |

At the 1152 MiB page that is two pages, 2.25 GiB a rank, which no slots x context fits in 12 GiB. A 1408 MiB page
holds it in one. The budget now bills whole pages of the platform's extent:

| Slots x context | Weights | Caches | Runtime | Scratchpad | Programs | Free |
|---|---|---|---|---|---|---|
| 4 x 32K | 8.83 | 0.26 | 0.60 | 1.45 | 0.37 | 0.49 |
| 2 x 32K | 8.83 | 0.18 | 0.60 | 1.45 | 0.37 | 0.57 |
| 1 x 16K | 8.83 | 0.12 | 0.60 | 1.45 | 0.37 | 0.63 |

GiB a rank, predicted; a launch keeps 0.25 GiB free. Too little is left for the resume and small prefill programs
(they need 0.75 GiB free), so the launch leaves them off.

### Router near-ties

Each MoE layer routes a token to the 8 experts with the highest biased scores. When the 8th and 9th scores are closer
than the rounding differences between the device and the reference, the two can pick different experts, and that row
then differs by about 0.2. This is expected with random gate weights and is not a kernel error. Splitting the rows of
the two MoE layers by margin (8th minus 9th score):

| Cutoff | Local: near-tie rows | Local: clear rows > 5e-2 | Global: near-tie rows | Global: clear rows > 5e-2 |
|---|---|---|---|---|
| 1e-3 | 1976 (12%) | 13 | 1885 (12%) | 29 |
| 3e-3 | 5308 (32%) | 0 | 5256 (32%) | 0 |
| 5e-3 | 7897 (48%) | 0 | 7770 (47%) | 0 |

The rows still off at 1e-3 all have margins between 1.0e-3 and 1.9e-3. From 3e-3 on, every outlier is a near tie and
every clear row is within 5.1e-3, the accuracy of the dense layer. A stricter check would give the reference the
device's own expert choices.

## Collective limits on trn2 (fixed)

Two collectives that trn3 runs are refused by the trn2 runtime when it loads the program.

**Large cross-device all_to_all.** The full prefill layer first failed with:

```
ENC:__select_mesh_subtype  not a supported operation for mesh (op_type 7) total_sz:0x2000000
ENC:compose_operation      Failed to find mesh subtype that can execute this collective operation
```

Collective probes on 128 ranks of a trn2 narrowed it down. Every case passes except one:

| Collective | Within a device (8 ranks) | Across devices (16 ranks, one per device) | All 128 ranks |
|---|---|---|---|
| all_gather, small and 32 MiB | ok | ok | ok |
| all_to_all, up to 16 MiB | ok | ok | ok |
| all_to_all, 32 MiB | ok | **fails** | ok |
| all_reduce, small | ok | ok | ok |
| reduce_scatter, small and 32 MiB | ok | ok | ok |

In the layer this is the MoE combine: 16384 rows x 1024 columns of bf16 partials (32 MiB) over the cross-device group.
The fix splits it on trn2 into column chunks of at most 16 MiB, each staged contiguous: the same bytes to the same
ranks. `ERGO_A2A_MAX_MB` overrides the limit (0: never split); trn3 does not split.

**All_gather from SBUF.** The decode layer first failed with:

```
ENC:enc_post_operation  Two-dimensional input is only supported by mesh algorithm. allgather: ... size 320
```

Two decode projection all_gathers over the cross-device group send straight from SBUF (QKV: 4 rows x 80 columns of
bf16; o_proj: an [8, 64] fp32 tile), a trn3 latency option. On trn2 both now go through HBM, the same bytes
(`ERGO_QKV_SBUF`, `ERGO_OP_SBUF` override).

## Next

1. Decode speed: the 64-layer step takes 140 ms at batch 4 and 330 ms at batch 16 on trn2; the two trn3 speed options
   off on trn2 (the fixed-offset page loop, the pipelined MoE finalize) are where to start.
2. Longer contexts, which AgentX needs: HBM back from the scratchpad (1.45 GiB) or the per-tier prefill programs, or a
   split prefill / decode deployment; at present a trn2 rank tops out at 64K a request.
3. The budget's runtime figure against the measured 0.23 GiB of slack, which would admit 1 x 128K.

## Files

| Path | What it is |
|---|---|
| [`sglang-neuron-ergo-trn2.patch`](sglang-neuron-ergo-trn2.patch) | The port, as a diff against sglang-neuron `3bff88e` |
| [`ergo-vs-glm-8k1k-light.png`](ergo-vs-glm-8k1k-light.png), [`ergo-vs-glm-8k1k-dark.png`](ergo-vs-glm-8k1k-dark.png) | 8K/1K curve: Ergo against the GLM-5.3-Flash baseline |

Inside the patch:

| Path in sglang-neuron | What it is |
|---|---|
| `sglang_neuron/models/ergo/kernels/experts_dq.py` | MXFP4 to bf16 decode and the expert GEMMs for trn2, with a numpy reference |
| `sglang_neuron/models/ergo/kernels/moe_device.py`, `decode/moe.py` | Prefill and decode routed experts on the trn2 path |
| `sglang_neuron/models/ergo/kernels/layer.py` | Chunked cross-device all_to_all on trn2 |
| `sglang_neuron/models/ergo/decode/proj.py` | Decode projection all_gathers through HBM on trn2 |
| `sglang_neuron/models/ergo/launch.py` | trn2 scratchpad page and extent; budget in whole pages |
| `sglang_neuron/env_registry.py` | The page and extent variables |
| `tools/kernels/ergo_*_compile.py` | Compile a kernel, a layer or a whole program for trn2 without a device |
| `tools/kernels/ergo_cc_audit.py` | Every collective of a serving program, with its group and size |
| `tools/device/ergo_layer_device_check.py`, `check_layer_device.py` | Prefill layer and segment on 128 ranks, torch reference |
| `tools/device/ergo_dec_device_check.py`, `check_dec_device.py` | Decode layer on 128 ranks, torch reference |
| `tools/device/ergo_moe_device_check.py`, `check_moe_device.py` | Routed experts on 128 ranks, numpy reference |
| `tools/device/cc_probe.py` | Collective probe: op, group and size on 128 ranks |
| `tests/models/ergo/test_experts_dq.py` | Simulator tests of the dequantize path |
