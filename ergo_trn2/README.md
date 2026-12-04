# Ergo on Trainium2

Status of porting Amazon Ergo (1.1T MoE, MXFP4) to `trn2.48xlarge`, 4 Dec 2026.

The starting point is the Ergo implementation in [sglang-neuron PR #28](https://github.com/sgl-project/sglang-neuron/pull/28)
(branch `pr/ergo`, head `3bff88e`), written for Trainium3. The port runs it on `trn2.48xlarge` at LNC1: 128 ranks
(16 chips x 8 NeuronCores), MoE as EP16 x TP8, attention as CP16 x TP8, MXFP4 routed experts.

The code is [`sglang-neuron-ergo-trn2.patch`](sglang-neuron-ergo-trn2.patch), a diff against `3bff88e`. The same code
is on the `trn2-port` branch of [debjyotictr-sudo/sglang-neuron](https://github.com/debjyotictr-sudo/sglang-neuron/tree/trn2-port)
(commits `b368991` and `5fdf041`).

## Status

| Item | Status |
|---|---|
| Compile, every serving program, for trn2 | Done |
| Collectives of every serving program within the trn2 runtime's limits | Done (audit on CPU, two fixes) |
| Routed experts (prefill and decode) on trn2 hardware | Correct, 128 ranks |
| Prefill layer (dense, local, global) on trn2 hardware | Correct, 128 ranks |
| Prefill segment, 16K tokens, 4 layers, on trn2 hardware | Runs, 128 ranks; correct on clear-routing rows |
| Decode layer (local, global) on trn2 hardware | Correct, 128 ranks |
| Decode step, 64 layers, on hardware | Not run (every layer in it passes alone) |
| Real weights: HBM fit, first tokens | Not started |
| AgentX c1 to c32 | Not started |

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
  3.2 GiB for caches, runtime and programs. This is tight and not yet measured on a device.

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

1. Real weights on a trn2: HBM use a rank against the 12 GiB budget, then a short prompt through the prefill segment,
   the first-token program and a few decode steps.
2. Serving through sglang, then the AgentX c1 to c32 benchmark.

## Files

| Path | What it is |
|---|---|
| [`sglang-neuron-ergo-trn2.patch`](sglang-neuron-ergo-trn2.patch) | The port, as a diff against sglang-neuron `3bff88e` |

Inside the patch:

| Path in sglang-neuron | What it is |
|---|---|
| `sglang_neuron/models/ergo/kernels/experts_dq.py` | MXFP4 to bf16 decode and the expert GEMMs for trn2, with a numpy reference |
| `sglang_neuron/models/ergo/kernels/moe_device.py`, `decode/moe.py` | Prefill and decode routed experts on the trn2 path |
| `sglang_neuron/models/ergo/kernels/layer.py` | Chunked cross-device all_to_all on trn2 |
| `sglang_neuron/models/ergo/decode/proj.py` | Decode projection all_gathers through HBM on trn2 |
| `tools/kernels/ergo_*_compile.py` | Compile a kernel, a layer or a whole program for trn2 without a device |
| `tools/kernels/ergo_cc_audit.py` | Every collective of a serving program, with its group and size |
| `tools/device/ergo_layer_device_check.py`, `check_layer_device.py` | Prefill layer and segment on 128 ranks, torch reference |
| `tools/device/ergo_dec_device_check.py`, `check_dec_device.py` | Decode layer on 128 ranks, torch reference |
| `tools/device/ergo_moe_device_check.py`, `check_moe_device.py` | Routed experts on 128 ranks, numpy reference |
| `tools/device/cc_probe.py` | Collective probe: op, group and size on 128 ranks |
| `tests/models/ergo/test_experts_dq.py` | Simulator tests of the dequantize path |
