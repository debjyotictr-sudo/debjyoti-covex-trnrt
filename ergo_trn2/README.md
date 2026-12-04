# Ergo on Trainium2

Status of porting Amazon Ergo (1.1T MoE, MXFP4) to `trn2.48xlarge`, 4 Dec 2026.

The starting point is the Ergo implementation in [sglang-neuron PR #28](https://github.com/sgl-project/sglang-neuron/pull/28)
(branch `pr/ergo`, head `3bff88e`), written for Trainium3. The port runs it on `trn2.48xlarge` at LNC1: 128 ranks
(16 chips x 8 NeuronCores), MoE as EP16 x TP8, attention as CP16 x TP8, MXFP4 routed experts.

The code is [`sglang-neuron-ergo-trn2.patch`](sglang-neuron-ergo-trn2.patch), a diff against `3bff88e`. It is also on
the `trn2-port` branch of [debjyotictr-sudo/sglang-neuron](https://github.com/debjyotictr-sudo/sglang-neuron/tree/trn2-port)
(commit `b368991`; the patch here adds the collective fix and the hardware tests made after that commit).

## Status

| Item | Status |
|---|---|
| Compile, every serving program, for trn2 | Done |
| Routed experts (prefill and decode) on trn2 hardware | Numerically correct, 128 ranks |
| Full prefill layer on trn2 hardware | Runs on 128 ranks. Dense layer correct; MoE layers have a few outlier rows per rank, likely router near-ties (check pending) |
| Real weights, AgentX c1 to c32 | Not started |

## What changed for trn2

trn2 (NeuronCore-v3) lacks three Trainium3 instructions that the PR uses: `nc_matmul_mx`, `quantize_mx` and
`nisa.exponential`. The port switches on the platform target and leaves trn3 behaviour unchanged.

- Routed experts, prefill and decode: the MXFP4 words are decoded to bf16 on the Vector engine (E2M1 lookup, E8M0 scale)
  and fed to the ordinary matmul. The hidden slots between the up and down projections move between ranks as bf16.
- Softmax exponentials stay on the Scalar engine.
- Two trn3 speed options are off on trn2: the fixed-offset prefill page loop (its tiles do not fit trn2 SBUF) and the
  pipelined MoE finalize (it does not compile for trn2).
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

### Hardware

`trn2.48xlarge`, all 128 ranks, seeded random MXFP4 weights, run under the nki-library collective test harness
(commit `ad2f1b9`). Every rank's output is compared with an independent numpy reference that decodes the full weights
of all 8 ranks of each device.

| Check | Bad ranks | Worst relative L2 | NaN / Inf |
|---|---|---|---|
| Decode routed experts, 4 rows | 0 / 128 | 2.3e-4 | 0 |
| Prefill routed experts, 2048 tokens | 0 / 128 | 2.0e-4 | 0 |

Tolerance 2e-2. Before hardware: in the NKI simulator the MXFP4 dequantize tiles match the reference bit for bit, and a
one-rank expert MLP is within 2e-2 of a dense numpy reference.

#### Full prefill layer

One whole layer (`kernels/layer.py` `layer_body`) on all 128 ranks: chunk 0 of a 16384-token prompt, 128 rows a rank.
The reference is the forward of `modeling_ergo.ErgoDecoderLayer` written out in torch, on the full weights rebuilt
from the same seeds. Tolerance 3e-2 relative L2 a rank.

| Layer | Bad ranks | Worst rank, relative L2 | Rows off | NaN / Inf |
|---|---|---|---|---|
| Dense (local attention, dense FFN) | **0 / 128** | **4.0e-3** | none: every row within 4.4e-3 | 0 |
| Local (sliding window 512, RoPE, MoE) | 80 / 128 | 5.2e-2 | 3 to 7 a rank, about 0.2 each | 0 |
| Global (full causal, MoE) | 77 / 128 | 5.3e-2 | 3 to 9 a rank, about 0.2 each | 0 |

The dense layer passing shows that attention (projections, q / k norm, RoPE, sliding-window attention, o_proj), the
norms and gated residuals, the dense FFN and the collectives that carry them are correct on hardware.

The MoE layers differ from it only in the FFN. Their routed experts matched to 2e-4 with fixed routing (table above),
and a shared-expert error would touch every row, not a few. The likely cause of the outlier rows is the router: a token
whose 8th and 9th expert scores nearly tie can pick a different expert on the device than in the reference. With random
gate weights some tokens tie closely. This is not yet proven. The checker now splits the row errors by routing margin
(near-tie rows against clear rows) and judges each rank on its clear rows; the rerun of the two MoE layers with it is
pending.

## Collective limit on trn2 (fixed)

The full layer compiled, but at first the Neuron runtime refused one collective when it loaded the program:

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

So the trn2 runtime has no mesh algorithm for an all_to_all across devices larger than 16 MiB. In the layer this is the
MoE combine: 16384 rows x 1024 columns of bf16 partials (32 MiB) sent over the cross-device group
(`kernels/layer.py`).

The fix splits that exchange on trn2 into column chunks of at most 16 MiB, each staged contiguous. The same bytes reach
the same ranks, so the result does not change. `ERGO_A2A_MAX_MB` overrides the limit (0: never split), and trn3 does
not split. With it, all three layer types load and run on 128 ranks (results above).

## Next

1. Rerun the local and global MoE layers with the margin-aware checker, to confirm the outlier rows are routing near-ties.
2. Measure HBM use on a device with the real weights (12 GiB a rank budget).
3. Real weights end to end, then the AgentX c1 to c32 benchmark.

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
| `tools/kernels/ergo_*_compile.py` | Compile a kernel, a layer or a whole program for trn2 without a device |
| `tools/device/` | 128-rank hardware checks and their numpy / torch references; the collective probe |
| `tests/models/ergo/test_experts_dq.py` | Simulator tests of the dequantize path |
