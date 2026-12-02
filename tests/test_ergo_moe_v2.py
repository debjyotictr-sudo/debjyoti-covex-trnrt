"""The v2 MXFP4 MoE kernel: its packing on CPU, and its output against the v1 reference in the NKI simulator."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from trnrt.kernels.ergo_moe_mxfp4 import HALF_IS, IS_RANK, ergo_moe_mxfp4_torch_ref, pack_rank_mxfp4_weights
from trnrt.kernels.ergo_moe_mxfp4_v2 import (
    ergo_moe_mxfp4_v2_torch_ref,
    pack_rank_mxfp4_weights_v2,
    run_ergo_moe_mxfp4_v2,
    unpack_v2_to_v1,
)
from trnrt.models.ergo import ErgoConfig, ErgoMoELayer, dequant_mxfp4, pack_mxfp4, route_ergo_topk

needs_nki = pytest.mark.skipif(importlib.util.find_spec("nki") is None, reason="needs the NKI package (Neuron venv)")


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(torch.linalg.vector_norm(b.float()))
    return 0.0 if denom == 0.0 else float(torch.linalg.vector_norm(a.float() - b.float())) / denom


def _rank_shard(hidden: int, experts: int, seed: int = 3):
    """Rank 0's TP=64 shard of a random MoE layer with real expert geometry (4096 columns) and a small hidden size."""
    torch.manual_seed(seed)
    cfg = ErgoConfig(
        vocab_size=64,
        hidden_size=hidden,
        num_hidden_layers=2,
        num_dense_blocks=1,
        first_dense_intermediate_size=hidden,
        moe_intermediate_size=4096,
        shared_intermediate_size=512,
        num_experts=experts,
        num_experts_per_tok=2,
    )
    moe = ErgoMoELayer(cfg)
    with torch.no_grad():
        moe.gate_kernel.normal_(0, 0.05)
        up, up_s = pack_mxfp4(torch.randn(experts, 4096, hidden) * 0.05)
        dn, dn_s = pack_mxfp4(torch.randn(experts, hidden, 4096) * 0.05)
        moe.up_proj.copy_(up)
        moe.up_proj_scale.copy_(up_s)
        moe.down_proj.copy_(dn)
        moe.down_proj_scale.copy_(dn_s)
    return cfg, moe.shard_weights_tp64(0)


def test_v2_packing_is_a_pure_reordering_of_the_up_scales():
    _, shard = _rank_shard(hidden=256, experts=4)  # C = 2 tiles
    v1 = pack_rank_mxfp4_weights(shard)
    v2 = pack_rank_mxfp4_weights_v2(shard)
    assert v1.keys() == v2.keys()
    for key in ("up_u8", "dn_u8", "dn_sc"):
        assert torch.equal(v1[key], v2[key]), key
    assert v1["up_sc"].shape == v2["up_sc"].shape
    assert not torch.equal(v1["up_sc"], v2["up_sc"])
    assert torch.equal(v1["up_sc"].flatten().sort().values, v2["up_sc"].flatten().sort().values)
    assert all(torch.equal(unpack_v2_to_v1(v2)[k], v1[k]) for k in v1)


def test_v2_up_scales_are_half_major():
    _, shard = _rank_shard(hidden=384, experts=2, seed=9)  # C = 3
    v1 = pack_rank_mxfp4_weights(shard)["up_sc"]
    v2 = pack_rank_mxfp4_weights_v2(shard)["up_sc"]
    c_tiles = 3
    for block in range(4):
        for c in range(c_tiles):
            for jj in range(HALF_IS):
                assert v2[1, block, c * HALF_IS + jj] == v1[1, block, c * IS_RANK + jj]
                assert v2[1, block, (c_tiles + c) * HALF_IS + jj] == v1[1, block, c * IS_RANK + HALF_IS + jj]


def test_reference_on_v2_data_matches_a_dense_dequantised_computation():
    """Guards the byte layout: the packed route and a plain dequantise-then-multiply must agree."""
    cfg, shard = _rank_shard(hidden=256, experts=4)
    tokens = 2
    torch.manual_seed(1)
    x = torch.randn(tokens, cfg.hidden_size, dtype=torch.bfloat16)
    _, idx = route_ergo_topk(x, shard["gate_kernel"], shard["router_bias"], 2, cfg.moe_routed_scaling_factor)
    got = ergo_moe_mxfp4_v2_torch_ref(x, idx.to(torch.int32), pack_rank_mxfp4_weights_v2(shard))

    want = torch.zeros_like(got)
    for t in range(tokens):
        for s in range(idx.shape[1]):
            e = int(idx[t, s])
            w_up = dequant_mxfp4(shard["up_proj"][e], shard["up_proj_scale"][e], dtype=torch.bfloat16)
            w_dn = dequant_mxfp4(shard["down_proj"][e], shard["down_proj_scale"][e], dtype=torch.bfloat16)
            act = torch.relu(x[t].float() @ w_up.float().T).square().to(torch.bfloat16)
            want[t, s] = (act.float() @ w_dn.float().T).to(torch.bfloat16)
    assert _rel_l2(got, want) < 0.01


@needs_nki
@pytest.mark.parametrize(
    ("tokens", "hidden", "up_block", "dn_chunk"),
    [
        (1, 256, 8, 512),  # fewer tiles than one block, one chunk
        (2, 256, 8, 512),
        (1, 1024, 8, 512),  # one full block, two chunks
        (1, 1024, 4, 256),  # two blocks, four chunks: the accumulation spans blocks
    ],
)
def test_v2_kernel_matches_the_v1_reference_in_the_simulator(tokens, hidden, up_block, dn_chunk):
    cfg, shard = _rank_shard(hidden=hidden, experts=4)
    torch.manual_seed(40 + tokens)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    _, idx = route_ergo_topk(x, shard["gate_kernel"], shard["router_bias"], 2, cfg.moe_routed_scaling_factor)
    idx = idx.to(torch.int32)
    ref = ergo_moe_mxfp4_torch_ref(x, idx, pack_rank_mxfp4_weights(shard))
    got = run_ergo_moe_mxfp4_v2(
        x, idx, pack_rank_mxfp4_weights_v2(shard), simulate=True, up_block=up_block, dn_chunk=dn_chunk
    )
    assert got.shape == ref.shape
    assert _rel_l2(got, ref) < 0.01
