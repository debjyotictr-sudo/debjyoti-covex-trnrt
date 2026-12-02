"""Trn2 NKI MXFP4 MoE kernel v2 for Amazon Ergo at TP=64: the same maths as v1 with far fewer instructions.

Why. The v1 report (docs/ERGO_GATE2.md) times one MoE layer at 3.97 ms for 1 user and 29.9 ms for 16 users, and the
compiled program has 148,167 instructions per core at 16 users. v1 decodes an expert 128 columns at a time: for each
of 64 tiles it runs about 12 small instructions on the way up and about 16 on the way down, about 1,800 per (token,
expert) pair by a count of its loops, on tiles of 32 or 64 columns. An instruction of that size is dominated by its
fixed cost. One pair's 544 KiB of weights would take about 1 us at an even share of the chip's memory bandwidth (2.9
TB/s over 4 logical cores, a datasheet figure), against at most 500 us per pair at 1 user (3.97 ms for a whole layer
of 8 pairs, attention included), so the kernel looks bound by instruction issue, not bandwidth. That reading is an
inference from these numbers, not a profile.

What changes (the numbers of every step are unchanged, so v2 must match v1 to rounding):

* Up projection: decode 8 tiles per instruction (256 columns) instead of 1, so the lookups, the scale lookup and the
  scale broadcast run once per 8 tiles. The low and high nibble columns stay in two separate accumulators, so the
  per-tile copy that joined them into one 64-column tile and the shift-matmul that split the activation again are gone.
  Both accumulators sum over all 64 tiles inside PSUM, which removes 128 PSUM copies and 128 adds per pair.
* Down projection: the activation becomes the stationary operand and the decoded weight the moving one, 512 output
  columns per matmul, so the output row is built in 16 chunks instead of 64 tiles of 128.
* Scales: the packer lays the up scales out half-major (all low-nibble columns of a block, then all high-nibble
  columns), so one slice of ``su_all`` lines up with one slice of the decoded values without a strided view.

Measured, one decode layer with attention at TP=64 (docs/ERGO_WEIGHTS.md has the tables and the setup):

* compiler, instructions per core: 2,394 at 1 user, 9,558 at 4 and 38,214 at 16, against 9,267, 37,047 and 148,167
  for v1, about 3.9x fewer, with no spills;
* trn2.48xlarge, time per layer with 8 layers chained: 1.37 ms at 1 user, 4.08 ms at 4 and 17.7 ms at 16, against 1.97,
  6.47 and 28.0 ms for v1;
* the simulator output equals the v1 reference bit for bit (tests/test_ergo_moe_v2.py).

Each (token, expert) pair decodes its expert on its own. Sharing one decode between the tokens that route to the same
expert would help most at 16 and 32 users, where about 100 and 160 of 256 experts are touched (an estimate of 1.3x and
1.6x); at 1 to 4 users the pairs almost all name different experts.
"""

from __future__ import annotations

import numpy as np
import torch

from .ergo_moe_mxfp4 import (
    HALF_IS,
    IS_RANK,
    P,
    ergo_moe_mxfp4_torch_ref,
    pack_rank_mxfp4_weights,
    prepare_nki_tables,
)

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl
except ImportError:  # pragma: no cover - CPU hosts without nki installed
    nki = None
    nisa = None
    nl = None

UP_BLOCK_TILES = 8  # 128-row tiles decoded per instruction on the way up (256 columns)
DN_CHUNK = 512  # output columns per down matmul: one full PSUM bank of fp32


def pack_rank_mxfp4_weights_v2(shard: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The v1 tiles with the up scales reordered half-major.

    v1 ``up_sc`` is ``[E, 4, C * 64]`` with the 64 columns of a tile in order. v2 is ``[E, 4, 2 * C * 32]``: first the
    low-nibble columns (0..31) of every tile, then the high-nibble columns (32..63). Same bytes, no re-quantisation.
    """
    packed = pack_rank_mxfp4_weights(shard)
    e_cnt, blocks, width = packed["up_sc"].shape
    c_tiles = width // IS_RANK
    sc = packed["up_sc"].view(e_cnt, blocks, c_tiles, 2, HALF_IS).permute(0, 1, 3, 2, 4)
    packed["up_sc"] = sc.reshape(e_cnt, blocks, 2 * c_tiles * HALF_IS).contiguous()
    return packed


def unpack_v2_to_v1(packed: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Inverse of the v2 scale reordering, so the v1 reference can check v2 data."""
    e_cnt, blocks, width = packed["up_sc"].shape
    c_tiles = width // (2 * HALF_IS)
    sc = packed["up_sc"].view(e_cnt, blocks, 2, c_tiles, HALF_IS).permute(0, 1, 3, 2, 4)
    return {**packed, "up_sc": sc.reshape(e_cnt, blocks, c_tiles * IS_RANK).contiguous()}


def ergo_moe_mxfp4_v2_torch_ref(
    x_bf16: torch.Tensor, idx_i32: torch.Tensor, packed: dict[str, torch.Tensor]
) -> torch.Tensor:
    """The v1 reference on v2-packed data: output ``[T, K, H]`` bf16 partials, one row per (token, expert) pair."""
    return ergo_moe_mxfp4_torch_ref(x_bf16, idx_i32, unpack_v2_to_v1(packed))


if nki is not None:

    @nki.jit
    def ergo_moe_mxfp4_v2_kernel(
        x_ct,  # bf16 [128, C * T]
        idx_i32,  # int32 [T, K]
        up_u8,  # uint8 [E, 128, C * 32]
        up_sc,  # uint8 [E, 4, 2 * C * 32], half-major (pack_rank_mxfp4_weights_v2)
        dn_u8,  # uint8 [E, 32, C * 128]
        dn_sc,  # uint8 [E, 1, 2 * C * 128]
        lut_e2m1,  # float32 [128, 16]
        lut_e8m0,  # bf16 [128, 256]
        oh4_bf16,  # bf16 [4, 128]
        up_block: int = UP_BLOCK_TILES,
        dn_chunk: int = DN_CHUNK,
        rev: int = 0,
    ):
        """TP=64 routed-expert down-projection partials ``[n_pairs, 1, H]`` (bf16) from packed MXFP4 weights.

        Each program owns disjoint (token, expert) pairs and writes one row of H columns per pair. ``rev`` is the
        kernel-source CRC (``kernels.shell.kernel_rev``): the compile-cache key ignores kernel source, so it is passed
        as a static argument to force a recompile when this file changes.
        """
        tokens = idx_i32.shape[0]
        top_k = idx_i32.shape[1]
        c_tiles = x_ct.shape[1] // tokens
        h_dim = c_tiles * P
        n_pairs = tokens * top_k
        gw = min(up_block, c_tiles)
        w = gw * HALF_IS  # columns decoded per up block
        dc = min(dn_chunk, h_dim)
        assert c_tiles % gw == 0, "the number of 128-row tiles must be a multiple of the up block"
        assert h_dim % dc == 0, "H must be a multiple of the down chunk"

        out_hbm = nl.ndarray((n_pairs, 1, h_dim), dtype=nl.bfloat16, buffer=nl.shared_hbm)

        # Tables, copied once on entry.
        l2_sb = nl.ndarray((P, 16), dtype=nl.float32, buffer=nl.sbuf)
        l8_sb = nl.ndarray((P, 256), dtype=nl.bfloat16, buffer=nl.sbuf)
        oh4_sb = nl.ndarray((4, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        ones_1x32 = nl.ndarray((1, HALF_IS), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=l2_sb, src=lut_e2m1)
        nisa.dma_copy(dst=l8_sb, src=lut_e8m0)
        nisa.dma_copy(dst=oh4_sb, src=oh4_bf16)
        nisa.memset(dst=ones_1x32, value=1.0)

        x_sb = nl.ndarray((P, c_tiles * tokens), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=x_ct)
        e_sb = nl.ndarray((1, n_pairs), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=e_sb, src=idx_i32.reshape((1, n_pairs)))

        # One expert's packed bytes, loaded with four DMAs per pair as in v1.
        pu_all = nl.ndarray((P, c_tiles * HALF_IS), dtype=nl.uint8, buffer=nl.sbuf)
        su_all = nl.ndarray((4, 2 * c_tiles * HALF_IS), dtype=nl.uint8, buffer=nl.sbuf)
        pd_all = nl.ndarray((HALF_IS, c_tiles * P), dtype=nl.uint8, buffer=nl.sbuf)
        sd_all = nl.ndarray((1, 2 * c_tiles * P), dtype=nl.uint8, buffer=nl.sbuf)

        # Up block scratch: one block of gw tiles, low and high nibble columns kept apart.
        pi = nl.ndarray((P, w), dtype=nl.uint32, buffer=nl.sbuf)
        lo = nl.ndarray((P, w), dtype=nl.uint32, buffer=nl.sbuf)
        hi = nl.ndarray((P, w), dtype=nl.uint32, buffer=nl.sbuf)
        vl = nl.ndarray((P, w), dtype=nl.float32, buffer=nl.sbuf)
        vh = nl.ndarray((P, w), dtype=nl.float32, buffer=nl.sbuf)
        sui = nl.ndarray((4, w), dtype=nl.uint32, buffer=nl.sbuf)
        suf = nl.ndarray((4, w), dtype=nl.bfloat16, buffer=nl.sbuf)
        sc_p = nl.ndarray((P, w), dtype=nl.float32, buffer=nl.psum)
        sc_sb = nl.ndarray((P, w), dtype=nl.float32, buffer=nl.sbuf)
        wf = nl.ndarray((P, w), dtype=nl.float32, buffer=nl.sbuf)
        w_lo = nl.ndarray((P, w), dtype=nl.bfloat16, buffer=nl.sbuf)
        w_hi = nl.ndarray((P, w), dtype=nl.bfloat16, buffer=nl.sbuf)

        # Up accumulators: 32 low-nibble and 32 high-nibble intermediate columns of one token.
        acc_lo_p = nl.ndarray((HALF_IS, 1), dtype=nl.float32, buffer=nl.psum)
        acc_hi_p = nl.ndarray((HALF_IS, 1), dtype=nl.float32, buffer=nl.psum)
        acc_lo = nl.ndarray((HALF_IS, 1), dtype=nl.float32, buffer=nl.sbuf)
        acc_hi = nl.ndarray((HALF_IS, 1), dtype=nl.float32, buffer=nl.sbuf)
        relu_lo = nl.ndarray((HALF_IS, 1), dtype=nl.float32, buffer=nl.sbuf)
        relu_hi = nl.ndarray((HALF_IS, 1), dtype=nl.float32, buffer=nl.sbuf)
        sq_lo = nl.ndarray((HALF_IS, 1), dtype=nl.float32, buffer=nl.sbuf)
        sq_hi = nl.ndarray((HALF_IS, 1), dtype=nl.float32, buffer=nl.sbuf)
        act_lo = nl.ndarray((HALF_IS, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        act_hi = nl.ndarray((HALF_IS, 1), dtype=nl.bfloat16, buffer=nl.sbuf)

        # Down chunk scratch: dc output columns, 32 partitions (the 32 byte columns of a down row).
        pdi = nl.ndarray((HALF_IS, dc), dtype=nl.uint32, buffer=nl.sbuf)
        dlo = nl.ndarray((HALF_IS, dc), dtype=nl.uint32, buffer=nl.sbuf)
        dhi = nl.ndarray((HALF_IS, dc), dtype=nl.uint32, buffer=nl.sbuf)
        vdl = nl.ndarray((HALF_IS, dc), dtype=nl.float32, buffer=nl.sbuf)
        vdh = nl.ndarray((HALF_IS, dc), dtype=nl.float32, buffer=nl.sbuf)
        sdi = nl.ndarray((1, dc), dtype=nl.uint32, buffer=nl.sbuf)
        sdf = nl.ndarray((1, dc), dtype=nl.bfloat16, buffer=nl.sbuf)
        sd_p = nl.ndarray((HALF_IS, dc), dtype=nl.float32, buffer=nl.psum)
        sd_exp = nl.ndarray((HALF_IS, dc), dtype=nl.float32, buffer=nl.sbuf)
        wdf = nl.ndarray((HALF_IS, dc), dtype=nl.float32, buffer=nl.sbuf)
        wd_lo = nl.ndarray((HALF_IS, dc), dtype=nl.bfloat16, buffer=nl.sbuf)
        wd_hi = nl.ndarray((HALF_IS, dc), dtype=nl.bfloat16, buffer=nl.sbuf)
        dn_o = nl.ndarray((1, dc), dtype=nl.float32, buffer=nl.psum)
        out_pair_sb = nl.ndarray((1, h_dim), dtype=nl.bfloat16, buffer=nl.sbuf)

        npg, pid = (nl.num_programs(axes=0), nl.program_id(axis=0)) if nl.program_ndim() else (1, 0)
        for pair in range(pid, n_pairs, npg):
            t_idx = pair // top_k
            e = e_sb.ap(pattern=[[n_pairs, 1], [1, 1]], offset=pair)
            nisa.dma_copy(dst=pu_all, src=up_u8.select(0, e))
            nisa.dma_copy(dst=su_all, src=up_sc.select(0, e))
            nisa.dma_copy(dst=pd_all, src=dn_u8.select(0, e))
            nisa.dma_copy(dst=sd_all, src=dn_sc.select(0, e))

            # ---- up: relu(x @ W_up^T) for this pair's token, 64 columns as two 32-column halves -------------
            for blk in range(c_tiles // gw):
                c0 = blk * gw
                nisa.tensor_copy(dst=pi, src=pu_all[:, c0 * HALF_IS : (c0 + gw) * HALF_IS], engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=lo, data=pi, op0=nl.bitwise_and, operand0=0xF, engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=hi, data=pi, op0=nl.right_shift, operand0=4, engine=nisa.vector_engine)
                nisa.nc_n_gather(dst=vl, data=l2_sb, indices=lo)
                nisa.nc_n_gather(dst=vh, data=l2_sb, indices=hi)
                # Scales of the low-nibble columns (first half of su_all), then of the high-nibble columns. Written
                # out twice, not as a loop over tiles: the NKI front end rejects a tuple as a for-loop target.
                s0 = c0 * HALF_IS
                nisa.tensor_copy(dst=sui, src=su_all[:, s0 : s0 + w], engine=nisa.vector_engine)
                nisa.nc_n_gather(dst=suf, data=l8_sb[:4, :], indices=sui)
                nisa.nc_matmul(dst=sc_p, stationary=oh4_sb, moving=suf, accumulate=False)
                nisa.tensor_copy(dst=sc_sb, src=sc_p)
                nisa.tensor_tensor(dst=wf, data1=vl, data2=sc_sb, op=nl.multiply)
                nisa.tensor_copy(dst=w_lo, src=wf)
                s1 = (c_tiles + c0) * HALF_IS
                nisa.tensor_copy(dst=sui, src=su_all[:, s1 : s1 + w], engine=nisa.vector_engine)
                nisa.nc_n_gather(dst=suf, data=l8_sb[:4, :], indices=sui)
                nisa.nc_matmul(dst=sc_p, stationary=oh4_sb, moving=suf, accumulate=False)
                nisa.tensor_copy(dst=sc_sb, src=sc_p)
                nisa.tensor_tensor(dst=wf, data1=vh, data2=sc_sb, op=nl.multiply)
                nisa.tensor_copy(dst=w_hi, src=wf)
                for k in range(gw):
                    xc = (c0 + k) * tokens + t_idx
                    nisa.nc_matmul(
                        dst=acc_lo_p,
                        stationary=w_lo[:, k * HALF_IS : (k + 1) * HALF_IS],
                        moving=x_sb[:, xc : xc + 1],
                        accumulate=(blk + k > 0),
                    )
                    nisa.nc_matmul(
                        dst=acc_hi_p,
                        stationary=w_hi[:, k * HALF_IS : (k + 1) * HALF_IS],
                        moving=x_sb[:, xc : xc + 1],
                        accumulate=(blk + k > 0),
                    )

            nisa.tensor_copy(dst=acc_lo, src=acc_lo_p)
            nisa.tensor_copy(dst=acc_hi, src=acc_hi_p)
            nisa.activation(dst=relu_lo, op=nl.relu, data=acc_lo)
            nisa.activation(dst=relu_hi, op=nl.relu, data=acc_hi)
            nisa.tensor_tensor(dst=sq_lo, data1=relu_lo, data2=relu_lo, op=nl.multiply)
            nisa.tensor_tensor(dst=sq_hi, data1=relu_hi, data2=relu_hi, op=nl.multiply)
            nisa.tensor_copy(dst=act_lo, src=sq_lo)
            nisa.tensor_copy(dst=act_hi, src=sq_hi)

            # ---- down: act @ W_down^T in chunks of dc output columns ---------------------------------------
            for ch in range(h_dim // dc):
                d0 = ch * dc
                nisa.tensor_copy(dst=pdi, src=pd_all[:, d0 : d0 + dc], engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=dlo, data=pdi, op0=nl.bitwise_and, operand0=0xF, engine=nisa.vector_engine)
                nisa.tensor_scalar(dst=dhi, data=pdi, op0=nl.right_shift, operand0=4, engine=nisa.vector_engine)
                nisa.nc_n_gather(dst=vdl, data=l2_sb[:HALF_IS, :], indices=dlo)
                nisa.nc_n_gather(dst=vdh, data=l2_sb[:HALF_IS, :], indices=dhi)
                nisa.tensor_copy(dst=sdi, src=sd_all[:, d0 : d0 + dc], engine=nisa.vector_engine)
                nisa.nc_n_gather(dst=sdf, data=l8_sb[:1, :], indices=sdi)
                nisa.nc_matmul(dst=sd_p, stationary=ones_1x32, moving=sdf, accumulate=False)
                nisa.tensor_copy(dst=sd_exp, src=sd_p)
                nisa.tensor_tensor(dst=wdf, data1=vdl, data2=sd_exp, op=nl.multiply)
                nisa.tensor_copy(dst=wd_lo, src=wdf)
                nisa.tensor_copy(dst=sdi, src=sd_all[:, h_dim + d0 : h_dim + d0 + dc], engine=nisa.vector_engine)
                nisa.nc_n_gather(dst=sdf, data=l8_sb[:1, :], indices=sdi)
                nisa.nc_matmul(dst=sd_p, stationary=ones_1x32, moving=sdf, accumulate=False)
                nisa.tensor_copy(dst=sd_exp, src=sd_p)
                nisa.tensor_tensor(dst=wdf, data1=vdh, data2=sd_exp, op=nl.multiply)
                nisa.tensor_copy(dst=wd_hi, src=wdf)
                nisa.nc_matmul(dst=dn_o, stationary=act_lo, moving=wd_lo, accumulate=False)
                nisa.nc_matmul(dst=dn_o, stationary=act_hi, moving=wd_hi, accumulate=True)
                nisa.tensor_copy(dst=out_pair_sb[:, d0 : d0 + dc], src=dn_o)

            nisa.dma_copy(dst=out_hbm[pair, :, :], src=out_pair_sb)

        return out_hbm

else:
    ergo_moe_mxfp4_v2_kernel = None


def run_ergo_moe_mxfp4_v2(
    x_bf16: torch.Tensor,
    idx_i32: torch.Tensor,
    packed: dict[str, torch.Tensor],
    *,
    simulate: bool = False,
    tables: dict[str, np.ndarray | torch.Tensor] | None = None,
    up_block: int = UP_BLOCK_TILES,
    dn_chunk: int = DN_CHUNK,
) -> torch.Tensor:
    """Run one rank's MoE pass with the v2 kernel (NKI simulator or device). Returns ``[T, K, H]`` bf16 partials."""
    tokens, top_k = idx_i32.shape
    c_tiles = packed["up_u8"].shape[2] // HALF_IS
    h_dim = c_tiles * P
    x_ct = x_bf16.detach().view(tokens, c_tiles, P).permute(2, 1, 0).reshape(P, c_tiles * tokens).contiguous()

    if nki is None:
        raise RuntimeError("nki package is required for run_ergo_moe_mxfp4_v2; refusing silent fallback to torch")

    tbl = tables if tables is not None else prepare_nki_tables(x_bf16.device, simulate=simulate)
    if simulate:
        import ml_dtypes

        args = (
            x_ct.float().numpy().astype(ml_dtypes.bfloat16),
            idx_i32.detach().to(torch.int32).numpy(),
            packed["up_u8"].detach().numpy(),
            packed["up_sc"].detach().numpy(),
            packed["dn_u8"].detach().numpy(),
            packed["dn_sc"].detach().numpy(),
            tbl["lut_e2m1"],
            tbl["lut_e8m0"],
            tbl["oh4_bf16"],
        )
        raw = nki.simulate(ergo_moe_mxfp4_v2_kernel)(*args, up_block=up_block, dn_chunk=dn_chunk)
        out = torch.from_numpy(np.asarray(raw).astype(np.float32)).to(torch.bfloat16)
        return out.reshape(tokens, top_k, h_dim)

    args = (
        x_ct,
        idx_i32.to(torch.int32),
        packed["up_u8"],
        packed["up_sc"],
        packed["dn_u8"],
        packed["dn_sc"],
        tbl["lut_e2m1"],
        tbl["lut_e8m0"],
        tbl["oh4_bf16"],
    )
    out = ergo_moe_mxfp4_v2_kernel(*args, up_block=up_block, dn_chunk=dn_chunk)
    return out.reshape(tokens, top_k, h_dim)


__all__ = [
    "DN_CHUNK",
    "UP_BLOCK_TILES",
    "ergo_moe_mxfp4_v2_kernel",
    "ergo_moe_mxfp4_v2_torch_ref",
    "pack_rank_mxfp4_weights_v2",
    "run_ergo_moe_mxfp4_v2",
    "unpack_v2_to_v1",
]
