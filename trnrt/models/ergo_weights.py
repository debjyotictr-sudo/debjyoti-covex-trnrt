"""Read the Amazon-FMR/Ergo safetensors checkpoint and cut it into TP=64 per-rank weights.

The released MXFP4 checkpoint is 65 shards (626 GB). Shard 1 holds the embedding, the output head and the final norm.
Shard ``L + 2`` holds exactly layer ``L``. So a layer can be read, cut for all 64 ranks and written out on its own,
without ever holding more than one layer (about 9.6 GB for a MoE layer) in memory.

Cutting rules (they match ``ErgoAttention.shard_weights_tp64`` and ``ErgoMoELayer.shard_weights_tp64``):

* attention: rank ``r`` gets query head ``r`` and key/value head ``r // 8`` (``wqkv`` rows are query, key, value in that
  order) and the matching ``wo`` columns;
* routed experts: rank ``r`` gets rows ``64 r .. 64 r + 63`` of every expert's up projection and the matching 32 bytes
  (two scale blocks) of every row of its down projection;
* shared expert and the dense layer 0: ``1/64`` of the intermediate dimension;
* embedding and output head: ``1/64`` of the vocabulary rows (this one is new here; the model file does not define it).

Everything small (norms, residual gates, the router) is replicated on every rank.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import torch

from .ergo import ErgoConfig, required_checkpoint_keys

WORLD = 64
INDEX_NAME = "model.safetensors.index.json"
_DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "U8": torch.uint8}

LayerShard = dict[str, dict[str, torch.Tensor]]


def expected_specs(cfg: ErgoConfig) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Every tensor name of the released checkpoint with its safetensors dtype and shape."""
    h, d = cfg.hidden_size, cfg.head_dim
    e, im, ish = cfg.num_experts, cfg.moe_intermediate_size, cfg.shared_intermediate_size
    qkv_rows = (cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * d
    specs: dict[str, tuple[str, tuple[int, ...]]] = {
        "tok_embeddings.weight": ("F32", (cfg.vocab_size, h)),
        "output.weight": ("BF16", (cfg.vocab_size, h)),
        "norm.weight": ("F32", (h,)),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}"
        specs[f"{p}.attention.wqkv.weight"] = ("BF16", (qkv_rows, h))
        specs[f"{p}.attention.wo.weight"] = ("BF16", (h, cfg.num_attention_heads * d))
        specs[f"{p}.attention.q_norm.weight"] = ("F32", (d,))
        specs[f"{p}.attention.k_norm.weight"] = ("F32", (d,))
        for name in ("attention_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffn_norm.weight"):
            specs[f"{p}.{name}"] = ("F32", (h,))
        specs[f"{p}.post_attention_residual.scale"] = ("F32", (h,))
        specs[f"{p}.post_ffn_residual.scale"] = ("F32", (h,))
        if cfg.is_moe_layer(i):
            f = f"{p}.feed_forward"
            specs[f"{f}.gate_kernel"] = ("BF16", (h, e))
            specs[f"{f}.router_bias"] = ("F32", (e,))
            specs[f"{f}.up_proj"] = ("U8", (e, im, h // 2))
            specs[f"{f}.up_proj_scale"] = ("U8", (e, im, h // 32))
            specs[f"{f}.down_proj"] = ("U8", (e, h, im // 2))
            specs[f"{f}.down_proj_scale"] = ("U8", (e, h, im // 32))
            specs[f"{f}.expert_output_norm.scale"] = ("F32", (e, h))
            specs[f"{f}.shared_up_proj"] = ("BF16", (h, ish))
            specs[f"{f}.shared_down_proj"] = ("BF16", (ish, h))
            specs[f"{f}.shared_expert_output_norm.scale"] = ("F32", (h,))
        else:
            idn = cfg.first_dense_intermediate_size
            specs[f"{p}.feed_forward.up.weight"] = ("BF16", (idn, h))
            specs[f"{p}.feed_forward.down.weight"] = ("BF16", (h, idn))
    return specs


class ErgoCheckpoint:
    """A directory with ``model.safetensors.index.json`` and its shards (or one ``model.safetensors``)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        index = self.path / INDEX_NAME
        if index.exists():
            self.weight_map: dict[str, str] = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        else:
            single = self.path / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"neither {INDEX_NAME} nor model.safetensors in {self.path}")
            from safetensors import safe_open

            with safe_open(str(single), framework="pt") as f:
                self.weight_map = {k: single.name for k in f.keys()}  # noqa: SIM118 - safetensors handle, not a dict
        self._open: dict[str, object] = {}

    def _handle(self, name: str):
        from safetensors import safe_open

        if name not in self.weight_map:
            raise KeyError(f"{name} is not in the checkpoint index")
        fname = self.weight_map[name]
        if fname not in self._open:
            self._open[fname] = safe_open(str(self.path / fname), framework="pt", device="cpu")
        return self._open[fname]

    def get(self, name: str) -> torch.Tensor:
        """The whole tensor."""
        return self._handle(name).get_tensor(name)

    def part(self, name: str, *index: slice) -> torch.Tensor:
        """A rectangular piece of a tensor, read without loading the rest where the file layout allows it."""
        return self._handle(name).get_slice(name)[tuple(index)].contiguous()

    def spec(self, name: str) -> tuple[str, tuple[int, ...]]:
        sl = self._handle(name).get_slice(name)
        return sl.get_dtype(), tuple(sl.get_shape())

    def validate(self, cfg: ErgoConfig, layers: range | None = None) -> list[str]:
        """Problems found, empty if none: missing or unexpected names, wrong dtype or shape. Reads headers only."""
        expected = expected_specs(cfg)
        wanted = required_checkpoint_keys(cfg)
        if set(expected) != wanted:
            # The two lists describe the same checkpoint; a difference is a bug in this file or in models/ergo.py.
            return [f"internal: expected_specs and required_checkpoint_keys differ: {sorted(set(expected) ^ wanted)[:5]}"]
        problems: list[str] = []
        have = set(self.weight_map)
        if layers is None:
            names = sorted(wanted)
            problems += [f"missing {n}" for n in sorted(wanted - have)]
            problems += [f"unexpected {n}" for n in sorted(have - wanted)]
        else:
            keep = {"tok_embeddings.weight", "output.weight", "norm.weight"}
            names = sorted(n for n in wanted if n in keep or int(n.split(".")[1]) in layers)
            problems += [f"missing {n}" for n in names if n not in have]
        for n in names:
            if n not in have:
                continue
            try:
                dtype, shape = self.spec(n)
            except Exception as exc:  # safetensors raises its own error type when a shard lacks the tensor
                problems.append(f"{n}: cannot read it from {self.weight_map[n]} ({exc})")
                continue
            want_dtype, want_shape = expected[n]
            if dtype != want_dtype or shape != want_shape:
                problems.append(f"{n}: got {dtype} {shape}, expected {want_dtype} {want_shape}")
        return problems


def _check_rank(rank: int) -> None:
    if not 0 <= rank < WORLD:
        raise ValueError(f"rank must be in 0..{WORLD - 1}, got {rank}")


def _check_tp64(cfg: ErgoConfig) -> None:
    if cfg.num_attention_heads != 64 or cfg.num_key_value_heads != 8:
        raise ValueError("TP=64 expects 64 query heads and 8 key/value heads")
    for what, n in (
        ("moe_intermediate_size", cfg.moe_intermediate_size),
        ("shared_intermediate_size", cfg.shared_intermediate_size),
        ("first_dense_intermediate_size", cfg.first_dense_intermediate_size),
        ("vocab_size", cfg.vocab_size),
    ):
        if n % WORLD:
            raise ValueError(f"{what}={n} is not divisible by {WORLD}")
    if cfg.moe_intermediate_size // WORLD != 64:
        raise ValueError("the MoE kernels need 64 intermediate columns per rank (moe_intermediate_size = 4096)")


def _norms(ckpt: ErgoCheckpoint, layer: int) -> dict[str, torch.Tensor]:
    p = f"layers.{layer}"
    names = (
        "attention_norm.weight",
        "post_attention_norm.weight",
        "post_attention_residual.scale",
        "ffn_norm.weight",
        "post_ffn_norm.weight",
        "post_ffn_residual.scale",
    )
    return {n: ckpt.get(f"{p}.{n}") for n in names}


def _attention(ckpt: ErgoCheckpoint, cfg: ErgoConfig, layer: int, rank: int) -> dict[str, torch.Tensor]:
    p = f"layers.{layer}.attention"
    d = cfg.head_dim
    q_width = cfg.num_attention_heads * d
    kv_width = cfg.num_key_value_heads * d
    kv = rank // (cfg.num_attention_heads // cfg.num_key_value_heads)
    q_rows = ckpt.part(f"{p}.wqkv.weight", slice(rank * d, (rank + 1) * d), slice(None))
    k_rows = ckpt.part(f"{p}.wqkv.weight", slice(q_width + kv * d, q_width + (kv + 1) * d), slice(None))
    v_rows = ckpt.part(
        f"{p}.wqkv.weight", slice(q_width + kv_width + kv * d, q_width + kv_width + (kv + 1) * d), slice(None)
    )
    return {
        "wqkv": torch.cat((q_rows, k_rows, v_rows), dim=0).contiguous(),
        "wo": ckpt.part(f"{p}.wo.weight", slice(None), slice(rank * d, (rank + 1) * d)),
        "q_norm": ckpt.get(f"{p}.q_norm.weight"),
        "k_norm": ckpt.get(f"{p}.k_norm.weight"),
    }


def _moe_small(ckpt: ErgoCheckpoint, cfg: ErgoConfig, layer: int, rank: int) -> dict[str, torch.Tensor]:
    f = f"layers.{layer}.feed_forward"
    sh = cfg.shared_intermediate_size // WORLD
    return {
        "gate_kernel": ckpt.get(f"{f}.gate_kernel"),
        "router_bias": ckpt.get(f"{f}.router_bias"),
        "expert_output_norm_scale": ckpt.get(f"{f}.expert_output_norm.scale"),
        "shared_up_proj": ckpt.part(f"{f}.shared_up_proj", slice(None), slice(rank * sh, (rank + 1) * sh)),
        "shared_down_proj": ckpt.part(f"{f}.shared_down_proj", slice(rank * sh, (rank + 1) * sh), slice(None)),
        "shared_norm": ckpt.get(f"{f}.shared_expert_output_norm.scale"),
    }


def _moe_experts(ckpt: ErgoCheckpoint, cfg: ErgoConfig, layer: int, rank: int) -> dict[str, torch.Tensor]:
    """One rank's slice of the routed experts, read by range (many small reads for the down projection)."""
    f = f"layers.{layer}.feed_forward"
    i_r = cfg.moe_intermediate_size // WORLD  # 64 intermediate columns
    r0, r1 = rank * i_r, (rank + 1) * i_r
    all_e = slice(None)
    return {
        "up_proj": ckpt.part(f"{f}.up_proj", all_e, slice(r0, r1), all_e),
        "up_proj_scale": ckpt.part(f"{f}.up_proj_scale", all_e, slice(r0, r1), all_e),
        "down_proj": ckpt.part(f"{f}.down_proj", all_e, all_e, slice(r0 // 2, r1 // 2)),
        "down_proj_scale": ckpt.part(f"{f}.down_proj_scale", all_e, all_e, slice(r0 // 32, r1 // 32)),
    }


def _dense(ckpt: ErgoCheckpoint, cfg: ErgoConfig, layer: int, rank: int) -> dict[str, torch.Tensor]:
    f = f"layers.{layer}.feed_forward"
    n = cfg.first_dense_intermediate_size // WORLD
    return {
        "up": ckpt.part(f"{f}.up.weight", slice(rank * n, (rank + 1) * n), slice(None)),
        "down": ckpt.part(f"{f}.down.weight", slice(None), slice(rank * n, (rank + 1) * n)),
    }


def load_rank_layer(ckpt: ErgoCheckpoint, cfg: ErgoConfig, layer: int, rank: int) -> LayerShard:
    """One rank's weights of one layer, read straight from the checkpoint.

    Returns ``{"norms": ..., "attention": ..., "moe": ...}`` for a MoE layer and ``"dense"`` instead of ``"moe"``
    for the dense layer. MoE keys are those of ``ErgoMoELayer.shard_weights_tp64``.
    """
    _check_rank(rank)
    _check_tp64(cfg)
    out: LayerShard = {"norms": _norms(ckpt, layer), "attention": _attention(ckpt, cfg, layer, rank)}
    if cfg.is_moe_layer(layer):
        out["moe"] = {**_moe_small(ckpt, cfg, layer, rank), **_moe_experts(ckpt, cfg, layer, rank)}
    else:
        out["dense"] = _dense(ckpt, cfg, layer, rank)
    return out


def iter_layer_all_ranks(
    ckpt: ErgoCheckpoint, cfg: ErgoConfig, layer: int, ranks: range = range(WORLD)
) -> Iterator[tuple[int, LayerShard]]:
    """All requested ranks of one layer. The expert tensors are read once and cut with views, not re-read per rank.

    This is the offline packing path. For a MoE layer it holds the layer's two big expert tensors (about 8.5 GB)
    in memory at once. The ranks' pieces are copied out one at a time.
    """
    _check_tp64(cfg)
    if not cfg.is_moe_layer(layer):
        for r in ranks:
            yield r, load_rank_layer(ckpt, cfg, layer, r)
        return
    f = f"layers.{layer}.feed_forward"
    e, h = cfg.num_experts, cfg.hidden_size
    i_r = cfg.moe_intermediate_size // WORLD
    up = ckpt.get(f"{f}.up_proj").view(e, WORLD, i_r, h // 2)
    up_s = ckpt.get(f"{f}.up_proj_scale").view(e, WORLD, i_r, h // 32)
    dn = ckpt.get(f"{f}.down_proj").view(e, h, WORLD, i_r // 2)
    dn_s = ckpt.get(f"{f}.down_proj_scale").view(e, h, WORLD, i_r // 32)
    for r in ranks:
        _check_rank(r)
        shard: LayerShard = {"norms": _norms(ckpt, layer), "attention": _attention(ckpt, cfg, layer, r)}
        shard["moe"] = {
            **_moe_small(ckpt, cfg, layer, r),
            "up_proj": up[:, r].contiguous(),
            "up_proj_scale": up_s[:, r].contiguous(),
            "down_proj": dn[:, :, r].contiguous(),
            "down_proj_scale": dn_s[:, :, r].contiguous(),
        }
        yield r, shard


def load_rank_vocab(ckpt: ErgoCheckpoint, cfg: ErgoConfig, rank: int) -> dict[str, torch.Tensor]:
    """Embedding rows, output-head rows and the final norm for one rank (vocabulary split in 64 equal row blocks)."""
    _check_rank(rank)
    _check_tp64(cfg)
    n = cfg.vocab_size // WORLD
    rows = slice(rank * n, (rank + 1) * n)
    return {
        "tok_embeddings": ckpt.part("tok_embeddings.weight", rows, slice(None)),
        "output": ckpt.part("output.weight", rows, slice(None)),
        "norm": ckpt.get("norm.weight"),
    }


_EXPERT_KEYS = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale")


def pack_layer(shard: LayerShard, layout: str = "v2") -> LayerShard:
    """Replace a MoE shard's four routed-expert tensors by the kernel's packed tiles (``up_u8``, ``up_sc``, ...).

    ``layout`` is ``"v1"`` for ``trnrt.kernels.ergo_moe_mxfp4`` or ``"v2"`` for ``ergo_moe_mxfp4_v2``. A dense layer
    is returned unchanged. The bytes are rearranged, never re-quantised, so the output has the input's size.
    """
    if "moe" not in shard:
        return shard
    from ..kernels.ergo_moe_mxfp4 import pack_rank_mxfp4_weights
    from ..kernels.ergo_moe_mxfp4_v2 import pack_rank_mxfp4_weights_v2

    packers = {"v1": pack_rank_mxfp4_weights, "v2": pack_rank_mxfp4_weights_v2}
    if layout not in packers:
        raise ValueError(f"layout must be one of {sorted(packers)}, got {layout!r}")
    moe = dict(shard["moe"])
    raw = {k: moe.pop(k) for k in _EXPERT_KEYS}
    moe.update(packers[layout](raw))
    return {**shard, "moe": moe}


def flatten(shard: LayerShard) -> dict[str, torch.Tensor]:
    """``{"moe": {"up_proj": t}}`` -> ``{"moe.up_proj": t}``, the form safetensors files store."""
    return {f"{group}.{name}": t for group, tensors in shard.items() for name, t in tensors.items()}


def unflatten(flat: dict[str, torch.Tensor]) -> LayerShard:
    out: LayerShard = {}
    for key, t in flat.items():
        group, name = key.split(".", 1)
        out.setdefault(group, {})[name] = t
    return out
