"""The Ergo checkpoint reader and the TP=64 cut, checked on a tiny random checkpoint written in the real format."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from trnrt.models.ergo import ErgoBlock, ErgoConfig, required_checkpoint_keys
from trnrt.models.ergo_weights import (
    WORLD,
    ErgoCheckpoint,
    expected_specs,
    flatten,
    iter_layer_all_ranks,
    load_rank_layer,
    load_rank_vocab,
    pack_layer,
    unflatten,
)

REPO = Path(__file__).resolve().parent.parent


def _cfg() -> ErgoConfig:
    """Real head and expert geometry (64 query, 8 KV heads, 4096 expert columns); small hidden size and counts."""
    return ErgoConfig(
        vocab_size=512,
        hidden_size=256,
        num_hidden_layers=2,
        num_dense_blocks=1,
        first_dense_intermediate_size=512,
        moe_intermediate_size=4096,
        shared_intermediate_size=512,
        num_experts=8,
        num_experts_per_tok=2,
    )


def _randomize(module: torch.nn.Module) -> None:
    with torch.no_grad():
        for name, p in module.named_parameters():
            if p.dtype == torch.uint8:
                low, high = (100, 140) if name.endswith("_scale") else (0, 256)  # never the NaN scale byte 255
                p.copy_(torch.randint(low, high, p.shape, dtype=torch.uint8))
            else:
                p.normal_(0, 0.05)


def _layer_tensors(block: ErgoBlock, layer: int) -> dict[str, torch.Tensor]:
    p = f"layers.{layer}"
    t = {
        f"{p}.attention_norm.weight": block.attention_norm.weight,
        f"{p}.post_attention_norm.weight": block.post_attention_norm.weight,
        f"{p}.post_attention_residual.scale": block.post_attention_residual.scale,
        f"{p}.ffn_norm.weight": block.ffn_norm.weight,
        f"{p}.post_ffn_norm.weight": block.post_ffn_norm.weight,
        f"{p}.post_ffn_residual.scale": block.post_ffn_residual.scale,
        f"{p}.attention.wqkv.weight": block.attention.wqkv.weight,
        f"{p}.attention.wo.weight": block.attention.wo.weight,
        f"{p}.attention.q_norm.weight": block.attention.q_norm.weight,
        f"{p}.attention.k_norm.weight": block.attention.k_norm.weight,
    }
    ff = block.feed_forward
    if hasattr(ff, "gate_kernel"):
        f = f"{p}.feed_forward"
        t.update(
            {
                f"{f}.gate_kernel": ff.gate_kernel,
                f"{f}.router_bias": ff.router_bias,
                f"{f}.up_proj": ff.up_proj,
                f"{f}.up_proj_scale": ff.up_proj_scale,
                f"{f}.down_proj": ff.down_proj,
                f"{f}.down_proj_scale": ff.down_proj_scale,
                f"{f}.expert_output_norm.scale": ff.expert_output_norm_scale,
                f"{f}.shared_up_proj": ff.shared_up_proj,
                f"{f}.shared_down_proj": ff.shared_down_proj,
                f"{f}.shared_expert_output_norm.scale": ff.shared_norm.weight,
            }
        )
    else:
        t[f"{p}.feed_forward.up.weight"] = ff.up.weight
        t[f"{p}.feed_forward.down.weight"] = ff.down.weight
    return {k: v.detach().contiguous().clone() for k, v in t.items()}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """(cfg, blocks, checkpoint directory): layer 0 dense, layer 1 MoE, one file per layer plus one for the rest."""
    torch.manual_seed(5)
    cfg = _cfg()
    blocks = [ErgoBlock(cfg, 0), ErgoBlock(cfg, 1)]
    for b in blocks:
        _randomize(b)
    rest = {
        "tok_embeddings.weight": torch.randn(cfg.vocab_size, cfg.hidden_size),
        "output.weight": torch.randn(cfg.vocab_size, cfg.hidden_size).to(torch.bfloat16),
        "norm.weight": torch.rand(cfg.hidden_size) + 0.5,
    }
    root = tmp_path_factory.mktemp("ergo")
    files = {
        "model-00001-of-00003.safetensors": rest,
        "model-00002-of-00003.safetensors": _layer_tensors(blocks[0], 0),
        "model-00003-of-00003.safetensors": _layer_tensors(blocks[1], 1),
    }
    weight_map = {}
    for fname, tensors in files.items():
        save_file(tensors, str(root / fname))
        weight_map.update({k: fname for k in tensors})
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (root / "config.json").write_text(json.dumps(dataclasses.asdict(cfg)))
    return cfg, blocks, root


def test_expected_specs_describe_the_released_checkpoint():
    cfg = ErgoConfig()
    specs = expected_specs(cfg)
    assert set(specs) == required_checkpoint_keys(cfg)
    assert len(specs) == 1275  # the tensor count of the released model.safetensors.index.json
    assert specs["layers.1.feed_forward.up_proj"] == ("U8", (256, 4096, 4096))
    assert specs["layers.1.feed_forward.down_proj_scale"] == ("U8", (256, 8192, 128))
    assert specs["layers.0.feed_forward.up.weight"] == ("BF16", (32768, 8192))
    assert specs["layers.5.attention.wqkv.weight"] == ("BF16", (10240, 8192))
    assert specs["tok_embeddings.weight"] == ("F32", (262144, 8192))


def test_validate_accepts_the_checkpoint_and_names_a_wrong_shape(tiny, tmp_path):
    cfg, _, root = tiny
    assert ErgoCheckpoint(root).validate(cfg) == []
    assert ErgoCheckpoint(root).validate(cfg, range(1, 2)) == []

    bad = tmp_path / "bad"
    bad.mkdir()
    index = json.loads((root / "model.safetensors.index.json").read_text())
    for fname in set(index["weight_map"].values()):
        (bad / fname).write_bytes((root / fname).read_bytes())
    (bad / "model.safetensors.index.json").write_text(json.dumps(index))
    from safetensors.torch import load_file

    layer1 = load_file(str(bad / "model-00003-of-00003.safetensors"))
    layer1["layers.1.attention.wo.weight"] = torch.zeros(3, 3, dtype=torch.bfloat16)
    del layer1["layers.1.feed_forward.router_bias"]
    save_file(layer1, str(bad / "model-00003-of-00003.safetensors"))
    problems = ErgoCheckpoint(bad).validate(cfg)
    assert any("wo.weight" in p and "expected BF16" in p for p in problems)
    assert any("router_bias" in p for p in problems)


@pytest.mark.parametrize("rank", [0, 7, 8, 63])
def test_moe_layer_matches_the_model_files_tp64_cut(tiny, rank):
    cfg, blocks, root = tiny
    shard = load_rank_layer(ErgoCheckpoint(root), cfg, 1, rank)
    want_attn = blocks[1].attention.shard_weights_tp64(rank)
    want_moe = blocks[1].feed_forward.shard_weights_tp64(rank)
    assert set(shard["attention"]) == set(want_attn)
    for k, v in want_attn.items():
        assert torch.equal(shard["attention"][k], v), k
    assert set(shard["moe"]) == set(want_moe)
    for k, v in want_moe.items():
        assert torch.equal(shard["moe"][k], v), k
    assert shard["norms"]["post_ffn_residual.scale"].shape == (cfg.hidden_size,)


@pytest.mark.parametrize("rank", [0, 31, 63])
def test_dense_layer_is_one_64th_of_the_intermediate_dimension(tiny, rank):
    cfg, blocks, root = tiny
    shard = load_rank_layer(ErgoCheckpoint(root), cfg, 0, rank)
    n = cfg.first_dense_intermediate_size // WORLD
    ff = blocks[0].feed_forward
    assert torch.equal(shard["dense"]["up"], ff.up.weight[rank * n : (rank + 1) * n])
    assert torch.equal(shard["dense"]["down"], ff.down.weight[:, rank * n : (rank + 1) * n])
    assert "moe" not in shard


def test_all_ranks_pass_equals_the_per_rank_reads(tiny):
    cfg, _, root = tiny
    ckpt = ErgoCheckpoint(root)
    seen = []
    for rank, shard in iter_layer_all_ranks(ckpt, cfg, 1, range(0, WORLD, 21)):
        seen.append(rank)
        want = flatten(load_rank_layer(ckpt, cfg, 1, rank))
        got = flatten(shard)
        assert set(got) == set(want)
        for k, v in want.items():
            assert torch.equal(got[k], v), (rank, k)
    assert seen == [0, 21, 42, 63]


def test_ranks_together_cover_the_experts_exactly_once(tiny):
    cfg, blocks, root = tiny
    ckpt = ErgoCheckpoint(root)
    ups = [load_rank_layer(ckpt, cfg, 1, r)["moe"]["up_proj"] for r in range(WORLD)]
    assert torch.equal(torch.cat(ups, dim=1), blocks[1].feed_forward.up_proj)
    downs = [load_rank_layer(ckpt, cfg, 1, r)["moe"]["down_proj"] for r in range(WORLD)]
    assert torch.equal(torch.cat(downs, dim=2), blocks[1].feed_forward.down_proj)


def test_vocab_rows_cover_the_table(tiny):
    cfg, _, root = tiny
    ckpt = ErgoCheckpoint(root)
    parts = [load_rank_vocab(ckpt, cfg, r) for r in range(WORLD)]
    assert torch.equal(torch.cat([p["tok_embeddings"] for p in parts]), ckpt.get("tok_embeddings.weight"))
    assert torch.equal(torch.cat([p["output"] for p in parts]), ckpt.get("output.weight"))
    assert parts[0]["tok_embeddings"].shape == (cfg.vocab_size // WORLD, cfg.hidden_size)


@pytest.mark.parametrize("layout", ["v1", "v2"])
def test_pack_layer_rearranges_bytes_without_changing_them(tiny, layout):
    cfg, _, root = tiny
    shard = load_rank_layer(ErgoCheckpoint(root), cfg, 1, 3)
    packed = pack_layer(shard, layout)
    raw_bytes = sum(shard["moe"][k].numel() for k in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale"))
    new_bytes = sum(packed["moe"][k].numel() for k in ("up_u8", "up_sc", "dn_u8", "dn_sc"))
    assert new_bytes == raw_bytes
    assert not {"up_proj", "down_proj"} & set(packed["moe"])
    assert packed["moe"]["gate_kernel"] is shard["moe"]["gate_kernel"]
    assert pack_layer(load_rank_layer(ErgoCheckpoint(root), cfg, 0, 3), layout).keys() == {"norms", "attention", "dense"}
    with pytest.raises(ValueError, match="layout"):
        pack_layer(shard, "v3")


def test_flatten_round_trip(tiny):
    cfg, _, root = tiny
    shard = load_rank_layer(ErgoCheckpoint(root), cfg, 1, 0)
    again = unflatten(flatten(shard))
    assert again.keys() == shard.keys()
    assert all(torch.equal(again[g][k], v) for g, d in shard.items() for k, v in d.items())


def test_rank_and_geometry_are_checked(tiny):
    cfg, _, root = tiny
    with pytest.raises(ValueError, match="rank"):
        load_rank_layer(ErgoCheckpoint(root), cfg, 1, WORLD)
    odd = dataclasses.replace(cfg, moe_intermediate_size=2048)
    with pytest.raises(ValueError, match="4096|64 intermediate"):
        load_rank_layer(ErgoCheckpoint(root), odd, 1, 0)


def test_pack_tool_writes_files_the_loader_would_produce(tiny, tmp_path):
    cfg, _, root = tiny
    spec = importlib.util.spec_from_file_location("pack_ergo_tp64", REPO / "tools" / "pack_ergo_tp64.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    out = tmp_path / "out"
    assert tool.main(["--checkpoint", str(root), "--validate-only"]) == 0
    assert tool.main(["--checkpoint", str(root), "--out", str(out), "--layers", "0-1", "--ranks", "0-1", "--vocab"]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["layout"] == "v2" and manifest["ranks"] == [0, 1]
    from safetensors.torch import load_file

    ckpt = ErgoCheckpoint(root)
    for rank in (0, 1):
        got = load_file(str(out / f"rank{rank:02d}" / "layer01.safetensors"))
        want = flatten(pack_layer(load_rank_layer(ckpt, cfg, 1, rank), "v2"))
        assert set(got) == set(want)
        assert all(torch.equal(got[k], v) for k, v in want.items())
        assert (out / f"rank{rank:02d}" / "vocab.safetensors").exists()
    # A second run finds the files and skips them.
    assert tool.main(["--checkpoint", str(root), "--out", str(out), "--layers", "0-1", "--ranks", "0-1"]) == 0
