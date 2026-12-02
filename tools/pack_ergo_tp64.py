"""Cut the Amazon-FMR/Ergo checkpoint into per-rank TP=64 files, one layer at a time.

    python tools/pack_ergo_tp64.py --checkpoint /data/Ergo --out /data/ergo-tp64 --layout v2

Reads the 65 safetensors shards of the MXFP4 checkpoint. Writes ``<out>/rank<RR>/layer<LL>.safetensors`` for every
rank and layer, ``<out>/rank<RR>/vocab.safetensors`` with ``--vocab``, and ``<out>/manifest.json``. A MoE layer's routed
experts are stored in the packed tile layout of the chosen kernel. Memory use is one layer at a time, about 10 GB.
The output is the same size as the input: bytes are rearranged, not re-quantised.

Run it on a machine with the checkpoint on local disk (a Trainium host's NVMe or an attached volume). It needs no
NeuronCore. ``--validate-only`` reads the shard headers and checks every name, dtype and shape without reading weights.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from safetensors.torch import save_file

from trnrt.models.ergo import ErgoConfig
from trnrt.models.ergo_weights import (
    WORLD,
    ErgoCheckpoint,
    flatten,
    iter_layer_all_ranks,
    load_rank_vocab,
    pack_layer,
)


def parse_range(text: str, limit: int) -> range:
    """``"all"``, ``"5"`` or ``"1-63"`` (inclusive) -> a range inside ``0..limit-1``."""
    if text == "all":
        return range(limit)
    lo, _, hi = text.partition("-")
    first, last = int(lo), int(hi or lo)
    if not 0 <= first <= last < limit:
        raise argparse.ArgumentTypeError(f"{text!r} is outside 0..{limit - 1}")
    return range(first, last + 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--checkpoint", required=True, type=Path, help="directory with config.json and the shards")
    ap.add_argument("--out", type=Path, help="output directory (not needed with --validate-only)")
    ap.add_argument("--layout", choices=("v1", "v2"), default="v2", help="MoE kernel tile layout")
    ap.add_argument("--layers", default="all", help="'all', one layer or an inclusive range such as 1-63")
    ap.add_argument("--ranks", default="all", help="'all', one rank or an inclusive range such as 0-7")
    ap.add_argument("--vocab", action="store_true", help="also write each rank's embedding and head rows")
    ap.add_argument("--validate-only", action="store_true", help="check names, dtypes and shapes, then stop")
    ap.add_argument("--force", action="store_true", help="rewrite files that already exist")
    args = ap.parse_args(argv)

    cfg = ErgoConfig.from_json(args.checkpoint / "config.json")
    ckpt = ErgoCheckpoint(args.checkpoint)
    layers = parse_range(args.layers, cfg.num_hidden_layers)
    ranks = parse_range(args.ranks, WORLD)

    problems = ckpt.validate(cfg, None if args.layers == "all" else layers)
    for p in problems[:50]:
        print("PROBLEM:", p)
    if problems:
        print(f"{len(problems)} problem(s); nothing written")
        return 1
    print(f"checkpoint ok: {len(ckpt.weight_map)} tensors")
    if args.validate_only:
        return 0
    if args.out is None:
        ap.error("--out is required unless --validate-only")

    args.out.mkdir(parents=True, exist_ok=True)
    for r in ranks:
        (args.out / f"rank{r:02d}").mkdir(exist_ok=True)
    written = skipped = 0
    started = time.time()
    for layer in layers:
        todo = [
            r for r in ranks if args.force or not (args.out / f"rank{r:02d}" / f"layer{layer:02d}.safetensors").exists()
        ]
        skipped += len(ranks) - len(todo)
        if not todo:
            continue
        for rank, shard in iter_layer_all_ranks(ckpt, cfg, layer, range(todo[0], todo[-1] + 1)):
            if rank not in todo:
                continue
            flat = flatten(pack_layer(shard, args.layout))
            path = args.out / f"rank{rank:02d}" / f"layer{layer:02d}.safetensors"
            save_file({k: v.contiguous() for k, v in flat.items()}, str(path), metadata={"layout": args.layout})
            written += 1
        print(f"layer {layer:2d} done, {written} files written, {time.time() - started:.0f} s")
    if args.vocab:
        for r in ranks:
            path = args.out / f"rank{r:02d}" / "vocab.safetensors"
            if args.force or not path.exists():
                save_file({k: v.contiguous() for k, v in load_rank_vocab(ckpt, cfg, r).items()}, str(path))
                written += 1

    manifest = {
        "layout": args.layout,
        "world": WORLD,
        "checkpoint_total_size": json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
        .get("metadata", {})
        .get("total_size"),
        "layers": [layers.start, layers.stop - 1],
        "ranks": [ranks.start, ranks.stop - 1],
        "vocab": args.vocab,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {written} files, skipped {skipped} that existed, in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
