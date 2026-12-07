#!/usr/bin/env python3
"""
Убирает мёртвые байты после --resume и переносит embed_tokens.weight в конец файла,
чтобы GPU-слабы в VRAM занимали только реально нужные на видеокарте веса (~14.10 GiB).
"""

import json
import os
import shutil
from pathlib import Path

ALIGN = 64
SLAB_SIZE = 1536 * 1024 * 1024
MAGIC = b"QW4E8V1\x00" + b"\x00" * (ALIGN - 8)


def align_up(f, item_bytes: int = 0) -> int:
    pos = f.tell()
    pad = (ALIGN - (pos % ALIGN)) % ALIGN
    next_pos = pos + pad
    # Never let an item cross a SLAB_SIZE boundary
    if item_bytes > 0 and item_bytes <= SLAB_SIZE:
        slab_rem = SLAB_SIZE - (next_pos % SLAB_SIZE)
        if item_bytes > slab_rem:
            pad += slab_rem
            next_pos += slab_rem
    if pad:
        f.write(b"\x00" * pad)
    return next_pos


def copy_range(src, dst, offset: int, nbytes: int, buf_size: int = 16 * 1024 * 1024):
    src.seek(offset)
    rem = nbytes
    while rem > 0:
        chunk = src.read(min(rem, buf_size))
        if not chunk:
            raise RuntimeError("Unexpected EOF during compaction")
        dst.write(chunk)
        rem -= len(chunk)


def main():
    out_dir = Path(r"c:\LLM_theory\out_qwen4_e8")
    bin_path = out_dir / "qwen4_e8.bin"
    idx_path = out_dir / "qwen4_e8.index.json"
    tmp_bin = out_dir / "qwen4_e8.bin.compact"

    with open(idx_path, "r", encoding="utf-8") as f:
        idx = json.load(f)

    tensors = idx["tensors"]
    # Put embed_tokens.weight at the very end (CPU mmap only, saves ~510 MiB VRAM)
    ordered_names = sorted(
        tensors.keys(),
        key=lambda n: (1 if n == "model.language_model.embed_tokens.weight" else 0, n),
    )

    gpu_end_offset = 0
    with open(bin_path, "rb") as src, open(tmp_bin, "wb") as dst:
        dst.write(MAGIC)
        for name in ordered_names:
            meta = tensors[name]
            if "experts" in meta:
                for exp in meta["experts"]:
                    new_off = align_up(dst, exp["nbytes"])
                    copy_range(src, dst, exp["offset"], exp["nbytes"])
                    exp["offset"] = new_off
            else:
                new_off = align_up(dst, meta["nbytes"])
                copy_range(src, dst, meta["offset"], meta["nbytes"])
                meta["offset"] = new_off

            if name != "model.language_model.embed_tokens.weight":
                gpu_end_offset = dst.tell()

    idx["gpu_end_offset"] = gpu_end_offset

    # Atomic replace
    os.replace(tmp_bin, bin_path)
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(idx, f, indent=2)

    total_gib = bin_path.stat().st_size / (1024 ** 3)
    gpu_gib = gpu_end_offset / (1024 ** 3)
    print(f"[Compact Done] Total={total_gib:.3f} GiB | GPU VRAM needed={gpu_gib:.3f} GiB")


if __name__ == "__main__":
    main()
