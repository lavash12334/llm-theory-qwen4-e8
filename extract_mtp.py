import json
import os
import time
import numpy as np
import torch
from safetensors import safe_open

from convert_qwen4_e8 import (
    align_file,
    classify_tensor,
    pack_fwht_e8_batch_torch,
    quantize_q8_0,
    EXPERT_RE,
)

MTP_CACHE = r"c:\LLM_theory\_mtp_cache"
OUT_DIR = r"c:\LLM_theory\out_qwen4_e8"


def main():
    t0 = time.time()
    idx_path = os.path.join(MTP_CACHE, "model.safetensors.index.json")
    with open(idx_path, "r", encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]

    mtp_keys = sorted(k for k in wm if k.startswith("mtp."))
    print(f"[MTP] Found {len(mtp_keys)} mtp.* tensors")

    shards = {}
    for k in mtp_keys:
        s = wm[k]
        if s not in shards:
            shards[s] = safe_open(os.path.join(MTP_CACHE, s), framework="pt")

    bin_path = os.path.join(OUT_DIR, "mtp_e8.bin")
    out_index = {
        "format": "qwen4_e8_v1",
        "alignment": 256,
        "model_type": "qwen4_mtp",
        "tensors": {},
    }

    device = torch.device("cpu")
    rng = np.random.default_rng(42)

    with open(bin_path, "wb") as bf:
        for k in mtp_keys:
            sf = shards[wm[k]]
            sl = sf.get_slice(k)
            shape = list(sl.get_shape())
            dtype_str = sl.get_dtype()
            kind = classify_tensor(k, tuple(shape), dtype_str, include_vision=False, include_mtp=True)

            if kind == "FP16":
                t = sf.get_tensor(k)
                arr = t.to(torch.float16).contiguous().numpy().view(np.uint8)
                off = align_file(bf)
                bf.write(arr.tobytes())
                out_index["tensors"][k] = {
                    "quant": "FP16",
                    "shape": shape,
                    "offset": off,
                    "nbytes": int(arr.nbytes),
                }
                print(f"  [FP16] {k} {shape}")

            elif kind == "Q8_0":
                t = sf.get_tensor(k)
                scales, quants = quantize_q8_0(t)
                off = align_file(bf)
                bf.write(scales.tobytes())
                bf.write(quants.tobytes())
                out_index["tensors"][k] = {
                    "quant": "Q8_0",
                    "shape": shape,
                    "block_size": 32,
                    "n_blocks": int(scales.shape[0]),
                    "offset": off,
                    "scales_nbytes": int(scales.nbytes),
                    "quants_nbytes": int(quants.nbytes),
                    "nbytes": int(scales.nbytes + quants.nbytes),
                }
                print(f"  [Q8_0] {k} {shape}")

            elif kind == "EXPERT":
                m = EXPERT_RE.match(k)
                proj = m.group(4)
                profile = "high" if proj == "down_proj" else "medium"
                quant_tag = "E8_HIGH" if profile == "high" else "E8_MED"
                n_exp, m_rows, k_cols = shape
                signs_np = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k_cols)
                signs_t = torch.from_numpy(signs_np).to(device)

                experts_meta = []
                bs = 32
                for b0 in range(0, n_exp, bs):
                    b1 = min(b0 + bs, n_exp)
                    w_dev = sl[b0:b1, :, :].to(device=device, dtype=torch.float32)
                    pkgs = pack_fwht_e8_batch_torch(w_dev, signs_t, profile=profile)
                    for pkg in pkgs:
                        off = align_file(bf)
                        e8_b = pkg["e8_data"].tobytes()
                        ms_b = pkg["micro_scales"].tobytes()
                        rs_b = pkg["row_scale"].tobytes()
                        csr = pkg["csr"]

                        bf.write(e8_b)
                        bf.write(ms_b)
                        bf.write(rs_b)

                        if csr["packed24"]:
                            rc_b = csr["row_counts"].tobytes()
                            en_b = csr["entries"].tobytes()
                            bf.write(rc_b)
                            bf.write(en_b)
                            csr_meta = {
                                "packed24": True,
                                "col_bits": csr["col_bits"],
                                "nnz": csr["nnz"],
                                "row_counts_bytes": len(rc_b),
                                "entries_bytes": len(en_b),
                            }
                            csr_total = len(rc_b) + len(en_b)
                        else:
                            rp_b = csr["row_ptr"].tobytes()
                            ci_b = csr["col_idx"].tobytes()
                            va_b = csr["vals"].tobytes()
                            bf.write(rp_b)
                            bf.write(ci_b)
                            bf.write(va_b)
                            csr_meta = {
                                "packed24": False,
                                "col_bits": csr["col_bits"],
                                "nnz": csr["nnz"],
                                "row_ptr_bytes": len(rp_b),
                                "col_idx_bytes": len(ci_b),
                                "vals_bytes": len(va_b),
                            }
                            csr_total = len(rp_b) + len(ci_b) + len(va_b)

                        experts_meta.append({
                            "offset": off,
                            "nbytes": len(e8_b) + len(ms_b) + len(rs_b) + csr_total,
                            "e8_bytes": len(e8_b),
                            "micro_scales_bytes": len(ms_b),
                            "row_scale_bytes": len(rs_b),
                            "csr": csr_meta,
                        })

                total_mb = sum(e["nbytes"] for e in experts_meta) / (1024 * 1024)
                out_index["tensors"][k] = {
                    "quant": quant_tag,
                    "shape": shape,
                    "scale_group": 16 if profile == "high" else 32,
                    "hadamard_signs": signs_np.astype(np.int8).tolist(),
                    "awq_scales": None,
                    "experts": experts_meta,
                }
                print(f"  [{quant_tag}] {k} {shape} ({total_mb:.1f} MiB)")

            else:
                raise RuntimeError(f"Unexpected kind {kind} for {k}")

    idx_out_path = os.path.join(OUT_DIR, "mtp_e8.index.json")
    with open(idx_out_path, "w", encoding="utf-8") as f:
        json.dump(out_index, f, indent=2)

    sz_mb = os.path.getsize(bin_path) / (1024 * 1024)
    print(f"[MTP Done] Wrote {bin_path} ({sz_mb:.1f} MiB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
