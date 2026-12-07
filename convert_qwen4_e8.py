#!/usr/bin/env python3
"""
Потоковый конвертер Qwen4-35B-A3B (qwen4_moe) -> qwen4_e8.bin + engram_table.bin
Под строгий лимит 16 ГБ VRAM (AMD RX 6800: <= 14.8 ГиБ веса + 1.2 ГиБ KV-кэш)
и пик потребления системной RAM < 3 ГБ при конвертации.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

ALIGN_BYTES = 64
MAGIC_HEADER = b"QW4E8V1\x00" + b"\x00" * (ALIGN_BYTES - 8)
SUB_GAIN_LOW = 0.62

EXPERT_RE = re.compile(
    r"^(model\.language_model\.layers\.(\d+)|mtp\.layers\.(\d+))\.mlp\.experts\.(down_proj|gate_up_proj)$"
)
NGRAM_SHARD_RE = re.compile(
    r"^model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
)


# =====================================================================
# 1. Смешанный план квантования (только high + medium, без compact)
# =====================================================================
def find_optimal_mix_no_compact(
    n_layers: int = 40,
    n_experts: int = 256,
    vram_limit_gib: float = 14.8,
    non_expert_gib: float = 2.7,
) -> Dict[Tuple[int, str], str]:
    """
    Распределяет профили ('medium', 'high') по 80 тензорам экспертов (40 слоёв x down/gate_up).
    'compact' не используется по архитектурному правилу.
    """
    profile_bpe = {"medium": 2.83, "high": 3.51}
    profile_err = {"medium": 0.016, "high": 0.009}

    proj_params = {
        "down_proj": n_experts * 2048 * 512,      # 268.4M
        "gate_up_proj": n_experts * 1024 * 2048,  # 536.9M
    }

    budget_bytes = int((vram_limit_gib - non_expert_gib) * (1024 ** 3))
    plan: Dict[Tuple[int, str], str] = {}
    sens: Dict[Tuple[int, str], float] = {}

    for l in range(n_layers):
        edge_dist = min(l, n_layers - 1 - l)
        if edge_dist <= 1:
            layer_w = 5.0
        elif edge_dist <= 3:
            layer_w = 3.2
        elif edge_dist <= 6:
            layer_w = 1.6
        else:
            layer_w = 1.0

        for proj in ("down_proj", "gate_up_proj"):
            proj_w = 2.2 if proj == "down_proj" else 1.0
            sens[(l, proj)] = layer_w * proj_w
            plan[(l, proj)] = "medium"

    def tensor_bytes(proj: str, prof: str) -> int:
        return int(proj_params[proj] * profile_bpe[prof] / 8.0)

    used_bytes = sum(tensor_bytes(p, prof) for (_, p), prof in plan.items())

    while True:
        best_key = None
        best_ratio = -1.0
        best_delta_b = 0

        for key, cur_prof in plan.items():
            if cur_prof != "medium":
                continue
            delta_b = tensor_bytes(key[1], "high") - tensor_bytes(key[1], "medium")
            if used_bytes + delta_b > budget_bytes:
                continue
            gain = sens[key] * (profile_err["medium"] - profile_err["high"])
            ratio = gain / delta_b
            if ratio > best_ratio:
                best_ratio = ratio
                best_key = key
                best_delta_b = delta_b

        if best_key is None:
            break
        plan[best_key] = "high"
        used_bytes += best_delta_b

    experts_gib = used_bytes / (1024 ** 3)
    total_gib = non_expert_gib + experts_gib
    counts = {p: {"high": 0, "medium": 0} for p in proj_params}
    for (_, proj), prof in plan.items():
        counts[proj][prof] += 1

    print(
        f"[Plan] Limit={vram_limit_gib:.2f} GiB | Non-expert={non_expert_gib:.2f} GiB | "
        f"Experts={experts_gib:.2f} GiB | Total={total_gib:.2f} GiB (KV headroom={16.0 - total_gib:.2f} GiB)"
    )
    print(
        f"[Plan] down_proj: High={counts['down_proj']['high']}, Med={counts['down_proj']['medium']} | "
        f"gate_up_proj: High={counts['gate_up_proj']['high']}, Med={counts['gate_up_proj']['medium']}"
    )
    return plan


# =====================================================================
# 2. Векторизованная математика FWHT + E8 + CSR-24 на PyTorch (GPU/CPU)
# =====================================================================
def fwht_torch(a: torch.Tensor) -> torch.Tensor:
    x = a.to(torch.float32)
    orig_shape = x.shape
    K = orig_shape[-1]
    assert (K & (K - 1)) == 0, f"K={K} must be a power of 2"
    h = 1
    while h < K:
        x = x.reshape(-1, K // (2 * h), 2, h)
        u = x[:, :, 0, :]
        v = x[:, :, 1, :]
        x = torch.stack((u + v, u - v), dim=2)
        h *= 2
    x = x.reshape(orig_shape) * (1.0 / math.sqrt(K))
    return x


def _quantize_d8_bounded_torch(u: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    z = torch.round(u).clamp_(float(lo), float(hi)).to(torch.int32)
    odd_mask = (z.sum(dim=1) & 1) == 1
    if not torch.any(odd_mask):
        return z

    u_odd = u[odd_mask]
    z_odd = z[odd_mask]

    delta = torch.where(u_odd >= z_odd.to(torch.float32), 1, -1)
    delta = torch.where((z_odd == hi) & (delta == 1), -1, delta)
    delta = torch.where((z_odd == lo) & (delta == -1), 1, delta)

    cost = 1.0 - 2.0 * delta.to(torch.float32) * (u_odd - z_odd.to(torch.float32))
    best_j = torch.argmin(cost, dim=1)
    idx = torch.arange(z_odd.shape[0], device=u.device)
    z_odd[idx, best_j] += delta[idx, best_j]
    z[odd_mask] = z_odd
    return z


def _project_e8_torch(u: torch.Tensor, lo: int, hi: int):
    z0 = _quantize_d8_bounded_torch(u, lo, hi)
    z1 = _quantize_d8_bounded_torch(u - 0.5, lo, hi)
    err0 = torch.sum((u - z0.to(torch.float32)) ** 2, dim=1)
    err1 = torch.sum((u - (z1.to(torch.float32) + 0.5)) ** 2, dim=1)
    use_half = err1 < err0
    z_best = torch.where(use_half[:, None], z1, z0)
    err_best = torch.where(use_half, err1, err0)
    return z_best, use_half, err_best


def pack_6bit_torch(q_s: torch.Tensor) -> np.ndarray:
    flat = q_s.reshape(-1, 4).to(torch.int32)
    p24 = flat[:, 0] | (flat[:, 1] << 6) | (flat[:, 2] << 12) | (flat[:, 3] << 18)
    out = torch.stack((p24 & 0xFF, (p24 >> 8) & 0xFF, (p24 >> 16) & 0xFF), dim=1).to(torch.uint8)
    return out.cpu().numpy()


def pack_20bit_pairs_torch(code20: torch.Tensor) -> np.ndarray:
    pairs = code20.reshape(-1, 2).to(torch.int32)
    c0, c1 = pairs[:, 0], pairs[:, 1]
    out = torch.stack(
        (
            c0 & 0xFF,
            (c0 >> 8) & 0xFF,
            ((c0 >> 16) & 0x0F) | ((c1 & 0x0F) << 4),
            (c1 >> 4) & 0xFF,
            (c1 >> 12) & 0xFF,
        ),
        dim=1,
    ).to(torch.uint8)
    return out.cpu().numpy()


def _build_csr_from_mask_cpu(W_cpu: np.ndarray, mask_cpu: np.ndarray, sigma_thresh: float = 3.5) -> dict:
    M, K = W_cpu.shape
    rows, cols = np.nonzero(mask_cpu)
    counts = np.bincount(rows, minlength=M)
    nnz = len(rows)
    vals_f16 = W_cpu[rows, cols].astype(np.float16)

    col_bits = int(math.ceil(math.log2(max(K, 2))))
    use_packed24 = (col_bits <= 12) and (nnz == 0 or int(counts.max()) <= 255)

    if use_packed24:
        val_bits = 24 - col_bits
        val_shift = 16 - val_bits
        val_mask = np.uint32((1 << val_bits) - 1)
        fp_q = (vals_f16.view(np.uint16).astype(np.uint32) >> np.uint32(val_shift)) & val_mask
        entry24 = cols.astype(np.uint32) | (fp_q << np.uint32(col_bits))

        entries = np.empty((nnz, 3), dtype=np.uint8)
        entries[:, 0] = entry24 & 0xFF
        entries[:, 1] = (entry24 >> 8) & 0xFF
        entries[:, 2] = (entry24 >> 16) & 0xFF
        return {
            "packed24": True,
            "col_bits": col_bits,
            "row_counts": counts.astype(np.uint8),
            "entries": entries,
            "nnz": nnz,
        }
    else:
        row_ptr = np.empty(M + 1, dtype=np.uint32)
        row_ptr[0] = 0
        np.cumsum(counts, out=row_ptr[1:])
        return {
            "packed24": False,
            "col_bits": col_bits,
            "row_ptr": row_ptr,
            "col_idx": cols.astype(np.uint16),
            "vals": vals_f16,
            "nnz": nnz,
        }


def compute_awq_scales_torch(act_rms: Optional[torch.Tensor], K: int, alpha: float = 0.5, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    if act_rms is None:
        return torch.ones(K, dtype=torch.float32, device=device)
    a = torch.clamp(act_rms.to(device=device, dtype=torch.float32), min=1e-6)
    s = (a / (torch.median(a) + 1e-6)) ** alpha
    return torch.clamp(s, 0.25, 4.0)


def pack_fwht_e8_batch_torch(
    W_batch: torch.Tensor,
    hadamard_signs: torch.Tensor,
    profile: str,
    act_rms: Optional[torch.Tensor] = None,
    awq_alpha: float = 0.5,
    sigma_thresh: float = 3.5,
) -> List[dict]:
    """
    Батчевая упаковка [B, M, K] на PyTorch (GPU/CPU).
    """
    assert profile in ("high", "medium")
    B, M, K = W_batch.shape
    device = W_batch.device

    if profile == "high":
        lo, hi, offset, scale_group = -4, 3, 4, 16
        div_base = 3.40
        rdo_mults = (0.68, 0.78, 0.87, 0.96, 1.05, 1.15)
    else:
        lo, hi, offset, scale_group = -2, 2, 2, 32
        div_base = 2.20
        rdo_mults = (0.65, 0.76, 0.86, 0.96, 1.07, 1.20)

    blocks_per_group = scale_group // 8
    n_groups = K // scale_group

    awq_s = compute_awq_scales_torch(act_rms, K, awq_alpha, device=device)
    W_f32 = W_batch.to(torch.float32) * awq_s[None, None, :]

    # 1) Вырезка редких всплесков в CSR-24 (по каждому эксперту отдельно)
    mad = torch.median(W_f32.abs().reshape(B, -1), dim=1).values + 1e-8
    thresh = (sigma_thresh * 1.4826) * mad[:, None, None]
    mask = W_f32.abs() > thresh
    E = torch.where(mask, torch.zeros((), dtype=torch.float32, device=device), W_f32)

    # Копируем маски и значения всплесков на CPU для сборки CSR и сразу освобождаем
    mask_cpu = mask.cpu().numpy()
    W_cpu = W_f32.cpu().numpy()
    csrs = [_build_csr_from_mask_cpu(W_cpu[b], mask_cpu[b], sigma_thresh) for b in range(B)]
    del mask, mask_cpu, W_cpu, W_f32, mad, thresh

    # 2) Ортогональное перемешивание FWHT
    E_rot = fwht_torch(E * hadamard_signs[None, None, :])
    del E
    G = E_rot.reshape(B, M, n_groups, blocks_per_group, 8)
    G_flat = G.reshape(-1, 8)

    # 3) Векторизованный RDO-подбор масштаба группы
    s0 = torch.amax(G.abs(), dim=(3, 4)) / div_base + 1e-8  # [B, M, n_groups]
    best_err = torch.full((B, M, n_groups), float("inf"), dtype=torch.float32, device=device)
    best_s = s0.clone()

    for m in rdo_mults:
        s_cand = s0 * m
        s_rep = s_cand.reshape(-1).repeat_interleave(blocks_per_group)
        _, _, err_a = _project_e8_torch(G_flat / s_rep[:, None], lo, hi)

        if profile == "medium":
            _, _, err_b_raw = _project_e8_torch(G_flat / (s_rep * SUB_GAIN_LOW)[:, None], lo, hi)
            err_blk = torch.minimum(err_a, (SUB_GAIN_LOW ** 2) * err_b_raw)
        else:
            err_blk = err_a

        err_grp = (s_cand ** 2) * torch.sum(err_blk.reshape(B, M, n_groups, blocks_per_group), dim=3)
        better = err_grp < best_err
        best_err = torch.where(better, err_grp, best_err)
        best_s = torch.where(better, s_cand, best_s)

    # 4) Квантование масштабов в 6 бит
    row_max_s = (torch.amax(best_s, dim=2) + 1e-8).to(torch.float16)  # [B, M]
    step = row_max_s.to(torch.float32)[:, :, None] / 64.0
    q_s = torch.clamp(torch.round(best_s / step) - 1.0, 0.0, 63.0).to(torch.uint8)
    s_actual = (q_s.to(torch.float32) + 1.0) * step
    s_act_rep = s_actual.reshape(-1).repeat_interleave(blocks_per_group)

    # 5) Финальная проекция на E8
    if profile == "medium":
        z_a, h_a, err_a = _project_e8_torch(G_flat / s_act_rep[:, None], lo, hi)
        z_b, h_b, err_b_raw = _project_e8_torch(G_flat / (s_act_rep * SUB_GAIN_LOW)[:, None], lo, hi)
        use_sub = ((SUB_GAIN_LOW ** 2) * err_b_raw) < err_a
        z_best = torch.where(use_sub[:, None], z_b, z_a)
        use_half = torch.where(use_sub, h_b, h_a)
        sub_bit = use_sub.to(torch.int32)
    else:
        z_best, use_half, _ = _project_e8_torch(G_flat / s_act_rep[:, None], lo, hi)
        sub_bit = None

    q = (z_best + offset).to(torch.int32)
    h_bit = use_half.to(torch.int32)

    # 6) Битовая упаковка
    if profile == "high":
        code24 = (
            q[:, 0] | (q[:, 1] << 3) | (q[:, 2] << 6) | (q[:, 3] << 9)
            | (q[:, 4] << 12) | (q[:, 5] << 15) | (q[:, 6] << 18)
            | ((q[:, 7] >> 1) << 21) | (h_bit << 23)
        )
        e8_all = torch.stack((code24 & 0xFF, (code24 >> 8) & 0xFF, (code24 >> 16) & 0xFF), dim=1)
        e8_all_np = e8_all.to(torch.uint8).cpu().numpy().reshape(B, M, K // 8, 3)
    else:
        k7 = q[:, 7] >> 1
        v18 = (
            ((((((k7 * 5 + q[:, 6]) * 5 + q[:, 5]) * 5 + q[:, 4]) * 5 + q[:, 3]) * 5 + q[:, 2]) * 5 + q[:, 1]) * 5
            + q[:, 0]
        )
        code20 = v18 | (h_bit << 18) | (sub_bit << 19)
        e8_all_np = pack_20bit_pairs_torch(code20.reshape(B, M, K // 8)).reshape(B, M, K // 16, 5)

    micro_all_np = pack_6bit_torch(q_s).reshape(B, M, -1, 3)
    row_scale_all_np = row_max_s.cpu().numpy()

    results = []
    for b in range(B):
        results.append(
            {
                "profile": profile,
                "scale_group": scale_group,
                "M": M,
                "K": K,
                "e8_data": np.ascontiguousarray(e8_all_np[b]),
                "micro_scales": np.ascontiguousarray(micro_all_np[b]),
                "row_scale": np.ascontiguousarray(row_scale_all_np[b]),
                "csr": csrs[b],
            }
        )
    return results


# =====================================================================
# 3. Самопроверка forward_fwht_e8 (эталон из test_qwen_moe.py)
# =====================================================================
def _unpack_6bit(packed: np.ndarray, target_shape: tuple) -> np.ndarray:
    p = packed.astype(np.uint32)
    p24 = p[:, 0] | (p[:, 1] << 8) | (p[:, 2] << 16)
    out = np.empty((len(p24), 4), dtype=np.uint8)
    out[:, 0] = p24 & 0x3F
    out[:, 1] = (p24 >> 6) & 0x3F
    out[:, 2] = (p24 >> 12) & 0x3F
    out[:, 3] = (p24 >> 18) & 0x3F
    return out.reshape(target_shape)


def _unpack_20bit_pairs(packed: np.ndarray, target_shape: tuple) -> np.ndarray:
    b = packed.reshape(-1, 5).astype(np.uint32)
    out = np.empty((len(b), 2), dtype=np.uint32)
    out[:, 0] = b[:, 0] | (b[:, 1] << 8) | ((b[:, 2] & 0x0F) << 16)
    out[:, 1] = (b[:, 2] >> 4) | (b[:, 3] << 4) | (b[:, 4] << 12)
    return out.reshape(target_shape)


def _divmod5_magic(v: np.ndarray):
    q = (v.astype(np.uint64) * np.uint64(0xCCCCCCCD)) >> np.uint64(34)
    q32 = q.astype(np.uint32)
    return q32, v - q32 * np.uint32(5)


def _csr_matvec(csr: dict, x: np.ndarray, M: int) -> np.ndarray:
    if csr["nnz"] == 0:
        return np.zeros(M, dtype=np.float32)
    if csr["packed24"]:
        col_bits = csr["col_bits"]
        val_shift = 16 - (24 - col_bits)
        col_mask = np.uint32((1 << col_bits) - 1)
        row_idx = np.repeat(np.arange(M, dtype=np.int32), csr["row_counts"])
        e = csr["entries"].astype(np.uint32)
        entry24 = e[:, 0] | (e[:, 1] << 8) | (e[:, 2] << 16)
        col_idx = entry24 & col_mask
        vals = ((entry24 >> col_bits) << val_shift).astype(np.uint16).view(np.float16).astype(np.float32)
    else:
        row_idx = np.repeat(np.arange(M, dtype=np.int32), np.diff(csr["row_ptr"]))
        col_idx = csr["col_idx"]
        vals = csr["vals"].astype(np.float32)
    prod = vals * x[col_idx]
    return np.bincount(row_idx, weights=prod, minlength=M).astype(np.float32)


def forward_fwht_e8_ref(pkg: dict, x_scaled: np.ndarray, x_rot: np.ndarray) -> np.ndarray:
    M, K = pkg["M"], pkg["K"]
    profile = pkg["profile"]
    blocks_per_group = pkg["scale_group"] // 8
    sub_mult = None

    if profile == "high":
        b = pkg["e8_data"].astype(np.uint32)
        c = b[:, :, 0] | (b[:, :, 1] << 8) | (b[:, :, 2] << 16)
        q0, q1, q2, q3 = (c >> 0) & 7, (c >> 3) & 7, (c >> 6) & 7, (c >> 9) & 7
        q4, q5, q6 = (c >> 12) & 7, (c >> 15) & 7, (c >> 18) & 7
        q7_hi = (c >> 21) & 3
        h = ((c >> 23) & 1).astype(np.float32) * np.float32(0.5)
        offset = np.float32(4.0)
    else:
        c = _unpack_20bit_pairs(pkg["e8_data"], (M, K // 8))
        v = c & np.uint32(0x3FFFF)
        v, q0 = _divmod5_magic(v)
        v, q1 = _divmod5_magic(v)
        v, q2 = _divmod5_magic(v)
        v, q3 = _divmod5_magic(v)
        v, q4 = _divmod5_magic(v)
        v, q5 = _divmod5_magic(v)
        q7_hi, q6 = _divmod5_magic(v)
        h = ((c >> 18) & 1).astype(np.float32) * np.float32(0.5)
        sub_mult = np.where(((c >> 19) & 1) == 1, np.float32(SUB_GAIN_LOW), np.float32(1.0))
        offset = np.float32(2.0)

    q7_lsb = (q0 ^ q1 ^ q2 ^ q3 ^ q4 ^ q5 ^ q6) & 1
    q7 = (q7_hi << 1) | q7_lsb

    xb = x_rot.reshape(K // 8, 8)
    xb_sum = np.sum(xb, axis=1)
    block_dots = (
        q0 * xb[None, :, 0] + q1 * xb[None, :, 1] + q2 * xb[None, :, 2] + q3 * xb[None, :, 3]
        + q4 * xb[None, :, 4] + q5 * xb[None, :, 5] + q6 * xb[None, :, 6] + q7 * xb[None, :, 7]
        + (h - offset) * xb_sum[None, :]
    )
    if sub_mult is not None:
        block_dots *= sub_mult

    n_groups = K // pkg["scale_group"]
    q_s = _unpack_6bit(pkg["micro_scales"].reshape(-1, 3), (M, n_groups)).astype(np.float32) + np.float32(1.0)
    scales = q_s * (pkg["row_scale"].astype(np.float32)[:, None] / np.float32(64.0))

    group_dots = np.sum(block_dots.reshape(M, n_groups, blocks_per_group), axis=2)
    y = np.sum(group_dots * scales, axis=1)
    y += _csr_matvec(pkg["csr"], x_scaled, M)
    return y


def verify_expert_self_check(
    W_ref: torch.Tensor,
    pkg: dict,
    hadamard_signs_np: np.ndarray,
    profile: str,
    tensor_name: str,
    device: torch.device,
):
    M, K = pkg["M"], pkg["K"]
    rng = np.random.default_rng(2026)
    W_np = W_ref.to(torch.float32).cpu().numpy()

    # 1) Проверка реально упакованного тензора (No-AWQ)
    cos_raw = []
    for _ in range(4):
        x = rng.normal(0.0, 1.0, size=K).astype(np.float32)
        x_rot = fwht_torch(torch.from_numpy(x * hadamard_signs_np)).numpy()
        yt = W_np @ x
        yh = forward_fwht_e8_ref(pkg, x, x_rot)
        cos_raw.append(float(np.dot(yt, yh) / (np.linalg.norm(yt) * np.linalg.norm(yh) + 1e-12)))

    mean_raw = float(np.mean(cos_raw))
    raw_thresh = 0.988 if profile == "high" else 0.970

    # 2) Проверка AWQ-режима на реалистичном спектре активаций (как в test_qwen_moe.py)
    channel_std = np.ones(K, dtype=np.float32)
    loud = rng.choice(K, size=max(1, K // 20), replace=False)
    channel_std[loud] = rng.uniform(4.0, 9.0, size=len(loud)).astype(np.float32)

    act_t = torch.from_numpy(channel_std).to(device)
    signs_t = torch.from_numpy(hadamard_signs_np).to(device)
    awq_s = compute_awq_scales_torch(act_t, K, 0.5, device=device).cpu().numpy()
    inv_s = 1.0 / awq_s
    pkg_awq = pack_fwht_e8_batch_torch(
        W_ref.unsqueeze(0).to(device=device, dtype=torch.float32),
        signs_t,
        profile=profile,
        act_rms=act_t,
    )[0]

    cos_awq = []
    for _ in range(5):
        x = rng.normal(0.0, 1.0, size=K).astype(np.float32) * channel_std
        x_sc = x * inv_s
        x_rot = fwht_torch(torch.from_numpy(x_sc * hadamard_signs_np)).numpy()
        yt = W_np @ x
        yh = forward_fwht_e8_ref(pkg_awq, x_sc, x_rot)
        cos_awq.append(float(np.dot(yt, yh) / (np.linalg.norm(yt) * np.linalg.norm(yh) + 1e-12)))

    mean_awq = float(np.mean(cos_awq))
    awq_thresh = 0.994 if profile == "high" else 0.988
    ok = (mean_raw >= raw_thresh) and (mean_awq >= awq_thresh)
    status = "PASS" if ok else "WARN"
    print(
        f"  [Self-Check {status}] {tensor_name} ({profile}): "
        f"No-AWQ Cosine={mean_raw:.5f} (target>={raw_thresh:.3f}) | "
        f"AWQ Cosine={mean_awq:.5f} (target>={awq_thresh:.3f})",
        flush=True,
    )
    if mean_raw < 0.95 or mean_awq < 0.95:
        raise RuntimeError(
            f"Self-check critical failure for {tensor_name}: raw={mean_raw:.5f}, awq={mean_awq:.5f}"
        )


# =====================================================================
# 4. Q8_0 и FP16/FP32 упаковка
# =====================================================================
def quantize_q8_0(t: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Блочное квантование Q8_0 (32 элемента + FP16 scale)."""
    flat = t.to(torch.float32).reshape(-1, 32)
    max_abs = torch.amax(flat.abs(), dim=1, keepdim=True)
    scales = (max_abs / 127.0).clamp_(min=1e-12)
    quants = torch.round(flat / scales).clamp_(-127.0, 127.0).to(torch.int8)
    return scales.squeeze(1).to(torch.float16).cpu().numpy(), quants.cpu().numpy()


def align_file(f) -> int:
    pos = f.tell()
    pad = (ALIGN_BYTES - (pos % ALIGN_BYTES)) % ALIGN_BYTES
    if pad:
        f.write(b"\x00" * pad)
    return pos + pad


def classify_tensor(name: str, shape: Tuple[int, ...], dtype_str: str, include_vision: bool, include_mtp: bool) -> str:
    if name.startswith("model.visual."):
        return "SKIP" if not include_vision else "FP16"
    if name.startswith("mtp.") and not include_mtp:
        return "SKIP"
    if NGRAM_SHARD_RE.match(name):
        return "ENGRAM"
    if EXPERT_RE.match(name):
        return "EXPERT"

    # Lossless INT64 / FP16 / FP32
    if dtype_str in ("I64", "int64"):
        return "INT64"
    if (
        "mlp.gate.weight" in name
        or "norm" in name
        or name.endswith("A_log")
        or name.endswith("dt_bias")
        or ".ple." in name
        or "shared_expert_gate.weight" in name
    ):
        return "FP32" if dtype_str in ("F32", "float32") else "FP16"

    # Q8_0 targets
    q8_prefixes = (
        "model.language_model.embed_tokens.",
        "lm_head.",
        "mtp.fc_embedding.",
        "mtp.fc_hidden.",
    )
    q8_substrings = (
        "linear_attn.",
        "self_attn.",
        "shared_expert.",
        "hyper_connection",
    )
    if name.startswith(q8_prefixes) or any(s in name for s in q8_substrings):
        numel = 1
        for d in shape:
            numel *= d
        if numel >= 256 and numel % 32 == 0:
            return "Q8_0"
        return "FP16"

    return "FP16"


# =====================================================================
# 5. Загрузка шардов (hf_dl.exe / hf cli)
# =====================================================================
def resolve_downloader(user_dl: Optional[str]) -> Optional[str]:
    if user_dl:
        return user_dl
    local_exe = Path(__file__).resolve().parent / "hf_dl.exe"
    if local_exe.exists():
        return str(local_exe)
    which_dl = shutil.which("hf_dl.exe") or shutil.which("hf_dl")
    return which_dl


def download_shard(
    repo_id: str,
    shard_name: str,
    dest_path: Path,
    downloader: Optional[str],
    workers: int,
    max_mib_s: float = 0.0,
):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"  [DL] Using cached shard: {dest_path}")
        return

    if downloader:
        cmd = [
            downloader,
            "--repo", repo_id,
            "--file", shard_name,
            "--out", str(dest_path),
            "--workers", str(workers),
        ]
        if max_mib_s > 0.0:
            cmd.extend(["--max-mib-s", str(max_mib_s)])
        print(f"  [DL] Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
    else:
        cmd = [
            "hf", "download", repo_id, shard_name,
            "--local-dir", str(dest_path.parent),
        ]
        print(f"  [DL] Running fallback CLI: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)


# =====================================================================
# 6. Основной потоковый пайплайн
# =====================================================================
def process_shard(
    shard_path: Path,
    tensor_names: List[str],
    plan: Dict[Tuple[int, str], str],
    out_bin,
    engram_file,
    index_data: dict,
    device: torch.device,
    expert_batch: int,
    include_vision: bool,
    include_mtp: bool,
    engram_dtype: str,
    self_checked_profiles: set,
    sigma_thresh: float = 3.5,
    awq_calib: Optional[dict] = None,
    awq_alpha: float = 0.5,
    max_experts: int = 0,
):
    rng = np.random.default_rng(2026)

    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        for name in tensor_names:
            if name not in f.keys():
                continue
            sl = f.get_slice(name)
            shape = tuple(sl.get_shape())
            dtype_str = str(sl.get_dtype())
            kind = classify_tensor(name, shape, dtype_str, include_vision, include_mtp)

            if kind == "SKIP":
                continue

            if kind == "ENGRAM":
                m = NGRAM_SHARD_RE.match(name)
                shard_idx = int(m.group(1))
                t = f.get_tensor(name)
                target_dt = torch.bfloat16 if engram_dtype == "bf16" else torch.float16
                t = t.to(target_dt).contiguous()
                raw = t.view(torch.uint8).numpy().tobytes()
                engram_file.seek(shard_idx * len(raw))
                engram_file.write(raw)
                index_data["engram_table"]["shards_written"] += 1
                del t, raw
                continue

            if kind in ("FP16", "FP32", "INT64"):
                t = f.get_tensor(name)
                if kind == "INT64":
                    arr = t.to(torch.int64).contiguous().cpu().numpy()
                    dt_str = "int64"
                elif kind == "FP32":
                    arr = t.to(torch.float32).contiguous().cpu().numpy()
                    dt_str = "float32"
                else:
                    arr = t.to(torch.float16).contiguous().cpu().numpy()
                    dt_str = "float16"
                off = align_file(out_bin)
                raw = arr.tobytes()
                out_bin.write(raw)
                index_data["tensors"][name] = {
                    "quant": kind,
                    "shape": list(shape),
                    "dtype": dt_str,
                    "offset": off,
                    "nbytes": len(raw),
                }
                del t, arr, raw
                continue

            if kind == "Q8_0":
                t = f.get_tensor(name)
                if device.type != "cpu" and t.numel() >= 65536:
                    t = t.to(device)
                scales_np, quants_np = quantize_q8_0(t)
                off = align_file(out_bin)
                s_bytes = scales_np.tobytes()
                q_bytes = quants_np.tobytes()
                out_bin.write(s_bytes)
                out_bin.write(q_bytes)
                index_data["tensors"][name] = {
                    "quant": "Q8_0",
                    "shape": list(shape),
                    "block_size": 32,
                    "n_blocks": int(scales_np.shape[0]),
                    "offset": off,
                    "scales_nbytes": len(s_bytes),
                    "quants_nbytes": len(q_bytes),
                    "nbytes": len(s_bytes) + len(q_bytes),
                }
                del t, scales_np, quants_np
                continue

            if kind == "EXPERT":
                m = EXPERT_RE.match(name)
                layer_idx = int(m.group(2) if m.group(2) is not None else m.group(3))
                proj = m.group(4)
                is_mtp = name.startswith("mtp.")
                if is_mtp:
                    profile = "high" if proj == "down_proj" else "medium"
                else:
                    profile = plan.get((layer_idx, proj), "medium")

                quant_tag = "E8_HIGH" if profile == "high" else "E8_MED"
                N_exp_total, M, K = shape
                N_exp = min(N_exp_total, max_experts) if max_experts > 0 else N_exp_total

                # Детерминированные знаки Адамара для данного тензора
                signs_np = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=K)
                signs_t = torch.from_numpy(signs_np).to(device)

                act_rms_t = None
                awq_scales_list = None
                if awq_calib and name in awq_calib:
                    act_rms_t = awq_calib[name].to(device=device, dtype=torch.float32)
                    awq_scales_list = compute_awq_scales_torch(act_rms_t, K, awq_alpha, device=device).cpu().tolist()

                experts_meta = []
                t_start = time.perf_counter()

                # Потоковое чтение батчами по expert_batch экспертов (минимум RAM!)
                for b0 in range(0, N_exp, expert_batch):
                    b1 = min(b0 + expert_batch, N_exp)
                    W_cpu_slice = sl[b0:b1, :, :]  # [B, M, K]
                    W_dev = W_cpu_slice.to(device=device, dtype=torch.float32)

                    pkgs = pack_fwht_e8_batch_torch(
                        W_dev,
                        signs_t,
                        profile=profile,
                        act_rms=act_rms_t,
                        awq_alpha=awq_alpha,
                        sigma_thresh=sigma_thresh,
                    )

                    # Самопроверка на первом попавшемся эксперте данного профиля
                    if profile not in self_checked_profiles:
                        verify_expert_self_check(W_cpu_slice[0], pkgs[0], signs_np, profile, name, device)
                        self_checked_profiles.add(profile)

                    for pkg in pkgs:
                        off = align_file(out_bin)
                        e8_b = pkg["e8_data"].tobytes()
                        ms_b = pkg["micro_scales"].tobytes()
                        rs_b = pkg["row_scale"].tobytes()
                        csr = pkg["csr"]

                        out_bin.write(e8_b)
                        out_bin.write(ms_b)
                        out_bin.write(rs_b)

                        if csr["packed24"]:
                            rc_b = csr["row_counts"].tobytes()
                            en_b = csr["entries"].tobytes()
                            out_bin.write(rc_b)
                            out_bin.write(en_b)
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
                            out_bin.write(rp_b)
                            out_bin.write(ci_b)
                            out_bin.write(va_b)
                            csr_meta = {
                                "packed24": False,
                                "col_bits": csr["col_bits"],
                                "nnz": csr["nnz"],
                                "row_ptr_bytes": len(rp_b),
                                "col_idx_bytes": len(ci_b),
                                "vals_bytes": len(va_b),
                            }
                            csr_total = len(rp_b) + len(ci_b) + len(va_b)

                        total_exp_bytes = len(e8_b) + len(ms_b) + len(rs_b) + csr_total
                        experts_meta.append(
                            {
                                "offset": off,
                                "nbytes": total_exp_bytes,
                                "e8_bytes": len(e8_b),
                                "micro_scales_bytes": len(ms_b),
                                "row_scale_bytes": len(rs_b),
                                "csr": csr_meta,
                            }
                        )

                    del W_cpu_slice, W_dev, pkgs

                dt = time.perf_counter() - t_start
                total_exp_mb = sum(e["nbytes"] for e in experts_meta) / (1024 * 1024)
                print(
                    f"  [EXPERT] {name} -> {quant_tag} | {total_exp_mb:.1f} MiB | {dt:.2f}s"
                )
                index_data["tensors"][name] = {
                    "quant": quant_tag,
                    "shape": [N_exp, M, K],
                    "scale_group": 16 if profile == "high" else 32,
                    "hadamard_signs": signs_np.astype(np.int8).tolist(),
                    "awq_scales": awq_scales_list,
                    "experts": experts_meta,
                }
                del signs_t, signs_np

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Streaming Qwen4-35B-A3B E8/Q8_0 converter")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--index", default="model.safetensors.index.json", help="Path to model.safetensors.index.json")
    parser.add_argument("--out-dir", default=".", help="Output directory for qwen4_e8.bin & engram_table.bin")
    parser.add_argument("--local-dir", default=None, help="Directory with local .safetensors shards")
    parser.add_argument("--stream-hf", default=None, help="Hugging Face repo_id (e.g. Qwen/Qwen4-35B-A3B)")
    parser.add_argument("--downloader", default=None, help="Path to hf_dl.exe")
    parser.add_argument("--dl-workers", type=int, default=8, help="Concurrent HTTP Range workers for hf_dl.exe")
    parser.add_argument("--dl-max-mib-s", type=float, default=0.0, help="Max download speed in MiB/s (e.g. 7.5 for ~70%% of 100Mbps)")
    parser.add_argument("--cache-dir", default="_stream_cache", help="Temp cache dir for streamed shards")
    parser.add_argument("--keep-shards", action="store_true", help="Keep downloaded shards in --stream-hf mode")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted conversion using existing index")
    parser.add_argument("--include-vision", action="store_true", help="Include model.visual.* weights")
    parser.add_argument("--include-mtp", action="store_true", help="Include mtp.* weights")
    parser.add_argument("--engram-dtype", choices=["bf16", "fp16"], default="bf16", help="Dtype for engram_table.bin")
    parser.add_argument("--vram-limit", type=float, default=14.8, help="VRAM weight budget in GiB")
    parser.add_argument("--non-expert-gib", type=float, default=2.7, help="Estimated non-expert weights in GiB")
    parser.add_argument("--expert-batch", type=int, default=0, help="Experts per batch (0 = auto: 16 on GPU, 4 on CPU for <3GB RAM)")
    parser.add_argument("--max-experts", type=int, default=0, help="Limit experts per tensor (0 = all 256; for quick tests)")
    parser.add_argument("--sigma-thresh", type=float, default=3.5, help="CSR outlier sigma threshold (e.g. 3.5 or 3.8)")
    parser.add_argument("--sub-gain", type=float, default=0.62, help="Local sub-gain for Medium E8-20 (e.g. 0.60 or 0.62)")
    parser.add_argument("--awq-calib", default=None, help="Optional .pt/.safetensors file with real per-tensor act_rms")
    parser.add_argument("--awq-alpha", type=float, default=0.5, help="AWQ exponent alpha (0.35..0.65)")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Compute device")
    args = parser.parse_args()

    if not args.local_dir and not args.stream_hf:
        parser.error("Specify either --local-dir or --stream-hf <repo_id>")

    global SUB_GAIN_LOW
    SUB_GAIN_LOW = float(args.sub_gain)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if args.expert_batch <= 0:
        args.expert_batch = 16 if device.type == "cuda" else 4
    print(f"[Init] Device: {device} | Expert batch: {args.expert_batch} | Include vision: {args.include_vision}", flush=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(args.index, "r", encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]

    text_cfg = cfg.get("text_config", cfg)
    n_layers = int(text_cfg.get("num_hidden_layers", 40))
    n_experts = int(text_cfg.get("num_experts", 256))
    plan = find_optimal_mix_no_compact(
        n_layers=n_layers,
        n_experts=n_experts,
        vram_limit_gib=args.vram_limit,
        non_expert_gib=args.non_expert_gib,
    )

    # Группируем тензоры по шардам в порядке shard_00001..shard_00033
    shard_to_tensors: Dict[str, List[str]] = {}
    for t_name, s_name in wm.items():
        shard_to_tensors.setdefault(s_name, []).append(t_name)
    all_shards = sorted(shard_to_tensors.keys())

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "qwen4_e8.bin"
    idx_path = out_dir / "qwen4_e8.index.json"
    engram_path = out_dir / "engram_table.bin"

    if args.resume and idx_path.exists() and bin_path.exists():
        with open(idx_path, "r", encoding="utf-8") as jf:
            index_data = json.load(jf)
        if "completed_shards" not in index_data:
            completed = set()
            sw = index_data.get("engram_table", {}).get("shards_written", 0)
            for s_name in all_shards:
                ts = shard_to_tensors[s_name]
                if all(NGRAM_SHARD_RE.match(t) for t in ts):
                    idxs = [int(NGRAM_SHARD_RE.match(t).group(1)) for t in ts]
                    if idxs and max(idxs) < sw:
                        completed.add(s_name)
                else:
                    non_skip = [
                        t for t in ts
                        if not (t.startswith("model.visual.") and not args.include_vision)
                        and not (t.startswith("mtp.") and not args.include_mtp)
                    ]
                    if non_skip and all(t in index_data.get("tensors", {}) for t in non_skip):
                        completed.add(s_name)
            index_data["completed_shards"] = sorted(completed)
        completed_shards = set(index_data.get("completed_shards", []))
        print(f"[Resume] Loaded index: {len(completed_shards)} completed shards, {len(index_data['tensors'])} tensors", flush=True)
        bin_mode = "r+b"
        eng_mode = "r+b" if engram_path.exists() else "wb"
    else:
        completed_shards = set()
        index_data = {
            "format": "qwen4_e8_v1",
            "alignment": ALIGN_BYTES,
            "model_type": cfg.get("model_type", "qwen4_moe"),
            "config": {
                "hidden_size": text_cfg.get("hidden_size", 2048),
                "num_hidden_layers": n_layers,
                "num_experts": n_experts,
                "num_experts_per_tok": text_cfg.get("num_experts_per_tok", 8),
                "moe_intermediate_size": text_cfg.get("moe_intermediate_size", 512),
                "vocab_size": text_cfg.get("vocab_size", 248320),
                "num_attention_heads": text_cfg.get("num_attention_heads", 16),
                "num_key_value_heads": text_cfg.get("num_key_value_heads", 2),
            },
            "engram_table": {
                "file": "engram_table.bin",
                "dtype": "bfloat16" if args.engram_dtype == "bf16" else "float16",
                "num_shards": 128,
                "shard_shape": [1250028, 128],
                "shards_written": 0,
            },
            "completed_shards": [],
            "tensors": {},
        }
        bin_mode = "wb"
        eng_mode = "wb"

    downloader = resolve_downloader(args.downloader) if args.stream_hf else None
    if args.stream_hf:
        print(f"[Init] Streaming from HF: {args.stream_hf} | Downloader: {downloader or 'hf CLI'}", flush=True)

    awq_calib = None
    if args.awq_calib:
        if args.awq_calib.endswith(".json"):
            with open(args.awq_calib, "r", encoding="utf-8") as cf:
                raw_calib = json.load(cf).get("tensors", {})
            awq_calib = {k: torch.tensor(v, dtype=torch.float32) for k, v in raw_calib.items()}
        else:
            awq_calib = torch.load(args.awq_calib, map_location="cpu", weights_only=True)
        print(f"[Init] Loaded AWQ calibration for {len(awq_calib)} tensors (alpha={args.awq_alpha})", flush=True)

    self_checked_profiles = set()
    t_global = time.perf_counter()

    with open(bin_path, bin_mode) as out_bin, open(engram_path, eng_mode) as engram_file:
        if bin_mode == "wb":
            out_bin.write(MAGIC_HEADER)
        else:
            out_bin.seek(0, os.SEEK_END)

        active_shards = []
        for shard_name in all_shards:
            if shard_name in completed_shards:
                print(f"[Resume] Skipping completed {shard_name}", flush=True)
                continue
            t_names = shard_to_tensors[shard_name]
            need_shard = any(
                not (tn.startswith("model.visual.") and not args.include_vision)
                and not (tn.startswith("mtp.") and not args.include_mtp)
                for tn in t_names
            )
            if not need_shard:
                print(f"[Skip] {shard_name} (only skipped vision/mtp tensors)", flush=True)
                continue
            active_shards.append(shard_name)

        def _prepare_shard(s_name: str) -> Tuple[Path, bool]:
            if args.local_dir:
                return Path(args.local_dir) / s_name, False
            local_existing = Path(".") / s_name
            if local_existing.exists():
                return local_existing, False
            cache_p = Path(args.cache_dir) / s_name
            download_shard(args.stream_hf, s_name, cache_p, downloader, args.dl_workers, args.dl_max_mib_s)
            return cache_p, True

        with ThreadPoolExecutor(max_workers=1) as dl_pool:
            next_future = dl_pool.submit(_prepare_shard, active_shards[0]) if active_shards else None

            for idx_s, shard_name in enumerate(active_shards):
                shard_path, downloaded_here = next_future.result()
                if idx_s + 1 < len(active_shards):
                    next_future = dl_pool.submit(_prepare_shard, active_shards[idx_s + 1])
                else:
                    next_future = None

                if args.local_dir and not shard_path.exists():
                    continue

                t_names = shard_to_tensors[shard_name]
                print(f"[Shard] Processing {shard_name} ({len(t_names)} tensors)...", flush=True)
                process_shard(
                    shard_path=shard_path,
                    tensor_names=t_names,
                    plan=plan,
                    out_bin=out_bin,
                    engram_file=engram_file,
                    index_data=index_data,
                    device=device,
                    expert_batch=args.expert_batch,
                    include_vision=args.include_vision,
                    include_mtp=args.include_mtp,
                    engram_dtype=args.engram_dtype,
                    self_checked_profiles=self_checked_profiles,
                    sigma_thresh=args.sigma_thresh,
                    awq_calib=awq_calib,
                    awq_alpha=args.awq_alpha,
                    max_experts=args.max_experts,
                )

                if downloaded_here and not args.keep_shards and shard_path.exists():
                    shard_path.unlink()
                    print(f"  [Clean] Deleted {shard_path}", flush=True)

                if shard_name not in completed_shards:
                    completed_shards.add(shard_name)
                    index_data.setdefault("completed_shards", []).append(shard_name)

                # Промежуточный сброс индекса на диск
                out_bin.flush()
                engram_file.flush()
                with open(idx_path, "w", encoding="utf-8") as jf:
                    json.dump(index_data, jf, indent=2)

    elapsed = time.perf_counter() - t_global
    bin_gib = bin_path.stat().st_size / (1024 ** 3)
    eng_gib = engram_path.stat().st_size / (1024 ** 3)
    print(
        f"\n[Done] {elapsed:.1f}s | qwen4_e8.bin={bin_gib:.2f} GiB | "
        f"engram_table.bin={eng_gib:.2f} GiB | Tensors={len(index_data['tensors'])}"
    )


if __name__ == "__main__":
    main()
