import time
import numpy as np
from safetensors import safe_open
import torch

# =====================================================================
# 1. Быстрое преобразование Уолша-Адамара (FWHT)
# =====================================================================
def fwht(a: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(a, dtype=np.float32)
    orig_shape = x.shape
    K = orig_shape[-1]
    assert (K & (K - 1)) == 0, "K должно быть степенью двойки"
    h = 1
    while h < K:
        x = x.reshape(-1, K // (2 * h), 2, h)
        u = x[:, :, 0, :]
        v = x[:, :, 1, :]
        x = np.stack((u + v, u - v), axis=2)
        h *= 2
    x = x.reshape(orig_shape)
    x *= np.float32(1.0 / np.sqrt(K))
    return x


# =====================================================================
# 2. Компактный CSR-24 (поддержка K <= 512 [9b+FP15] и K <= 2048 [11b+FP13])
# =====================================================================
def extract_csr_outliers(W: np.ndarray, sigma_thresh: float = 3.5):
    M, K = W.shape
    mad = np.median(np.abs(W)) + np.float32(1e-8)
    thresh = np.float32(sigma_thresh * 1.4826) * mad
    mask = np.abs(W) > thresh

    rows, cols = np.nonzero(mask)
    counts = np.bincount(rows, minlength=M)
    nnz = len(rows)
    vals_f16 = W[rows, cols].astype(np.float16)

    # Динамически выбираем битность индекса столбца (9 бит для 512, 11 бит для 2048)
    col_bits = int(np.ceil(np.log2(max(K, 2))))
    use_packed24 = (col_bits <= 12) and (nnz == 0 or int(counts.max()) <= 255)

    if use_packed24:
        val_bits = 24 - col_bits
        val_shift = 16 - val_bits  # сколько младших бит мантиссы FP16 отбрасываем (1 для K=512, 3 для K=2048)
        val_mask = np.uint32((1 << val_bits) - 1)
        fp_q = (vals_f16.view(np.uint16).astype(np.uint32) >> np.uint32(val_shift)) & val_mask
        entry24 = cols.astype(np.uint32) | (fp_q << np.uint32(col_bits))

        entries = np.empty((nnz, 3), dtype=np.uint8)
        entries[:, 0] = entry24 & 0xFF
        entries[:, 1] = (entry24 >> 8) & 0xFF
        entries[:, 2] = (entry24 >> 16) & 0xFF
        csr = {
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
        csr = {
            "packed24": False,
            "row_ptr": row_ptr,
            "col_idx": cols.astype(np.uint16),
            "vals": vals_f16,
            "nnz": nnz,
        }

    E = np.where(mask, np.float32(0.0), W)
    return E, csr


def csr_matvec(csr: dict, x: np.ndarray, M: int) -> np.ndarray:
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


def csr_nbytes(csr: dict) -> int:
    if csr["packed24"]:
        return csr["row_counts"].nbytes + csr["entries"].nbytes
    ptr_bytes = csr["row_ptr"].size * (2 if csr["nnz"] < 65535 else 4)
    return ptr_bytes + csr["col_idx"].nbytes + csr["vals"].nbytes


# =====================================================================
# 3. Упаковка 6-битных масштабов и 20-битных пар E8 (Base-5)
# =====================================================================
def pack_6bit(q_s: np.ndarray) -> np.ndarray:
    flat = q_s.reshape(-1, 4).astype(np.uint32)
    p24 = flat[:, 0] | (flat[:, 1] << 6) | (flat[:, 2] << 12) | (flat[:, 3] << 18)
    out = np.empty((len(p24), 3), dtype=np.uint8)
    out[:, 0] = p24 & 0xFF
    out[:, 1] = (p24 >> 8) & 0xFF
    out[:, 2] = (p24 >> 16) & 0xFF
    return out


def unpack_6bit(packed: np.ndarray, target_shape: tuple) -> np.ndarray:
    p = packed.astype(np.uint32)
    p24 = p[:, 0] | (p[:, 1] << 8) | (p[:, 2] << 16)
    out = np.empty((len(p24), 4), dtype=np.uint8)
    out[:, 0] = p24 & 0x3F
    out[:, 1] = (p24 >> 6) & 0x3F
    out[:, 2] = (p24 >> 12) & 0x3F
    out[:, 3] = (p24 >> 18) & 0x3F
    return out.reshape(target_shape)


def pack_20bit_pairs(code20: np.ndarray) -> np.ndarray:
    """Пакует пары 20-битных кодов (16 эл.) ровно в 5 байт."""
    pairs = code20.reshape(-1, 2).astype(np.uint32)
    c0, c1 = pairs[:, 0], pairs[:, 1]
    out = np.empty((len(pairs), 5), dtype=np.uint8)
    out[:, 0] = c0 & 0xFF
    out[:, 1] = (c0 >> 8) & 0xFF
    out[:, 2] = ((c0 >> 16) & 0x0F) | ((c1 & 0x0F) << 4)
    out[:, 3] = (c1 >> 4) & 0xFF
    out[:, 4] = (c1 >> 12) & 0xFF
    return out


def unpack_20bit_pairs(packed: np.ndarray, target_shape: tuple) -> np.ndarray:
    b = packed.astype(np.uint32)
    out = np.empty((len(b), 2), dtype=np.uint32)
    out[:, 0] = b[:, 0] | (b[:, 1] << 8) | ((b[:, 2] & 0x0F) << 16)
    out[:, 1] = (b[:, 2] >> 4) | (b[:, 3] << 4) | (b[:, 4] << 12)
    return out.reshape(target_shape)


# =====================================================================
# 4. Проекция на E8 (универсально для High [-4,3], Medium [-2,2], Compact [-2,1])
# =====================================================================
def _quantize_d8_bounded(u: np.ndarray, lo: int, hi: int) -> np.ndarray:
    z = np.clip(np.rint(u), float(lo), float(hi)).astype(np.int32)
    odd_mask = (np.sum(z, axis=1) & 1) == 1
    if not np.any(odd_mask):
        return z

    u_odd = u[odd_mask]
    z_odd = z[odd_mask]

    delta = np.where(u_odd >= z_odd, 1, -1)
    delta = np.where((z_odd == hi) & (delta == 1), -1, delta)
    delta = np.where((z_odd == lo) & (delta == -1), 1, delta)

    cost = 1.0 - 2.0 * delta * (u_odd - z_odd)
    best_j = np.argmin(cost, axis=1)
    z_odd[np.arange(len(z_odd)), best_j] += delta[np.arange(len(z_odd)), best_j]
    z[odd_mask] = z_odd
    return z


def _project_e8(u: np.ndarray, lo: int, hi: int):
    z0 = _quantize_d8_bounded(u, lo, hi)
    z1 = _quantize_d8_bounded(u - np.float32(0.5), lo, hi)
    err0 = np.sum((u - z0) ** 2, axis=1)
    err1 = np.sum((u - (z1 + np.float32(0.5))) ** 2, axis=1)
    use_half = err1 < err0
    return np.where(use_half[:, None], z1, z0), use_half, np.where(use_half, err1, err0)


def compute_awq_scales(act_rms: np.ndarray | None, K: int, alpha: float = 0.5) -> np.ndarray:
    """Вычисляет диагональные веса AWQ из калибровочных RMS активаций (нормализованы к медиане)."""
    if act_rms is None:
        return np.ones(K, dtype=np.float32)
    a = np.maximum(act_rms.astype(np.float32), np.float32(1e-6))
    s = (a / (np.median(a) + np.float32(1e-6))) ** np.float32(alpha)
    return np.clip(s, np.float32(0.25), np.float32(4.0))


# =====================================================================
# 5. Универсальный упаковщик (High / Medium / Compact + AWQ + RDO)
# =====================================================================
SUB_GAIN_LOW = np.float32(0.62)  # локальный множитель для бита 19 в профиле Medium


def pack_fwht_e8(
    W: np.ndarray,
    hadamard_signs: np.ndarray,
    profile: str = "medium",
    act_rms: np.ndarray | None = None,
    awq_alpha: float = 0.5,
    sigma_thresh: float = 3.5,
) -> dict:
    """
    profile:
      - 'high'    : E8-24 ([-4, 3]), 6b масштаб / 16 эл. (~3.51 bpe)
      - 'medium'  : E8-20 Base-5 ([-2, 2] + 1b sub_scale), 6b масштаб / 32 эл. (~2.83 bpe)
      - 'compact' : E8-16 ([-2, 1]), 6b масштаб / 16 эл. (~2.51 bpe)
    """
    assert profile in ("high", "medium", "compact")
    M, K = W.shape

    if profile == "high":
        lo, hi, offset, scale_group = -4, 3, 4, 16
        div_base = np.float32(3.40)
        rdo_mults = (0.68, 0.78, 0.87, 0.96, 1.05, 1.15)
    elif profile == "medium":
        lo, hi, offset, scale_group = -2, 2, 2, 32
        div_base = np.float32(2.20)
        rdo_mults = (0.65, 0.76, 0.86, 0.96, 1.07, 1.20)
    else:
        lo, hi, offset, scale_group = -2, 1, 2, 16
        div_base = np.float32(1.65)
        rdo_mults = (0.58, 0.70, 0.82, 0.94, 1.06, 1.20)

    blocks_per_group = scale_group // 8
    n_groups = K // scale_group

    # 1) AWQ-масштабирование столбцов ДО CSR и FWHT (0 байт на эксперт — общий вектор на слой)
    awq_s = compute_awq_scales(act_rms, K, awq_alpha)
    W_awq = W.astype(np.float32, copy=False) * awq_s[None, :]

    # 2) Вырезка редких всплесков в CSR-24
    E, csr = extract_csr_outliers(W_awq, sigma_thresh)

    # 3) Ортогональное перемешивание FWHT
    E_rot = fwht(E * hadamard_signs[None, :])
    G = E_rot.reshape(M, n_groups, blocks_per_group, 8)
    G_flat = G.reshape(-1, 8)

    # 4) Векторизованный RDO-подбор масштаба группы
    s0 = np.max(np.abs(G), axis=(2, 3)) / div_base + np.float32(1e-8)
    best_err = np.full((M, n_groups), np.inf, dtype=np.float32)
    best_s = s0.copy()

    for m in rdo_mults:
        s_cand = s0 * np.float32(m)
        s_rep = np.repeat(s_cand.ravel(), blocks_per_group)
        _, _, err_a = _project_e8(G_flat / s_rep[:, None], lo, hi)

        if profile == "medium":
            # Проверяем локальный зум 0.62x для каждого 8-элементного блока отдельно
            _, _, err_b_raw = _project_e8(G_flat / (s_rep * SUB_GAIN_LOW)[:, None], lo, hi)
            err_blk = np.minimum(err_a, (SUB_GAIN_LOW ** 2) * err_b_raw)
        else:
            err_blk = err_a

        err_grp = (s_cand ** 2) * np.sum(err_blk.reshape(M, n_groups, blocks_per_group), axis=2)
        better = err_grp < best_err
        best_err = np.where(better, err_grp, best_err)
        best_s = np.where(better, s_cand, best_s)

    # 5) Квантование масштабов в 6 бит
    row_max_s = (np.max(best_s, axis=1) + np.float32(1e-8)).astype(np.float16)
    step = row_max_s.astype(np.float32)[:, None] / np.float32(64.0)
    q_s = np.clip(np.rint(best_s / step) - 1.0, 0, 63).astype(np.uint8)
    s_actual = (q_s.astype(np.float32) + 1.0) * step
    s_act_rep = np.repeat(s_actual.ravel(), blocks_per_group)

    # 6) Финальная проекция на E8 под квантованный 6-битный масштаб
    if profile == "medium":
        z_a, h_a, err_a = _project_e8(G_flat / s_act_rep[:, None], lo, hi)
        z_b, h_b, err_b_raw = _project_e8(G_flat / (s_act_rep * SUB_GAIN_LOW)[:, None], lo, hi)
        use_sub = ((SUB_GAIN_LOW ** 2) * err_b_raw) < err_a
        z_best = np.where(use_sub[:, None], z_b, z_a)
        use_half = np.where(use_sub, h_b, h_a)
        sub_bit = use_sub.astype(np.uint32)
    else:
        z_best, use_half, _ = _project_e8(G_flat / s_act_rep[:, None], lo, hi)

    q = (z_best + offset).astype(np.uint32)
    h_bit = use_half.astype(np.uint32)

    # 7) Битовая упаковка (без LUT)
    if profile == "high":
        code24 = (
            q[:, 0] | (q[:, 1] << 3) | (q[:, 2] << 6) | (q[:, 3] << 9)
            | (q[:, 4] << 12) | (q[:, 5] << 15) | (q[:, 6] << 18)
            | ((q[:, 7] >> 1) << 21) | (h_bit << 23)
        )
        e8_data = np.empty((len(code24), 3), dtype=np.uint8)
        e8_data[:, 0] = code24 & 0xFF
        e8_data[:, 1] = (code24 >> 8) & 0xFF
        e8_data[:, 2] = (code24 >> 16) & 0xFF
        e8_data = e8_data.reshape(M, K // 8, 3)
    elif profile == "medium":
        # Base-5 упаковка (0..234374 -> 18 бит) + h_bit (18) + sub_bit (19) = 20 бит
        k7 = q[:, 7] >> 1
        v18 = (
            ((((((k7 * 5 + q[:, 6]) * 5 + q[:, 5]) * 5 + q[:, 4]) * 5 + q[:, 3]) * 5 + q[:, 2]) * 5 + q[:, 1]) * 5
            + q[:, 0]
        )
        code20 = v18 | (h_bit << 18) | (sub_bit << 19)
        e8_data = pack_20bit_pairs(code20.reshape(M, K // 8))
    else:
        code16 = (
            q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)
            | (q[:, 4] << 8) | (q[:, 5] << 10) | (q[:, 6] << 12)
            | ((q[:, 7] >> 1) << 14) | (h_bit << 15)
        ).astype(np.uint16)
        e8_data = code16.reshape(M, K // 8)

    micro_scales_packed = pack_6bit(q_s)
    total_bytes = e8_data.nbytes + micro_scales_packed.nbytes + row_max_s.nbytes + csr_nbytes(csr)

    return {
        "profile": profile,
        "scale_group": scale_group,
        "M": M,
        "K": K,
        "e8_data": e8_data,
        "micro_scales": micro_scales_packed,
        "row_scale": row_max_s,
        "csr": csr,
        "total_bytes": total_bytes,
    }


# =====================================================================
# 6. Инференс (чистые целочисленные операции, без деления и без LUT)
# =====================================================================
def _divmod5_magic(v: np.ndarray):
    """Точное деление на 5 без инструкции деления (аналог RDNA2 v_mul_hi_u32(v, 0xCCCCCCCD) >> 2)."""
    q = (v.astype(np.uint64) * np.uint64(0xCCCCCCCD)) >> np.uint64(34)
    q32 = q.astype(np.uint32)
    return q32, v - q32 * np.uint32(5)


def forward_fwht_e8(pkg: dict, x_scaled: np.ndarray, x_rot: np.ndarray) -> np.ndarray:
    """
    x_scaled = x / awq_s (считается 1 раз на слой / вклеивается в RMSNorm).
    x_rot    = fwht(x_scaled * hadamard_signs) (считается 1 раз на шаг для всех активных экспертов).
    """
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
    elif profile == "medium":
        c = unpack_20bit_pairs(pkg["e8_data"], (M, K // 8))
        v = c & np.uint32(0x3FFFF)
        v, q0 = _divmod5_magic(v)
        v, q1 = _divmod5_magic(v)
        v, q2 = _divmod5_magic(v)
        v, q3 = _divmod5_magic(v)
        v, q4 = _divmod5_magic(v)
        v, q5 = _divmod5_magic(v)
        q7_hi, q6 = _divmod5_magic(v)
        h = ((c >> 18) & 1).astype(np.float32) * np.float32(0.5)
        sub_mult = np.where(((c >> 19) & 1) == 1, SUB_GAIN_LOW, np.float32(1.0))
        offset = np.float32(2.0)
    else:
        c = pkg["e8_data"].astype(np.uint32)
        q0, q1, q2, q3 = (c >> 0) & 3, (c >> 2) & 3, (c >> 4) & 3, (c >> 6) & 3
        q4, q5, q6 = (c >> 8) & 3, (c >> 10) & 3, (c >> 12) & 3
        q7_hi = (c >> 14) & 1
        h = ((c >> 15) & 1).astype(np.float32) * np.float32(0.5)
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
    q_s = unpack_6bit(pkg["micro_scales"], (M, n_groups)).astype(np.float32) + np.float32(1.0)
    scales = q_s * (pkg["row_scale"].astype(np.float32)[:, None] / np.float32(64.0))

    group_dots = np.sum(block_dots.reshape(M, n_groups, blocks_per_group), axis=2)
    y = np.sum(group_dots * scales, axis=1)
    y += csr_matvec(pkg["csr"], x_scaled, M)
    return y


# =====================================================================
# 7. Автоподборщик Mixed-Precision под жёсткий лимит 14.5 ГиБ VRAM
# =====================================================================
def find_optimal_mix(
    n_layers: int = 40,
    n_experts: int = 256,
    vram_limit_gib: float = 14.5,
    non_expert_gib: float = 3.0,
    measured_sensitivity: dict | None = None,
):
    """
    Распределяет профили ('compact', 'medium', 'high') по 80 тензорам (40 слоёв × down/gate_up)
    жадной оптимизацией отношения (выигрыш качества / доп. байты) под жёсткий лимит VRAM.

    measured_sensitivity: опциональный словарь {(layer, proj): float} с реальными замерами
                          чувствительности (например, ΔMSE на калибровке). Если None — U-приор.
    """
    # Фактический бюджет бит/элемент и прокси-ошибка (1 - Cosine) для каждого профиля
    profile_bpe = {"compact": 2.51, "medium": 2.83, "high": 3.51}
    profile_err = {"compact": 0.040, "medium": 0.016, "high": 0.009}

    # Размеры тензоров Qwen4-35B-A3B на 1 слой
    proj_params = {
        "down_proj": n_experts * 2048 * 512,     # 268.4M
        "gate_up_proj": n_experts * 1024 * 2048, # 536.9M
    }

    budget_bytes = int((vram_limit_gib - non_expert_gib) * (1024 ** 3))
    plan = {}
    sens = {}

    for l in range(n_layers):
        # U-образный приор важности слоя: края (0..3, 36..39) критичны, середина устойчивее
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
            proj_w = 2.2 if proj == "down_proj" else 1.0  # down_proj пишет в residual stream
            sens[(l, proj)] = (
                measured_sensitivity[(l, proj)]
                if measured_sensitivity and (l, proj) in measured_sensitivity
                else layer_w * proj_w
            )
            plan[(l, proj)] = "compact"

    def tensor_bytes(proj, prof):
        return int(proj_params[proj] * profile_bpe[prof] / 8.0)

    used_bytes = sum(tensor_bytes(p, prof) for (_, p), prof in plan.items())
    next_tier = {"compact": "medium", "medium": "high"}

    # Жадный апгрейд по максимальному (снижение взвешенной ошибки / добавленные байты)
    while True:
        best_key = None
        best_ratio = -1.0
        best_delta_b = 0

        for key, cur_prof in plan.items():
            if cur_prof not in next_tier:
                continue
            nxt = next_tier[cur_prof]
            delta_b = tensor_bytes(key[1], nxt) - tensor_bytes(key[1], cur_prof)
            if used_bytes + delta_b > budget_bytes:
                continue
            gain = sens[key] * (profile_err[cur_prof] - profile_err[nxt])
            ratio = gain / delta_b
            if ratio > best_ratio:
                best_ratio = ratio
                best_key = key
                best_delta_b = delta_b

        if best_key is None:
            break
        plan[best_key] = next_tier[plan[best_key]]
        used_bytes += best_delta_b

    # Статистика итогового распределения
    total_params = n_layers * sum(proj_params.values())
    avg_bpe = (used_bytes * 8.0) / total_params
    experts_gib = used_bytes / (1024 ** 3)
    total_gib = non_expert_gib + experts_gib

    counts = {p: {k: 0 for k in profile_bpe} for p in proj_params}
    for (_, proj), prof in plan.items():
        counts[proj][prof] += 1

    print(f"=== План Mixed-Precision под {vram_limit_gib:.1f} ГиБ VRAM (Attention/Router/Head = {non_expert_gib:.2f} ГиБ) ===")
    print(f"  Эксперты (32.21B): {experts_gib:.2f} ГиБ  (средний бюджет: {avg_bpe:.3f} bpe)")
    print(f"  ИТОГО веса:        {total_gib:.2f} ГиБ  | Запас под KV-кэш (из 16 ГиБ): {16.0 - total_gib:.2f} ГиБ")
    print(f"  down_proj    (40): High={counts['down_proj']['high']}, Medium={counts['down_proj']['medium']}, Compact={counts['down_proj']['compact']}")
    print(f"  gate_up_proj (40): High={counts['gate_up_proj']['high']}, Medium={counts['gate_up_proj']['medium']}, Compact={counts['gate_up_proj']['compact']}\n")
    return plan


# =====================================================================
# 8. Бенчмарк профилей + демонстрация эффекта AWQ на tables (256, M, K)
# =====================================================================
def run_benchmark(tables: np.ndarray, act_rms: np.ndarray | None = None, active_indices=(0, 42, 127, 255)):
    N, M, K = tables.shape
    rng = np.random.default_rng(2026)
    hadamard_signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=K)
    fp16_bytes = M * K * 2

    # Если реальные калибровочные RMS не переданы — моделируем реалистичный LLM-спектр активаций (5% громких каналов)
    if act_rms is None:
        channel_std = np.ones(K, dtype=np.float32)
        loud = rng.choice(K, size=max(1, K // 20), replace=False)
        channel_std[loud] = rng.uniform(4.0, 9.0, size=len(loud)).astype(np.float32)
    else:
        channel_std = act_rms.astype(np.float32)

    x_trials = [rng.normal(0.0, 1.0, size=K).astype(np.float32) * channel_std for _ in range(5)]
    y_true = {(t, i): tables[i].astype(np.float32) @ x_trials[t] for t in range(5) for i in active_indices}

    print(f"Тензор: ({N}, {M}, {K}) | FP16 на 1 эксперта: {fp16_bytes/1024:.1f} КБ\n")

    for prof in ("high", "medium", "compact"):
        for use_awq in (False, True):
            s_vec = compute_awq_scales(channel_std if use_awq else None, K, alpha=0.5)
            inv_s = 1.0 / s_vec

            t0 = time.perf_counter()
            pkgs = {
                i: pack_fwht_e8(tables[i], hadamard_signs, profile=prof, act_rms=(channel_std if use_awq else None))
                for i in active_indices
            }
            dt = (time.perf_counter() - t0) / len(active_indices) * 1000.0

            cos_l, l2_l = [], []
            for t in range(5):
                x_sc = x_trials[t] * inv_s
                x_rot = fwht(x_sc * hadamard_signs)
                for i in active_indices:
                    yh = forward_fwht_e8(pkgs[i], x_sc, x_rot)
                    yt = y_true[(t, i)]
                    cos_l.append(np.dot(yt, yh) / (np.linalg.norm(yt) * np.linalg.norm(yh) + 1e-12))
                    l2_l.append(np.linalg.norm(yt - yh) / (np.linalg.norm(yt) + 1e-12))

            avg_b = np.mean([p["total_bytes"] for p in pkgs.values()])
            bpe = avg_b * 8.0 / (M * K)
            tag = "AWQ" if use_awq else "No-AWQ"
            print(
                f"  [{prof:7s} | {tag:6s}] {bpe:.3f} bpe ({fp16_bytes/avg_b:.2f}x) | "
                f"Cosine: {np.mean(cos_l):.5f} (min {np.min(cos_l):.5f}) | "
                f"Rel L2: {np.mean(l2_l)*100:5.2f}% | Pack: {dt:5.1f} мс"
            )
        print()


if __name__ == "__main__":
    import torch
    from safetensors import safe_open

    # 1) Выводим оптимальное распределение слоёв под RX 6800 (14.5 ГиБ)
    plan = find_optimal_mix(n_layers=40, n_experts=256, vram_limit_gib=14.5, non_expert_gib=3.0)

    # 2) Тестируем все 3 профиля (с AWQ и без) на реальных весах Qwen4
    shard_path = r"C:\LLM_theory\model-00012-of-00033.safetensors"
    tensor_key = "model.language_model.layers.0.mlp.experts.down_proj"

    print(f"Загружаю реальные веса {tensor_key}...")
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        tables = f.get_tensor(tensor_key).to(torch.float32).numpy()

    run_benchmark(tables, active_indices=(0, 42, 127, 255))