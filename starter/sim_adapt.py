"""CP4 · Đo khoảng cách Sim-to-Real từ log thật chưa gán nhãn và áp dụng Targeted Domain Randomization."""
from __future__ import annotations

import numpy as np


def channel_mean_std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính trung bình và độ lệch chuẩn riêng cho từng kênh đặc trưng (chiều D) của ma trận X (N, D).

    Độ lệch chuẩn mỗi kênh được chặn dưới bởi 1e-6 để tránh chia cho 0.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0:
        d = X.shape[1] if X.ndim == 2 else 0
        return np.zeros(int(d), dtype=float), np.ones(int(d), dtype=float)
    mean = np.mean(X, axis=0)
    std = np.maximum(np.std(X, axis=0), 1e-6)
    return mean.astype(float), std.astype(float)


def sanitize_sim_pool(
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
    max_abs: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Loại bỏ các khung mô phỏng bị lỗi render (chứa NaN, Inf hoặc giá trị gai nhiễu |x| > max_abs).

    Nếu không làm sạch trước, một khung chứa NaN/Inf hoặc gai ±48 sẽ phá hỏng toàn bộ thống kê
    `channel_mean_std` và làm hỏng quá trình huấn luyện.

    Trả về `(clean_embs, clean_labels, stats)` với `stats` gồm:
        `total`, `dropped_nonfinite`, `dropped_outlier`, `kept` (mẫu nonfinite ưu tiên đếm trước outlier).
    """
    sim_embs = np.asarray(sim_embs, dtype=float)
    sim_labels = np.asarray(sim_labels).ravel()
    total = int(len(sim_labels)) if sim_embs.ndim >= 1 else 0
    if total == 0 or sim_embs.size == 0:
        return sim_embs.copy(), sim_labels.copy(), {
            "total": 0,
            "dropped_nonfinite": 0,
            "dropped_outlier": 0,
            "kept": 0,
        }
    finite_mask = np.all(np.isfinite(sim_embs), axis=1)
    dropped_nonfinite = int(np.sum(~finite_mask))
    finite_idx = np.where(finite_mask)[0]
    if len(finite_idx) > 0:
        outlier_flags = np.max(np.abs(sim_embs[finite_idx]), axis=1) > float(max_abs)
    else:
        outlier_flags = np.zeros(0, dtype=bool)
    dropped_outlier = int(np.sum(outlier_flags))
    keep_idx = finite_idx[~outlier_flags] if len(finite_idx) > 0 else np.zeros(0, dtype=int)
    clean_embs = sim_embs[keep_idx].copy() if len(keep_idx) > 0 else np.zeros((0, sim_embs.shape[1]), dtype=float)
    clean_labels = sim_labels[keep_idx].copy() if len(keep_idx) > 0 else np.zeros(0, dtype=sim_labels.dtype)
    stats = {
        "total": total,
        "dropped_nonfinite": dropped_nonfinite,
        "dropped_outlier": dropped_outlier,
        "kept": int(len(clean_labels)),
    }
    return clean_embs, clean_labels, stats


def estimate_real_gap(
    sim_embs: np.ndarray,
    real_unlabeled_embs: np.ndarray,
    zero_tol: float = 1e-6,
) -> dict:
    """Ước lượng thống kê khoảng cách Sim-to-Real từ tập đặc trưng đêm mưa thật chưa gán nhãn.

    Cần tính:
        1. `dropout_p` : tỷ lệ phần tử trong `real_unlabeled_embs` bị rớt tín hiệu (`|x| <= zero_tol`).
        2. `sim_mean`, `sim_std` : trung bình và độ lệch chuẩn từng kênh của `sim_embs` (dùng `channel_mean_std`).
        3. `real_active_mean`, `real_active_std` : trên từng kênh j = 0..D-1, lấy các phần tử chưa bị rớt
           (`|real_unlabeled_embs[:, j]| > zero_tol`) để tính mean và std (chặn dưới std >= 1e-6; nếu cả kênh đều rớt
           thì lấy 0.0 và 1.0). Lý do: khi áp dropout sau bước căn chỉnh, phân phối đầu ra sẽ khớp đúng log thật!
        4. `mean_l2_gap` : chuẩn L2 `||real_active_mean - sim_mean||_2`.

    Trả về dict chứa các khoá trên.
    """
    sim_embs = np.asarray(sim_embs, dtype=float)
    real_unlabeled_embs = np.asarray(real_unlabeled_embs, dtype=float)
    if real_unlabeled_embs.size == 0:
        dropout_p = 0.0
    else:
        dropout_p = float(np.mean(np.abs(real_unlabeled_embs) <= float(zero_tol)))
    sim_mean, sim_std = channel_mean_std(sim_embs)
    d = int(sim_embs.shape[1]) if sim_embs.ndim == 2 else 0
    real_active_mean = np.zeros(d, dtype=float)
    real_active_std = np.ones(d, dtype=float)
    if real_unlabeled_embs.ndim == 2 and real_unlabeled_embs.shape[0] > 0:
        for j in range(d):
            col = real_unlabeled_embs[:, j]
            active = col[np.abs(col) > float(zero_tol)]
            if len(active) > 0:
                real_active_mean[j] = float(np.mean(active))
                real_active_std[j] = float(max(float(np.std(active)), 1e-6))
            else:
                real_active_mean[j] = 0.0
                real_active_std[j] = 1.0
    if d > 0 and len(sim_mean) == d:
        mean_l2_gap = float(np.linalg.norm(real_active_mean - sim_mean))
    else:
        mean_l2_gap = 0.0
    return {
        "dropout_p": float(dropout_p),
        "sim_mean": sim_mean,
        "sim_std": sim_std,
        "real_active_mean": real_active_mean,
        "real_active_std": real_active_std,
        "mean_l2_gap": float(mean_l2_gap),
    }


def apply_targeted_dr(
    sim_embs: np.ndarray,
    gap_stats: dict,
    seed: int = 0,
    jitter_range: float = 0.15,
) -> np.ndarray:
    """Biến đổi đặc trưng mô phỏng sang miền thật kèm Domain Randomization có mục tiêu (Targeted DR).

    Các bước với `rng = np.random.default_rng(seed)` trên `S = np.asarray(sim_embs, dtype=float)`:
        1. Chuẩn hoá theo kênh: `Z = (S - sim_mean) / sim_std`.
        2. Lấy hệ số co giãn ngẫu nhiên `scale = rng.uniform(1.0 - jitter_range, 1.0 + jitter_range, size=S.shape)`
           và độ dịch ngẫu nhiên `shift = rng.normal(0.0, jitter_range, size=S.shape) * real_active_std`.
        3. Đưa sang miền thật: `X = Z * (real_active_std * scale) + real_active_mean + shift`.
        4. Giả lập rớt tín hiệu cảm biến: lấy `drop_mask = rng.random(S.shape) < dropout_p`, gán `X[drop_mask] = 0.0`.
        5. Trả về `X` (kiểu float).
    """
    S = np.asarray(sim_embs, dtype=float)
    if S.size == 0:
        return S.copy().astype(float)
    if S.ndim == 1:
        S = S.reshape(1, -1)
    sim_mean = np.asarray(gap_stats["sim_mean"], dtype=float)
    sim_std = np.asarray(gap_stats["sim_std"], dtype=float)
    real_active_mean = np.asarray(gap_stats["real_active_mean"], dtype=float)
    real_active_std = np.asarray(gap_stats["real_active_std"], dtype=float)
    dropout_p = float(gap_stats["dropout_p"])
    rng = np.random.default_rng(seed)
    Z = (S - sim_mean) / sim_std
    scale = rng.uniform(1.0 - float(jitter_range), 1.0 + float(jitter_range), size=S.shape)
    shift = rng.normal(0.0, float(jitter_range), size=S.shape) * real_active_std
    X = Z * (real_active_std * scale) + real_active_mean + shift
    drop_mask = rng.random(S.shape) < dropout_p
    X = X.copy()
    X[drop_mask] = 0.0
    return X.astype(float)
