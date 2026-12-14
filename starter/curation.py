"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.size == 0 or B.size == 0:
        n = A.shape[0] if A.ndim == 2 else 0
        m = B.shape[0] if B.ndim == 2 else 0
        return np.zeros((int(n), int(m)), dtype=float)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if B.ndim == 1:
        B = B.reshape(1, -1)
    norm_a = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    norm_b = np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return (A / norm_a) @ (B / norm_b).T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    embs = np.asarray(embs, dtype=float)
    candidate_mask = np.asarray(candidate_mask, dtype=bool).ravel()
    val_embs = np.asarray(val_embs, dtype=float) if val_embs is not None else np.zeros((0, embs.shape[1] if embs.ndim == 2 else 0))
    final_keep = np.zeros(len(candidate_mask), dtype=bool)
    candidates = np.where(candidate_mask)[0]
    candidates_in = int(len(candidates))
    if candidates_in == 0:
        return final_keep, {
            "candidates_in": 0,
            "dropped_val_leak": 0,
            "dropped_duplicate": 0,
            "kept_final": 0,
        }
    remaining = candidates.copy()
    dropped_val_leak = 0
    if val_embs.ndim == 2 and val_embs.shape[0] > 0:
        sim_to_val = cosine_sim_matrix(embs[remaining], val_embs)
        max_sim = np.max(sim_to_val, axis=1) if sim_to_val.size else np.zeros(len(remaining))
        leak_flags = max_sim >= float(leak_thresh)
        dropped_val_leak = int(np.sum(leak_flags))
        remaining = remaining[~leak_flags]
    dropped_duplicate = 0
    kept_idx: list[int] = []
    if len(remaining) > 0:
        first = int(remaining[0])
        kept_idx.append(first)
        # Vector hoá: sim của từng ứng viên còn lại với các mẫu đã giữ (cập nhật dần).
        kept_embs = embs[[first]]
        for idx in remaining[1:].tolist():
            sims = cosine_sim_matrix(embs[[int(idx)]], kept_embs)[0]
            if float(np.max(sims)) >= float(dup_thresh):
                dropped_duplicate += 1
            else:
                kept_idx.append(int(idx))
                kept_embs = np.vstack([kept_embs, embs[[int(idx)]]])
    for idx in kept_idx:
        final_keep[idx] = True
    stats = {
        "candidates_in": candidates_in,
        "dropped_val_leak": int(dropped_val_leak),
        "dropped_duplicate": int(dropped_duplicate),
        "kept_final": int(len(kept_idx)),
    }
    return final_keep, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    w = np.asarray(weights, dtype=float).ravel()
    if w.size == 0:
        return 0.0
    w = np.maximum(w, 0.0)
    total = float(np.sum(w))
    if total <= 0:
        return 0.0
    denom = float(np.sum(w * w))
    if denom <= 0:
        return 0.0
    return float((total * total) / denom)


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    import math

    labels = np.asarray(labels).ravel()
    v1_probs = np.asarray(v1_probs, dtype=float).ravel()
    keep_mask = np.asarray(keep_mask, dtype=bool).ravel()
    n = len(labels)
    selected_mask = np.zeros(n, dtype=bool)
    candidates = np.where(keep_mask)[0]
    if len(candidates) == 0 or int(budget_k) <= 0:
        return selected_mask
    if len(candidates) <= int(budget_k):
        selected_mask[candidates] = True
        return selected_mask
    uncertainty = 1.0 - np.abs(2.0 * v1_probs - 1.0)

    def _sorted_by_uncertainty(idxs: np.ndarray) -> list[int]:
        if len(idxs) == 0:
            return []
        order = sorted(idxs.tolist(), key=lambda i: (-float(uncertainty[int(i)]), int(i)))
        return [int(i) for i in order]

    pos = _sorted_by_uncertainty(candidates[labels[candidates] == 1])
    neg = _sorted_by_uncertainty(candidates[labels[candidates] == 0])
    q = int(math.floor(int(budget_k) * float(min_class_ratio)))
    chosen: list[int] = []
    chosen.extend(pos[:q])
    chosen.extend(neg[:q])
    if len(chosen) < int(budget_k):
        chosen_set = set(chosen)
        rest = [int(i) for i in candidates.tolist() if int(i) not in chosen_set]
        rest_sorted = sorted(rest, key=lambda i: (-float(uncertainty[int(i)]), int(i)))
        need = int(budget_k) - len(chosen)
        chosen.extend(rest_sorted[:need])
    for idx in chosen[: int(budget_k)]:
        selected_mask[int(idx)] = True
    return selected_mask
