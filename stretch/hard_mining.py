"""ST2 - Tuyen chon mau kho (Hard-Example Curation) tiet kiem ngan sach.

Doc thuat ST2: cham diem bat dinh cua det-v1 tren kho tong hop da lam sach
(gen da loc + sim da Targeted DR), chi giu 50% mau gan bien quyet dinh nhat
(|p-0.5| nho nhat, hoa-theo p roi chi so tang dan), diem bat dinh u=1-|2p-1|.
So sanh duong cong alpha giua "chon ngau nhien 50%" (seed tai lap, bao cao
trung binh 5 lan chay) va "hard-mining 50%" o cung ngan sach.

Chay: python stretch/hard_mining.py [--data PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

import numpy as np  # noqa: E402

from lib.io import load_pack  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65)


def _curated_pool(R, G, S, X_va):
    keep, _ = label_trust.filter_label_trust(G)
    gk, _ = curation.dedup_and_decontaminate(G["emb"], keep, X_va)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)
    X = np.vstack([G["emb"][gk], sim_dr])
    y = np.concatenate([G["label"][gk], csy])
    return X, y


def _sweep(X_tr, y_tr, X_va, y_va, sl_va, sX, sy):
    rows = []
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, sX, sy, a)
        mh = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, mh.predict_proba(X_va), sl_va)
        rows.append({
            "alpha": float(a),
            "night_rain_recall": float(sm["per_slice"]["night_rain"]["recall"]),
            "day_clear_f1": float(sm["per_slice"]["day_clear"]["f1"]),
            "macro_recall": float(sm["macro_recall"]),
        })
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ST2: hard mining 50% vs ngau nhien 50% cung ngan sach")
    ap.add_argument("--data", default=str(LAB / "data" / "my_data"))
    ap.add_argument("--out", default=str(LAB / "stretch" / "results_st2.json"))
    args = ap.parse_args(argv)
    pack = load_pack(Path(args.data))
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    pool_X, pool_y = _curated_pool(R, G, S, X_va)
    n_pool = len(pool_y)
    k_half = int(round(0.5 * n_pool))
    print(f"Kho tong hop da lam sach: {n_pool} mau; giu 50% = {k_half} mau")

    v1 = train_detector_head(X_tr, y_tr)
    probs = v1.predict_proba(pool_X)
    uncertainty = 1.0 - np.abs(2.0 * probs - 1.0)
    order = sorted(range(n_pool), key=lambda i: (-float(uncertainty[i]), int(i)))
    hard_idx = np.array(sorted(order[:k_half]), dtype=int)

    print("=== Duong cong alpha: hard-mining 50% ===")
    rows_hard = _sweep(X_tr, y_tr, X_va, y_va, sl_va, pool_X[hard_idx], pool_y[hard_idx])
    for r in rows_hard:
        print(f" a={r['alpha']:.2f} NRrec={r['night_rain_recall']:.4f} dayF1={r['day_clear_f1']:.4f}")

    print("=== Duong cong alpha: ngau nhien 50% (trung binh 5 seed) ===")
    rand_rows_all = []
    for seed in (0, 1, 2, 3, 4):
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n_pool, size=k_half, replace=False))
        rand_rows_all.append(_sweep(X_tr, y_tr, X_va, y_va, sl_va, pool_X[idx], pool_y[idx]))
        print(f" seed={seed} done")
    rows_random_mean = []
    for j, a in enumerate(ALPHAS):
        rows_random_mean.append({
            "alpha": float(a),
            "night_rain_recall": float(np.mean([rows[j]["night_rain_recall"] for rows in rand_rows_all])),
            "day_clear_f1": float(np.mean([rows[j]["day_clear_f1"] for rows in rand_rows_all])),
            "macro_recall": float(np.mean([rows[j]["macro_recall"] for rows in rand_rows_all])),
        })
        print(f" a={a:.2f} NRrec(mean)={rows_random_mean[-1]['night_rain_recall']:.4f} dayF1={rows_random_mean[-1]['day_clear_f1']:.4f}")

    rows_full = _sweep(X_tr, y_tr, X_va, y_va, sl_va, pool_X, pool_y)
    print("=== Tham chieu: dung 100% kho da lam sach ===")
    for r in rows_full:
        print(f" a={r['alpha']:.2f} NRrec={r['night_rain_recall']:.4f} dayF1={r['day_clear_f1']:.4f}")

    payload = {
        "pool_size": int(n_pool), "half_size": int(k_half),
        "hard_mining_50pct": rows_hard,
        "random_50pct_mean_5seeds": rows_random_mean,
        "random_50pct_by_seed": rand_rows_all,
        "full_pool_reference": rows_full,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Da ghi {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
