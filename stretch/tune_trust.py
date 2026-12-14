"""ST1 - Quet luoi nguong Label Trust tren tap kiem tay 60 mau (audit).

Doc thuat ST1: thay nguong co dinh (0.60, 0.55) bang nguong tu chon tren
audit_mask/audit_is_clean: uu tien cap giu duoc nhieu mau nhat ma
clean_precision_kept >= 0.98, roi do anh huong len Recall night_rain o CP5.

Chay tu thu muc goc repo:  python stretch/tune_trust.py [--data PATH]
Du lieu mac dinh: data/my_data (sinh theo MSHV). Ket qua in ra man hinh
va ghi stretch/results_st1.json neu co thu muc stretch/results (tu tao).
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


def _night_rain_recall(R, G, S, min_iou, min_score):
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]
    keep, _ = label_trust.filter_label_trust(G, min_iou=float(min_iou), min_score=float(min_score), max_ghosts=0)
    gk, _ = curation.dedup_and_decontaminate(G["emb"], keep, X_va)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)
    cur_X = np.vstack([G["emb"][gk], sim_dr])
    cur_y = np.concatenate([G["label"][gk], csy])
    # Quet alpha cung kieu run.py all, chon alpha* bang select_mix_ratio (max_day_drop=0.04)
    sweep = []
    heads = {}
    for a in (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85):
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
        mh = train_detector_head(Xm, ym, wm)
        heads[a] = mh
        sm = audit.slice_metrics(y_va, mh.predict_proba(X_va), sl_va)
        sweep.append({
            "alpha": a,
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
        })
    sel = mixing.select_mix_ratio(sweep, max_day_drop=0.04)
    return float(sel["selected_alpha"]), float(sel["selected_night_rain_recall"]), int(np.sum(gk))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ST1: tune nguong Label Trust tu tap kiem tay")
    ap.add_argument("--data", default=str(LAB / "data" / "my_data"))
    ap.add_argument("--out", default=str(LAB / "stretch" / "results_st1.json"))
    args = ap.parse_args(argv)
    pack = load_pack(Path(args.data))
    R, G, S = pack.real, pack.gen, pack.sim

    print("=== ST1: quet luoi nguong Label Trust (clean_precision_kept >= 0.98) ===")
    results = []
    for min_iou in (0.30, 0.40, 0.50, 0.60, 0.70):
        for min_score in (0.30, 0.40, 0.50, 0.55, 0.65):
            keep, rep = label_trust.filter_label_trust(G, min_iou=float(min_iou), min_score=float(min_score), max_ghosts=0)
            aq = label_trust.audit_filter_quality(keep, G["audit_mask"], G["audit_is_clean"])
            results.append({
                "min_iou": float(min_iou), "min_score": float(min_score),
                "kept": int(rep["kept"]), "retention_rate": float(rep["retention_rate"]),
                "clean_precision_kept": float(aq["clean_precision_kept"]),
                "dirty_rejection_recall": float(aq["dirty_rejection_recall"]),
                "kept_in_audit": int(aq["kept_in_audit"]),
            })
    feasible = [r for r in results if r["clean_precision_kept"] >= 0.98]
    feasible.sort(key=lambda r: (r["kept"], r["clean_precision_kept"], -r["min_iou"], -r["min_score"]), reverse=True)
    best = feasible[0] if feasible else None
    fixed = next(r for r in results if r["min_iou"] == 0.60 and r["min_score"] == 0.55)
    print(f"cap co dinh  (0.60, 0.55): kept={fixed['kept']} clean_prec={fixed['clean_precision_kept']:.3f}")
    if best is not None:
        print(f"cap tot nhat ({best['min_iou']:.2f}, {best['min_score']:.2f}): kept={best['kept']} clean_prec={best['clean_precision_kept']:.3f}")
    else:
        print("khong cap nao dat clean_precision >= 0.98; giu nguyen nguong co dinh.")

    a_fixed, nr_fixed, gk_fixed = _night_rain_recall(R, G, S, 0.60, 0.55)
    print(f"CP5 (nguong co dinh): alpha*={a_fixed} night_rain_recall={nr_fixed:.4f} gen_curated={gk_fixed}")
    payload = {"fixed": fixed, "best_feasible": best, "grid": results,
               "cp5_fixed": {"alpha": a_fixed, "night_rain_recall": nr_fixed, "gen_curated": gk_fixed}}
    if best is not None:
        a_best, nr_best, gk_best = _night_rain_recall(R, G, S, best["min_iou"], best["min_score"])
        print(f"CP5 (nguong toi uu): alpha*={a_best} night_rain_recall={nr_best:.4f} gen_curated={gk_best}")
        print(f"delta night_rain_recall = {nr_best - nr_fixed:+.4f}")
        payload["cp5_best"] = {"alpha": a_best, "night_rain_recall": nr_best, "gen_curated": gk_best,
                               "delta_night_rain_recall_vs_fixed": float(nr_best - nr_fixed)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Da ghi {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
