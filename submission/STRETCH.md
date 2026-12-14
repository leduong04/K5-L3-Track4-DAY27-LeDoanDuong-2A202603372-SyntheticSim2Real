# Phần mở rộng (Stretch) · Lab Day 27 (`t4d27`)

- **MSHV:** 2A202603372
- **Họ và tên:** Lê Đoàn Dương
- **Lớp (L3/L4):** L3
- Số liệu dưới đây đo trên gói dữ liệu riêng `data/my_data` (MSHV 2A202603372), chạy bằng `python stretch/tune_trust.py` và `python stretch/hard_mining.py`; kết quả thô lưu tại `stretch/results_st1.json` và `stretch/results_st2.json`.

## ST1 (+5) · Tự động chọn ngưỡng Label Trust từ tập kiểm tay

Script `stretch/tune_trust.py` quét lưới `min_iou ∈ {0.30, 0.40, 0.50, 0.60, 0.70}` × `min_score ∈ {0.30, 0.40, 0.50, 0.55, 0.65}` trên 60 mẫu kiểm tay (`audit_mask`, `audit_is_clean`), chọn cặp giữ được nhiều mẫu nhất mà vẫn đạt `clean_precision_kept >= 0.98`, rồi đo lại Recall `night_rain` ở CP5 (quét α cùng ngân sách, `max_day_drop = 0.04`).

Kết quả trên dữ liệu MSHV:

- Cặp cố định (0.60, 0.55): giữ 439/640 mẫu, `clean_precision_kept = 1.000`, `dirty_rejection_recall = 1.000`; CP5 chọn α* = 0,30 với `night_rain_recall = 0.9333`.
- Cặp tốt nhất trong lưới: (0.30, 0.30) — nhưng cũng chỉ giữ 439 mẫu, `clean_precision_kept = 1.000`; CP5 vẫn α* = 0,30, `night_rain_recall = 0.9333` (**Δ = 0,0000**).

Vì sao Δ = 0: trên gói dữ liệu này các lỗi ảo giác tách rời hoàn toàn khỏi mẫu sạch — IoU của mẫu lệch hộp nằm hẳn dưới 0,30 (134 hộp có IoU < 0,30 và không hộp nào trong khoảng 0,30–0,60) trong khi mẫu sạch có IoU ≥ 0,70; điểm verifier của mẫu thiếu vật đều < 0,30 trong khi mẫu đạt đều có điểm ≥ 0,65. Do đó mọi ngưỡng trong lưới đều cho đúng cùng một tập 439 mẫu giữ, và việc "tối ưu ngưỡng" không đổi được gì. Đây là kết quả trung thực của ST1 trên dữ liệu này: ngưỡng cố định (0.60, 0.55) đã nằm trong khoảng tối ưu, không cần điều chỉnh; script vẫn có giá trị vì trên gói Release khó hơn (nhiễu chồng lấp vùng ngưỡng), cơ chế chọn theo `clean_precision_kept >= 0.98` sẽ tự siết ngưỡng khi cần.

## ST2 (+5) · Hard-mining 50% so với chọn ngẫu nhiên 50% cùng ngân sách

Script `stretch/hard_mining.py`: lấy kho tổng hợp đã làm sạch (gen sau Label Trust + khử trùng/rò rỉ = 319 mẫu, cộng sim sau Targeted DR = 407 mẫu, tổng 726 mẫu), chấm bất định `u = 1 − |2p − 1|` bằng `det-v1`, chỉ giữ 50% mẫu gần biên quyết định nhất (363 mẫu; hoà theo xác suất rồi chỉ số tăng dần). So sánh đường cong α với (a) chọn ngẫu nhiên 50% — trung bình 5 seed (0–4), và (b) đối chiếu toàn bộ 100% kho.

| α | night_rain_recall — hard 50% | night_rain_recall — random 50% (TB 5 seed) | night_rain_recall — full 100% | day_clear_f1 — hard 50% |
|---|---|---|---|---|
| 0,00 | 0,4333 | 0,4333 | 0,4333 | 0,9889 |
| 0,10 | 0,7500 | 0,7900 | 0,8000 | 0,9724 |
| 0,20 | 0,8500 | 0,9100 | 0,9000 | 0,9724 |
| 0,30 | 0,9000 | 0,9333 | 0,9333 | 0,9617 |
| 0,45 | 0,9333 | 0,9367 | 0,9333 | 0,9620 |
| 0,65 | 0,9333 | 0,9533 | 0,9500 | 0,9434 |

Nhận xét: hard-mining 50% **không** vượt chọn ngẫu nhiên 50% ở bất kỳ α nào trên dữ liệu này (thấp hơn ở α = 0,10–0,30, ngang ở α = 0,45, và vẫn thấp hơn ở α = 0,65; cả hai đều thấp hơn hoặc ngang dùng 100% kho). Lý do có thể kiểm chứng: các mẫu gần biên quyết định của `det-v1` tập trung ở vùng night_rain mà v1 vốn đã yếu, nên việc chỉ giữ chúng làm mất tính đa dạng (coverage) của kho — mất các mẫu "dễ" nhưng đại diện cho phân phối thật, vốn cần để head học đúng scale/ngưỡng; trong khi chọn ngẫu nhiên giữ được phân phối gốc. Kết luận thực nghiệm: với kho đã làm sạch này, không nên cắt 50%, càng không nên chỉ giữ mẫu khó — giữ toàn bộ kho sạch (đúng quy trình CP5) là lựa chọn tốt nhất, còn hard-mining chỉ đáng cân nhắc khi ngân sách mẫu bị giới hạn cứng bởi chi phí gán nhãn/huấn luyện chứ không phải ở đây.
