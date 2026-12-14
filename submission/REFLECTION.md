# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Trợ lý lập trình AI (Cline/Claude) chạy trực tiếp trong môi trường làm bài.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Đọc hiểu cấu trúc repo và hợp đồng hàm trong docstring; gợi ý cách cài các hàm NumPy/vector hoá (IoU, cosine, Targeted DR); phân tích kết quả thực nghiệm trên P1/P2/my_data để thiết kế build_v2_recipe và hai phần stretch; rà soát thông báo lỗi pytest. Việc khai báo tại đây là khai báo trung thực theo RULES.md mục 2.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện): (1) Kiểm chứng độc lập bằng bộ test công khai từng checkpoint (python run.py check CP0–CP5, toàn bộ 25 test đạt) và python evaluate.py chạy lại hàm trên fixture P1/P2 độc lập với results/ tự sinh, trước khi tin bất kỳ số nào ghi vào REPORT. (2) Một gợi ý sai của AI đã bị phát hiện bằng thực nghiệm: bản build_v2_recipe đầu tiên đề xuất hiệu chuẩn nhiệt độ (temperature scaling T>1) và tăng L2 để giảm ECE, nhưng khi tự đo trên P1/P2/my_data thì ECE xấu đi rõ rệt (ví dụ ở α=0,20, T=2,0 cho ECE ≈ 0,145 so với 0,053 ở T=1; L2=12 cho ECE ≈ 0,09) vì head vốn đã under-confident — cơ chế đề xuất bị loại bỏ sau khi đối chiếu số đo. Tương tự, ngưỡng 0,65 do việc tối đa hoá riêng night_rain F1 gợi ý đã bị kiểm chứng làm tụt điểm tổng quát trên val thật nên build_v2_recipe chỉ chấp nhận lệch khỏi 0,50 khi night F1 hơn ≥ 0,02 mà day F1 không tụt. Mọi quyết định cuối cùng đều dựa trên số đo tự chạy lại, không dựa vào gợi ý chưa kiểm chứng.
