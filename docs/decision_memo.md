# Đề xuất chính sách kiểm tra giao dịch

**Bản làm việc B22 · Người nhận: trưởng nhóm vận hành rủi ro.** Quyết định cần đưa ra ở B26 là có đưa chính sách mới vào pilot hay tiếp tục áp dụng luật hiện tại.

**1. Vấn đề.** Giảm tổn thất ròng trên 1.000 giao dịch trong khi xử lý tối đa 5% giao dịch qua hàng đợi review và giữ tỷ lệ chặn nhầm giao dịch hợp lệ ở mức ≤ 1%. Đối chiếu định nghĩa KPI với cây KPI của P2 ở B09.

**2. Khuyến nghị tạm thời.** Đưa LightGBM vào danh sách thử shadow. Theo ngưỡng v1 đã lưu, cho qua nếu điểm dưới 0,000014, chuyển review từ 0,000014 đến dưới 0,7 và chặn từ 0,7. Khi hàng đợi vượt năng lực, ưu tiên theo xác suất gian lận × số tiền giao dịch và chuyển phần vượt tải sang xác minh bổ sung (OTP). Dùng B24 để chốt mô hình và ngưỡng v2.

**3. Bằng chứng.** B21 so sánh 7 ứng viên trên giao dịch PaySim có nhãn và các feature ngữ cảnh tự sinh. Trên validation, chi phí mô phỏng của LightGBM là 134.652,68 USD, thấp hơn XGBoost 10.204 USD. LightGBM đưa 2,45% giao dịch vào review và chặn nhầm 0,0018% giao dịch hợp lệ. B25 sẽ bổ sung AP kèm tỷ lệ fraud, gain ở top 5%, hai ma trận nhầm lẫn và chi phí tại ngưỡng v2 đã chốt. [Kết quả B21 trên v1](../reports/cost_champion_v1.json)

**4. Rủi ro.** Mô phỏng cơ sở giả định analyst bắt được 100% fraud trong hàng đợi. Số tiền ước tính nhạy với giả định này, giá trị đơn hàng và phí chặn nhầm. Tín hiệu synthetic phụ thuộc cách sinh dữ liệu. Khi tỷ lệ fraud hoặc hành vi khách hàng thay đổi, cùng một ngưỡng có thể vượt năng lực review.

**5. Bước tiếp theo.** P4 cập nhật số v2 và khoảng giả định mà khuyến nghị còn phù hợp sau B24–B25. P5 xác nhận năng lực hàng đợi, quy trình OTP và theo dõi độ trễ. Sau shadow, nhóm quyết định mở A/B theo điều kiện trong thiết kế pilot. [Thiết kế pilot](pilot_ab.md)
