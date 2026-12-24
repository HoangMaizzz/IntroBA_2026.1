# Pilot chính sách chống gian lận thanh toán

**Quyết định.** So sánh chính sách ba mức của champion đã khóa với luật hiện hành. Mục tiêu là giảm ít nhất 20% tổn thất ròng trên 1.000 giao dịch, với đủ năng lực xử lý review và các giới hạn bảo vệ khách hàng.

## Thiết kế và thời gian

**Chính sách thử nghiệm.** Dùng ngưỡng review 0,022281% và chặn 65% của [bản triển khai v2](../artifacts/champion.json). Chọn phương án nhân sự B trong [decision memo](decision_memo.md) làm chuẩn cho quy mô toàn bộ lưu lượng, với 50 analyst mỗi giờ, xử lý theo thứ tự đến và chuyển OTP khi quá hạn 4 giờ. Phân bổ năng lực theo lưu lượng từng nhóm khi chia đôi thử nghiệm. Ghi nhận cả hồ sơ tồn cuối kỳ và theo dõi đến khi xử lý xong.

1. **Shadow trong 4 tuần.** Chạy song song hai chính sách, giữ quyết định vận hành theo luật hiện hành. Ghi nhóm tài khoản, điểm, ngưỡng, quyết định giả lập, thời điểm vào/ra hàng đợi, phí xử lý và khiếu nại. Chờ nhãn chargeback đủ 30 ngày để ước tính chi phí nền, phương sai và cỡ mẫu.
2. **A/B 50/50 theo tài khoản.** Cố định nhóm bằng mã tài khoản ổn định và seed đã lưu. Mọi giao dịch tiếp theo của tài khoản vào cùng nhóm. A dùng luật cũ, B dùng ngưỡng B24. Phân bổ số analyst và giờ trực bằng nhau. Ghi cả giao dịch bị chặn, chuyển OTP và các lần analyst can thiệp. Lấy mẫu kiểm tra ngẫu nhiên ở cả hai nhóm để đánh giá nhãn fraud bị bỏ sót và các giao dịch chặn nhầm.
3. **Thời gian đo.** Dự kiến tuyển tối thiểu 4 tuần, tiếp tục đến khi đủ cỡ mẫu đã chốt sau shadow. Khóa dữ liệu sau khi giao dịch cuối cùng đủ 30 ngày. So sánh theo nhóm đã phân ban đầu. Gộp theo tài khoản khi ước lượng sai số và khoảng tin cậy.

## Chỉ số và quy tắc quyết định

| Chỉ số | Cách tính, ngưỡng |
|---|---|
| Tổn thất ròng trên 1.000 giao dịch | 1.000 × (tiền fraud thực mất + phí chargeback + phí review + chi phí chặn nhầm + chi phí OTP + chi phí nhân sự) / tổng giao dịch của nhóm. Dùng cùng biểu phí cho hai nhóm, loại phần nhân công trùng trong phí review. |
| Hiệu quả nhân sự | Theo [cây KPI](business/kpi_tree.md), báo thêm chi phí tránh được trên mỗi giờ analyst. Với lưu lượng khác nhau, chuẩn hóa chi phí của nhóm đối chứng theo số giao dịch nhóm thử nghiệm rồi trừ chi phí nhóm thử nghiệm và chia cho số giờ analyst được bố trí ở nhóm thử nghiệm. |
| FPR chặn | Giao dịch hợp lệ bị chặn / tổng giao dịch hợp lệ có nhãn đã trưởng thành. Mức tối đa 1%. |
| Tải và thời gian chờ review | Số giao dịch vào review / tổng giao dịch ≤ 5%. p95 thời gian từ lúc vào hàng đợi đến khi bắt đầu xử lý ≤ 4 giờ. |
| Khiếu nại | Số giao dịch phát sinh khiếu nại / tổng giao dịch. Yêu cầu tỷ lệ ở B không tăng so với A. |

H0 là tổn thất ròng trên 1.000 giao dịch bằng nhau ở hai nhóm. Đặt α = 0,05 (hai phía), power = 80%, MDE giảm 20%. Đo chênh lệch B − A và khoảng tin cậy 95% bằng bootstrap theo tài khoản. Mở rộng khi tổn thất giảm có ý nghĩa, đạt mức cải thiện kinh doanh đã chốt và mọi giới hạn đều đạt. Nếu tải, chặn nhầm hoặc thời gian chờ vượt giới hạn, tạm dừng can thiệp tự động và chuyển về luật hiện hành để rà soát. Đọc kết quả hiệu quả sau khi đủ nhãn.

## Cỡ mẫu khởi điểm và cách chốt sau shadow

Hai phép tính sau dùng giả định thiết kế. Thay bằng số đo shadow trước khi phân nhóm. Với KPI chính là tỷ số giữa tổng chi phí và tổng giao dịch, ước lượng độ lệch chuẩn theo tài khoản của đại lượng tuyến tính hóa `1000 × (chi phí tài khoản − chi phí trung bình/giao dịch × số giao dịch tài khoản) / số giao dịch trung bình mỗi tài khoản`.

| Mục tiêu | Giả định ban đầu | Mẫu cần cho mỗi nhóm |
|---|---|---:|
| KPI chính | Độ lệch chuẩn của đại lượng theo tài khoản bằng 2 lần mức tổn thất nền trên 1.000 giao dịch. MDE bằng 0,2 lần mức nền, nên hiệu ứng chuẩn hóa bằng 0,10. | 1.571 tài khoản độc lập |
| Độ nhạy với FPR chặn | So sánh hai tỷ lệ 0,5% và 1,0% với cùng α và power. Đây là phép tính khả năng phát hiện thay đổi 0,5 điểm phần trăm. Khi kiểm tra an toàn, báo cả cận trên của FPR so với giới hạn 1%. | 4.541 giao dịch hợp lệ độc lập |

Để chốt số tài khoản, điều chỉnh mẫu FPR theo hệ số cụm `1 + (m − 1) × ICC` với `m` là số giao dịch hợp lệ trung bình/tài khoản và `ICC` là tương quan nội cụm đo trong shadow. Chia cho `m` để đổi về tài khoản, lấy số lớn hơn giữa hai yêu cầu rồi điều chỉnh cho tỷ lệ thiếu nhãn. Nếu kích thước tài khoản biến động mạnh, dùng mô phỏng lấy mẫu lại theo tài khoản từ shadow để chốt power và lịch tuyển.

```python
from math import ceil
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import proportion_effectsize

accounts_per_arm = ceil(TTestIndPower().solve_power(
    effect_size=0.20 / 2, alpha=0.05, power=0.80, ratio=1))
legitimate_transactions_per_arm = ceil(NormalIndPower().solve_power(
    effect_size=abs(proportion_effectsize(0.005, 0.010)),
    alpha=0.05, power=0.80, ratio=1))
```
