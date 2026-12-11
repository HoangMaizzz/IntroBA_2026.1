# Kế hoạch đầu việc sửa và bổ sung dự án Fraud Detection

Dec 10, 2026 · @Hoang

## Tổng quan và phân việc

Có 22 đầu việc chia 4 giai đoạn, giao cho 5 người, làm trong 7 ngày từ 11/12 đến hạn nộp 17/12/2026. Giai đoạn 1 và 2 là điều kiện để nộp; giai đoạn 3 và 4 nâng chất lượng và giúp bảo vệ. Mã số việc giữ đúng theo tài liệu đánh giá trước.

## Giải thích dễ hiểu: dự án đang chạy thế nào và vì sao cần sửa

### Dự án hiện tại hoạt động thế nào

Hình dung hệ thống như một nhân viên kiểm duyệt giao dịch: học từ giao dịch cũ, rồi với mỗi giao dịch mới thì quyết định cho qua, đưa người kiểm tra, hay chặn.

1. **Lấy dữ liệu:** dùng PaySim, bộ dữ liệu giả lập giao dịch ví điện tử khoảng 6,3 triệu dòng. Mỗi "step" là 1 giờ. Mỗi giao dịch có nhãn `isFraud`, tức đáp án là gian lận hay không.
2. **Thêm cột giả:** PaySim không có thông tin như thiết bị, IP, email, địa chỉ giao hàng. Nhóm tự sinh thêm 15 cột đó để giống thương mại điện tử.
3. **Làm sạch và chia theo thời gian:** học trên step 1–280 (train), chỉnh trên 281–340 (val), chấm thử trên 341–400 (test). Step 401–743 (OOT, dữ liệu "tương lai") để riêng.
4. **Tạo đặc trưng (feature):** tính các chỉ số gợi ý gian lận, ví dụ thiết bị này vừa giao dịch bao nhiêu lần, số dư trước và sau có khớp không.
5. **Huấn luyện mô hình:** thử 5 loại mô hình, chỉnh lại để điểm ra đúng nghĩa xác suất (calibration), rồi chọn XGBoost làm mô hình chính (champion) vì có điểm AP cao nhất. AP là thước đo mô hình xếp giao dịch gian lận lên đầu tốt đến đâu.
6. **Đặt ngưỡng 3 mức:** điểm thấp thì cho qua, trung bình thì đưa người kiểm tra (tốn 4 USD/lượt), cao thì chặn (chặn nhầm tốn 15 USD). Ngưỡng được chọn để tổng chi phí thấp nhất, với điều kiện không đưa quá 5% giao dịch đi kiểm tra.
7. **Dùng thử:** API (FastAPI) nhận một giao dịch và trả về điểm, quyết định, các yếu tố ảnh hưởng (SHAP). Giao diện Streamlit để bấm thử, lưu lịch sử vào SQLite, đóng gói bằng Docker. Tất cả mới chạy trên máy cá nhân.
8. **Giám sát (monitoring):** tự sinh một luồng giao dịch "giả production" có cài sẵn thay đổi, rồi đo xem hệ thống có phát hiện được không.

### Vì sao cần sửa (mỗi việc 1–2 câu)

**Nhóm lỗi nghiêm trọng, ảnh hưởng đến độ tin cậy của kết quả**

- **Việc 10, sửa cột giả:** 15 cột giả được sinh theo đáp án, ví dụ giao dịch gian lận thì cho xác suất "thiết bị mới" cao hơn. Giống như đề thi lộ đáp án: mình thử chỉ dùng cột giả mà mô hình đã đạt AUC 0,889, nên điểm đẹp không chứng minh mô hình giỏi thật.
- **Việc 11, bảng ablation:** cho biết bao nhiêu phần kết quả đến từ dữ liệu thật, bao nhiêu từ cột giả. Không có bảng này thì khi bị hỏi "mô hình dựa vào đâu", nhóm không trả lời được.
- **Việc 12, chọn mô hình theo chi phí:** dự án nói mục tiêu là giảm chi phí, nhưng lại chọn XGBoost theo AP, trong khi LightGBM rẻ hơn (val 134.653 so với 144.857 USD, test 104.033 so với 132.594 USD). Đây là mâu thuẫn dễ bị hỏi vặn.
- **Việc 13, thử độ nhạy chi phí:** phí kiểm tra 4 USD quá rẻ so với một vụ gian lận trung bình 1,47 triệu, nên máy gần như đưa hết vào kiểm tra cho đến khi chạm trần 5%. Con số "tiết kiệm 1,16 tỷ USD" phụ thuộc hoàn toàn vào giả định này và giả định người kiểm tra luôn bắt đúng 100%, nên cần thử với giả định khác.
- **Việc 14, giám sát trên dữ liệu thật:** hiện tự tạo thay đổi rồi tự phát hiện, giống tự ra đề tự chấm. Trong khi đó có sẵn 575.590 giao dịch OOT thật (tỷ lệ gian lận tăng 7,2 lần) mà chưa dùng.
- **Việc 15, kiểm thử API:** chưa có gì chứng minh API cho cùng kết quả với lúc đánh giá. API còn coi "chưa có lịch sử" giống "lịch sử bằng 0", nên khách mới có thể bị chấm sai. Cả repo mới có 6 test.
- **Việc 18, kiểm tra rò rỉ:** rò rỉ (leakage) là khi mô hình vô tình dùng thông tin mà lúc giao dịch xảy ra chưa thể biết. Chưa có danh sách kiểm tra từng feature, trong khi mô hình vẫn dựa nhiều vào các cột số dư đặc thù của PaySim.

**Nhóm thiếu sản phẩm nộp, bị trừ điểm trực tiếp**

- **Việc 1, xoá PDF nhóm khác:** file `Business_Analytics_Report.pdf` ở gốc repo là báo cáo "News Sentiment" của nhóm khác. Giảng viên mở repo sẽ thấy ngay, dễ bị coi là sao chép.
- **Việc 2, link chạy thật:** đề yêu cầu nộp link dùng được, hiện chỉ chạy trên máy cá nhân.
- **Việc 3, báo cáo PDF và slide:** chưa có báo cáo hay slide nào đúng đề tài Fraud Detection.
- **Việc 4, chạy lại được:** thiếu thư viện trong `requirements.txt`, đường dẫn ghi cứng theo máy cá nhân, bắt buộc có GPU. Người chấm tải về sẽ không chạy được.
- **Việc 16, lịch sử commit:** repo chỉ có 1 commit "first", không thể hiện ai làm gì, trong khi đề chấm cả phần làm việc nhóm.

**Nhóm thiếu nội dung theo slide môn học**

- **Việc 5, cây KPI:** KPI là chỉ số kinh doanh cần cải thiện (ví dụ tổn thất do gian lận, tỷ lệ chặn nhầm khách thật). Chưa có sơ đồ nối mô hình với các chỉ số này, nên dự án trông như bài kỹ thuật hơn bài phân tích kinh doanh.
- **Việc 6, CRISP-DM:** đây là quy trình 6 bước môn học dạy. Chỉ cần chỉ ra phần nào của dự án ứng với bước nào, việc dễ mà có điểm.
- **Việc 7, EDA 7 bước:** EDA là khám phá dữ liệu trước khi làm mô hình. Notebook hiện không có kết quả chạy, câu hỏi không gắn với KPI, không có bảng ghi lại phát hiện (finding log) như slide yêu cầu.
- **Việc 21, kiểm định giả thuyết:** các nhận xét kiểu "giao dịch gian lận có số tiền lớn hơn" mới là nhìn biểu đồ. Cần chứng minh bằng phép thử thống kê theo Chương 8.
- **Việc 8, 4 loại analytics:** chỉ ra phần nào là mô tả, chẩn đoán, dự đoán, đề xuất. Mất 1 giờ, giúp khớp với slide.
- **Việc 9, cây quyết định nông:** XGBoost khó giải thích cho người kinh doanh. Một cây vài tầng cho ra luật dễ đọc, kèm cách tính khi nào nên kiểm tra hay chặn.
- **Việc 22, memo, A/B, ma trận nhầm lẫn, gain chart:** chưa có trang kết luận "nên làm gì" cho quản lý, chưa có kế hoạch thử nghiệm thật (A/B), chưa có bảng đúng/sai và biểu đồ lợi ích mà Chương 10 yêu cầu.
- **Việc 17, chất lượng dữ liệu:** đã làm sạch nhưng không đo và không ghi lại đã sửa gì, trong khi Chương 4 yêu cầu bảng điểm chất lượng và nhật ký làm sạch.
- **Việc 19, RFM:** phương pháp phân nhóm theo độ gần đây, tần suất, số tiền ở Chương 5, chưa dùng.
- **Việc 20, kiến trúc dữ liệu:** Chương 7 về kho dữ liệu chưa được nhắc, dù repo đã có sẵn các tầng dữ liệu tương ứng, chỉ cần viết ra.

**Vai trò** (theo mục 5 của đề): DE = Data Engineer, DA = Data Analyst, MLM = ML Engineer Modeling, MLE = ML Engineer Evaluation, OPS = MLOps Lead. Điền tên thành viên vào cột Người làm.

**Quy ước chung cho mọi việc:**

- Mỗi việc làm trên một nhánh git riêng, tên `fix/<số>-<mô-tả>` (ví dụ `fix/05-kpi-tree`), mở Pull Request, một người khác duyệt rồi merge. Cách này cũng là bằng chứng đóng góp (việc 16).
- Mọi con số đưa vào báo cáo phải sinh ra từ code và lưu vào `reports/*.json`, không gõ tay.
- Việc cần huấn luyện lại (10, 11, 12, 14) chạy trên Kaggle như hiện tại, nhưng sau việc 4 phải chạy được cả trên máy thường.

| # | Đầu việc | Giai đoạn | Vai | Phụ thuộc | Ước lượng | Người làm |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Xoá PDF của nhóm khác, làm sạch lịch sử git | 1 | OPS | Không | 0,5 giờ |  |
| 4 | Sửa để chạy lại được (requirements, đường dẫn, CPU/GPU, README) | 1 | OPS | 1 | 0,5 ngày |  |
| 2 | Deploy có link live | 1 | OPS | 4 | 1 ngày |  |
| 17 | Scorecard chất lượng dữ liệu và audit log | 1 | DE | Không | 1 ngày |  |
| 3 | Báo cáo PDF và slide PPTX | 1 (làm cuối) | Cả nhóm | Tất cả | 1,5 ngày |  |
| 5 | KPI tree | 2 | DA | Không | 0,5 ngày |  |
| 6 | CRISP-DM | 2 | DA | 5 | 2 giờ |  |
| 7 | EDA theo quy trình 7 bước và finding log | 2 | DA | 5 | 1 ngày |  |
| 21 | Kiểm định giả thuyết trong EDA | 2 | DA | 7 | 0,5 ngày |  |
| 8 | Gọi tên 4 loại analytics | 2 | DA | 6 | 1 giờ |  |
| 18 | Leakage checklist và feature selection | 2 | MLM | Không | 0,5 ngày |  |
| 9 | Decision tree nông và cây quyết định chi phí | 2 | MLM | Không | 0,5 ngày |  |
| 22 | Decision memo, pilot A/B, confusion matrix, gain chart | 2 | MLE | 12 | 1 ngày |  |
| 10 | Sửa dữ liệu synthetic và kiểm tra leakage tổ hợp | 3 | DE | 4 | 1–2 ngày |  |
| 11 | Bảng ablation | 3 | MLM | 10 | 1 ngày |  |
| 12 | Chọn champion theo chi phí, metric tại ngưỡng | 3 | MLE | 11 | 0,5 ngày |  |
| 13 | Phân tích độ nhạy chi phí | 3 | MLE | 12 | 0,5 ngày |  |
| 14 | Monitoring trên tập OOT thật | 3 | OPS | 12 | 1 ngày |  |
| 15 | Kiểm thử API, sửa giao diện | 4 | OPS | 2 | 1 ngày |  |
| 16 | Chứng minh đóng góp | 4 (làm suốt) | Cả nhóm | Không | Liên tục |  |
| 19 | RFM theo thiết bị/người nhận | 4 | MLM | 10 | 0,5 ngày |  |
| 20 | Trang kiến trúc dữ liệu | 4 | DE | Không | 2 giờ |  |

**Thứ tự làm:** xem lịch theo ngày ở mục "Phân việc cho 5 người" bên dưới. Hạn nộp là thứ Năm 17/12/2026.

## Phân việc cho 5 người (hạn 17/12)

Còn 7 ngày làm việc, từ thứ Sáu 11/12 đến thứ Năm 17/12. Có ba nguyên tắc. Thứ nhất, mỗi file chỉ một người được sửa. Thứ hai, ai cần kết quả của người khác thì làm trước trên dữ liệu hoặc kết quả hiện có (bản v1), rồi chạy lại khi có bản chính thức. Thứ ba, các điểm nối giữa các phần được chốt ngay từ sáng ngày đầu.

| Người | Vai | Việc | Khối lượng |
| --- | --- | --- | --- |
| P1 | Data Engineer (DE) | 1, 4, 17, 10, 20 | khoảng 3,5 ngày |
| P2 | Data Analyst (DA) | 5, 6, 8, 7, 21, 19 | khoảng 3 ngày |
| P3 | ML Modeling (MLM) | 18, 9, 11, huấn luyện lại trên dữ liệu v2 | khoảng 3,5 ngày |
| P4 | ML Evaluation (MLE) | 12, 13, 22 | khoảng 3 ngày |
| P5 | MLOps, kiêm trưởng nhóm (OPS) | 2, 15, 14, 16, ghép báo cáo và slide (3) | khoảng 4 ngày |

### Mức độ nặng của từng việc

Giờ công là ước tính cho một sinh viên đã quen repo, chưa tính thời gian chờ Kaggle chạy. Độ khó: **Dễ** là viết tài liệu hoặc làm theo mẫu; **Vừa** là cần viết code hoặc phân tích; **Khó** là phải hiểu sâu code cũ và có rủi ro làm hỏng kết quả khác.

| Việc | Nội dung | Giờ | Độ khó | Trên chuỗi phụ thuộc chính? |
| --- | --- | --- | --- | --- |
| 10 | Sửa cột giả, kiểm tra rò rỉ tổ hợp | 9 | Khó | Có, người khác chờ |
| 3 | Ghép báo cáo PDF và slide | 9 | Vừa | Cuối chuỗi |
| 2 | Deploy link live, build lại | 6 | Vừa–Khó (lỗi môi trường khó đoán) | Không |
| 7 | EDA 7 bước, finding log | 6 | Vừa | Không |
| 11 | Ablation và huấn luyện lại trên v2 | 6 + 5 | Khó | Có |
| 14 | Monitoring trên OOT thật | 6 | Vừa | Không |
| 15 | Test API, sửa giao diện | 6 | Vừa | Không |
| 17 | Scorecard, audit log | 6 | Vừa | Không |
| 22 | Memo, pilot A/B, ma trận nhầm lẫn, gain | 6 | Vừa | Không |
| 4 | Chạy lại được (requirements, config) | 4 | Vừa | Có, người khác chờ |
| 12 | Chọn champion theo chi phí | 3 + 2 | Vừa | Có |
| 13 | Độ nhạy chi phí | 4 | Vừa | Không |
| 5 | KPI tree | 3 | Dễ | Người khác chờ (ít) |
| 9 | Cây quyết định nông | 3 | Dễ–Vừa | Không |
| 18 | Leakage checklist | 3 | Vừa | Người khác chờ (ít) |
| 19 | RFM | 3 | Dễ–Vừa | Không |
| 21 | Kiểm định giả thuyết | 3 | Vừa | Không |
| 6 | CRISP-DM | 2 | Dễ | Không |
| 20 | Kiến trúc dữ liệu | 2 | Dễ | Không |
| 8 | 4 loại analytics | 1 | Dễ | Không |
| 1 | Xoá PDF nhóm khác | 0,5 | Dễ | Không |
| 16 | Điều phối commit, PR | 1 + duyệt PR hằng ngày | Dễ | Không |

**Tổng theo người với cách chia hiện tại** (đã gồm chạy lại và viết phần báo cáo):

| Người | Việc | Giờ | Nhận xét |
| --- | --- | --- | --- |
| P1 | 1, 4, 17, 10, 20 | khoảng 24 | Có việc khó nhất (10), bị nhiều người chờ |
| P2 | 5, 6, 8, 7, 21, 19 | khoảng 22 | Nhẹ nhất về độ khó |
| P3 | 18, 9, 11, huấn luyện lại | khoảng 21 | Khó, có thời gian chờ Kaggle |
| P4 | 12, 13, 22 | khoảng 20 | Vừa |
| P5 | 2, 15, 14, 16, 3 | khoảng 30 | Nặng nhất, dồn vào cuối |

### Đề xuất nếu trưởng nhóm chỉ ghép báo cáo và nhận thêm 1 việc

Trưởng nhóm (P5) giữ việc 16 (điều phối), 3 (khung báo cáo và ghép cuối), và nhận thêm **việc 2 (deploy link live)**. Lý do chọn việc 2:

- Làm được ngay. Chỉ cần P1 xong việc 4 vào tối 11/12, không ai phải chờ việc này.
- Rơi vào 11–12/12, sau đó chỉ build lại 1 lần ngày 15/12, nên không đụng lúc ghép bài 16–17/12.
- Link live là sản phẩm nộp bắt buộc và được dùng trong slide và demo. Người ghép bài nắm link thì kiểm soát được cả bản nộp.

Hai việc còn lại của P5 chuyển cho người khác, và cân lại như sau:

| Người | Việc sau khi cân lại | Giờ | Thay đổi |
| --- | --- | --- | --- |
| P1 | 1, 4, 17, 10, 20 | khoảng 24 | Giữ nguyên |
| P2 | 5, 6, 8, 7, 21, 19, **9** | khoảng 25 | Nhận việc 9 từ P3 |
| P3 | 18, 11, huấn luyện lại, **14** | khoảng 24 | Nhận monitoring (sau B19 P3 gần như rảnh) |
| P4 | 12, 13, 22, **15** | khoảng 26 | Nhận test API (P4 giữ `champion.json` nên kiểm tra khớp offline dễ nhất) |
| P5 (trưởng nhóm) | 16, 3, **2** | khoảng 22 | Bớt 14 và 15 |

Nếu trưởng nhóm muốn nhẹ hơn nữa, có thể nhận việc 20 (2 giờ, dễ) thay cho việc 2. Khi đó việc 2 chuyển cho P1, vì P1 đã làm Docker và requirements ở việc 4.

### Bảng thứ tự công việc B00–B35 (cả nhóm theo dõi bảng này)

Mỗi bước có một mã Bxx không trùng. Cột "Việc gốc" là số việc 1–22 trong bảng tổng quan ở trên, nơi có hướng dẫn chi tiết. Cột "Bắt đầu khi" ghi **LÀM NGAY** nếu không cần chờ ai, hoặc ghi rõ bước nào của ai phải xong trước. Cột "Người khác đang chờ" cho biết bước này trễ thì ai bị ảnh hưởng. Khi xong một bước, nhắn nhóm: "Xong B05".

| Bước | Người | Việc gốc | Nội dung | Ngày | Bắt đầu khi | Người khác đang chờ |
| --- | --- | --- | --- | --- | --- | --- |
| B00 | Cả nhóm | — | Họp 30 phút chốt schema dữ liệu, `champion.json` tạm, `config.py`, khung báo cáo | Sáng 11/12 | **LÀM NGAY** | Tất cả |
| B01 | P1 | 1 | Xoá PDF nhóm khác, làm sạch lịch sử git | 11/12 | **LÀM NGAY** | — |
| B02 | P1 | 4 | `requirements.txt`, `config.py` đọc biến môi trường, `run_pipeline.py` chạy trên CPU | 11/12 | **LÀM NGAY** | B19 (P3), B28, B29 (P5) |
| B03 | P1 | 17 | Scorecard chất lượng và audit log trên dữ liệu v1 | 12/12 | **LÀM NGAY** | — |
| B04 | P1 | 10 | Sửa bộ sinh 15 cột giả cho không phụ thuộc nhãn | 12–13/12 | **LÀM NGAY** | — |
| B05 | P1 | 10 | Kiểm tra rò rỉ tổ hợp, **giao dữ liệu v2** | Tối 13/12 | Sau B04 (P1) và B16 (P3) | B14 (P2), B19 (P3), B33 (P5) |
| B06 | P1 | 20 | Trang kiến trúc dữ liệu, star schema | 14/12 | **LÀM NGAY** (có thể làm sớm) | — |
| B07 | P1 | 17 | Chạy lại scorecard trên dữ liệu v2 | 14/12 | Sau B05 (P1) | — |
| B08 | P1 | 3 | Viết phần báo cáo Module 1–2 | 15/12 | Sau B07 (P1) | B34 (P5) |
| B09 | P2 | 5 | **KPI tree** | 11/12 | **LÀM NGAY** | B26 (P4), B29 (P5) |
| B10 | P2 | 6, 8 | CRISP-DM và 4 loại analytics | 11/12 | **LÀM NGAY** | — |
| B11 | P2 | 7 | EDA 7 bước phần cột gốc PaySim, finding log | 12/12 | **LÀM NGAY** | — |
| B12 | P2 | 21 | Kiểm định giả thuyết trên v1 | 13/12 | **LÀM NGAY** | — |
| B13 | P2 | 19 | RFM trên v1 | 13/12 | **LÀM NGAY** | — |
| B14 | P2 | 7, 19 | Chạy lại EDA và RFM phần cột giả trên v2 | 14/12 | Sau B05 (P1) | — |
| B15 | P2 | 3 | Viết phần báo cáo Module 0–2 | 15/12 | Sau B14 (P2) | B34 (P5) |
| B16 | P3 | 18 | Leakage checklist, **giao danh sách feature** | 11/12 | **LÀM NGAY** | B05 (P1) |
| B17 | P3 | 9 | Cây quyết định nông và cây quyết định chi phí | 11–12/12 | **LÀM NGAY** | — |
| B18 | P3 | 11 | Viết `ablation.py`, chạy trên v1 (Kaggle) | 12–13/12 | **LÀM NGAY** | — |
| B19 | P3 | 10, 11 | Huấn luyện lại mọi mô hình và ablation trên v2, **giao mô hình** | 14/12 | Sau B02, B05 (P1) | B24 (P4) |
| B20 | P3 | 3 | SHAP, viết `modeling_report.md` và phần báo cáo Module 3–4 | 15/12 | Sau B19 (P3) | B34 (P5) |
| B21 | P4 | 12, 13 | Sửa `evaluate_policy`, viết code chọn champion theo chi phí, chạy trên kết quả v1 | 11/12 | **LÀM NGAY** | — |
| B22 | P4 | 22 | Khung memo, thiết kế pilot A/B, code ma trận nhầm lẫn và gain chart | 12/12 | **LÀM NGAY** | — |
| B23 | P4 | 13 | Script độ nhạy chi phí, chạy trên v1 | 13/12 | **LÀM NGAY** | — |
| B24 | P4 | 12 | Chọn champion trên mô hình v2, **giao `champion.json`** | Sáng 15/12 | Sau B19 (P3) | B25 (P4), B32, B33 (P5) |
| B25 | P4 | 13, 22 | Chạy độ nhạy, ma trận nhầm lẫn, gain chart với số cuối | Chiều 15/12 | Sau B24 (P4) | — |
| B26 | P4 | 22, 3 | Memo bản cuối và phần báo cáo Module 5 | Sáng 16/12 | Sau B25 (P4) và B09 (P2) | B34 (P5) |
| B27 | P5 | 16, 3 | Quy ước nhánh và PR, GitHub Actions, khung báo cáo và slide | 11/12 | **LÀM NGAY** | — |
| B28 | P5 | 2 | Viết Dockerfile, chuẩn bị Hugging Face Space | 11/12 | **LÀM NGAY** (build đầy đủ sau B02) | — |
| B29 | P5 | 2, 15 | Deploy link live với champion tạm; giao diện đọc `champion.json` | 12/12 | Sau B02 (P1); tên chỉ số theo B09 (P2) | — |
| B30 | P5 | 15 | Test API, test khớp offline, đo độ trễ | 13–14/12 | **LÀM NGAY** (trên champion tạm) | — |
| B31 | P5 | 14 | Script monitoring trên OOT v1 | 13/12 | **LÀM NGAY** | — |
| B32 | P5 | 2, 15 | Build lại bản deploy và bộ test 20 giao dịch với champion cuối | 15/12 | Sau B24 (P4) | — |
| B33 | P5 | 14 | Monitoring bản cuối trên OOT v2, báo cáo monitoring | 15/12 | Sau B05 (P1) và B24 (P4) | B34 (P5) |
| B34 | P5 | 3 | **12h 16/12 đóng băng code**; ghép PDF và slide | Chiều 16/12 | Sau B08, B15, B20, B26, B33 | B35 |
| B35 | Cả nhóm | 3, 16 | Đọc chéo số liệu, chạy checklist trước khi nộp, tập thuyết trình, **nộp bài** | 17/12 | Sau B34 (P5) | — |

### Thứ tự của từng người

Mỗi người làm từ trên xuống. ✅ là làm ngay được, ⏳ là phải chờ. Nếu đang chờ một bước ⏳, làm tiếp bước ✅ kế tiếp.

**P1 (Data Engineer)**

1. ✅ B01: xoá PDF nhóm khác (việc 1)
2. ✅ B02: sửa để chạy lại được (việc 4). P3 và P5 đang chờ, xong trong 11/12.
3. ✅ B03: scorecard, audit log trên v1 (việc 17)
4. ✅ B04: sửa bộ sinh cột giả (việc 10)
5. ⏳ B05: kiểm tra rò rỉ tổ hợp và giao dữ liệu v2, chờ B16 của P3. P2, P3, P5 đang chờ, xong tối 13/12.
6. ✅ B06: kiến trúc dữ liệu (việc 20)
7. ⏳ B07: scorecard trên v2, chờ B05
8. ⏳ B08: phần báo cáo, chờ B07

**P2 (Data Analyst)**

1. ✅ B09: KPI tree (việc 5). P4 và P5 đang chờ, xong trong 11/12.
2. ✅ B10: CRISP-DM, 4 loại analytics (việc 6, 8)
3. ✅ B11: EDA phần cột gốc (việc 7)
4. ✅ B12: kiểm định giả thuyết (việc 21)
5. ✅ B13: RFM trên v1 (việc 19)
6. ⏳ B14: EDA, RFM phần cột giả trên v2, chờ B05 của P1
7. ⏳ B15: phần báo cáo, chờ B14

**P3 (ML Modeling)**

1. ✅ B16: leakage checklist (việc 18). P1 đang chờ, xong trong 11/12.
2. ✅ B17: cây quyết định nông (việc 9)
3. ✅ B18: ablation trên v1 (việc 11)
4. ⏳ B19: huấn luyện lại trên v2, chờ B02 và B05 của P1. P4 đang chờ, xong tối 14/12.
5. ⏳ B20: SHAP và phần báo cáo, chờ B19

**P4 (ML Evaluation)**

1. ✅ B21: sửa `evaluate_policy`, code chọn champion (việc 12, 13)
2. ✅ B22: khung memo, pilot A/B, code ma trận nhầm lẫn và gain (việc 22)
3. ✅ B23: script độ nhạy trên v1 (việc 13)
4. ⏳ B24: chốt champion, chờ B19 của P3. P5 đang chờ, xong sáng 15/12.
5. ⏳ B25: chạy 13, 22 với số cuối, chờ B24
6. ⏳ B26: memo bản cuối, chờ B25 và B09 của P2

**P5 (MLOps, trưởng nhóm)**

1. ✅ B27: quy ước nhánh và PR, GitHub Actions, khung báo cáo (việc 16, 3)
2. ✅ B28: Dockerfile, chuẩn bị Space (việc 2)
3. ⏳ B29: deploy với champion tạm, chờ B02 của P1 (tối 11/12)
4. ✅ B30: test API trên champion tạm (việc 15)
5. ✅ B31: script monitoring trên OOT v1 (việc 14)
6. ⏳ B32: build lại với champion cuối, chờ B24 của P4
7. ⏳ B33: monitoring bản cuối, chờ B05 của P1 và B24 của P4
8. ⏳ B34: ghép báo cáo và slide, chờ B08, B15, B20, B26, B33
9. ⏳ B35 (cả nhóm): đọc chéo, tập thuyết trình, nộp bài 17/12

### Output và tiêu chí đạt của từng bước

Cách làm chi tiết của từng bước nằm ở việc gốc tương ứng trong các giai đoạn bên dưới. Bảng này ghi đầu ra phải giao và cách người nhận hoặc người duyệt PR kiểm tra. Chỉ được báo "Xong Bxx" khi đạt đủ cột cuối. Mọi file nằm trong repo trừ dữ liệu lớn.

| Bước | Output phải giao (file, nơi lưu) | Đạt khi |
| --- | --- | --- |
| B00 | `docs/contracts/data_schema.md`, `artifacts/champion.json` (tạm), `report/outline.md`, đã merge vào `main` | Cả 3 file có trên `main`; schema liệt kê đủ cột và kiểu; outline ghi tên người viết từng mục |
| B01 | Repo không còn `Business_Analytics_Report.pdf` | Clone mới không có file; `git log --all -- Business_Analytics_Report.pdf` không ra kết quả |
| B02 | `requirements.txt`, `src/config.py`, `run_pipeline.py`, mục "Cài đặt" gửi P5 đưa vào README | Người khác (P3 hoặc P5) chạy trên máy mình: cài xong và chạy pipeline đến bước tạo feature không lỗi, không cần GPU; tìm trong code không còn đường dẫn tuyệt đối |
| B03 | `src/quality/quality_scorecard.py`, `reports/data_quality.json`, `reports/audit_log.csv`, `docs/data_quality_report.md` | Scorecard có điểm cho các chiều chất lượng của Chương 4; mỗi thao tác làm sạch có một dòng audit log ghi số dòng trước và sau |
| B04 | `src/data/generate_synthetic.py` bản mới, `tests/test_data_synthetic.py` | Code sinh cột giả không đọc `isFraud`; test xác nhận điều này và qua |
| B05 | Dữ liệu v2 trên Kaggle Dataset hoặc Drive, `reports/data_manifest.json`, `reports/leakage_multivariate.json` | Mô hình chỉ dùng cột giả có AUC thấp hơn rõ so với 0,889 cũ, ghi số cụ thể; cột đúng schema B00; P3 tải về và checksum khớp |
| B06 | `docs/data_architecture.md` (bảng 4 tầng, sơ đồ Mermaid, star schema) | Sơ đồ hiển thị trên GitHub; mỗi tầng chỉ ra thư mục thật trong repo |
| B07 | `reports/data_quality.json` cập nhật | Có trường `data_version: v2` |
| B08 | `report/sections/A_module1_2.md` | Mọi con số ghi nguồn là file trong `reports/`; P5 đọc và chấp nhận |
| B09 | `docs/business/kpi_tree.md` (sơ đồ Mermaid) | Có KPI gốc (tổng chi phí do gian lận), ít nhất 3 nhánh; mỗi chỉ số lá ghi cách đo và cột dữ liệu dùng để đo |
| B10 | `docs/business/crisp_dm.md`, `docs/business/analytics_types.md` | Đủ 6 pha CRISP-DM, mỗi pha chỉ ra file hoặc notebook cụ thể; đủ 4 loại analytics, mỗi loại một ví dụ trong dự án |
| B11 | `notebooks/01_eda.ipynb` có output, `docs/eda_report.md`, `reports/eda_findings.csv` | Đủ 7 bước theo slide; mỗi câu hỏi EDA gắn với một KPI; finding log từ 8 dòng trở lên, mỗi dòng có phát hiện, bằng chứng, hành động |
| B12 | Phần kiểm định trong notebook EDA, `reports/eda_tests.json` | Ít nhất 3 kiểm định, mỗi cái ghi giả thuyết H0, phép thử, p-value, độ lớn hiệu ứng, kết luận bằng lời |
| B13 | `notebooks/09_rfm.ipynb`, `reports/figures/rfm_*` | Có bảng RFM, bảng tỷ lệ gian lận theo phân khúc, 1 kết luận hành động |
| B14 | Notebook EDA, RFM chạy lại trên v2; finding log cập nhật | Notebook ghi `data_version v2`; các phát hiện về cột giả đã sửa theo số mới |
| B15 | `report/sections/B_module0_2.md` | Như B08 |
| B16 | `docs/leakage_checklist.md`, `reports/feature_selection.json` | Mỗi feature có: nguồn, thời điểm biết được, đạt hay loại, lý do; P1 nhận được danh sách cuối |
| B17 | `notebooks/05_decision_tree.ipynb`, `reports/figures/m3_tree.png` | Cây không quá 4 tầng, luật viết dạng NẾU–THÌ; có cây quyết định chi phí với ngưỡng hòa vốn 4/(A+25) và 11/15 |
| B18 | `src/models/ablation.py`, `reports/ablation_v1.json` | Đủ 5 cấu hình, mỗi cấu hình có AP val, recall tại 5%, chi phí; chạy bằng `--data-version` |
| B19 | `artifacts/*.joblib` bản v2, `reports/model_benchmark.json`, `reports/ablation_v2.json` | Mọi mô hình có kết quả val, test, OOT; ghi `data_version v2`; P4 nạp được mô hình không lỗi |
| B20 | `docs/modeling_report.md`, hình SHAP, `report/sections/C_module3_4.md` | Bảng so sánh mô hình có cột tỷ lệ gian lận; có bảng ablation; như B08 |
| B21 | `src/models/metrics_and_cost.py` (thêm `analyst_catch_rate`, `fn_multiplier`), `src/models/evaluate_and_explain.py` (chọn theo chi phí), test đi kèm | Với tham số mặc định, chi phí tính ra trùng số cũ; log in rõ champion được chọn và chi phí từng ứng viên |
| B22 | `docs/decision_memo.md` (khung), `docs/pilot_ab.md`, code vẽ ma trận nhầm lẫn và gain | Memo 1 trang đủ 5 phần: vấn đề, khuyến nghị, số liệu, rủi ro, bước tiếp; pilot có đơn vị chia nhóm, cỡ mẫu, thời gian, chỉ số chính, chỉ số bảo vệ |
| B23 | `src/models/cost_sensitivity.py`, `reports/cost_sensitivity_v1.json` | Chạy đủ lưới kịch bản của việc 13; mỗi kịch bản có 2 ngưỡng, review rate, chi phí |
| B24 | `artifacts/champion.json` chính thức và file mô hình | Đủ trường theo B00; `data_version v2`; trên val review ≤ 5% và tỷ lệ chặn nhầm ≤ 1%; P5 nạp được trong API |
| B25 | `reports/cost_sensitivity.json`, `reports/figures/m5_07_cost_sensitivity.png`, hình ma trận nhầm lẫn và gain chart | Số khớp với `champion.json`; heatmap có nhãn trục rõ |
| B26 | `docs/decision_memo.md` bản cuối, `report/sections/C_module5.md` | Memo dùng KPI của B09; con số tiết kiệm ghi rõ là ước tính mô phỏng; như B08 |
| B27 | `.github/workflows/test.yml`, mục "Quy ước làm việc" trong README, `report/outline.md`, mẫu slide | GitHub Actions chạy xanh trên `main`; cả nhóm biết cách đặt tên nhánh |
| B28 | `Dockerfile.space`, `start.sh` | Build Docker thành công trên máy khác |
| B29 | Link live ghi ở đầu README | Mở được từ điện thoại hoặc máy khác; chấm thử một giao dịch ra kết quả |
| B30 | `tests/test_api_*.py`, `tests/fixtures/golden_20.parquet`, `reports/latency.json` | Từ 15 test trở lên và đều qua; có số p50, p95 |
| B31 | `src/monitoring/run_oot_monitoring.py` | Chạy ra bảng theo cửa sổ 24 step trên OOT v1 |
| B32 | Bản deploy mới, bộ 20 giao dịch cố định cập nhật | Test khớp offline qua với champion cuối; giao diện hiện đúng tên mô hình |
| B33 | `reports/monitoring/oot_*.html`, `docs/monitoring_report.md` | Khoảng 14 cửa sổ có PSI, review rate, AP; ghi rõ trigger nào bật và xử lý thế nào |
| B34 | Báo cáo PDF, slide PPTX | Đủ 8 module theo đề; số liệu khớp `reports/*.json`; đúng số trang và định dạng đề yêu cầu |
| B35 | Bài nộp | Tick hết mục "Checklist trước khi nộp" cuối doc; mỗi người trình bày được phần mình trong thời gian quy định |

### Hướng dẫn chi tiết của từng bước nằm ở đâu

Phần lớn các bước đã có hướng dẫn đầy đủ trong mục "Việc X" ở các giai đoạn bên dưới. Mỗi mục có checklist từng thao tác, file cần mở, code mẫu và "Hoàn thành khi". Một số bước là bước ghép hoặc chạy lại, không thuộc riêng việc nào; hướng dẫn cho các bước đó viết ngay bên dưới bảng này.

| Bước | Đọc hướng dẫn ở |
| --- | --- |
| B00 | Mục "Hướng dẫn bổ sung" bên dưới |
| B01 | Việc 1 (Giai đoạn 1), làm hết |
| B02 | Việc 4 (Giai đoạn 1), làm hết |
| B03 | Việc 17 (Giai đoạn 1), chạy trên dữ liệu v1 |
| B04 | Việc 10 (Giai đoạn 3a), phần sửa bộ sinh theo thực thể (entity) |
| B05 | Việc 10, phần kiểm tra rò rỉ đa biến; cách giao dữ liệu xem "Hướng dẫn bổ sung" |
| B06 | Việc 20 (Giai đoạn 4), làm hết |
| B07 | "Hướng dẫn bổ sung": chạy lại trên v2 |
| B08, B15, B20, B26 | Việc 3 (Giai đoạn 1) và "Hướng dẫn bổ sung": viết phần báo cáo |
| B09 | Việc 5 (Giai đoạn 2) |
| B10 | Việc 6 và Việc 8 (Giai đoạn 2) |
| B11 | Việc 7 (Giai đoạn 2), chỉ các cột gốc PaySim |
| B12 | Việc 21 (Giai đoạn 2) |
| B13 | Việc 19 (Giai đoạn 4) |
| B14 | "Hướng dẫn bổ sung": chạy lại trên v2 |
| B16 | Việc 18 (Giai đoạn 2) |
| B17 | Việc 9 (Giai đoạn 2) |
| B18 | Việc 11 (Giai đoạn 3a), chạy với `--data-version v1` |
| B19 | Việc 11 và "Hướng dẫn bổ sung": huấn luyện lại |
| B21 | Việc 12 bước 1, 3, 4, 5 và Việc 13 bước 1 (Giai đoạn 3b) |
| B22 | Việc 22 (Giai đoạn 2): phần memo, pilot, code bảng đúng/sai và gain |
| B23 | Việc 13 bước 2–3 |
| B24 | Việc 12 bước 1–2 và "Hướng dẫn bổ sung": ghi `champion.json` |
| B25 | Việc 13 bước 4–5 và Việc 22 phần số liệu |
| B27 | Việc 16 bước 1–3, Việc 15 bước 7 (GitHub Actions), Việc 3 (khung báo cáo) |
| B28, B29 | Việc 2 (Giai đoạn 1) |
| B30 | Việc 15 bước 1–6 (Giai đoạn 4) |
| B31 | Việc 14 bước 1–3 (Giai đoạn 3b) |
| B32 | Việc 15 bước 1–2 (sinh lại 20 giao dịch), Việc 2 (build lại) |
| B33 | Việc 14 bước 4–6 |
| B34 | Việc 3 và Việc 16 bước 4 |
| B35 | "Checklist trước khi nộp" ở cuối doc |

### Hướng dẫn bổ sung cho các bước ghép và chạy lại

**B00, họp chốt hợp đồng (30 phút):**

1. P1 mở `data/processed/train_features.parquet`, chạy `python -c "import pandas as pd; print(pd.read_parquet('data/processed/train_features.parquet').dtypes.to_string())"`, dán kết quả vào `docs/contracts/data_schema.md` và ghi thêm ý nghĩa từng cột.
2. P4 tạo `artifacts/champion.json` theo mẫu dưới đây. Lấy tên mô hình, đường dẫn và hai ngưỡng từ file kết quả hiện có trong `reports/`.
3. P5 tạo `report/outline.md` gồm 8 module, mỗi mục ghi người viết và file số liệu nguồn.
4. Cả nhóm đọc lại 3 file, P5 merge vào `main`. Từ đây, muốn đổi 3 file này phải báo cả nhóm.

```json
{
  "model_name": "xgb",
  "model_path": "artifacts/xgb.joblib",
  "calibrator_path": "artifacts/xgb_calibrator.joblib",
  "feature_list": ["..."],
  "tau_review": 0.0,
  "tau_block": 0.0,
  "data_version": "v1"
}
```

**B05, giao dữ liệu v2:**

1. Chạy lại pipeline với `DATA_VERSION=v2 python run_pipeline.py`. Kết quả ghi vào `data/processed/v2/`.
2. Tính checksum: `python -c "import hashlib,glob,json; print(json.dumps({f: hashlib.sha256(open(f,'rb').read()).hexdigest() for f in glob.glob('data/processed/v2/*.parquet')}, indent=2))" > reports/data_manifest.json`.
3. Tải thư mục `data/processed/v2/` lên Kaggle Dataset (nút New Version trên trang dataset của nhóm) hoặc thư mục Drive chung.
4. Nhắn nhóm "Xong B05" kèm link và số AUC mô hình chỉ dùng cột giả.

**B07 và B14, chạy lại trên v2:**

1. Tải dữ liệu v2 theo link của B05, kiểm tra checksum khớp `reports/data_manifest.json`.
2. Đặt `DATA_VERSION=v2`. Chạy lại script hoặc notebook (Kernel → Restart & Run All), không sửa code.
3. So sánh với bản v1. Với mỗi phát hiện trong finding log hoặc mục scorecard bị đổi, sửa câu chữ và ghi "cập nhật theo v2".
4. Commit cả notebook có output và file `reports/` mới.

**B19, huấn luyện lại trên v2:**

1. Trên Kaggle, thêm dataset v2 vào notebook huấn luyện, đặt `DATA_VERSION=v2`.
2. Chạy lần lượt `python -m src.models.train_classical --data-version v2`, các script huấn luyện mô hình deep learning và blend hiện có trong `src/models/`, rồi `python -m src.models.ablation --data-version v2`.
3. Tải về `artifacts/*.joblib` và `reports/model_benchmark.json`, `reports/ablation_v2.json`, commit lên nhánh `fix/19-retrain-v2`.
4. Báo P4 "Xong B19".

**B24, ghi `champion.json`:**

1. Chạy `python -m src.models.evaluate_and_explain --data-version v2` (đã sửa ở B21). Script in ra champion và hai ngưỡng.
2. Ghi các giá trị đó vào `artifacts/champion.json`, đổi `data_version` thành `v2`. Tốt nhất script tự ghi file để không phải gõ tay.
3. Kiểm tra: nạp model theo `model_path` và chấm 5 dòng test mà không lỗi.
4. Merge và báo P5 "Xong B24".

**B08, B15, B20, B26, viết phần báo cáo:**

1. Mở `report/outline.md` và viết đúng các mục ghi tên mình vào `report/sections/<tên file>.md`.
2. Mỗi mục có 3 phần: làm gì và vì sao (liên hệ KPI), kết quả (bảng hoặc hình), ý nghĩa kinh doanh và hạn chế.
3. Mỗi con số ghi nguồn trong ngoặc, ví dụ "(reports/model\_benchmark.json)". Hình lấy từ `reports/figures/`, không chụp màn hình.
4. Gửi P5 trước trưa 16/12, kèm 3–4 gạch đầu dòng dùng cho slide.

### Mỗi người làm được gì ngay, phải chờ ai

Cột "Làm được ngay" là việc bắt đầu được ngay hôm nay, không cần chờ ai. Cột "Phải chờ" ghi rõ chờ ai, chờ việc gì và khi nào có.

| Người | Làm được ngay | Phải chờ (chờ ai, việc gì, khi nào) |
| --- | --- | --- |
| P1 (DE) | Việc 1 (xoá PDF), 4 (requirements, config, chạy trên CPU), 17 (scorecard, audit log), 10 (sửa bộ sinh cột giả), 20 (kiến trúc dữ liệu) | Phần kiểm tra rò rỉ tổ hợp của việc 10 cần danh sách feature cuối của **P3** (việc 18, tối 11/12). Ngoài ra P1 không phải chờ ai. |
| P2 (DA) | Việc 5 (KPI tree), 6 (CRISP-DM), 8 (4 loại analytics), 7 phần cột gốc PaySim, 21 và 19 trên dữ liệu v1 hiện có | Phần EDA và RFM trên cột giả, bản cuối: chờ **P1** giao dữ liệu v2 (việc 10, tối 13/12). |
| P3 (MLM) | Việc 18 (leakage checklist), 9 (cây quyết định nông), viết `ablation.py` và chạy trên v1 (trên Kaggle như hiện tại) | Chạy trên máy thường: chờ **P1** (việc 4, tối 11/12). Huấn luyện lại và ablation bản cuối: chờ **P1** giao dữ liệu v2 (việc 10, tối 13/12). |
| P4 (MLE) | Sửa `evaluate_policy` (việc 13 bước 1), viết code chọn champion (việc 12), script độ nhạy (việc 13), chạy trên kết quả v1 có sẵn trong `reports/`; khung memo và thiết kế pilot A/B (việc 22) | Phần KPI trong memo: chờ **P2** (KPI tree, tối 11/12). Chốt champion: chờ **P3** giao mô hình v2 (tối 14/12). Ma trận nhầm lẫn, gain chart, độ nhạy với số cuối: làm sau khi tự chốt champion (15/12). |
| P5 (OPS) | Việc 16 (lập quy ước nhánh, PR, GitHub Actions), khung báo cáo và slide, Dockerfile và Space, test API (việc 15) và script monitoring (việc 14) trên champion tạm và OOT v1 | Build Docker đầy đủ: chờ **P1** (việc 4, tối 11/12). Tên chỉ số trên giao diện: chờ **P2** (KPI tree, tối 11/12). Monitoring bản cuối: chờ **P1** (dữ liệu v2, tối 13/12) và **P4** (champion, trưa 15/12). Deploy bản cuối: chờ **P4** (trưa 15/12). Ghép báo cáo: chờ **cả 4 người** gửi phần của mình (trưa 16/12). |

**Ai đang được người khác chờ (ưu tiên làm trước):**

- **P1:** việc 4 (P3, P5 chờ) và việc 10 (P2, P3, P5 chờ). Đây là người có nhiều người chờ nhất.
- **P2:** KPI tree (P4, P5 chờ).
- **P3:** việc 18 (P1 chờ), mô hình v2 (P4 chờ).
- **P4:** `champion.json` (P5 chờ).
- **P5:** không ai chờ P5, nhưng P5 nhận đầu ra cuối cùng nên phải theo dõi tiến độ cả nhóm.

### Phần nào nối với phần nào

Dữ liệu chạy theo một chuỗi: **P1 → P3 → P4 → P5**. P2 chạy song song và gửi KPI cho P4, P5. Chuỗi này quyết định lịch, nên P1, P3, P4 phải giao đúng hạn.

| Ai giao | Giao cái gì | Cho ai | Hạn | Người nhận làm gì trong lúc chờ |
| --- | --- | --- | --- | --- |
| Cả nhóm | Hợp đồng: schema dữ liệu, file `champion.json` tạm, `config.py`, khung báo cáo | Cả nhóm | Sáng T6 11/12 | Không cần chờ |
| P1 | Code chạy lại được, có `requirements.txt` và `config.py` (việc 4) | P3, P5 | Tối T6 11/12 | P5 viết Dockerfile trên code cũ |
| P2 | KPI tree (việc 5) | P4, P5 | Tối T6 11/12 | P4 dùng tạm 3 KPI: tổn thất gian lận, tỷ lệ chặn nhầm, tải kiểm tra |
| P3 | Danh sách feature bị loại sau leakage checklist (việc 18) | P1 | Tối T6 11/12 | P1 vẫn sửa bộ sinh dữ liệu, chỉ chờ để kiểm tra rò rỉ |
| P1 | Dữ liệu v2 sau khi sửa cột giả (việc 10) | P2, P3, P5 | Tối CN 13/12 | P3 chạy ablation trên v1; P2 làm EDA phần cột gốc PaySim; P5 viết monitoring trên OOT v1 |
| P3 | Mô hình huấn luyện lại trên v2 và bảng ablation (việc 11) | P4 | Tối T2 14/12 | P4 viết sẵn script chọn champion và độ nhạy trên kết quả v1 |
| P4 | `champion.json` chính thức: mô hình, ngưỡng, danh sách feature (việc 12) | P5 | Trưa T3 15/12 | P5 deploy và viết test trên champion tạm |
| Cả 4 người | Phần báo cáo của mình và số liệu trong `reports/*.json` | P5 | Trưa T4 16/12 | P5 dựng khung PDF và slide từ trước |

### P1: Data Engineer

**Làm:** 1 (xoá PDF nhóm khác), 4 (chạy lại được), 17 (scorecard, audit log), 10 (sửa cột giả, kiểm tra rò rỉ tổ hợp), 20 (kiến trúc dữ liệu).

**Phụ trách file:** `requirements.txt`, `src/config.py`, `run_pipeline.py`, `src/data/`, `src/quality/`, `docs/data_quality_report.md`, `docs/data_architecture.md`, `docs/contracts/data_schema.md`, `reports/data_*`, `reports/audit_log.csv`.

**Làm trước vì người khác chờ:** việc 4 trong ngày 11/12 (P3 và P5 cần). Việc 10 xong trước tối 13/12 (P2, P3, P5 cần). Dữ liệu v2 đăng lên một chỗ chung (Kaggle Dataset hoặc Drive), ghi checksum vào `reports/data_manifest.json`.

**Liên quan:** nhận danh sách feature từ P3 (việc 18) để kiểm tra rò rỉ tổ hợp. Phần kiến trúc dữ liệu (việc 20) dùng chung sơ đồ luồng với P5.

### P2: Data Analyst

**Làm:** 5 (KPI tree), 6 (CRISP-DM), 8 (4 loại analytics), 7 (EDA 7 bước, finding log), 21 (kiểm định giả thuyết), 19 (RFM).

**Phụ trách file:** `docs/business/`, `notebooks/01_eda*.ipynb`, `notebooks/09_rfm.ipynb`, `docs/eda_report.md`, `reports/eda_*`, `reports/figures/eda_*`, `reports/figures/rfm_*`.

**Làm trước vì người khác chờ:** KPI tree trong ngày 11/12 (P4 viết memo, P5 đặt tên chỉ số trên giao diện).

**Liên quan:** EDA chia 2 phần: cột gốc PaySim (làm ngay trên v1) và cột giả (chạy lại trên v2 vào 14/12). Các phát hiện EDA gửi P3 để tham khảo khi chọn feature. CRISP-DM ghi đúng tên việc của mọi người, nên cần bảng phân việc này.

### P3: ML Modeling

**Làm:** 18 (leakage checklist, chọn feature), 9 (cây quyết định nông, cây quyết định chi phí), 11 (ablation), huấn luyện lại toàn bộ mô hình trên dữ liệu v2.

**Phụ trách file:** `src/features/`, `src/models/train_*.py`, `src/models/ablation.py`, `notebooks/03_*` đến `05_*`, `docs/modeling_report.md`, `reports/model_*`, `reports/ablation*`, `artifacts/*.joblib`.

**Làm trước vì người khác chờ:** việc 18 trong ngày 11/12 (P1 cần). Huấn luyện lại và ablation xong trước tối 14/12 (P4 cần).

**Chờ ai:** P1 (code chạy được 11/12, dữ liệu v2 13/12). Trong lúc chờ v2, viết và chạy `ablation.py` trên v1. Mọi script nhận `--data-version` để chỉ cần chạy lại, không sửa code.

### P4: ML Evaluation

**Làm:** 12 (chọn champion theo chi phí, báo metric đúng cách), 13 (độ nhạy chi phí), 22 (memo, pilot A/B, ma trận nhầm lẫn, gain chart).

**Phụ trách file:** `src/models/metrics_and_cost.py`, `src/models/evaluate_and_explain.py`, `src/models/cost_sensitivity.py`, `docs/decision_memo.md`, `reports/cost_*`, `reports/figures/m5_*`, `artifacts/champion.json`.

**Làm trước vì người khác chờ:** `champion.json` chính thức trưa 15/12 (P5 cần để deploy bản cuối).

**Chờ ai:** P3 (mô hình v2, tối 14/12), P2 (KPI tree). Ngày 11–14/12 viết sẵn toàn bộ code của 12, 13, 22 và chạy trên kết quả v1 có sẵn trong `reports/`. Khung memo và thiết kế pilot A/B viết trước vì không phụ thuộc số liệu.

### P5: MLOps, kiêm trưởng nhóm

**Làm:** 2 (link chạy thật), 15 (test API, sửa giao diện), 14 (monitoring trên OOT thật), 16 (điều phối commit/PR), 3 (ghép báo cáo PDF và slide).

**Phụ trách file:** `app/`, `Dockerfile*`, `docker-compose.yml`, `start.sh`, `src/monitoring/`, `tests/`, `.github/`, `docs/monitoring_report.md`, `reports/monitoring/`, `reports/latency.json`, `README.md`, `report/` (trừ `report/sections/` của người khác), file slide.

**Chờ ai:** P1 (code chạy được 11/12, dữ liệu OOT v2 13/12), P4 (champion chính thức 15/12), cả nhóm (phần báo cáo 16/12).

**Cách không bị chặn:** API và giao diện đọc mô hình và ngưỡng từ `champion.json`, không gõ cứng, nên deploy được ngay từ 12/12 với champion tạm. Đến 15/12 chỉ cần build lại. Mỗi tối P5 kiểm tra các mốc bàn giao; mốc nào trễ thì báo cả nhóm và quyết định dùng bản tạm.

### Lịch theo ngày

| Ngày | P1 (DE) | P2 (DA) | P3 (MLM) | P4 (MLE) | P5 (OPS) |
| --- | --- | --- | --- | --- | --- |
| T6 11/12 | Họp chốt hợp đồng; việc 1, 4 → **giao code chạy được** | Họp; việc 5 → **giao KPI tree**; việc 6, 8 | Họp; việc 18 → **giao danh sách feature**; việc 9 | Họp; sửa `evaluate_policy`, viết code chọn champion | Họp; khung báo cáo; Dockerfile, chuẩn bị Space |
| T7 12/12 | Việc 17; bắt đầu việc 10 | Việc 7 (phần cột gốc) | Viết `ablation.py`, chạy trên v1 | Việc 22: khung memo, pilot A/B, code ma trận nhầm lẫn và gain | Việc 2: deploy với champion tạm; bắt đầu việc 15 |
| CN 13/12 | Xong việc 10 → **giao dữ liệu v2** | Việc 21, 19 trên v1 | Hoàn thiện ablation v1 | Việc 13: script độ nhạy chạy trên v1 | Việc 14: script monitoring trên OOT v1 |
| T2 14/12 | Scorecard trên v2; việc 20 | Chạy lại EDA, RFM phần cột giả trên v2 | Huấn luyện lại trên v2, ablation v2 → **giao mô hình** | Chạy thử script 12 trên mô hình v2 khi có | Việc 15: test, đo độ trễ |
| T3 15/12 | Viết phần báo cáo Module 1–2 | Viết phần báo cáo Module 0–2 | SHAP, viết `modeling_report.md` | Sáng chọn champion → **giao `champion.json`**; chiều chạy 13, 22 với số liệu cuối | Build lại bản deploy; chạy monitoring trên OOT v2 với champion cuối |
| T4 16/12 | Đọc chéo, sửa theo góp ý | Đọc chéo | Đọc chéo | Viết memo bản cuối | **12h đóng băng code**; chiều ghép PDF và slide |
| T5 17/12 | Tập thuyết trình | Tập thuyết trình | Tập thuyết trình | Tập thuyết trình | Kiểm tra checklist trước khi nộp; **nộp bài** |

**Nếu trễ:** dữ liệu v2 trễ quá trưa 14/12 thì P3 và P4 dùng kết quả v1 cho bản nộp, và ghi rõ trong báo cáo là cột giả còn phụ thuộc nhãn (nêu như một hạn chế). Champion trễ quá tối 15/12 thì giữ XGBoost hiện tại và ghi lý do.

### Quy tắc khi cần sửa file của người khác

- Không sửa trực tiếp. Nhắn chủ file hoặc mở issue; chủ file làm trong ngày.
- `README.md` do P5 giữ; người khác viết vào `docs/` của mình, P5 thêm link.
- `requirements.txt` và `src/config.py` do P1 giữ.
- Trước khi mở PR: `git pull --rebase origin main` rồi chạy `pytest`. PR chỉ chứa file của mình, một người khác duyệt rồi mới merge.

## Giai đoạn 1: bộ nộp bắt buộc

Năm việc này khớp trực tiếp với mục 4 (Deliverables) và mục 6 (tiêu chí chấm) của đề. Thiếu bất kỳ việc nào là mất điểm chắc chắn.

### Việc 1: Xoá PDF của nhóm khác (OPS, 30 phút)

**Vấn đề:** `Business_Analytics_Report.pdf` ở gốc repo là báo cáo "News Sentiment vs. Market Indices" có tên và MSSV của nhóm khác. Giảng viên mở repo thấy file này có thể nghi sao chép.

- [ ] Bước 1: xác nhận trong nhóm không ai cần file này (nếu là file tham khảo, cất riêng ngoài repo).
- [ ] Bước 2: vì repo mới có 1 commit, tạo lại lịch sử sạch rồi đẩy đè:

```bash
git checkout --orphan clean-main
git rm --cached Business_Analytics_Report.pdf
rm Business_Analytics_Report.pdf
git commit -m "Initial import of fraud detection prototype"
git branch -D main
git branch -m main
git push --force origin main
```

- [ ] Bước 3: trên GitHub kiểm tra tab Commits chỉ còn commit mới; mở link cũ của file phải báo 404. Nếu repo đã có fork, tạo repo mới sạch thay vì force-push.
- [ ] Bước 4: báo cả nhóm `git fetch && git reset --hard origin/main` để không ai đẩy lại lịch sử cũ.

**Hoàn thành khi:** không commit nào trên GitHub còn chứa file này.

### Việc 4: Sửa để chạy lại được (OPS, nửa ngày)

**Vấn đề:** `requirements.txt` thiếu thư viện; `src/config.py` ghi cứng `/kaggle/...`; `train_classical.py` ghi cứng `device="cuda"`; README chỉ có luồng Docker.

- [ ] Bước 1: thêm vào `requirements.txt` và ghim phiên bản đang chạy được trên Kaggle (`pip freeze | grep -i -E "imbalanced|onnx|xgboost|lightgbm|torch|scikit"`):

```text
imbalanced-learn>=0.12
onnx>=1.16
onnxruntime>=1.18
joblib>=1.3
```

- [ ] Bước 2: trong `src/config.py`, thay các hằng `/kaggle/...` bằng biến môi trường có mặc định cục bộ:

```python
import os
OUT_ROOT = os.environ.get("FRAUD_OUT_ROOT", ".")
RAW_DATA_PATH = os.environ.get(
    "RAW_DATA_PATH", "data/raw/PS_20174392719_1491204439457_log.csv")
ENRICHED_DATA_PATH = f"{OUT_ROOT}/data/synthetic/paysim_enriched.parquet"
PROCESSED_DATA_DIR = f"{OUT_ROOT}/data/processed"
ARTIFACTS_DIR = f"{OUT_ROOT}/artifacts"
# ... tương tự cho reports/, docs/
XGB_DEVICE = os.environ.get("XGB_DEVICE", "cpu")  # "cuda" trên Kaggle GPU
```

- [ ] Bước 3: trong `src/models/train_classical.py` đổi `device="cuda"` thành `device=XGB_DEVICE`; trong `train_dl.py` dùng `torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
- [ ] Bước 4: tạo `scripts/run_pipeline.py` gọi lần lượt `generate_enriched_dataset → run_eda → clean_and_split → build_features → run_imbalance_and_feature_audit → train_classical_models → train_dl_models → evaluate_and_explain → run_monitoring`, có cờ `--from-step` để chạy tiếp từ giữa.
- [ ] Bước 5: viết lại README thành 4 phần: (1) link live và ảnh chụp demo; (2) **Chạy demo bằng artifact có sẵn** (Docker Compose, không cần Kaggle); (3) **Huấn luyện lại từ đầu**: tải dataset Kaggle vào `data/raw/`, Python 3.11, `pip install -r requirements.txt`, `python scripts/run_pipeline.py`, seed 42, thời gian và RAM cần; (4) cấu trúc repo và bảng module → file.
- [ ] Bước 6: một thành viên khác clone về máy mới, làm theo README.

**Đầu ra:** requirements, config, run\_pipeline.py, README mới. **Hoàn thành khi:** người không viết code chạy được luồng demo chỉ bằng README.

### Việc 2: Deploy có link live (OPS, 1 ngày)

**Vấn đề:** đề bắt buộc link live trên Render, Hugging Face Spaces hoặc Streamlit Cloud; README hiện chỉ có localhost. Cách đơn giản nhất là một Hugging Face Space loại Docker chạy cả FastAPI (cổng trong 8000) và Streamlit (cổng công khai 7860).

- [ ] Bước 1: tạo `deploy/start.sh`:

```bash
#!/usr/bin/env bash
set -e
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 &
sleep 5
curl -s -X POST localhost:8000/simulate_batch -H 'Content-Type: application/json' -d '{}' || true
exec streamlit run app/ui/streamlit_app.py --server.port 7860 \
  --server.address 0.0.0.0 --server.headless true
```

- [ ] Bước 2: tạo `deploy/Dockerfile.space` từ `Dockerfile` hiện có, thêm `ENV API_BASE_URL=http://localhost:8000`, `ENV FRAUD_DB_PATH=/tmp/fraud_ops.db`, `EXPOSE 7860`, `CMD ["bash", "deploy/start.sh"]`. Kiểm tra đúng body mà `/simulate_batch` cần trong `app/api/main.py` để seed hàng đợi demo.
- [ ] Bước 3: bảo vệ `/admin/reset_demo` bằng biến môi trường `ADMIN_TOKEN` (trả 403 nếu header không khớp), đặt token trong Secrets của Space.
- [ ] Bước 4: tạo Space mới (SDK = Docker, public), file README của Space có header `sdk: docker` và `app_port: 7860`. Đẩy code (gồm `artifacts/`, đã nhỏ hơn 5 MB) lên Space bằng `git remote add space https://huggingface.co/spaces/<user>/<tên>` rồi `git push space main`.
- [ ] Bước 5: dựng 3 giao dịch mẫu cố định trong `app/ui/` (nút "Mẫu: duyệt / review / chặn") để demo không phụ thuộc may rủi.
- [ ] Bước 6: mở link bằng điện thoại và máy khác, ghi lại thời gian phản hồi. Space miễn phí sẽ ngủ khi không dùng; mở trước giờ bảo vệ 5 phút.
- [ ] Phương án dự phòng: API lên Render (Web Service, Docker, cổng 8000) và UI lên Streamlit Community Cloud với `API_BASE_URL` trỏ sang Render.

**Đầu ra:** link live, ghi ở dòng đầu README và trang bìa báo cáo. **Hoàn thành khi:** 3 giao dịch mẫu ra đúng AUTO\_APPROVE, MANUAL\_REVIEW, AUTO\_BLOCK; hàng đợi có dữ liệu và cập nhật được disposition.

### Việc 17: Scorecard chất lượng dữ liệu và audit log (DE, 1 ngày)

**Vấn đề:** slide 4.1–4.2 yêu cầu đánh giá 7 chiều chất lượng và log từng bước làm sạch. Repo chỉ làm sạch nhiễu do chính nhóm chèn vào cột synthetic, chưa kiểm tra lỗi thật của PaySim.

- [ ] Bước 1: tạo `src/data/quality_scorecard.py` chạy trên CSV PaySim gốc và trên bản enriched, ghi ra `reports/data_quality_scorecard.json`:

```python
checks = {
  "completeness_pct_nonnull": df.notna().mean().round(4).to_dict(),
  "uniqueness_dup_rows": int(df.duplicated().sum()),
  "validity_amount_negative": int((df.amount < 0).sum()),
  "validity_type_outside_set": int((~df.type.isin(TYPES)).sum()),
  "validity_step_outside_1_743": int((~df.step.between(1, 743)).sum()),
  # Consistency: số dư người gửi có khớp với số tiền không
  "consistency_orig_balance_mismatch_pct": float(
      ((df.oldbalanceOrg - df.amount - df.newbalanceOrig).abs() > 1).mean()),
  "consistency_dest_balance_mismatch_pct": float(
      ((df.oldbalanceDest + df.amount - df.newbalanceDest).abs() > 1).mean()),
  # Integrity: merchant (M...) luôn có số dư 0, chỉ xuất hiện ở PAYMENT
  "integrity_merchant_nonzero_balance": int(
      (df.nameDest.str.startswith("M") & (df.oldbalanceDest != 0)).sum()),
  "integrity_merchant_by_type": df[df.nameDest.str.startswith("M")].type.value_counts().to_dict(),
}
```

- [ ] Bước 2: viết bảng scorecard trong `docs/cleaning_report.md`: chiều, chỉ số, giá trị, ngưỡng chấp nhận, kết luận. Timeliness ghi rõ "dữ liệu mô phỏng, không đo được; khi triển khai thật đo độ trễ từ giao dịch tới lúc có đặc trưng và tới lúc có nhãn chargeback".
- [ ] Bước 3: quyết định xử lý cho lỗi consistency của số dư (giữ nguyên vì đã bỏ newbalance khỏi mô hình, nhưng ghi rõ tỷ lệ và ảnh hưởng tới oldbalanceOrg).
- [ ] Bước 4: trong `src/data/clean.py`, mỗi bước làm sạch ghi một dòng vào `reports/cleaning_audit_log.csv` với các cột: `step_id, issue, dimension, rule, rows_affected, rows_before, rows_after, fraud_rate_before, fraud_rate_after, fraud_amount_before, fraud_amount_after, approved_by, date, commit`. Bỏ dòng ghi cứng "Exact Duplicate Rows after = 0", thay bằng giá trị tính lại.
- [ ] Bước 5: thêm đoạn về cơ chế thiếu: GeoIP timeout (1,5%) gần MCAR vì do hệ thống; trình duyệt bị chặn (0,8%) có thể là MNAR (kẻ gian cố ý ẩn UA) nên giữ cờ `is_missing_browser` thay vì chỉ điền.
- [ ] Bước 6: thêm test `tests/test_cleaning.py` kiểm tra median điền thiếu chỉ tính từ train (thay đổi dữ liệu val/test không làm đổi median).

**Đầu ra:** scorecard JSON + bảng trong báo cáo, audit log CSV, test. **Hoàn thành khi:** mỗi quyết định làm sạch có một dòng log với số trước/sau.

### Việc 3: Báo cáo PDF và slide PPTX (cả nhóm, 1,5 ngày, làm cuối)

**Vấn đề:** đề yêu cầu PDF và PPTX; repo mới có `docs/final_report.tex` còn placeholder và dàn ý slide dạng Markdown.

- [ ] Bước 1: đưa `final_report.tex` và thư mục `reports/figures/` lên Overleaf, compile thử.
- [ ] Bước 2: điền `[Insert Instructor Name]`, `[Member 1 Name]`, `[ID]`; bảng phân công ghi đúng ai làm việc nào trong kế hoạch này; xoá câu "(Update member names prior to submission.)".
- [ ] Bước 3: thêm các phần mới từ giai đoạn 2–3: KPI tree và CRISP-DM vào mục 1; scorecard và audit log vào mục 3; ablation, confusion matrix, gain chart, độ nhạy vào mục 5; monitoring OOT vào mục 6; decision memo và pilot vào cuối. Cập nhật mục Limitations theo việc 10–11 (synthetic sinh theo nhãn, PaySim không phải checkout, PAYMENT có 0 fraud).
- [ ] Bước 4: làm PPTX 12–14 slide theo `docs/presentation_slide_outline.md`, thêm 3 slide: KPI tree, bảng quyết định × nhãn thật (duyệt 967.732 / 0 fraud; review 33.111 / 143 fraud; chặn 543 / 533 fraud), pilot A/B. Mỗi slide 1 thông điệp, 1 hình.
- [ ] Bước 5: quay video demo 2–3 phút theo kịch bản: mở link → 3 giao dịch mẫu → mở hồ sơ trong hàng đợi, đọc lý do, cập nhật kết quả → mở báo cáo Evidently.
- [ ] Bước 6: đặt `docs/final_report.pdf` và `docs/slides.pptx` vào repo; ghi link trong README.

**Hoàn thành khi:** PDF không còn placeholder, mọi con số khớp với `reports/*.json` mới nhất, PPTX mở được trên máy giảng đường.

## Giai đoạn 2: phần Business Analytics theo slide

Tám việc này lấp phần tư duy kinh doanh mà slide tuần 1–3, chương 3, 5, 8, 10 yêu cầu. Phần lớn là viết tài liệu và code nhỏ, không cần huấn luyện lại.

### Việc 5: KPI tree (DA, nửa ngày)

**Vấn đề:** slide Week 3 yêu cầu cây Outcome → Driver → Leading indicator có guardrail; repo chỉ có bảng KPI phẳng trong data dictionary.

- [ ] Bước 1: tạo `docs/kpi_tree.md`, vẽ cây bằng Mermaid (GitHub hiển thị sẵn) rồi xuất PNG cho báo cáo:

```text
flowchart TD
  O["Tổn thất ròng do gian lận / tháng"]
  O --> D1["Tiền fraud lọt qua = số fraud × tỷ lệ bỏ sót × (giá trị TB + 25)"]
  O --> D2["Chi phí review = số lượt review × 4 USD"]
  O --> D3["Ma sát khách thật = số giao dịch hợp lệ bị chặn × 15 USD"]
  D1 --> L1["Phân phối điểm rủi ro, PSI đầu vào"]
  D2 --> L2["Tỷ lệ review, thời gian chờ hàng đợi"]
  D3 --> L3["Tỷ lệ chặn tự động, khiếu nại"]
  G["Guardrail: FPR chặn ≤ 1%, review ≤ 5%"] -.- O
```

- [ ] Bước 2: dưới cây, bảng mỗi node với các cột: node, công thức, nguồn dữ liệu (cột nào, file nào), owner (Risk / Fraud Ops / Payment Ops / Finance), baseline "duyệt hết", giá trị của champion trên test, tần suất theo dõi (realtime / ngày / tháng). Lấy số từ `reports/modeling_summary.json` (ví dụ XGBoost test: 0 fraud lọt, 33.111 lượt review = 132.444 USD, 10 lần chặn nhầm = 150 USD).
- [ ] Bước 3: đánh dấu node nào là lever (nhóm tác động được): τ\_review, τ\_block, số analyst, step-up OTP.
- [ ] Bước 4: ghi một câu nối KPI tree với mô hình: mô hình tác động vào D1 và D3, ngưỡng tác động vào D2.

**Hoàn thành khi:** cây có trong README, báo cáo, slide; mỗi node có công thức, owner, baseline.

### Việc 6: CRISP-DM (DA, 2 giờ)

- [ ] Bước 1: tạo `docs/crisp_dm.md` với bảng 6 pha × cột: module của đề, câu hỏi chính, file trong repo, đầu ra. Gợi ý map: Business Understanding = Module 1 (KPI tree, chi phí); Data Understanding = Module 2; Data Preparation = Module 3–4; Modeling = Module 5; Evaluation = Module 5 (chi phí, ngưỡng) + việc 12–13; Deployment = Module 6–7, Module 8 là báo cáo.
- [ ] Bước 2: mục "Các vòng lặp đã xảy ra" ghi 3 ví dụ thật: (a) phát hiện shortcut amount = oldbalanceOrg (AUC-PR 0,99999) → quay lại Data Preparation, loại 3 biến; (b) phát hiện regime shift sau step 400 → đổi cách chia train/val/test; (c) kiểm tra leakage tổ hợp ở việc 10 → sửa bộ sinh.
- [ ] Bước 3: mục "Cổng Evaluation": điều kiện để được deploy = review ≤ 5%, FPR chặn ≤ 1%, chi phí thấp hơn baseline và luật `isFlaggedFraud`, đã qua shadow mode.

### Việc 7: EDA theo quy trình 7 bước và finding log (DA, 1 ngày)

**Vấn đề:** slide 3.2 yêu cầu bắt đầu bằng 2–4 câu hỏi gắn KPI và kết thúc bằng finding log; notebook 02 không có output.

- [ ] Bước 1: đầu `docs/eda_report.md` và notebook 02 thêm mục "Câu hỏi EDA", mỗi câu nối với một node KPI tree:
  - Q1 (D1): Fraud tập trung ở loại giao dịch và dải số tiền nào, theo số vụ và theo số tiền?
  - Q2 (D1, L1): Fraud rate và lưu lượng thay đổi thế nào theo thời gian; có thay đổi chế độ không?
  - Q3 (D3): Những tín hiệu nào tách được fraud mà không làm tăng chặn nhầm?
  - Q4 (chất lượng): Dữ liệu có lỗi hay trường hậu giao dịch nào gây leakage?
- [ ] Bước 2: cuối mỗi stage thêm bảng finding log 5 cột theo slide: Fact (có số và mẫu số) | Vấn đề chất lượng | Ý nghĩa kinh doanh | Câu hỏi mở | Việc tiếp theo. Ví dụ dòng: "TRANSFER 4.097/532.909 = 0,769% | — | Ưu tiên review TRANSFER | Có đúng với checkout thật? | Đưa vào Limitations".
- [ ] Bước 3: sửa mọi hình lift trong `src/eda/run_eda.py` để tiêu đề ghi mẫu số ("toàn bộ 6,36 triệu" hay "TRANSFER+CASH\_OUT 2,77 triệu") và cỡ mẫu trên thanh.
- [ ] Bước 4: với các phát hiện trên cột synthetic, ghi rõ "do thiết kế bộ sinh" (liên quan việc 10).
- [ ] Bước 5: chạy notebook 02 trên mẫu 500.000 dòng (có toàn bộ fraud) để có output, mỗi hình kèm 2–3 câu diễn giải, lưu lại kèm output khi commit.

### Việc 21: Kiểm định giả thuyết trong EDA (DA, nửa ngày)

**Vấn đề:** EDA chạy KS và Mann-Whitney trên 6,36 triệu dòng, p-value gần 0 nên không nói lên gì; không có H0/H1, không có chi-square cho tỷ lệ (slide 8.1).

- [ ] Bước 1: thêm hàm vào `src/eda/run_eda.py`:

```python
from scipy.stats import chi2_contingency, mannwhitneyu
import numpy as np, pandas as pd

def chi2_rate_test(df, col, target="isFraud"):
    tab = pd.crosstab(df[col], df[target])
    chi2, p, dof, _ = chi2_contingency(tab)
    n = tab.values.sum()
    cramers_v = np.sqrt(chi2 / (n * (min(tab.shape) - 1)))
    return {"chi2": chi2, "p": p, "dof": dof, "cramers_v": cramers_v}

def mw_test(df, col, target="isFraud"):
    a, b = df.loc[df[target] == 1, col], df.loc[df[target] == 0, col]
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    rank_biserial = 1 - 2 * u / (len(a) * len(b))
    return {"U": u, "p": p, "effect_rank_biserial": rank_biserial}
```

- [ ] Bước 2: áp dụng cho 3 giả thuyết, viết đầy đủ H0/H1, α = 0,05 đặt trước: (H-a) fraud rate độc lập với loại giao dịch (trong TRANSFER và CASH\_OUT); (H-b) amount của fraud và hợp lệ cùng phân phối; (H-c) fraud rate trước và sau step 400 bằng nhau.
- [ ] Bước 3: bảng kết quả gồm p-value, effect size và cột "Ý nghĩa thực tế". Viết một đoạn giải thích: với n rất lớn, khác biệt rất nhỏ cũng có p < 0,05, nên quyết định dựa vào effect size và chi phí. Không kiểm định trên cột synthetic (kết quả đã biết trước vì do bộ sinh).

### Việc 8: Gọi tên 4 loại analytics (DA, 1 giờ)

- [ ] Thêm vào mục 1 của báo cáo một bảng 4 dòng: Descriptive (EDA stage 1–3: "chuyện gì đã xảy ra"), Diagnostic (stage 4–7, leakage, regime shift: "vì sao"), Predictive (mô hình xác suất fraud), Prescriptive (ngưỡng 3 tầng, playbook, hàng đợi xếp theo p × amount). Mỗi dòng ghi file và hình tương ứng.

### Việc 18: Leakage checklist và feature selection (MLM, nửa ngày)

**Vấn đề:** slide 5.1 yêu cầu kiểm từng feature "có sẵn tại thời điểm quyết định T không" và làm selection sau engineering; repo chỉ audit, không loại biến.

- [ ] Bước 1: tạo `docs/feature_leakage_checklist.md` (hoặc sheet mới trong `data_dictionary.xlsx`) cho 42 feature với cột: feature | nguồn (PaySim / synthetic / derived) | cửa sổ thời gian (ví dụ "step < t", "24h trước") | có trước lúc authorize? | API nhận hay tự tính? | rủi ro (an toàn / cần chú ý / leakage) | ghi chú. Sinh khung bảng bằng code từ `artifacts/feature_spec.json`.
- [ ] Bước 2: đánh dấu "cần chú ý" cho `oldbalanceOrg`, `oldbalanceDest` (cổng checkout thật thường không biết số dư), và các cột synthetic sinh theo nhãn.
- [ ] Bước 3: feature selection thật trong `src/features/imbalance_benchmark.py`: loại feature có gain = 0 và permutation importance ≤ 0 (hiện là `is_missing_browser`, `is_zero_amount`), huấn luyện lại LightGBM, so AP val trước/sau; nếu AP không giảm quá 0,002 thì giữ bản gọn. Ghi kết quả vào `docs/feature_engineering_report.md`.
- [ ] Bước 4: sửa câu tự mâu thuẫn trong báo cáo Module 4 (nói SMOTE làm hỏng calibration nhưng SMOTE có Brier thấp nhất). Giải thích vì sao velocity không tính theo account: nameOrig chỉ lặp 0,29%.

### Việc 9: Decision tree nông và cây quyết định chi phí (MLM, nửa ngày)

- [ ] Bước 1: thêm vào `src/models/train_classical.py` một baseline dễ giải thích (nội dung chính của Lecture 10):

```python
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
dt = DecisionTreeClassifier(max_depth=4, min_samples_leaf=500,
                            class_weight="balanced", random_state=seed)
dt.fit(X_tr_rf, y_train[rf_idx])
Path("reports/decision_tree_rules.txt").write_text(
    export_text(dt, feature_names=list(X_tr_rf.columns)))
# plot_tree(dt, ...) -> reports/figures/m5_00_shallow_tree.png
```

- [ ] Bước 2: đưa cây vào bảng so sánh mô hình (AP, chi phí); dùng các nhánh của cây để viết 2–3 luật dễ hiểu cho analyst.
- [ ] Bước 3: vẽ cây quyết định chi phí (Lecture 2) cho một giao dịch có xác suất p và số tiền A: duyệt → chi phí kỳ vọng p × (A + 25); review → 4 USD; chặn → (1 − p) × 15. Suy ra điểm hòa vốn: review tốt hơn duyệt khi p > 4 / (A + 25); chặn tốt hơn review khi p > 11/15 ≈ 0,73 (nếu analyst luôn bắt đúng).
- [ ] Bước 4: so với ngưỡng học được (τ\_block = 0,85, τ\_review = 0,000079) và bình luận: ngưỡng review đúng ra nên phụ thuộc số tiền; đề xuất phiên bản ngưỡng theo dải số tiền như một hướng cải tiến.

### Việc 22: Decision memo, pilot A/B, confusion matrix, gain chart (MLE, 1 ngày, sau việc 12)

**Vấn đề:** slide 10.2–10.3 yêu cầu confusion matrix có số đếm tại ngưỡng chốt, lift/gain tại độ sâu ứng với năng lực, decision memo và thiết kế pilot; slide 8.2 yêu cầu primary + guardrail metric, MDE, cỡ mẫu.

- [ ] Bước 1: confusion matrix tại ngưỡng chốt, báo cả hai định nghĩa. Với XGBoost trên test:

| Định nghĩa "dương tính" | TP | FP | FN | TN | Precision | Recall | Specificity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bị gắn cờ (review hoặc chặn) | 676 | 32.978 | 0 | 967.732 | 2,01% | 100% | 96,70% |
| Chỉ chặn tự động | 533 | 10 | 143 | 1.000.700 | 98,16% | 78,85% | 99,999% |

- [ ] Bước 2: gain chart. Thêm vào `src/models/evaluate_and_explain.py`:

```python
def gain_table(y, p, depths=(0.005, 0.01, 0.02, 0.033, 0.05, 0.10)):
    order = np.argsort(-p); y_sorted = y[order]; n, n_pos = len(y), y.sum()
    rows = []
    for d in depths:
        k = int(np.ceil(d * n)); caught = y_sorted[:k].sum()
        rows.append({"depth_pct": d * 100, "captured_pct": 100 * caught / n_pos,
                     "precision_pct": 100 * caught / k, "lift": (caught / n_pos) / d})
    return rows
```

Vẽ đường gain của LR, RF, XGBoost, LightGBM trên cùng hình, đánh dấu độ sâu 5% (năng lực review). Lưu `reports/figures/m5_06_gain_chart.png`.

- [ ] Bước 3: đổi `best_f1` (quét ngưỡng trên test) thành precision, recall, F1 tại ngưỡng chốt từ val; nếu giữ best\_f1 thì đổi tên thành "F1 tối đa khi quét (tham khảo)".
- [ ] Bước 4: viết `docs/decision_memo.md` nửa trang theo khung 10.3: Bối cảnh (mục tiêu, năng lực review 5%) → Phương pháp (nhãn, feature, mô hình đã so) → Kết quả (AP, gain tại 5%, chi phí) → Khuyến nghị (mô hình, ngưỡng, quy tắc vượt năng lực) → Rủi ro (synthetic, lệch miền, drift, chi phí chưa chắc).
- [ ] Bước 5: viết `docs/pilot_design.md`:
  - Giai đoạn 0: 4 tuần shadow mode, mô hình chấm điểm nhưng không chặn, so với luật hiện tại.
  - Giai đoạn 1: A/B ngẫu nhiên theo tài khoản khách (không theo giao dịch, để mỗi khách có trải nghiệm nhất quán), 50/50 giữa chính sách mới và luật cũ, cùng số analyst.
  - Primary metric: tổn thất ròng trên 1.000 giao dịch, đo sau 30 ngày để đủ nhãn chargeback. Guardrail: FPR chặn ≤ 1%, review ≤ 5%, thời gian chờ p95 ≤ 4 giờ, tỷ lệ khiếu nại không tăng.
  - H0: tổn thất ròng hai nhóm bằng nhau; α = 0,05, power 80%, MDE − 20%; ước tính cỡ mẫu bằng `statsmodels.stats.power` cho guardrail FPR, ghi giả định độ lệch chuẩn.
  - Tiêu chí mở rộng: primary cải thiện có ý nghĩa và không guardrail nào bị vi phạm.

**Hoàn thành khi:** báo cáo mô hình có confusion matrix, gain chart, metric tại ngưỡng; memo và pilot có trong báo cáo và slide.

## Giai đoạn 3a: dữ liệu synthetic và ablation

Hai việc này trả lời câu hỏi khó nhất khi bảo vệ: "mô hình giỏi thật hay chỉ học lại giả định của nhóm và shortcut của PaySim?". Cần huấn luyện lại, nên chạy trên Kaggle.

### Việc 10: Sửa dữ liệu synthetic và kiểm tra leakage tổ hợp (DE, 1–2 ngày)

**Vấn đề:** `src/data/generate_synthetic.py` bốc phân phối cho từng cột dựa trên isFraud, mỗi dòng độc lập. Mô phỏng lại bộ sinh cho thấy chỉ riêng cột synthetic đạt ROC-AUC 0,889, bắt 68% fraud trong top 5%; lift 11,69× của "new device × mismatch" chỉ là tích hai tham số. `is_new_device`, `prior_tx_count_24h`, `time_since_last_tx_hours` là số ngẫu nhiên, không khớp với `device_id` và lịch sử thật.

**Phần tối thiểu (bắt buộc):**

- [ ] Bước 1: thêm kiểm tra leakage tổ hợp vào cuối `generate_enriched_dataset()`, ghi vào `reports/synthetic_generation_summary.json`:

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
syn_cols = ["account_age_days", "is_new_device", "shipping_billing_mismatch",
            "ip_to_billing_distance_km", "failed_payment_attempts_24h",
            "prior_tx_count_24h", "time_since_last_tx_hours",
            "browser_family", "channel", "billing_country", "shipping_country", "ip_country"]
X = sample_df[syn_cols].copy()
for c in ["browser_family", "channel", "billing_country", "shipping_country", "ip_country"]:
    X[c] = X[c].astype("category").cat.codes
# chia theo step để không lẫn train/test
tr = sample_df["step"] <= 340
m = HistGradientBoostingClassifier(max_iter=300, random_state=seed).fit(X[tr], y_sample[tr])
p = m.predict_proba(X[~tr])[:, 1]
summary["synthetic_only_multivariate"] = {
    "roc_auc": roc_auc_score(y_sample[~tr], p),
    "ap_on_sample": average_precision_score(y_sample[~tr], p)}
```

- [ ] Bước 2: sửa README và data dictionary: "anti-leakage kiểm tra 9 trường số từng cái một" (không phải 15) và báo kết quả tổ hợp. Sửa mục "Temporal Consistency" cho đúng với cách sinh thật.
- [ ] Bước 3: thêm sheet `Synthetic_Parameters` vào `docs/data_dictionary.xlsx`: tham số | giá trị hợp lệ | giá trị fraud | nguồn tham khảo hoặc "giả định của nhóm" | lý do. Với mỗi tham số lớn (14% vs 34–62% thiết bị mới, 6% vs 26% thiết bị dùng chung, 8% vs 35% IP khác quốc gia…), tìm một báo cáo ngành (các báo cáo fraud công khai của cổng thanh toán hoặc tổ chức thẻ) để dẫn, không tìm được thì ghi rõ là giả định.
- [ ] Bước 4: trong `final_report.tex` (mục 5 và playbook), gắn nhãn "theo giả định synthetic" cho các luật Tier 2b, Tier 3 và các lift 11,69×, 32,98×, 122,12×; viết rõ đây là stress test cho hệ thống, không phải phát hiện từ dữ liệu.

**Phần nâng cao (nên làm nếu còn 1 ngày):** sinh theo thực thể để các cột nhất quán với nhau.

- [ ] Bước 5: vì `nameOrig` gần như không lặp (0,29%), tạo tầng tài khoản nền tảng `customer_id`: gán khoảng 500.000 khách, mỗi khách 5–30 giao dịch theo thời gian. Mỗi khách có `account_created_step`, 1–3 thiết bị quen, quốc gia billing cố định.
- [ ] Bước 6: tính các cột từ lịch sử thay vì bốc thăm:

```python
df = df.sort_values(["customer_id", "step"])
g = df.groupby("customer_id")
df["account_age_days"] = (df["step"] - df["account_created_step"]) / 24
df["time_since_last_tx_hours"] = g["step"].diff()          # NaN = giao dịch đầu tiên
df["is_new_device"] = (~df.duplicated(["customer_id", "device_id"])).astype("int8")
# số giao dịch trong 24 step trước (không tính hiện tại)
df["prior_tx_count_24h"] = (g["step"].transform(
    lambda s: s.searchsorted(s, side="left") - s.searchsorted(s - 24, side="left")))
```

- [ ] Bước 7: để nhãn ảnh hưởng tới hành vi thay vì tới từng cột: giao dịch fraud kiểu ATO dùng thiết bị ngoài danh sách quen; kiểu velocity chèn thêm các lần thử thất bại trước đó vào bảng `failed_attempts`; các cột sau đó tính ra từ sự kiện.
- [ ] Bước 8: chạy lại kiểm tra tổ hợp ở bước 1 và so với bản cũ (0,889).

**Hoàn thành khi:** summary JSON có AUC/AP tổ hợp; dictionary và báo cáo không còn câu khẳng định sai; mọi tham số có nguồn hoặc nhãn giả định.

### Việc 11: Bảng ablation (MLM, 1 ngày, sau việc 10)

**Vấn đề:** top SHAP của XGBoost là `oldbalanceOrg` (2,39), `is_high_risk_type` (1,70), `amount` (1,20): mô hình có thể đang xấp xỉ lại shortcut amount = oldbalanceOrg đã bị loại. Chưa có số nào cho biết synthetic đóng góp bao nhiêu.

- [ ] Bước 1: tạo `src/models/ablation.py`, dùng LightGBM tham số cố định (giống Module 4) để chạy nhanh, cùng split train/val/test:

```python
PAYSIM = ["amount", "oldbalanceOrg", "oldbalanceDest", "type", "is_high_risk_type",
          "is_zero_oldbalance_org", "is_zero_oldbalance_dest", "is_zero_amount",
          "is_extreme_amount", "is_merchant_dest", "dest_hist_tx_count",
          "dest_hist_amount_mean", "dest_is_new_counterparty", "tx_hour_of_day",
          "hour_sin", "hour_cos"]
BALANCE = ["oldbalanceOrg", "oldbalanceDest", "is_zero_oldbalance_org", "is_zero_oldbalance_dest"]
SYNTH = [c for c in ALL_FEATURES if c not in PAYSIM]
CONFIGS = {
    "A_paysim_only": PAYSIM,
    "B_synthetic_only": SYNTH,
    "C_full": ALL_FEATURES,
    "D_full_no_balance": [c for c in ALL_FEATURES if c not in BALANCE],
    "E_paysim_no_balance": [c for c in PAYSIM if c not in BALANCE],
}
for name, cols in CONFIGS.items():
    model = LGBMClassifier(**FIXED_PARAMS).fit(X_train[cols], y_train)
    p_val, p_test = model.predict_proba(X_val[cols])[:, 1], model.predict_proba(X_test[cols])[:, 1]
    pol = optimize_dual_thresholds(y_val, p_val, amt_val)          # ngưỡng chọn trên val
    test_pol = evaluate_policy(y_test, p_test, amt_test, pol["tau_review"], pol["tau_block"])
    rows.append({"config": name, "n_features": len(cols),
                 "test_ap": average_precision_score(y_test, p_test),
                 "recall_at_5pct": recall_at_depth(y_test, p_test, 0.05),
                 "test_cost": test_pol["total_cost_usd"],
                 "review_rate": test_pol["review_rate"]})
```

Ghi chú: các feature velocity theo `device_id` xếp vào nhóm synthetic vì `device_id` là cột tự sinh. Nên dùng xác suất đã hiệu chỉnh khi so chi phí; nếu thiếu thời gian thì chỉ so AP và recall@5%.

- [ ] Bước 2: ghi `reports/ablation_summary.json` và bảng trong `docs/modeling_report.md`. Thêm SHAP top-10 cho cấu hình D để xem mô hình dựa vào gì khi không có số dư.
- [ ] Bước 3: viết 3–4 câu diễn giải vào Limitations, theo dạng: "PaySim-only đạt AP = x; thêm synthetic tăng lên y; bỏ nhóm số dư giảm còn z. Phần tăng từ synthetic phản ánh giả định của bộ sinh." Đưa bảng vào slide.

**Hoàn thành khi:** có bảng 5 cấu hình với AP, recall@5%, chi phí; báo cáo nói rõ hiệu năng đến từ đâu.

## Giai đoạn 3b: chọn mô hình, chi phí, monitoring

Ba việc này làm cho phần đánh giá và giám sát nhất quán với mục tiêu chi phí mà đề nhấn mạnh (Module 5 và 7).

### Việc 12: Chọn champion theo chi phí và báo metric đúng cách (MLE, nửa ngày)

**Vấn đề:** `src/models/evaluate_and_explain.py` chọn GBDT theo AP val trước (XGBoost 0,9334 > LightGBM 0,9297) rồi mới so chi phí giữa XGBoost, DL, blend. LightGBM rẻ hơn cả val (134.653 vs 144.857 USD) lẫn test (104.033 vs 132.594 USD) nhưng bị loại. Hybrid có review OOT 5,32% vượt 5%. AP được so giữa test và OOT dù tỷ lệ fraud khác 10 lần.

- [ ] Bước 1: sửa đoạn chọn champion (khoảng dòng 308) thành: xét mọi ứng viên, lọc theo guardrail trên val, rồi chọn chi phí val thấp nhất:

```python
cfg = COST_CONFIG
eligible = [r for r in benchmark_rows
            if r["val_policy"]["review_rate"] <= cfg.max_review_rate
            and r["val_policy"]["auto_block_fpr"] <= cfg.target_max_fpr]
champion_row = min(eligible, key=lambda r: (r["val_policy"]["total_cost_usd"],
                                            -r["val_metrics"]["auc_pr"]))
# Kiểm tra thêm trên OOT, chỉ để cảnh báo (không dùng để chọn):
for r in benchmark_rows:
    r["oot_guardrail_ok"] = r["oot_policy"]["review_rate"] <= cfg.max_review_rate
```

- [ ] Bước 2: nếu champion mới là LightGBM, cập nhật phần serving: lưu `artifacts/lgbm.joblib` (hiện chưa commit), thêm `"lgbm"` vào `Literal` của `model_name` trong `app/api/schemas.py`, nạp model trong `app/api/predictor.py` (TreeSHAP chạy được với LightGBM), đổi mặc định UI. Nếu nhóm vẫn muốn giữ XGBoost, ghi rõ tiêu chí và lý do (ví dụ AP cao hơn, OOT ổn định hơn) trong báo cáo.
- [ ] Bước 3: bảng so sánh mô hình trong `docs/modeling_report.md` thêm cột: chi phí val, chi phí test, review rate val/test/OOT, FPR chặn, "đạt guardrail OOT". Ghi chú Hybrid vượt 5% ở OOT.
- [ ] Bước 4: mọi bảng có AP của nhiều tập thêm cột tỷ lệ fraud của tập đó và cột "AP / tỷ lệ fraud"; bỏ câu so sánh trực tiếp AP test với OOT.
- [ ] Bước 5: ghi rõ trong báo cáo rằng val được dùng cho early stopping, chọn chiến lược, calibration, blend và ngưỡng; test chỉ dùng một lần sau khi chốt.

**Hoàn thành khi:** code chọn champion theo đúng tiêu chí ghi trong báo cáo; API phục vụ đúng champion đó.

### Việc 13: Phân tích độ nhạy chi phí (MLE, nửa ngày)

**Vấn đề:** phí review 4 USD quá nhỏ so với fraud trung bình 1,47 triệu, nên bộ tối ưu đẩy τ\_review xuống 0,000079 và lấp hàng đợi gần trần (232 lượt review mới gặp 1 fraud). Policy giả định analyst bắt đúng 100%. Con số "tránh được 1,16 tỷ USD" là kết quả mô phỏng. Slide 10.3 yêu cầu thử ±40% chi phí FN.

- [ ] Bước 1: thêm tham số vào `evaluate_policy()` trong `src/models/metrics_and_cost.py`:

```python
def evaluate_policy(y_true, cal_prob, amounts, tau_review, tau_block,
                    cost_cfg=COST_CONFIG, analyst_catch_rate=1.0, fn_multiplier=1.0):
    ...
    # fraud vào review nhưng analyst bỏ lọt vẫn gây tổn thất
    review_miss_cost = (1 - analyst_catch_rate) * float(
        (amounts[tp_review_mask] + cost_cfg.chargeback_fee_usd).sum())
    missed_fraud_cost = fn_multiplier * (float((amounts[fn_mask] + cost_cfg.chargeback_fee_usd).sum())
                                         + review_miss_cost)
```

- [ ] Bước 2: tạo `src/models/cost_sensitivity.py` chạy lưới kịch bản cho champion: `review_cost ∈ {4, 10}`, `false_decline_cost ∈ {15, 50}`, `analyst_catch_rate ∈ {0,8; 0,9; 1,0}`, `fn_multiplier ∈ {0,6; 1,0; 1,4}`. Mỗi kịch bản: tối ưu lại ngưỡng trên val, đánh giá trên test; ghi τ\_review, τ\_block, review rate, catch rate, chi phí.
- [ ] Bước 3: kịch bản tuỳ chọn "quy mô thương mại điện tử": chia amount cho 1.000 (hoặc cắt trần 5.000) rồi chạy lại, để thấy ngưỡng thay đổi thế nào khi giá trị đơn hàng thực tế hơn.
- [ ] Bước 4: xuất `reports/cost_sensitivity.json` và heatmap `reports/figures/m5_07_cost_sensitivity.png`; viết kết luận: ngưỡng nào ổn định, ngưỡng nào nhạy với giả định.
- [ ] Bước 5: trong README, báo cáo, slide đổi cách gọi con số 1,16 tỷ thành "chênh lệch chi phí ước tính trong mô phỏng PaySim, với giả định analyst bắt đúng 100%"; báo riêng số vụ và số tiền.

**Hoàn thành khi:** có bảng và hình độ nhạy; khuyến nghị ngưỡng có nói rõ nó đứng vững trong khoảng giả định nào.

### Việc 14: Monitoring trên tập OOT thật (OPS, 1 ngày)

**Vấn đề:** `src/monitoring/simulate_production.py` là bộ sinh thứ hai, tự tạo drift rồi tự phát hiện; tỷ lệ fraud "steady" 0,3–0,6% cao gấp 4–7 lần train. Repo có sẵn 575.590 giao dịch OOT thật (step 401–743, tỷ lệ fraud tăng 7,2×) mà báo cáo EDA đã hứa dùng cho Module 7 nhưng chưa dùng.

- [ ] Bước 1: tạo `src/monitoring/run_oot_monitoring.py`. Reference = mẫu 200.000 dòng của val (step 281–340) đã chấm điểm. Luồng production = `oot_drift_stream_features.parquet`, chia cửa sổ 24 step (khoảng 14 cửa sổ).
- [ ] Bước 2: mỗi cửa sổ tính: PSI từng feature trong `MONITORED_FEATURES`, PSI của điểm, review rate và FPR chặn tại ngưỡng champion, AP và recall. Mô phỏng nhãn đến trễ: hiệu năng của cửa sổ k chỉ được tính và xét trigger ở cửa sổ k+1. Gọi lại `evaluate_window_triggers()` có sẵn trong `triggers.py`.
- [ ] Bước 3: thêm quy tắc khi vượt năng lực: nếu số giao dịch cần review > 5% cửa sổ, chỉ đưa top theo `p × amount` vào review, phần còn lại chuyển sang "STEP\_UP\_OTP". Báo số fraud bị đẩy sang OTP ở mỗi cửa sổ.
- [ ] Bước 4: tạo 2 báo cáo Evidently (reference vs 3 cửa sổ đầu; reference vs 3 cửa sổ cuối), lưu `reports/monitoring/oot_*.html`; hình timeline PSI, review rate, AP theo cửa sổ.
- [ ] Bước 5: viết lại `docs/monitoring_report.md`: phần chính là kết quả trên OOT thật; phần mô phỏng cũ chuyển thành phụ lục "stress test", đổi tên kịch bản W06–W08 thành "prior + covariate shift" vì bộ sinh đổi cả đầu vào.
- [ ] Bước 6: ghi rõ trong báo cáo: retrain chưa tự động; khi trigger bật, quy trình là (1) xác định biến nào đổi, (2) kiểm tra hàng đợi, (3) chờ đủ nhãn, (4) hiệu chỉnh lại hoặc retrain. Nêu cách ước lượng fraud bị bỏ sót: lấy mẫu ngẫu nhiên 1% giao dịch đã duyệt để kiểm tra.

**Hoàn thành khi:** monitoring chính chạy trên dữ liệu OOT thật, có báo cáo Evidently và bảng trigger theo cửa sổ.

## Giai đoạn 4: hoàn thiện sản phẩm và bổ sung theo slide

Nhóm việc này làm sản phẩm chạy đúng, đáng tin, và bù các nội dung slide Chương 5 và 7 còn thiếu.

### Việc 15: Kiểm tra API khớp với offline, thêm test (MLE, 1 ngày)

**Vấn đề:** chưa có test nào chứng minh API cho cùng điểm với pipeline offline. API coi "không có lịch sử" giống "lịch sử bằng 0". UI hiển thị SHAP như "lý do" mà không ghi chú. Chỉ có 6 test, chưa đo độ trễ.

- [ ] Bước 1: chọn cố định 20 giao dịch từ test (10 fraud, 10 bình thường, có cả TRANSFER và CASH\_OUT), lưu `tests/fixtures/golden_20.parquet` kèm điểm offline đã hiệu chỉnh.
- [ ] Bước 2: viết `tests/test_api_consistency.py`:

```python
from fastapi.testclient import TestClient
import pandas as pd, numpy as np
from app.api.main import app

client = TestClient(app)

def test_api_matches_offline():
    df = pd.read_parquet("tests/fixtures/golden_20.parquet")
    for _, row in df.iterrows():
        payload = row[RAW_INPUT_COLS].to_dict()
        r = client.post("/predict", json=payload)
        assert r.status_code == 200
        assert np.isclose(r.json()["fraud_probability"], row["offline_prob"], atol=1e-6)
        assert r.json()["decision"] == row["offline_decision"]
```

- [ ] Bước 3: trong `app/api/predictor.py`, khi không có lịch sử của tài khoản/thiết bị thì đặt feature velocity là `NaN` (giống lúc train), không đặt 0. Thêm trường `history_available: bool` vào response.
- [ ] Bước 4: thêm test cho: input thiếu trường (422), amount âm (422), type không hợp lệ, ngưỡng biên (p đúng bằng τ\_block), cấu hình đọc từ biến môi trường.
- [ ] Bước 5: đo độ trễ: gửi 500 request, ghi p50 và p95 vào `reports/latency.json` và README.
- [ ] Bước 6: trên Streamlit, đổi tiêu đề phần SHAP thành "Yếu tố đóng góp vào điểm của mô hình (không phải nguyên nhân)".
- [ ] Bước 7: thêm GitHub Actions `.github/workflows/test.yml` chạy `pytest` mỗi lần push.

**Hoàn thành khi:** `pytest` có ít nhất 15 test và đều qua; test khớp offline qua; README có số p50/p95.

### Việc 16: Lịch sử commit theo thành viên (cả nhóm, xuyên suốt)

**Vấn đề:** repo chỉ có 1 commit "first", không thể hiện đóng góp của từng người, trong khi đề chấm phần làm việc nhóm.

- [ ] Bước 1: mỗi việc trong bảng tổng quan làm trên nhánh riêng `fix/<số>-<mô-tả>`, người phụ trách tự commit bằng tài khoản GitHub của mình.
- [ ] Bước 2: mở Pull Request cho mỗi việc, mô tả: vấn đề, thay đổi, cách kiểm tra. Ít nhất 1 người khác review rồi mới merge.
- [ ] Bước 3: commit message theo dạng `fix(12): chọn champion theo chi phí val`.
- [ ] Bước 4: cuối dự án, thêm mục "Phân công" trong README: bảng thành viên, việc phụ trách, link PR.

**Hoàn thành khi:** mỗi thành viên có commit và PR của riêng mình; README có bảng phân công.

### Việc 19: Phân tích RFM theo thiết bị/người nhận (DA, nửa ngày)

**Vấn đề:** Chương 5 dạy RFM nhưng dự án chưa dùng. PaySim không có khách hàng lặp lại rõ ràng (`nameOrig` gần như duy nhất), nên làm RFM theo `device_id` hoặc `nameDest`.

- [ ] Bước 1: tạo `notebooks/09_rfm.ipynb`, tính trên train:

```python
ref_step = train["step"].max() + 1
rfm = (train.groupby("nameDest")
       .agg(R=("step", lambda s: ref_step - s.max()),
            F=("step", "size"),
            M=("amount", "sum"),
            fraud_rate=("isFraud", "mean")))
for c, asc in [("R", False), ("F", True), ("M", True)]:
    rfm[c + "_score"] = pd.qcut(rfm[c].rank(method="first", ascending=asc), 5, labels=[1,2,3,4,5]).astype(int)
rfm["segment"] = rfm["R_score"].astype(str) + rfm["F_score"].astype(str) + rfm["M_score"].astype(str)
```

- [ ] Bước 2: bảng tỷ lệ fraud theo nhóm RFM (ví dụ nhóm F=1 và M=5: tài khoản nhận mới, nhận tiền lớn).
- [ ] Bước 3: nếu có nhóm khác biệt rõ, thử thêm `F_score`, `M_score` của `nameDest` làm feature (tính chỉ từ quá khứ để tránh rò rỉ) và so AP val trước/sau.
- [ ] Bước 4: viết 1 trang trong báo cáo: phân khúc nào rủi ro, gợi ý hành động (ví dụ siết review với người nhận mới nhận tiền lớn).

**Hoàn thành khi:** có bảng RFM, bảng fraud theo phân khúc, và 1 kết luận dùng được.

### Việc 20: Trang kiến trúc dữ liệu bronze/silver/gold (DE, nửa ngày)

**Vấn đề:** Chương 7 (DWH, data lake) chưa được nhắc trong dự án, dù pipeline đã có các tầng tương đương.

- [ ] Bước 1: tạo `docs/data_architecture.md`, ánh xạ thư mục hiện có:

| Tầng | Nội dung | File trong repo |
| --- | --- | --- |
| Bronze | Dữ liệu thô PaySim, chưa sửa | `data/raw/` |
| Silver | Đã làm sạch, thêm cột synthetic, kiểm tra chất lượng | `data/processed/*_clean.parquet` |
| Gold | Bảng feature theo split, sẵn sàng train/serve | `data/processed/*_features.parquet` |
| Serving | Log dự đoán của API | SQLite `predictions.db` |

- [ ] Bước 2: vẽ sơ đồ Mermaid luồng dữ liệu từ nguồn đến dashboard.
- [ ] Bước 3: thiết kế mô hình sao (star schema) cho kho phân tích: bảng sự kiện `fact_transaction` (step, amount, score, decision, isFraud) và các bảng chiều `dim_time`, `dim_type`, `dim_device`, `dim_account`. Ghi kiểu dữ liệu và khóa.
- [ ] Bước 4: viết 1 đoạn: nếu chạy thật, tầng nào lưu ở đâu (data lake cho bronze, warehouse cho gold), tần suất cập nhật, ai được truy cập.

**Hoàn thành khi:** có trang kiến trúc, sơ đồ luồng và star schema, được dẫn link từ README.

## Checklist trước khi nộp

Cả nhóm rà lại danh sách này cùng nhau trước hạn nộp 1 ngày.

**Sản phẩm nộp**

- [ ] Link chạy thật (Streamlit/API) mở được từ máy khác, ghi ở đầu README.
- [ ] Báo cáo PDF đúng đề tài Fraud Detection, đủ 8 module; đã xoá PDF "News Sentiment" của nhóm khác khỏi repo.
- [ ] Slide thuyết trình (PPTX) khớp số liệu với báo cáo.
- [ ] Notebook có output đã chạy, chạy lại từ đầu không lỗi.
- [ ] `python run_pipeline.py` chạy từ máy sạch theo README (requirements đủ, không đường dẫn cứng, không bắt buộc CUDA).

**Nội dung BA**

- [ ] Có cây KPI, ánh xạ CRISP-DM, câu hỏi EDA gắn với KPI và finding log.
- [ ] Có scorecard chất lượng dữ liệu và audit log làm sạch.
- [ ] Có kiểm định giả thuyết, confusion matrix, lift/gain chart.
- [ ] Có decision memo và thiết kế pilot A/B.
- [ ] Có RFM và trang kiến trúc dữ liệu.

**Tính đúng đắn**

- [ ] Cột synthetic không còn sinh theo nhãn; có bảng ablation và kiểm tra rò rỉ đa biến.
- [ ] Champion chọn theo tiêu chí ghi trong báo cáo; API phục vụ đúng champion.
- [ ] Có phân tích độ nhạy chi phí; con số tiết kiệm được gọi đúng là ước tính mô phỏng.
- [ ] Monitoring chạy trên OOT thật.
- [ ] Mọi bảng AP có cột tỷ lệ fraud; không so AP giữa các tập khác prevalence.

**Làm việc nhóm**

- [ ] Mỗi thành viên có commit và PR; README có bảng phân công.
- [ ] Mọi con số trong báo cáo, slide, README trùng nhau (một người đọc chéo).
