# Chấm điểm và giám sát rủi ro công nợ khách hàng doanh nghiệp

Ứng dụng Streamlit hỗ trợ bộ phận kế toán công nợ và tín dụng thương mại:

- **Chấm điểm khách hàng** bằng scorecard WOE + Logistic Regression để xếp hạng rủi ro và đề xuất hạn mức trả chậm.
- **Giám sát công nợ:** theo dõi dư nợ phải thu, nợ quá hạn, cơ cấu tuổi nợ và dòng tiền dự thu.
- **Nhắc nợ và cập nhật thanh toán**, xuất báo cáo Excel.

## Kết quả mô hình

Biến được tính trên hóa đơn năm 2022, nhãn xấu được xác định trên hóa đơn năm 2023. Kiểm định chéo phân tầng 5 fold × 5 lần; việc chia nhóm, tính WOE và chọn biến chỉ thực hiện trên phần train của từng fold.

| Mô hình | AUC | Gini | KS |
|---|---|---|---|
| **Logistic (WOE)** | **0,945 ± 0,046** | 0,89 | 0,86 |
| XGBoost (WOE) | 0,916 ± 0,058 | 0,83 | 0,83 |

| Hạng | Ngưỡng PD | Số KH | Tỷ lệ xấu thực tế |
|---|---|---|---|
| A | ≤ 2% | 68 | 0% |
| C | ≤ 20% | 2 | 0% |
| D | ≤ 60% | 16 | 31% |
| E | > 60% | 14 | 86% |

Không có khách hàng nào rơi vào hạng B.

## Phương pháp

**1. Biến ứng viên.** Có 11 biến, tính theo từng khách hàng: số ngày trễ trung bình và tối đa; tỷ lệ hóa đơn trễ hạn; tỷ trọng giá trị nợ trả trong 0–15, 16–30 và trên 30 ngày sau hạn; tỷ lệ hóa đơn tranh chấp; tỷ lệ hóa đơn điện tử; tổng giá trị hóa đơn; giá trị trung bình mỗi hóa đơn; số hóa đơn.

**2. Định nghĩa khách hàng xấu.** Trong năm đánh giá, khách hàng bị coi là xấu nếu có một trong ba dấu hiệu:
- trễ tối đa từ 35 ngày trở lên;
- từ 5% giá trị nợ trở lên bị trễ quá 30 ngày;
- trễ tối đa từ 20 ngày trở lên và từ 60% số hóa đơn trở lên bị trễ.

Kết quả: 17/100 khách hàng xấu.

**3. Chia nhóm** ([`src/binning.py`](src/binning.py)):
- Fine classing: chia mỗi biến thành 10 nhóm theo phân vị.
- Coarse classing: gộp dần các nhóm kề nhau đến khi mỗi nhóm có ít nhất 5% số khách hàng, tỷ lệ xấu đơn điệu theo biến và còn tối đa 4 nhóm.

**4. WOE và IV.** WOE = ln(% tốt / % xấu) của từng nhóm. IV = Σ (% tốt − % xấu) × WOE.

**5. Chọn biến.** Giữ các biến có IV > 0,3. Với các biến có tương quan WOE lớn hơn 0,7, chỉ giữ biến có IV cao nhất.

| Biến | IV | Nhóm (tỷ lệ xấu) |
|---|---|---|
| Số ngày trễ trung bình | 4,12 | ≤ 3,8 ngày (0%) · 3,8–5,3 (0%) · 5,3–10,8 (45%) · > 10,8 (80%) |
| Tỷ lệ hóa đơn tranh chấp | 0,91 | ≤ 11% (8%) · 11–38% (13%) · 38–67% (44%) · > 67% (50%) |

Các biến về mức độ trễ hạn (tỷ lệ hóa đơn trễ, tỷ trọng nợ trả trong 15 ngày, số ngày trễ tối đa) có IV từ 3,6 đến 3,8. Tuy nhiên chúng tương quan trên 0,7 với số ngày trễ trung bình, nên không được đưa vào mô hình.

**6. Scorecard.** 600 điểm ứng với odds tốt/xấu 50:1, PDO = 20. Bảng điểm chi tiết: [`reports/scorecard.csv`](reports/scorecard.csv).

## Dashboard

Dashboard có 4 chỉ tiêu: **Tổng phải thu · Nợ quá hạn · Dự thu 7 ngày · Số hóa đơn đang nợ**. Kèm theo đó là các biểu đồ:
- cơ cấu tuổi nợ (trong hạn / trễ 1–15 ngày / quá hạn trên 15 ngày);
- dòng tiền dự thu theo tuần;
- top 5 khách hàng có dư nợ lớn nhất.

<!-- ![Dashboard](docs/dashboard.png) -->

## Dữ liệu

Bộ dữ liệu mẫu công khai *Accounts Receivable* của IBM Watson Analytics, gồm 100 khách hàng và 2.466 hóa đơn (`data/Accounts_Receivable.csv`). File `data/data_raw.csv` là bản đã Việt hóa tên cột, giai đoạn 01/2022–12/2023.

## Chạy

```bash
pip install -r requirements.txt
streamlit run app.py
jupyter notebook notebooks/scorecard.ipynb      # huấn luyện lại mô hình
```

## Cấu trúc

```
├── app.py                       # ứng dụng Streamlit (5 phân hệ)
├── src/
│   ├── features.py              # biến hành vi và định nghĩa khách hàng xấu
│   └── binning.py               # chia nhóm, WOE, IV, chọn biến
├── notebooks/scorecard.ipynb    # xây dựng và kiểm định scorecard
├── models/
│   ├── scorecard_logistic.pkl
│   └── woe_config.json          # mốc chia nhóm và WOE, dùng chung cho notebook và app
├── data/
└── reports/                     # kết quả kiểm định, bảng điểm, biểu đồ
```
