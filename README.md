# Hệ thống Chấm điểm Tín dụng & Dự đoán Rủi ro Vỡ nợ theo chuẩn Ngân hàng
## (Credit Risk Scoring & Decision Engine — Basel II/III, XAI & MRM)
https://cham-diem-tin-dung.streamlit.app/
Dự án Machine Learning End-to-End được thiết kế theo quy trình thực chiến của Khối Quản trị Rủi ro tại ngân hàng thương mại hiện đại, bao gồm 6 giai đoạn từ làm sạch nghiệp vụ, tính IV/WoE, hiệu chỉnh xác suất PD (Probability Calibration), tối ưu ngưỡng cắt theo Tổn thất kỳ vọng (Expected Loss), chuyển đổi Thẻ điểm tín dụng (300–850), giải thích SHAP + Mã lý do từ chối (Adverse Action Reason Codes), giám sát PSI/Fairness đến ứng dụng web thẩm định tín dụng bằng Streamlit.

---

## 1. Cấu trúc dự án

```text
credit_risk_project/
├── 01_credit_risk_modeling.ipynb   # Notebook nghiên cứu đầy đủ 6 giai đoạn + biểu đồ
├── credit_risk_utils.py            # Module lõi (Feature Engineering, IV/WoE, Gini/KS, EL, Scorecard, LOS, SHAP, PSI, Fairness)
├── train_pipeline.py               # Script huấn luyện, tinh chỉnh, hiệu chỉnh PD & xuất model bundle
├── app.py                          # Ứng dụng web thẩm định tín dụng Streamlit (3 Tab)
├── requirements.txt                # Danh sách thư viện cần thiết
├── README.md                       # Tài liệu hướng dẫn cài đặt & vận hành
├── credit_risk_dataset.csv         # (Bạn tải từ Kaggle và đặt vào đây hoặc thư mục data/)
└── artifacts/                      # Tự động tạo khi chạy train_pipeline.py
    ├── credit_risk_bundle.joblib   # Gói mô hình hiệu chỉnh + cấu hình LOS + SHAP background + MRM
    └── model_summary.json          # Báo cáo tóm tắt hiệu năng & ngưỡng cắt
```

---

## 2. Tải dữ liệu Kaggle

Tải bộ dữ liệu **Credit Risk Dataset** (`credit_risk_dataset.csv`) từ Kaggle và đặt vào thư mục gốc dự án (`credit_risk_project/credit_risk_dataset.csv`) hoặc trong thư mục `data/credit_risk_dataset.csv`. Hệ thống sẽ tự động dò tìm file.

---

## 3. Hướng dẫn cài đặt và chạy trên VS Code (Local)

### Bước 1: Tạo môi trường ảo và cài thư viện
Mở Terminal trong VS Code tại thư mục `credit_risk_project/`:

```bash
# Windows (PowerShell / CMD)
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 2: Chạy pipeline huấn luyện & tạo gói mô hình (`joblib`)
```bash
python train_pipeline.py
```
*(Nếu file CSV nằm ở vị trí khác, chỉ định trực tiếp: `python train_pipeline.py --data-path "duong/dan/credit_risk_dataset.csv"`)*

### Bước 3: Mở ứng dụng web thẩm định tín dụng Streamlit
```bash
streamlit run app.py
```
Trình duyệt sẽ tự động mở tại `http://localhost:8501` với đầy đủ 3 tab: **Thẩm định hồ sơ cá nhân**, **Chấm điểm theo lô**, và **Dashboard Quản trị Danh mục & MRM**.

### Bước 4: Chạy Notebook nghiên cứu
Mở `01_credit_risk_modeling.ipynb` trong VS Code, chọn kernel `.venv`, rồi nhấn **Run All**.

---

## 4. Hướng dẫn chạy trên Google Colab

1. Tải toàn bộ thư mục dự án lên Google Drive (ví dụ `MyDrive/credit_risk_project/`) cùng với `credit_risk_dataset.csv`.
2. Mở `01_credit_risk_modeling.ipynb` bằng Google Colab.
3. Chạy cell đầu tiên để gắn Google Drive và cài thư viện:
```python
from google.colab import drive
drive.mount('/content/drive')

%cd /content/drive/MyDrive/credit_risk_project
!pip install -q -r requirements.txt
```
4. Chạy tuần tự các cell trong notebook, hoặc chạy nhanh pipeline huấn luyện:
```bash
!python train_pipeline.py --data-path /content/drive/MyDrive/credit_risk_project/credit_risk_dataset.csv
```
5. *(Tùy chọn)* Nếu muốn mở Streamlit trực tiếp từ Google Colab bằng `cloudflared` / `localtunnel`:
```bash
!npm install -g localtunnel
!streamlit run app.py & npx localtunnel --port 8501
```
