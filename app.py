"""
Ứng dụng Web Thẩm định Tín dụng, Định giá theo Rủi ro & Stress Testing (Streamlit)
Chuẩn Quản trị Rủi ro Ngân hàng (Basel II/III, Probability Calibration, Scorecard 300–850,
Risk-Based Pricing, Stress Testing, XAI SHAP & MRM).

Gồm 5 Tab chuyên nghiệp:
  - Tab 1: Thẩm định Hồ sơ Cá nhân, Risk-Based Pricing & Tư vấn Vay Thực tế (VNĐ/USD + EMI + What-If + SHAP)
  - Tab 2: Chấm điểm Theo lô (Batch Scoring + Xuất CSV)
  - Tab 3: Sổ Quản lý Hồ sơ Đã Thẩm định (Lưu cục bộ CSV + Xuất Excel/CSV)
  - Tab 4: Stress Testing (Mô phỏng cú sốc vĩ mô: Lãi suất +2%, Thu nhập -15%, Downturn LGD)
  - Tab 5: Dashboard Quản trị Danh mục & Giám sát Mô hình (MRM: ROC/KS, Calibration, PSI, Fairness)

Chạy ứng dụng:
    streamlit run app.py
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from credit_risk_utils import (
    CreditDecisionEngine,
    FEATURE_LABELS_VI,
    RAW_CATEGORICAL_COLS,
    RAW_NUMERIC_COLS,
    extract_adverse_action_reasons,
    map_transformed_feature_to_base,
)

# =============================================================================
# CẤU HÌNH TRANG & TẢI MÔ HÌNH
# =============================================================================

st.set_page_config(
    page_title="Hệ thống Chấm điểm Tín dụng & Thẩm định Rủi ro (LOS)",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

def inject_banking_theme_css() -> None:
    """Nạp giao diện Light Mode chuẩn Ngân hàng Thương mại / Khối Quản trị Rủi ro."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }

        /* Nền sáng chuẩn Cổng thông tin Ngân hàng (Light Banking Canvas) */
        .stApp {
            background-color: #F4F7FB !important;
            color: #0F172A !important;
        }

        /* Ẩn footer mặc định & tối ưu khoảng cách khung chính */
        footer {visibility: hidden;}
        .block-container {
            padding-top: 1.4rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1320px;
        }

        /* Banner tiêu đề chuẩn Ngân hàng (Deep Navy + Gold Accent) */
        .bank-hero {
            background: linear-gradient(135deg, #0B1F3A 0%, #13325B 55%, #1B4578 100%);
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-radius: 16px;
            padding: 1.5rem 1.85rem;
            margin-bottom: 1.35rem;
            box-shadow: 0 10px 26px rgba(11, 31, 58, 0.16);
            color: #F8FAFC;
        }
        .bank-hero-badge {
            display: inline-block;
            background: rgba(245, 158, 11, 0.18);
            color: #FCD34D;
            border: 1px solid rgba(245, 158, 11, 0.5);
            border-radius: 999px;
            padding: 0.22rem 0.75rem;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.6rem;
        }
        .bank-hero h1 {
            margin: 0 0 0.4rem 0;
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
            line-height: 1.25;
        }
        .bank-hero-sub {
            margin: 0 0 0.9rem 0;
            font-size: 0.92rem;
            color: #E2E8F0;
            line-height: 1.5;
        }
        .bank-hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .bank-pill {
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.18);
            color: #F1F5F9;
            border-radius: 8px;
            padding: 0.28rem 0.68rem;
            font-size: 0.78rem;
            font-weight: 500;
        }
        .bank-pill strong {
            color: #FCD34D;
        }

        /* Tab điều hướng dạng viên thuốc nền trắng sắc nét */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: #FFFFFF;
            padding: 0.38rem;
            border-radius: 12px;
            border: 1px solid #E2E8F0;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 9px !important;
            padding: 0.52rem 0.98rem !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            color: #334155 !important;
            border: none !important;
            transition: all 0.18s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            background: #F1F5F9 !important;
            color: #0F172A !important;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #1D4ED8 0%, #1E3A8A 100%) !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 12px rgba(29, 78, 216, 0.28);
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Thẻ KPI Metric nền trắng tinh khiết, viền mảnh sang trọng */
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #1D4ED8;
            border-radius: 12px;
            padding: 0.9rem 1.05rem !important;
            box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.76rem !important;
            font-weight: 700 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #475569 !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.48rem !important;
            font-weight: 800 !important;
            color: #0F172A !important;
            font-variant-numeric: tabular-nums;
        }

        /* Khung Form nhập liệu nền trắng nổi bật trên nền xanh nhạt */
        [data-testid="stForm"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.35rem 1.45rem !important;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
        }

        /* Nút hành động chính (Primary CTA) */
        button[kind="primary"], .stFormSubmitButton button {
            background: linear-gradient(135deg, #1D4ED8 0%, #1E3A8A 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
            padding: 0.65rem 1.25rem !important;
            box-shadow: 0 6px 14px rgba(29, 78, 216, 0.24) !important;
            transition: transform 0.15s ease, box-shadow 0.15s ease !important;
        }
        button[kind="primary"]:hover, .stFormSubmitButton button:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 20px rgba(29, 78, 216, 0.36) !important;
        }

        /* Thẻ kết quả Quyết định 3 tầng (LOS Banner) độ tương phản cao cho Light Mode */
        .los-decision-card {
            border-radius: 14px;
            padding: 1.1rem 1.4rem;
            margin: 0.75rem 0 1rem 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
        }
        .los-approve {
            background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
            border: 1px solid #6EE7B7;
            border-left: 5px solid #059669;
            color: #064E3B;
        }
        .los-review {
            background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%);
            border: 1px solid #FCD34D;
            border-left: 5px solid #D97706;
            color: #78350F;
        }
        .los-reject {
            background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
            border: 1px solid #FCA5A5;
            border-left: 5px solid #DC2626;
            color: #7F1D1D;
        }
        .los-title {
            font-size: 1.1rem;
            font-weight: 800;
            margin: 0;
        }
        .los-meta {
            font-size: 0.88rem;
            margin: 0.22rem 0 0 0;
            opacity: 0.92;
        }
        .los-grade-badge {
            font-size: 0.92rem;
            font-weight: 800;
            padding: 0.42rem 0.95rem;
            border-radius: 999px;
            background: #0F294A;
            color: #FCD34D;
            border: 1px solid rgba(245, 158, 11, 0.55);
        }

        /* Sidebar nền trắng sạch sẽ, phân tách rõ với vùng làm việc */
        [data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E2E8F0;
        }
        .sidebar-brand {
            background: linear-gradient(135deg, #0B1F3A, #163A63);
            border: 1px solid rgba(245, 158, 11, 0.4);
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-bottom: 1rem;
            color: #F8FAFC;
            box-shadow: 0 6px 14px rgba(11, 31, 58, 0.14);
        }
        .sidebar-brand-title {
            font-size: 0.95rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 0;
        }
        .sidebar-brand-sub {
            font-size: 0.74rem;
            color: #FCD34D;
            margin: 0.15rem 0 0 0;
            font-weight: 600;
        }

        /* Bảng dữ liệu & Expander đồng bộ nền trắng */
        [data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


BUNDLE_CANDIDATES = [
    Path("artifacts/credit_risk_bundle.joblib"),
    Path(__file__).resolve().parent / "artifacts" / "credit_risk_bundle.joblib",
]
HISTORY_FILE = Path(__file__).resolve().parent / "artifacts" / "lich_su_tham_dinh.csv"
REQUIRED_INPUT_COLS = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS

HOME_OWNERSHIP_OPTIONS = {
    "RENT": "Đang thuê nhà (RENT)",
    "MORTGAGE": "Đang trả góp nhà (MORTGAGE)",
    "OWN": "Sở hữu nhà riêng (OWN)",
    "OTHER": "Ở cùng gia đình / Khác (OTHER)",
}

LOAN_INTENT_OPTIONS = {
    "PERSONAL": "Tiêu dùng cá nhân (PERSONAL)",
    "EDUCATION": "Giáo dục / Học tập (EDUCATION)",
    "MEDICAL": "Y tế / Chữa bệnh (MEDICAL)",
    "VENTURE": "Kinh doanh / Khởi nghiệp (VENTURE)",
    "HOMEIMPROVEMENT": "Mua sắm / Sửa chữa nhà ở (HOMEIMPROVEMENT)",
    "DEBTCONSOLIDATION": "Cơ cấu / Đảo nợ (DEBTCONSOLIDATION)",
}

LOAN_GRADE_OPTIONS = ["A", "B", "C", "D", "E", "F", "G"]

# Hệ số trần hạn mức tín chấp theo Hạng rủi ro nội bộ (số tháng thu nhập)
GRADE_INCOME_MULTIPLIER: Dict[str, float] = {
    "A": 12.0,
    "B": 10.0,
    "C": 6.0,
    "D": 3.0,
    "E": 0.0,
}


@st.cache_resource(show_spinner="Đang tải gói mô hình chấm điểm tín dụng...")
def load_model_bundle() -> Tuple[Dict[str, Any] | None, str]:
    for candidate in BUNDLE_CANDIDATES:
        if candidate.is_file():
            return joblib.load(candidate), str(candidate.resolve())
    return None, ""


@st.cache_resource(show_spinner=False)
def build_shap_explainer(_estimator: Any, _background: np.ndarray) -> Tuple[Any, str]:
    """Khởi tạo SHAP Explainer tương thích với cả mô hình cây và tuyến tính."""
    est_name = type(_estimator).__name__.lower()
    if any(k in est_name for k in ("lgbm", "xgb", "catboost", "forest", "tree", "gradientboosting")):
        return shap.TreeExplainer(_estimator), "tree"
    if "logistic" in est_name or "linear" in est_name:
        return shap.LinearExplainer(_estimator, _background), "linear"
    return shap.Explainer(_estimator.predict_proba, _background), "generic"


def compute_single_shap(
    bundle: Dict[str, Any],
    input_df: pd.DataFrame,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Tính giá trị SHAP cho 1 hồ sơ vay (lớp 1 = Vỡ nợ)."""
    fe = bundle["feature_engineer"]
    prep = bundle["preprocessor"]
    estimator = bundle["base_estimator"]
    background = bundle["shap_background"]

    x_transformed = prep.transform(fe.transform(input_df))
    explainer, kind = build_shap_explainer(estimator, background)

    if kind == "tree":
        raw_vals = explainer.shap_values(x_transformed)
        base_val = explainer.expected_value
        if isinstance(raw_vals, list):
            sv = np.asarray(raw_vals[1][0], dtype=float)
            bv = float(base_val[1]) if isinstance(base_val, (list, np.ndarray)) else float(base_val)
        elif np.ndim(raw_vals) == 3:
            sv = np.asarray(raw_vals[0, :, 1], dtype=float)
            bv = float(base_val[1]) if np.ndim(base_val) > 0 else float(base_val)
        else:
            sv = np.asarray(raw_vals[0], dtype=float)
            bv = float(base_val[0]) if np.ndim(base_val) > 0 else float(base_val)
    elif kind == "linear":
        raw_vals = explainer.shap_values(x_transformed)
        sv = np.asarray(raw_vals[0], dtype=float)
        bv = float(explainer.expected_value[0]) if np.ndim(explainer.expected_value) > 0 else float(explainer.expected_value)
    else:
        exp = explainer(x_transformed)
        if exp.values.ndim == 3:
            sv = np.asarray(exp.values[0, :, 1], dtype=float)
            bv = float(exp.base_values[0, 1])
        else:
            sv = np.asarray(exp.values[0], dtype=float)
            bv = float(exp.base_values[0])

    return sv, bv, x_transformed[0]


def calculate_emi(principal: float, annual_rate_pct: float, months: int) -> Tuple[float, float, float]:
    """Tính tiền trả góp đều hằng tháng (EMI), tổng tiền trả và tổng lãi."""
    r = (annual_rate_pct / 100.0) / 12.0
    if r <= 0:
        emi = principal / max(months, 1)
    else:
        emi = principal * (r * (1 + r) ** months) / ((1 + r) ** months - 1)
    total_payment = emi * months
    total_interest = total_payment - principal
    return float(emi), float(total_payment), float(total_interest)


def max_principal_from_emi(max_monthly_payment: float, annual_rate_pct: float, months: int) -> float:
    """Tính ngược số tiền vay gốc tối đa tương ứng với khả năng trả góp hằng tháng."""
    if max_monthly_payment <= 0:
        return 0.0
    r = (annual_rate_pct / 100.0) / 12.0
    if r <= 0:
        return float(max_monthly_payment * months)
    factor = ((1 + r) ** months - 1) / (r * (1 + r) ** months)
    return float(max_monthly_payment * factor)


def compute_risk_based_pricing(
    pd_prob: float,
    risk_grade: str,
    monthly_income: float,
    existing_monthly_debt: float,
    tenor_months: int,
    lgd: float = 0.45,
    cof_pct: float = 5.5,
    opex_pct: float = 1.5,
    target_margin_pct: float = 2.0,
    max_dti_ratio: float = 0.45,
) -> Dict[str, Any]:
    """
    Tính định giá khoản vay theo rủi ro (Risk-Based Pricing) chuẩn ngân hàng:
      Lãi suất đề xuất = COF + Opex + Target Margin + Expected Loss Spread (PD × LGD)
      Hạn mức tối đa   = min(Trần theo Hạng A–E, Trần theo khả năng trả nợ DTI 45%)
    """
    el_spread_pct = float(pd_prob) * float(lgd) * 100.0
    # Làm tròn đến 0.1% và giới hạn trần thực tế tại 28%/năm
    suggested_rate_pct = round(min(cof_pct + opex_pct + target_margin_pct + el_spread_pct, 28.0), 2)

    income_mult = GRADE_INCOME_MULTIPLIER.get(risk_grade, 0.0)
    limit_by_grade = monthly_income * income_mult

    available_emi = max(monthly_income * max_dti_ratio - existing_monthly_debt, 0.0)
    limit_by_dti = max_principal_from_emi(available_emi, suggested_rate_pct, tenor_months)

    recommended_max_limit = round(min(limit_by_grade, limit_by_dti), 1)

    if risk_grade in ("A", "B"):
        pricing_policy = "Đủ điều kiện cấp tín chấp ưu tiên theo bảng lãi suất phân hạng"
    elif risk_grade == "C":
        pricing_policy = "Áp dụng phụ phí rủi ro vùng xám; khuyến nghị bổ sung chứng từ thu nhập"
    elif risk_grade == "D":
        pricing_policy = "Hạn mức tín chấp hạn chế; khuyến nghị chuyển sang vay có Tài sản bảo đảm (TSBĐ)"
    else:
        pricing_policy = "Không khuyến nghị cấp tín chấp do phần bù rủi ro vượt khẩu vị ngân hàng"

    return {
        "cof_pct": cof_pct,
        "opex_pct": opex_pct,
        "target_margin_pct": target_margin_pct,
        "el_spread_pct": round(el_spread_pct, 2),
        "suggested_rate_pct": suggested_rate_pct,
        "income_multiplier": income_mult,
        "limit_by_grade": round(limit_by_grade, 1),
        "limit_by_dti": round(limit_by_dti, 1),
        "recommended_max_limit": recommended_max_limit,
        "pricing_policy": pricing_policy,
    }


def format_currency(amount: float, is_vnd: bool) -> str:
    """Định dạng tiền tệ sạch theo VNĐ (triệu đồng) hoặc USD."""
    if is_vnd:
        return f"{amount:,.1f} triệu VNĐ"
    return f"${amount:,.2f}"


def make_score_gauge(score: int, grade: str) -> go.Figure:
    """Biểu đồ đồng hồ Điểm tín dụng thang 300–850."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            title={"text": f"Điểm Tín Dụng (Hạng {grade})", "font": {"size": 18}},
            gauge={
                "axis": {"range": [300, 850], "tickwidth": 1},
                "bar": {"color": "#1E3A8A"},
                "steps": [
                    {"range": [300, 470], "color": "#FEE2E2"},
                    {"range": [470, 515], "color": "#FFEDD5"},
                    {"range": [515, 560], "color": "#FEF9C3"},
                    {"range": [560, 620], "color": "#DCFCE7"},
                    {"range": [620, 850], "color": "#BBF7D0"},
                ],
                "threshold": {
                    "line": {"color": "#DC2626", "width": 3},
                    "thickness": 0.75,
                    "value": 560,
                },
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=45, b=10), paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Be Vietnam Pro"))
    return fig


def save_application_history(record: Dict[str, Any]) -> None:
    """Lưu lịch sử hồ sơ đã thẩm định ra file CSV cục bộ."""
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([record])
    if HISTORY_FILE.is_file():
        old_df = pd.read_csv(HISTORY_FILE)
        combined = pd.concat([new_df, old_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(HISTORY_FILE, index=False, encoding="utf-8-sig")


def build_credit_memo_markdown(
    customer_name: str,
    res: Dict[str, Any],
    rbp: Dict[str, Any],
    emi: float,
    monthly_dti_pct: float,
    loan_display: str,
    income_display: str,
    tenor_months: int,
    int_rate: float,
    reasons: List[Dict[str, Any]],
    is_vnd: bool,
) -> str:
    """Tạo Phiếu Thẩm định Tín dụng chuẩn ngân hàng kèm đề xuất Risk-Based Pricing."""
    reason_lines = "\n".join(
        f"- **{r['reason_code']} ({r['feature_vi']})**: {r['description_vi']} (SHAP: {r['shap_impact']:+.4f})"
        for r in reasons
    )
    return f"""# PHIẾU THẨM ĐỊNH TÍN DỤNG & ĐỊNH GIÁ THEO RỦI RO (CREDIT MEMO)
- **Thời gian thẩm định:** {datetime.now().strftime('%d/%m/%Y %H:%M')}
- **Khách hàng / Mã hồ sơ:** {customer_name or 'Khách hàng cá nhân'}
- **Quyết định hệ thống (LOS):** **{res['tier']} — {res['decision']}**

## 1. Thông số Khoản vay & Năng lực Tài chính
- **Thu nhập:** {income_display}
- **Số tiền đề nghị vay:** {loan_display}
- **Kỳ hạn vay:** {tenor_months} tháng | **Lãi suất đang xét:** {int_rate:.2f}%/năm
- **Tiền trả góp dự kiến hằng tháng (EMI):** {format_currency(emi, is_vnd)}
- **Tỷ lệ nghĩa vụ trả nợ / thu nhập tháng (Monthly DTI):** {monthly_dti_pct:.1f}%

## 2. Kết quả Chấm điểm Rủi ro & Risk-Based Pricing (Basel II/III)
- **Xác suất vỡ nợ hiệu chỉnh (Calibrated PD):** {res['pd_pct']:.2f}%
- **Điểm tín dụng (Thang 300–850):** {res['credit_score']} điểm — **Hạng {res['risk_grade']}** ({res['risk_grade_desc']})
- **Tổn thất kỳ vọng (EL = PD × 45% × EAD):** {format_currency(res['expected_loss'], is_vnd)}
- **Lãi suất đề xuất theo rủi ro:** **{rbp['suggested_rate_pct']:.2f}%/năm** (COF {rbp['cof_pct']:.1f}% + Opex {rbp['opex_pct']:.1f}% + Margin {rbp['target_margin_pct']:.1f}% + EL Spread {rbp['el_spread_pct']:.2f}%)
- **Hạn mức vay tối đa khuyến nghị:** **{format_currency(rbp['recommended_max_limit'], is_vnd)}**
- **Khuyến nghị chính sách:** {rbp['pricing_policy']}

## 3. Top 3 Yếu tố Rủi ro Chính (Adverse Action Reason Codes - SHAP)
{reason_lines}
"""


@st.cache_data(show_spinner=False)
def load_default_stress_portfolio(n_samples: int = 500) -> Tuple[pd.DataFrame, str]:
    """
    Nạp danh mục mẫu cho Stress Testing:
    Ưu tiên lấy mẫu từ credit_risk_dataset.csv hoặc data/sample_credit_risk_dataset.csv;
    nếu triển khai trên Cloud không có CSV gốc thì tự tạo danh mục đại diện ổn định (500 hồ sơ).
    """
    base_dir = Path(__file__).resolve().parent
    for cand in [
        Path("credit_risk_dataset.csv"),
        base_dir / "credit_risk_dataset.csv",
        Path("data/sample_credit_risk_dataset.csv"),
        base_dir / "data" / "sample_credit_risk_dataset.csv",
    ]:
        if cand.is_file():
            df = pd.read_csv(cand).dropna(subset=["person_income", "loan_amnt"]).copy()
            df = df[(df["person_age"] >= 18) & (df["person_age"] <= 90)]
            if len(df) > n_samples:
                df = df.sample(n=n_samples, random_state=42)
            return df[REQUIRED_INPUT_COLS].reset_index(drop=True), cand.name

    # Danh mục đại diện cố định (random_state=42) cho môi trường Streamlit Cloud không upload CSV
    rng = np.random.default_rng(42)
    ages = np.clip(rng.normal(30, 7, n_samples).round().astype(int), 20, 65)
    incomes = np.clip(np.exp(rng.normal(10.85, 0.50, n_samples)).round(-2).astype(int), 15000, 300000)
    homes = rng.choice(["RENT", "MORTGAGE", "OWN", "OTHER"], size=n_samples, p=[0.48, 0.42, 0.09, 0.01])
    emps = np.clip(rng.exponential(4.5, n_samples).round(1), 0.0, np.maximum(ages - 18, 1))
    intents = rng.choice(
        ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"],
        size=n_samples,
    )
    grades = rng.choice(["A", "B", "C", "D", "E"], size=n_samples, p=[0.34, 0.33, 0.20, 0.10, 0.03])
    rate_map = {"A": 7.8, "B": 10.6, "C": 13.4, "D": 15.9, "E": 18.2}
    rates = np.clip([rate_map[g] + rng.normal(0, 0.8) for g in grades], 5.5, 23.0).round(2)
    loans = np.clip((rng.uniform(0.06, 0.42, n_samples) * incomes).round(-2).astype(int), 1500, 35000)
    lti = np.round(loans / np.maximum(incomes, 1), 2)
    defaults = np.where(np.isin(grades, ["D", "E"]), rng.choice(["Y", "N"], n_samples, p=[0.4, 0.6]), rng.choice(["Y", "N"], n_samples, p=[0.08, 0.92]))
    cred_hist = np.clip(((ages - 18) * rng.uniform(0.25, 0.8, n_samples)).round().astype(int), 2, 25)

    synth_df = pd.DataFrame(
        {
            "person_age": ages,
            "person_income": incomes,
            "person_home_ownership": homes,
            "person_emp_length": emps,
            "loan_intent": intents,
            "loan_grade": grades,
            "loan_amnt": loans,
            "loan_int_rate": rates,
            "loan_percent_income": lti,
            "cb_person_default_on_file": defaults,
            "cb_person_cred_hist_length": cred_hist,
        }
    )
    return synth_df, "Danh mục đại diện 500 hồ sơ (tích hợp sẵn)"


def make_sample_batch_csv() -> bytes:
    """Tạo file CSV mẫu chuẩn schema cho cán bộ tín dụng tải về thử nghiệm."""
    sample = pd.DataFrame(
        [
            {
                "person_age": 29,
                "person_income": 75000,
                "person_home_ownership": "MORTGAGE",
                "person_emp_length": 6.0,
                "loan_intent": "HOMEIMPROVEMENT",
                "loan_grade": "A",
                "loan_amnt": 10000,
                "loan_int_rate": 7.9,
                "loan_percent_income": 0.13,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 7,
            },
            {
                "person_age": 23,
                "person_income": 28000,
                "person_home_ownership": "RENT",
                "person_emp_length": 1.0,
                "loan_intent": "DEBTCONSOLIDATION",
                "loan_grade": "D",
                "loan_amnt": 12000,
                "loan_int_rate": 16.5,
                "loan_percent_income": 0.43,
                "cb_person_default_on_file": "Y",
                "cb_person_cred_hist_length": 2,
            },
            {
                "person_age": 38,
                "person_income": 54000,
                "person_home_ownership": "RENT",
                "person_emp_length": 4.0,
                "loan_intent": "MEDICAL",
                "loan_grade": "C",
                "loan_amnt": 11000,
                "loan_int_rate": 12.8,
                "loan_percent_income": 0.20,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 8,
            },
        ]
    )
    return sample.to_csv(index=False).encode("utf-8")


# =============================================================================
# GIAO DIỆN CHÍNH
# =============================================================================

inject_banking_theme_css()
bundle, bundle_path = load_model_bundle()

if bundle is None:
    st.error(
        "Chưa tìm thấy gói mô hình `artifacts/credit_risk_bundle.joblib`. "
        "Vui lòng chạy `python train_pipeline.py` trước khi khởi chạy ứng dụng web."
    )
    st.stop()

cfg = bundle["decision_engine_config"]
m_hero = bundle["test_metrics_optimal"]

st.markdown(
    f"""
    <div class="bank-hero">
        <div class="bank-hero-badge">KHỐI QUẢN TRỊ RỦI RO • BASEL II/III DECISION ENGINE</div>
        <h1>🏦 Hệ thống Chấm điểm Tín dụng &amp; Thẩm định Rủi ro Vỡ nợ</h1>
        <p class="bank-hero-sub">
            Nền tảng đánh giá xác suất vỡ nợ hiệu chỉnh (Calibrated PD), Thẻ điểm 300–850, Định giá theo rủi ro (Risk-Based Pricing),
            Stress Testing vĩ mô và Giải thích minh bạch SHAP.
        </p>
        <div class="bank-hero-pills">
            <span class="bank-pill">Mô hình: <strong>{bundle['best_model_name']}</strong></span>
            <span class="bank-pill">Hiệu chỉnh PD: <strong>{bundle['calibration_method'].upper()}</strong></span>
            <span class="bank-pill">ROC-AUC: <strong>{m_hero['ROC_AUC']:.4f}</strong></span>
            <span class="bank-pill">Gini: <strong>{m_hero['Gini']:.4f}</strong></span>
            <span class="bank-pill">Cut-off EL: <strong>{cfg['optimal_cutoff'] * 100:.1f}%</strong></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
engine = CreditDecisionEngine(
    optimal_cutoff=cfg["optimal_cutoff"],
    grey_zone_half_width=cfg["grey_zone_half_width"],
    lgd=cfg["lgd"],
    base_score=cfg["base_score"],
    base_odds=cfg["base_odds"],
    pdo=cfg["pdo"],
)

# Sidebar cấu hình tiền tệ, Risk-Based Pricing & Basel
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <p class="sidebar-brand-title">🏛️ CREDIT RISK LOS</p>
            <p class="sidebar-brand-sub">Basel II/III • XAI • MRM Console</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("🇻🇳 Tiền tệ & Thị trường")
    currency_mode = st.radio(
        "Đơn vị nhập liệu",
        options=["VNĐ (Triệu đồng — Thực tế Việt Nam)", "USD (Chuẩn dữ liệu Kaggle)"],
        index=0,
    )
    is_vnd = currency_mode.startswith("VNĐ")
    if is_vnd:
        vnd_per_usd_equiv = st.number_input(
            "Hệ số quy đổi sức mua (triệu VNĐ / 1.000 USD)",
            min_value=3.0,
            max_value=30.0,
            value=8.0,
            step=0.5,
            help="Chuẩn hóa thu nhập Việt Nam theo sức mua tương đương (PPP), mặc định 8 triệu VNĐ ~ 1.000 USD.",
        )
    else:
        vnd_per_usd_equiv = 1.0

    with st.expander("💰 Tham số Định giá theo Rủi ro (RBP)", expanded=False):
        cof_pct = st.number_input("Chi phí vốn COF (%/năm)", min_value=1.0, max_value=15.0, value=5.5, step=0.25)
        opex_pct = st.number_input("Chi phí vận hành Opex (%/năm)", min_value=0.5, max_value=5.0, value=1.5, step=0.25)
        target_margin_pct = st.number_input("Biên lợi nhuận mục tiêu (%/năm)", min_value=0.5, max_value=8.0, value=2.0, step=0.25)

    st.divider()
    st.header("⚙️ Cấu hình Hệ thống LOS")
    st.markdown(f"**Mô hình chính:** `{bundle['best_model_name']}`")
    st.markdown(f"**Hiệu chỉnh PD:** `{bundle['calibration_method'].upper()}`")
    st.metric("Ngưỡng tối ưu lợi nhuận (Cut-off)", f"{cfg['optimal_cutoff'] * 100:.1f}%")
    st.markdown(
        f"- **Tầng 1 (Auto-Approve):** PD < **{cfg['approve_cutoff'] * 100:.1f}%**\n"
        f"- **Tầng 2 (Manual Review):** **{cfg['approve_cutoff'] * 100:.1f}%** ≤ PD < **{cfg['reject_cutoff'] * 100:.1f}%**\n"
        f"- **Tầng 3 (Auto-Reject):** PD ≥ **{cfg['reject_cutoff'] * 100:.1f}%**\n"
        f"- **LGD chuẩn Basel:** **{cfg['lgd'] * 100:.0f}%**"
    )

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "👤 Tab 1: Thẩm định & Risk-Based Pricing",
        "📂 Tab 2: Chấm điểm Lô (CSV)",
        "🗂️ Tab 3: Sổ Hồ sơ",
        "⚡ Tab 4: Stress Testing (Basel)",
        "📊 Tab 5: Dashboard MRM",
    ]
)

# =============================================================================
# TAB 1: THẨM ĐỊNH HỒ SƠ CÁ NHÂN, RISK-BASED PRICING & WHAT-IF
# =============================================================================
with tab1:
    st.subheader("Nhập thông tin khách hàng & khoản vay đề nghị")
    with st.form("single_scoring_form"):
        c_top1, c_top2 = st.columns([2, 1])
        with c_top1:
            customer_name = st.text_input("Họ tên khách hàng / Mã hồ sơ (tùy chọn)", placeholder="Ví dụ: Nguyễn Văn A - HS2026-001")
        with c_top2:
            tenor_months = st.selectbox("Kỳ hạn vay dự kiến (tháng)", options=[6, 12, 18, 24, 36, 48, 60, 84, 120], index=4)

        c1, c2, c3 = st.columns(3)
        with c1:
            person_age = st.number_input("Độ tuổi khách hàng", min_value=18, max_value=90, value=28, step=1)
            if is_vnd:
                monthly_income_val = st.number_input(
                    "Thu nhập thực nhận hằng tháng (triệu VNĐ)",
                    min_value=3.0,
                    max_value=500.0,
                    value=22.0,
                    step=1.0,
                )
                annual_income_display_val = monthly_income_val * 12.0
                person_income_model = (annual_income_display_val / vnd_per_usd_equiv) * 1000.0
            else:
                person_income_model = st.number_input(
                    "Thu nhập hằng năm (USD)",
                    min_value=1000.0,
                    max_value=5000000.0,
                    value=55000.0,
                    step=1000.0,
                )
                monthly_income_val = person_income_model / 12.0
                annual_income_display_val = person_income_model

            person_emp_length = st.number_input("Thâm niên công tác (năm)", min_value=0.0, max_value=50.0, value=4.0, step=0.5)
            home_key = st.selectbox(
                "Tình trạng nhà ở",
                options=list(HOME_OWNERSHIP_OPTIONS.keys()),
                format_func=lambda k: HOME_OWNERSHIP_OPTIONS[k],
            )

        with c2:
            if is_vnd:
                loan_amnt_display_val = st.number_input(
                    "Số tiền muốn vay (triệu VNĐ)",
                    min_value=5.0,
                    max_value=5000.0,
                    value=120.0,
                    step=5.0,
                )
                loan_amnt_model = (loan_amnt_display_val / vnd_per_usd_equiv) * 1000.0
            else:
                loan_amnt_model = st.number_input(
                    "Số tiền đề nghị vay (USD)",
                    min_value=500.0,
                    max_value=500000.0,
                    value=12000.0,
                    step=500.0,
                )
                loan_amnt_display_val = loan_amnt_model

            loan_int_rate = st.number_input("Lãi suất đang xét (%/năm)", min_value=3.0, max_value=35.0, value=10.5, step=0.1)
            intent_key = st.selectbox(
                "Mục đích vay vốn",
                options=list(LOAN_INTENT_OPTIONS.keys()),
                format_func=lambda k: LOAN_INTENT_OPTIONS[k],
            )
            loan_grade = st.selectbox("Hạng khoản vay / Nhóm sản phẩm", options=LOAN_GRADE_OPTIONS, index=1)

        with c3:
            cb_default = st.selectbox(
                "Lịch sử nợ xấu tại CIC",
                options=["N", "Y"],
                format_func=lambda k: "Không có nợ xấu (CIC sạch - N)" if k == "N" else "Từng có nợ xấu / chậm trả (Y)",
            )
            cb_cred_hist = st.number_input("Số năm có lịch sử tín dụng (thẻ/vay)", min_value=0, max_value=45, value=4, step=1)
            existing_monthly_debt = st.number_input(
                "Nghĩa vụ trả nợ khác mỗi tháng " + ("(triệu VNĐ)" if is_vnd else "(USD)"),
                min_value=0.0,
                max_value=500.0 if is_vnd else 50000.0,
                value=0.0,
                step=0.5 if is_vnd else 100.0,
            )
            save_to_log = st.checkbox("Tự động lưu hồ sơ vào Sổ thẩm định (Tab 3)", value=True)

        submitted = st.form_submit_button("🔍 Chấm điểm, Định giá Lãi suất & Tính phương án trả nợ", type="primary", use_container_width=True)

    if submitted:
        if person_emp_length > (person_age - 15):
            st.warning(
                f"Cảnh báo nghiệp vụ: Thâm niên làm việc ({person_emp_length} năm) vượt quá giới hạn hợp lý theo độ tuổi ({person_age - 15} năm)."
            )

        loan_percent_income = float(np.clip(loan_amnt_model / max(person_income_model, 1.0), 0.01, 5.0))
        input_df = pd.DataFrame(
            [
                {
                    "person_age": person_age,
                    "person_income": person_income_model,
                    "person_home_ownership": home_key,
                    "person_emp_length": person_emp_length,
                    "loan_intent": intent_key,
                    "loan_grade": loan_grade,
                    "loan_amnt": loan_amnt_model,
                    "loan_int_rate": loan_int_rate,
                    "loan_percent_income": loan_percent_income,
                    "cb_person_default_on_file": cb_default,
                    "cb_person_cred_hist_length": cb_cred_hist,
                }
            ]
        )

        cal_model = bundle["calibrated_model"]
        pd_prob = float(cal_model.predict_proba(input_df)[0, 1])
        res = engine.evaluate_single(pd_prob=pd_prob, loan_amnt=loan_amnt_display_val, loan_int_rate=loan_int_rate)

        # Tính Risk-Based Pricing (Lãi suất & Hạn mức đề xuất theo Hạng A-E)
        rbp = compute_risk_based_pricing(
            pd_prob=pd_prob,
            risk_grade=res["risk_grade"],
            monthly_income=monthly_income_val,
            existing_monthly_debt=existing_monthly_debt,
            tenor_months=tenor_months,
            lgd=cfg["lgd"],
            cof_pct=cof_pct,
            opex_pct=opex_pct,
            target_margin_pct=target_margin_pct,
        )

        # Tính lịch trả góp thực tế (EMI) & áp lực dòng tiền
        emi, total_payment, total_interest = calculate_emi(loan_amnt_display_val, loan_int_rate, tenor_months)
        total_monthly_debt = emi + existing_monthly_debt
        monthly_dti_pct = (total_monthly_debt / max(monthly_income_val, 1e-6)) * 100.0

        # Quyết định 3 tầng dạng Executive LOS Card
        if res["decision_code"] == "AUTO_APPROVE":
            dec_cls, dec_icon = "los-approve", "✅"
        elif res["decision_code"] == "MANUAL_REVIEW":
            dec_cls, dec_icon = "los-review", "⚠️"
        else:
            dec_cls, dec_icon = "los-reject", "⛔"
        st.markdown(
            f"""
            <div class="los-decision-card {dec_cls}">
                <div>
                    <p class="los-title">{dec_icon} {res['tier']} — {res['decision']}</p>
                    <p class="los-meta">{res['risk_grade_desc']} • Ngưỡng duyệt tự động PD &lt; {cfg['approve_cutoff']*100:.1f}% | Từ chối PD ≥ {cfg['reject_cutoff']*100:.1f}%</p>
                </div>
                <div class="los-grade-badge">HẠNG {res['risk_grade']} • {res['credit_score']} ĐIỂM</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if monthly_dti_pct > 50.0:
            st.error(
                f"🚨 **Cảnh báo dòng tiền thực tế:** Tổng trả nợ hằng tháng ({format_currency(total_monthly_debt, is_vnd)}) "
                f"chiếm **{monthly_dti_pct:.1f}%** thu nhập tháng — vượt ngưỡng an toàn 50%."
            )
        elif monthly_dti_pct > 40.0:
            st.warning(f"⚠️ **Lưu ý dòng tiền:** Tổng trả nợ hằng tháng chiếm **{monthly_dti_pct:.1f}%** thu nhập tháng (vùng cận ngưỡng 40–50%).")

        # KPI chính
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Xác suất vỡ nợ (PD)", f"{res['pd_pct']:.2f}%")
        m2.metric("Điểm tín dụng", f"{res['credit_score']} / 850")
        m3.metric("Trả góp/tháng (EMI)", format_currency(emi, is_vnd))
        m4.metric("DTI hàng tháng", f"{monthly_dti_pct:.1f}%")
        m5.metric("Tổn thất kỳ vọng (EL)", format_currency(res["expected_loss"], is_vnd))

        # Khối Risk-Based Pricing (Định giá lãi suất & Hạn mức tối đa theo hạng A–E)
        st.markdown("#### 💎 Đề xuất Định giá theo Rủi ro (Risk-Based Pricing — Chuẩn Ngân hàng)")
        r1, r2, r3, r4 = st.columns(4)
        rate_delta = round(rbp["suggested_rate_pct"] - loan_int_rate, 2)
        r1.metric(
            "Lãi suất đề xuất (RBP)",
            f"{rbp['suggested_rate_pct']:.2f}%/năm",
            delta=f"{rate_delta:+.2f}% so với mức nhập",
            delta_color="inverse",
        )
        r2.metric(
            "Phần bù rủi ro (PD × LGD)",
            f"+{rbp['el_spread_pct']:.2f}%",
            help=f"Cấu phần lãi suất = COF ({rbp['cof_pct']}%) + Opex ({rbp['opex_pct']}%) + Margin ({rbp['target_margin_pct']}%) + Phần bù rủi ro ({rbp['el_spread_pct']}%)",
        )
        r3.metric(
            f"Trần hạn mức Hạng {res['risk_grade']}",
            format_currency(rbp["limit_by_grade"], is_vnd),
            help=f"Hệ số {rbp['income_multiplier']:.0f}× thu nhập tháng",
        )
        r4.metric(
            "Hạn mức tối đa khuyến nghị",
            format_currency(rbp["recommended_max_limit"], is_vnd),
            help="Lấy mức nhỏ hơn giữa Trần theo Hạng A–E và Trần dòng tiền DTI 45%.",
        )
        st.info(
            f"**Chính sách định giá Hạng {res['risk_grade']}:** {rbp['pricing_policy']}. "
            f"*(Cấu phần lãi suất đề xuất: COF {rbp['cof_pct']:.1f}% + Opex {rbp['opex_pct']:.1f}% + "
            f"Biên LN {rbp['target_margin_pct']:.1f}% + Phần bù EL {rbp['el_spread_pct']:.2f}% = {rbp['suggested_rate_pct']:.2f}%/năm)*"
        )

        # Mô phỏng Stress Test nhanh cho riêng hồ sơ này (+2% lãi suất, -15% thu nhập)
        df_ind_stress = input_df.copy()
        df_ind_stress["person_income"] = person_income_model * 0.85
        df_ind_stress["loan_int_rate"] = loan_int_rate + 2.0
        df_ind_stress["loan_percent_income"] = float(np.clip(loan_amnt_model / max(person_income_model * 0.85, 1.0), 0.01, 5.0))
        pd_ind_stress = float(cal_model.predict_proba(df_ind_stress)[0, 1])
        res_ind_stress = engine.evaluate_single(pd_ind_stress, loan_amnt_display_val, loan_int_rate + 2.0)
        emi_stress, _, _ = calculate_emi(loan_amnt_display_val, loan_int_rate + 2.0, tenor_months)
        dti_stress = ((emi_stress + existing_monthly_debt) / max(monthly_income_val * 0.85, 1e-6)) * 100.0
        st.caption(
            f"⚡ **Kiểm tra sức chịu đựng cá nhân (Lãi suất +2%, Thu nhập -15%):** "
            f"PD tăng từ **{res['pd_pct']:.2f}% → {res_ind_stress['pd_pct']:.2f}%** | "
            f"Hạng **{res['risk_grade']} → {res_ind_stress['risk_grade']}** | "
            f"EMI tăng lên **{format_currency(emi_stress, is_vnd)}** (DTI tháng: **{dti_stress:.1f}%**)."
        )

        # Trợ lý Tư vấn Hạn mức Khả thi (What-If Simulator) nếu chưa Auto-Approve
        if res["decision_code"] != "AUTO_APPROVE":
            st.markdown("#### 💡 Trợ lý Tư vấn Phương án Vay Khả thi (What-If Simulator)")
            sim_rows = []
            for factor in [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]:
                test_loan_disp = round(loan_amnt_display_val * factor, 1)
                test_loan_mod = loan_amnt_model * factor
                df_sim = input_df.copy()
                df_sim["loan_amnt"] = test_loan_mod
                df_sim["loan_percent_income"] = float(np.clip(test_loan_mod / max(person_income_model, 1.0), 0.01, 5.0))
                p_sim = float(cal_model.predict_proba(df_sim)[0, 1])
                r_sim = engine.evaluate_single(p_sim, test_loan_disp, loan_int_rate)
                emi_sim, _, _ = calculate_emi(test_loan_disp, loan_int_rate, tenor_months)
                dti_sim = ((emi_sim + existing_monthly_debt) / max(monthly_income_val, 1e-6)) * 100.0
                sim_rows.append(
                    {
                        "Tỷ lệ hạn mức": f"{int(factor * 100)}%",
                        "Số tiền vay gợi ý": format_currency(test_loan_disp, is_vnd),
                        "Trả góp/tháng (EMI)": format_currency(emi_sim, is_vnd),
                        "DTI tháng (%)": round(dti_sim, 1),
                        "PD mới (%)": r_sim["pd_pct"],
                        "Điểm mới": r_sim["credit_score"],
                        "Kết quả dự kiến": r_sim["decision"],
                    }
                )
            st.dataframe(pd.DataFrame(sim_rows), use_container_width=True, hide_index=True)

        left_col, right_col = st.columns([1.0, 1.3])
        with left_col:
            st.plotly_chart(make_score_gauge(res["credit_score"], res["risk_grade"]), use_container_width=True)

        sv, base_val, x_row = compute_single_shap(bundle, input_df)
        feat_names = bundle["transformed_feature_names"]
        reasons = extract_adverse_action_reasons(sv, feat_names, top_k=3)

        with right_col:
            st.markdown("#### 📋 Top 3 Yếu tố Ảnh hưởng Rủi ro (Adverse Action Codes)")
            for r in reasons:
                st.markdown(
                    f"- **`{r['reason_code']}` — {r['feature_vi']}** *(SHAP: {r['shap_impact']:+.4f})*: {r['description_vi']}."
                )

            income_str = (
                f"{monthly_income_val:,.1f} triệu VNĐ/tháng ({annual_income_display_val:,.1f} triệu/năm)"
                if is_vnd
                else f"${person_income_model:,.0f}/năm"
            )
            memo_md = build_credit_memo_markdown(
                customer_name=customer_name,
                res=res,
                rbp=rbp,
                emi=emi,
                monthly_dti_pct=monthly_dti_pct,
                loan_display=format_currency(loan_amnt_display_val, is_vnd),
                income_display=income_str,
                tenor_months=tenor_months,
                int_rate=loan_int_rate,
                reasons=reasons,
                is_vnd=is_vnd,
            )
            st.download_button(
                label="📄 Tải Phiếu Thẩm định & Định giá (Credit Memo .md)",
                data=memo_md.encode("utf-8"),
                file_name=f"phieu_tham_dinh_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown",
                use_container_width=True,
            )

        if save_to_log:
            save_application_history(
                {
                    "Thời gian": datetime.now().strftime("%d/%m/%Y %H:%M"),
                    "Khách hàng": customer_name or "Khách hàng cá nhân",
                    "Đơn vị": "VNĐ (triệu)" if is_vnd else "USD",
                    "Thu nhập/tháng": round(monthly_income_val, 1),
                    "Khoản vay": round(loan_amnt_display_val, 1),
                    "Kỳ hạn (tháng)": tenor_months,
                    "Trả góp/tháng": round(emi, 2),
                    "DTI tháng (%)": round(monthly_dti_pct, 1),
                    "PD (%)": res["pd_pct"],
                    "Điểm tín dụng": res["credit_score"],
                    "Hạng": res["risk_grade"],
                    "Lãi suất RBP (%)": rbp["suggested_rate_pct"],
                    "Hạn mức max RBP": rbp["recommended_max_limit"],
                    "Quyết định": res["decision"],
                }
            )
            st.toast("Đã lưu hồ sơ vào Sổ thẩm định (Tab 3)!", icon="✅")

        st.markdown("#### 🔎 Biểu đồ SHAP Waterfall (Giải thích đóng góp từng yếu tố)")
        display_names = [
            f"{FEATURE_LABELS_VI.get(map_transformed_feature_to_base(n), n)} ({n.split('__')[-1]})"
            for n in feat_names
        ]
        exp_obj = shap.Explanation(
            values=sv,
            base_values=base_val,
            data=np.round(x_row, 3),
            feature_names=display_names,
        )
        fig_wf, _ = plt.subplots(figsize=(10, 5))
        shap.plots.waterfall(exp_obj, max_display=10, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)


# =============================================================================
# TAB 2: CHẤM ĐIỂM THEO LÔ (BATCH SCORING)
# =============================================================================
with tab2:
    st.subheader("Chấm điểm tín dụng hàng loạt từ file CSV")
    col_dl, col_info = st.columns([1, 2])
    with col_dl:
        st.download_button(
            label="📥 Tải file CSV mẫu chuẩn schema",
            data=make_sample_batch_csv(),
            file_name="mau_ho_so_tin_dung.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_info:
        st.info(
            "File CSV tải lên cần có đủ 11 cột đặc trưng theo chuẩn Kaggle Credit Risk Dataset "
            "(`person_age`, `person_income`, `person_home_ownership`, `person_emp_length`, "
            "`loan_intent`, `loan_grade`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, "
            "`cb_person_default_on_file`, `cb_person_cred_hist_length`)."
        )

    uploaded_file = st.file_uploader("Chọn file CSV danh sách hồ sơ cần chấm điểm", type=["csv"], key="batch_upload")
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        missing_cols = [c for c in REQUIRED_INPUT_COLS if c not in batch_df.columns]
        if missing_cols:
            st.error(f"File CSV thiếu các cột bắt buộc: {', '.join(missing_cols)}")
        else:
            cal_model = bundle["calibrated_model"]
            pd_batch = cal_model.predict_proba(batch_df[REQUIRED_INPUT_COLS])[:, 1]
            scored_batch = engine.evaluate_batch(batch_df, pd_batch)

            # Bổ sung cột Lãi suất đề xuất Risk-Based Pricing cho từng hồ sơ trong lô
            scored_batch["suggested_rate_rbp_pct"] = np.round(
                np.minimum(cof_pct + opex_pct + target_margin_pct + scored_batch["pd"] * cfg["lgd"] * 100.0, 28.0),
                2,
            )

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Tổng số hồ sơ", f"{len(scored_batch):,}")
            k2.metric("Tự động duyệt", f"{(scored_batch['decision_code'] == 'AUTO_APPROVE').mean() * 100:.1f}%")
            k3.metric("Thẩm định viên", f"{(scored_batch['decision_code'] == 'MANUAL_REVIEW').mean() * 100:.1f}%")
            k4.metric("Tổng dư nợ (EAD)", f"${scored_batch['ead'].sum():,.0f}")
            k5.metric("Tổng tổn thất kỳ vọng (EL)", f"${scored_batch['expected_loss'].sum():,.0f}")

            st.dataframe(
                scored_batch[
                    [
                        "person_age",
                        "person_income",
                        "loan_amnt",
                        "loan_grade",
                        "pd_pct",
                        "credit_score",
                        "risk_grade",
                        "suggested_rate_rbp_pct",
                        "expected_loss",
                        "decision",
                    ]
                ],
                use_container_width=True,
                height=380,
            )

            csv_out = scored_batch.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="⬇️ Tải xuống kết quả chấm điểm & định giá (CSV)",
                data=csv_out,
                file_name="ket_qua_cham_diem_tin_dung.csv",
                mime="text/csv",
                type="primary",
            )


# =============================================================================
# TAB 3: SỔ QUẢN LÝ HỒ SƠ ĐÃ THẨM ĐỊNH
# =============================================================================
with tab3:
    st.subheader("🗂️ Sổ theo dõi các hồ sơ đã thẩm định thực tế")
    if HISTORY_FILE.is_file():
        hist_df = pd.read_csv(HISTORY_FILE)
        h1, h2, h3 = st.columns(3)
        h1.metric("Tổng hồ sơ đã lưu", f"{len(hist_df):,}")
        h2.metric("Điểm tín dụng TB", f"{hist_df['Điểm tín dụng'].mean():.0f}")
        h3.metric("PD trung bình", f"{hist_df['PD (%)'].mean():.2f}%")

        st.dataframe(hist_df, use_container_width=True, hide_index=True)

        c_exp, c_clr = st.columns([1, 1])
        with c_exp:
            st.download_button(
                label="⬇️ Xuất toàn bộ Sổ thẩm định (Excel/CSV)",
                data=hist_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="so_tham_dinh_tin_dung.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )
        with c_clr:
            if st.button("🗑️ Xóa toàn bộ lịch sử thử nghiệm", use_container_width=True):
                HISTORY_FILE.unlink(missing_ok=True)
                st.rerun()
    else:
        st.info("Chưa có hồ sơ nào được lưu. Hãy chấm điểm một hồ sơ ở **Tab 1** (giữ tick lưu vào Sổ thẩm định).")


# =============================================================================
# TAB 4: STRESS TESTING (KIỂM TRA SỨC CHỊU ĐỰNG BASEL II/III)
# =============================================================================
with tab4:
    st.subheader("⚡ Stress Testing Danh mục Tín dụng theo Kịch bản Vĩ mô (Basel II/III)")
    st.caption(
        "Mô phỏng tác động đồng thời của cú sốc **Lãi suất tăng (+2%)**, **Thu nhập khách hàng giảm (-15%)** "
        "và **LGD suy thoái** lên PD, Tổng Tổn thất kỳ vọng (EL) và Ma trận dịch chuyển Hạng rủi ro A–E."
    )

    s_col1, s_col2, s_col3 = st.columns(3)
    with s_col1:
        rate_shock = st.slider("Cú sốc tăng lãi suất cho vay (%)", min_value=0.0, max_value=6.0, value=2.0, step=0.25)
    with s_col2:
        income_shock_pct = st.slider("Cú sốc giảm thu nhập khách hàng (%)", min_value=0, max_value=40, value=15, step=1)
    with s_col3:
        downturn_lgd_pct = st.slider(
            "LGD trong kịch bản suy thoái (%)",
            min_value=int(cfg["lgd"] * 100),
            max_value=75,
            value=int(cfg["lgd"] * 100),
            step=5,
            help="Chuẩn Basel cơ bản là 45%; trong khủng hoảng có thể tăng lên 55%–60% (Downturn LGD).",
        )

    stress_upload = st.file_uploader(
        "Tùy chọn: Tải lên file CSV danh mục riêng của bạn (để trống để chạy trên 500 hồ sơ mặc định)",
        type=["csv"],
        key="stress_upload",
    )
    if stress_upload is not None:
        base_portfolio = pd.read_csv(stress_upload)
        missing_st = [c for c in REQUIRED_INPUT_COLS if c not in base_portfolio.columns]
        if missing_st:
            st.error(f"File CSV thiếu cột: {', '.join(missing_st)}")
            base_portfolio, source_label = load_default_stress_portfolio(500)
        else:
            base_portfolio = base_portfolio[REQUIRED_INPUT_COLS].copy()
            source_label = stress_upload.name
    else:
        base_portfolio, source_label = load_default_stress_portfolio(500)

    st.caption(f"Nguồn danh mục mô phỏng: **{source_label}** ({len(base_portfolio):,} hồ sơ)")

    # Tạo danh mục Stressed
    stressed_portfolio = base_portfolio.copy()
    income_factor = max(1.0 - income_shock_pct / 100.0, 0.1)
    stressed_portfolio["person_income"] = stressed_portfolio["person_income"].astype(float) * income_factor
    rate_median = float(stressed_portfolio["loan_int_rate"].median()) if stressed_portfolio["loan_int_rate"].notna().any() else 11.0
    stressed_portfolio["loan_int_rate"] = stressed_portfolio["loan_int_rate"].fillna(rate_median) + rate_shock
    stressed_portfolio["loan_percent_income"] = np.clip(
        stressed_portfolio["loan_amnt"].astype(float) / np.maximum(stressed_portfolio["person_income"].astype(float), 1.0),
        0.01,
        5.0,
    )

    cal_model = bundle["calibrated_model"]
    pd_base = cal_model.predict_proba(base_portfolio)[:, 1]
    pd_stress = cal_model.predict_proba(stressed_portfolio)[:, 1]

    base_scored = engine.evaluate_batch(base_portfolio, pd_base)
    stress_engine = CreditDecisionEngine(
        optimal_cutoff=cfg["optimal_cutoff"],
        grey_zone_half_width=cfg["grey_zone_half_width"],
        lgd=downturn_lgd_pct / 100.0,
        base_score=cfg["base_score"],
        base_odds=cfg["base_odds"],
        pdo=cfg["pdo"],
    )
    stress_scored = stress_engine.evaluate_batch(stressed_portfolio, pd_stress)

    # KPI so sánh Baseline vs Stressed
    mean_pd_base = float(base_scored["pd_pct"].mean())
    mean_pd_stress = float(stress_scored["pd_pct"].mean())
    total_el_base = float(base_scored["expected_loss"].sum())
    total_el_stress = float(stress_scored["expected_loss"].sum())
    el_increase_pct = ((total_el_stress - total_el_base) / max(total_el_base, 1.0)) * 100.0

    app_base = float((base_scored["decision_code"] == "AUTO_APPROVE").mean() * 100.0)
    app_stress = float((stress_scored["decision_code"] == "AUTO_APPROVE").mean() * 100.0)
    rej_base = float((base_scored["decision_code"] == "AUTO_REJECT").mean() * 100.0)
    rej_stress = float((stress_scored["decision_code"] == "AUTO_REJECT").mean() * 100.0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("PD trung bình danh mục", f"{mean_pd_stress:.2f}%", delta=f"{mean_pd_stress - mean_pd_base:+.2f}%", delta_color="inverse")
    k2.metric(
        "Tổng Tổn thất kỳ vọng (EL)",
        f"${total_el_stress:,.0f}",
        delta=f"+${total_el_stress - total_el_base:,.0f} ({el_increase_pct:+.1f}%)",
        delta_color="inverse",
    )
    k3.metric("Tỷ lệ Auto-Approve", f"{app_stress:.1f}%", delta=f"{app_stress - app_base:+.1f}%")
    k4.metric("Tỷ lệ Auto-Reject", f"{rej_stress:.1f}%", delta=f"{rej_stress - rej_base:+.1f}%", delta_color="inverse")

    # Biểu đồ so sánh phân bố hạng & tổng EL theo hạng
    grades_order = ["A", "B", "C", "D", "E"]
    base_g = base_scored["risk_grade"].value_counts().reindex(grades_order, fill_value=0)
    stress_g = stress_scored["risk_grade"].value_counts().reindex(grades_order, fill_value=0)

    st_left, st_right = st.columns(2)
    with st_left:
        fig_g = go.Figure()
        fig_g.add_trace(go.Bar(name="Cơ sở (Baseline)", x=grades_order, y=base_g.values, marker_color="#1D4ED8"))
        fig_g.add_trace(go.Bar(name=f"Căng thẳng (+{rate_shock}% LS, -{income_shock_pct}% TN)", x=grades_order, y=stress_g.values, marker_color="#DC2626"))
        fig_g.update_layout(
            barmode="group",
            title="Dịch chuyển Phân bố Hạng Rủi ro A–E (Baseline vs Stressed)",
            xaxis_title="Hạng tín dụng",
            yaxis_title="Số lượng hồ sơ",
            height=360,
        )
        st.plotly_chart(fig_g, use_container_width=True)

    with st_right:
        el_base_g = base_scored.groupby("risk_grade")["expected_loss"].sum().reindex(grades_order, fill_value=0.0)
        el_stress_g = stress_scored.groupby("risk_grade")["expected_loss"].sum().reindex(grades_order, fill_value=0.0)
        fig_el = go.Figure()
        fig_el.add_trace(go.Bar(name="EL Cơ sở", x=grades_order, y=el_base_g.values, marker_color="#059669"))
        fig_el.add_trace(go.Bar(name="EL Căng thẳng", x=grades_order, y=el_stress_g.values, marker_color="#F59E0B"))
        fig_el.update_layout(
            barmode="group",
            title="Tổn thất kỳ vọng (EL) theo Hạng Rủi ro (USD)",
            xaxis_title="Hạng tín dụng",
            yaxis_title="Tổng EL ($)",
            height=360,
        )
        st.plotly_chart(fig_el, use_container_width=True)

    # Ma trận dịch chuyển hạng (Rating Migration Matrix)
    st.markdown("#### 🔄 Ma trận Dịch chuyển Hạng Rủi ro (Rating Migration Matrix: Hàng = Cơ sở → Cột = Căng thẳng)")
    mig = pd.crosstab(
        pd.Categorical(base_scored["risk_grade"], categories=grades_order, ordered=True),
        pd.Categorical(stress_scored["risk_grade"], categories=grades_order, ordered=True),
        dropna=False,
    )
    mig.index = [f"Cơ sở: Hạng {g}" for g in grades_order]
    mig.columns = [f"Stressed: {g}" for g in grades_order]
    downgrade_rate = float(
        (
            pd.Categorical(stress_scored["risk_grade"], categories=grades_order, ordered=True).codes
            > pd.Categorical(base_scored["risk_grade"], categories=grades_order, ordered=True).codes
        ).mean()
        * 100.0
    )
    st.info(
        f"Trong kịch bản lãi suất **+{rate_shock}%** và thu nhập **-{income_shock_pct}%**, "
        f"có **{downgrade_rate:.1f}%** tổng số hồ sơ bị hạ bậc tín dụng; ngân hàng cần trích lập dự phòng bổ sung "
        f"tương đương **+${total_el_stress - total_el_base:,.0f}** ({el_increase_pct:+.1f}% so với cơ sở)."
    )
    st.dataframe(mig, use_container_width=True)


# =============================================================================
# TAB 5: DASHBOARD QUẢN TRỊ DANH MỤC & GIÁM SÁT MÔ HÌNH (MRM)
# =============================================================================
with tab5:
    st.subheader("Dashboard Quản trị Rủi ro Mô hình (MRM) & Hiệu năng Danh mục Test")

    m_opt = bundle["test_metrics_optimal"]
    psi_info = bundle["psi"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("ROC-AUC (Test)", f"{m_opt['ROC_AUC']:.4f}")
    c2.metric("Gini Coefficient", f"{m_opt['Gini']:.4f}")
    c3.metric("KS Statistic", f"{m_opt['KS']:.4f}")
    c4.metric("Brier Score (Calibrated)", f"{m_opt['Brier_Score']:.4f}")
    c5.metric("Chỉ số PSI (Train vs Test)", f"{psi_info['value']:.4f}")

    if psi_info["value"] < 0.10:
        st.success(f"Trạng thái giám sát trôi dữ liệu (PSI): **{psi_info['status']}**")
    elif psi_info["value"] < 0.25:
        st.warning(f"Trạng thái giám sát trôi dữ liệu (PSI): **{psi_info['status']}**")
    else:
        st.error(f"Trạng thái giám sát trôi dữ liệu (PSI): **{psi_info['status']}**")

    row1_left, row1_right = st.columns(2)
    with row1_left:
        roc_data = bundle["roc_curve_data"]
        fpr = np.array(roc_data["fpr"])
        tpr = np.array(roc_data["tpr"])
        ks_idx = int(np.argmax(tpr - fpr))

        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"ROC (AUC={m_opt['ROC_AUC']:.3f}, Gini={m_opt['Gini']:.3f})",
                line=dict(color="#1D4ED8", width=2.5),
            )
        )
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ngẫu nhiên", line=dict(color="gray", dash="dash")))
        fig_roc.add_trace(
            go.Scatter(
                x=[fpr[ks_idx], fpr[ks_idx]],
                y=[fpr[ks_idx], tpr[ks_idx]],
                mode="lines+markers",
                name=f"KS = {m_opt['KS']:.3f}",
                line=dict(color="#DC2626", width=2.5),
            )
        )
        fig_roc.update_layout(
            title="Đường cong ROC & Khoảng tách biệt KS",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=380,
            legend=dict(x=0.45, y=0.05),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with row1_right:
        cal_data = bundle["calibration_curve_data"]
        brier_cmp = bundle["brier_comparison"]
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hiệu chỉnh hoàn hảo", line=dict(color="gray", dash="dash")))
        fig_cal.add_trace(
            go.Scatter(
                x=cal_data["raw_pred"],
                y=cal_data["raw_true"],
                mode="lines+markers",
                name=f"Trước hiệu chỉnh (Brier={brier_cmp['raw_test']:.4f})",
                line=dict(color="#F59E0B", width=2),
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=cal_data["cal_pred"],
                y=cal_data["cal_true"],
                mode="lines+markers",
                name=f"Sau hiệu chỉnh {bundle['calibration_method'].upper()} (Brier={m_opt['Brier_Score']:.4f})",
                line=dict(color="#059669", width=2.5),
            )
        )
        fig_cal.update_layout(
            title="Biểu đồ Calibration Curve (Độ chuẩn xác xác suất PD)",
            xaxis_title="PD dự báo trung bình",
            yaxis_title="Tỷ lệ vỡ nợ thực tế",
            height=380,
            legend=dict(x=0.05, y=0.95),
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    row2_left, row2_right = st.columns(2)
    with row2_left:
        cm = bundle["confusion_matrix_opt"]
        z_cm = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=z_cm,
                x=["Dự báo: Trả đúng hạn (0)", "Dự báo: Vỡ nợ (1)"],
                y=["Thực tế: Trả đúng hạn (0)", "Thực tế: Vỡ nợ (1)"],
                text=z_cm,
                texttemplate="%{text:,}",
                colorscale="Blues",
                showscale=False,
            )
        )
        fig_cm.update_layout(title=f"Ma trận nhầm lẫn tại ngưỡng tối ưu (PD = {cfg['optimal_cutoff']:.2f})", height=360)
        st.plotly_chart(fig_cm, use_container_width=True)

    with row2_right:
        grade_dist = bundle["grade_distribution"]
        grades = list(grade_dist.keys())
        counts = list(grade_dist.values())
        colors = ["#16A34A", "#4ADE80", "#FACC15", "#FB923C", "#EF4444"]
        fig_grade = go.Figure(data=[go.Bar(x=grades, y=counts, marker_color=colors, text=counts, textposition="outside")])
        fig_grade.update_layout(
            title="Phân bố Hạng Rủi ro Tín dụng (A–E) trên Tập Test",
            xaxis_title="Hạng tín dụng nội bộ",
            yaxis_title="Số lượng hồ sơ",
            height=360,
        )
        st.plotly_chart(fig_grade, use_container_width=True)

    st.markdown("#### 🛡️ Giám sát Trôi dữ liệu (PSI theo 10 phân vị) & Kiểm toán Công bằng (Fairness Audit)")
    psi_col, fair_col = st.columns([1, 1.3])
    with psi_col:
        st.dataframe(pd.DataFrame(psi_info["bins"]), use_container_width=True, hide_index=True)
    with fair_col:
        st.dataframe(pd.DataFrame(bundle["fairness_audit"]), use_container_width=True, hide_index=True)

    with st.expander("📈 Xem bảng so sánh hiệu năng toàn bộ mô hình & chỉ số IV"):
        b_tab, iv_tab = st.tabs(["So sánh mô hình (Validation)", "Information Value (IV)"])
        with b_tab:
            st.dataframe(pd.DataFrame(bundle["benchmark_table"]), use_container_width=True, hide_index=True)
        with iv_tab:
            st.dataframe(pd.DataFrame(bundle["iv_summary"]), use_container_width=True, hide_index=True)