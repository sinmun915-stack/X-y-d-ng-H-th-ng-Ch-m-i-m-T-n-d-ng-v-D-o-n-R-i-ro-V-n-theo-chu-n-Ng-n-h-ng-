"""
Module tiện ích lõi cho Hệ thống Chấm điểm Tín dụng & Dự đoán Rủi ro Vỡ nợ
theo chuẩn Ngân hàng (Basel II/III, Credit Scorecard, XAI & MRM).

Được dùng chung giữa:
- 01_credit_risk_modeling.ipynb (Notebook nghiên cứu)
- train_pipeline.py (Pipeline huấn luyện & đóng gói mô hình)
- app.py (Ứng dụng web thẩm định tín dụng Streamlit)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# =============================================================================
# 1. CẤU HÌNH CỘT DỮ LIỆU & ĐƯỜNG DẪN TỰ ĐỘNG
# =============================================================================

TARGET_COL = "loan_status"

RAW_NUMERIC_COLS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

RAW_CATEGORICAL_COLS = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

ENGINEERED_NUMERIC_COLS = [
    "adjusted_dti",
    "interest_burden_ratio",
    "income_to_loan_ratio",
    "credit_hist_to_age_ratio",
]

ENGINEERED_CATEGORICAL_COLS = [
    "age_group",
    "emp_length_group",
]

MODEL_NUMERIC_COLS = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS
MODEL_CATEGORICAL_COLS = RAW_CATEGORICAL_COLS + ENGINEERED_CATEGORICAL_COLS


def find_dataset_path(custom_path: Optional[str] = None) -> Path:
    """
    Tự động dò tìm file credit_risk_dataset.csv ở nhiều vị trí phổ biến
    (Local VS Code, thư mục data/, Google Colab, Google Drive, biến môi trường).
    """
    candidates: List[Path] = []
    if custom_path:
        candidates.append(Path(custom_path))

    env_path = os.environ.get("CREDIT_RISK_DATA_PATH")
    if env_path:
        candidates.append(Path(env_path))

    cwd = Path.cwd()
    script_dir = Path(__file__).resolve().parent
    rel_names = [
        "credit_risk_dataset.csv",
        "data/credit_risk_dataset.csv",
        "dataset/credit_risk_dataset.csv",
        "../credit_risk_dataset.csv",
        "../data/credit_risk_dataset.csv",
    ]
    for base in [cwd, script_dir]:
        for rel in rel_names:
            candidates.append(base / rel)

    # Đường dẫn phổ biến trên Google Colab & Kaggle
    candidates.extend(
        [
            Path("/content/credit_risk_dataset.csv"),
            Path("/content/data/credit_risk_dataset.csv"),
            Path("/content/drive/MyDrive/credit_risk_dataset.csv"),
            Path("/content/drive/MyDrive/data/credit_risk_dataset.csv"),
            Path("/kaggle/input/credit-risk-dataset/credit_risk_dataset.csv"),
        ]
    )

    for path in candidates:
        if path.is_file():
            return path.resolve()

    # Fallback sang dữ liệu mẫu đi kèm để chạy thử ngay lập tức nếu chưa tải file Kaggle
    fallback_candidates = [
        cwd / "data" / "sample_credit_risk_dataset.csv",
        script_dir / "data" / "sample_credit_risk_dataset.csv",
        cwd / "sample_credit_risk_dataset.csv",
    ]
    for fb in fallback_candidates:
        if fb.is_file():
            print(
                f"[LƯU Ý] Không thấy 'credit_risk_dataset.csv' (Kaggle). "
                f"Hệ thống tự động dùng dữ liệu mẫu đi kèm: {fb.resolve()}"
            )
            return fb.resolve()

    searched = "\n  - ".join(str(p) for p in candidates[:8])
    raise FileNotFoundError(
        "Không tìm thấy file 'credit_risk_dataset.csv'.\n"
        f"Đã kiểm tra các vị trí:\n  - {searched}\n"
        "Vui lòng đặt file vào thư mục dự án hoặc truyền tham số --data-path "
        "(hoặc thiết lập biến môi trường CREDIT_RISK_DATA_PATH)."
    )


# =============================================================================
# 2. LÀM SẠCH THEO QUY TẮC NGHIỆP VỤ TÍN DỤNG & FEATURE ENGINEERING
# =============================================================================

def clean_credit_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Làm sạch dữ liệu theo quy tắc nghiệp vụ tín dụng ngân hàng:
    - Loại bỏ bản ghi trùng lặp hoàn toàn.
    - Lọc các giá trị phi logic thực tế:
        + person_age < 18 hoặc person_age > 90
        + person_emp_length < 0 hoặc person_emp_length > (person_age - 15)
        + person_income <= 0 hoặc loan_amnt <= 0
    Lưu ý: Không điền khuyết (impute) tại đây để tránh rò rỉ dữ liệu (data leakage).
    Việc điền khuyết được thực hiện bên trong scikit-learn Pipeline trên tập Train.
    """
    report: Dict[str, Any] = {
        "initial_rows": int(len(df)),
        "missing_before": df.isna().sum().to_dict(),
    }

    cleaned = df.copy()

    # 1. Loại bỏ bản ghi trùng lặp
    dup_count = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = dup_count

    # 2. Lọc ngoại lai phi logic nghiệp vụ
    invalid_age_mask = (cleaned["person_age"] < 18) | (cleaned["person_age"] > 90)
    invalid_emp_mask = cleaned["person_emp_length"].notna() & (
        (cleaned["person_emp_length"] < 0)
        | (cleaned["person_emp_length"] > (cleaned["person_age"] - 15))
    )
    invalid_amt_mask = (cleaned["person_income"] <= 0) | (cleaned["loan_amnt"] <= 0)

    report["invalid_age_rows"] = int(invalid_age_mask.sum())
    report["invalid_emp_rows"] = int(invalid_emp_mask.sum())
    report["invalid_amt_rows"] = int(invalid_amt_mask.sum())

    valid_mask = ~(invalid_age_mask | invalid_emp_mask | invalid_amt_mask)
    cleaned = cleaned.loc[valid_mask].reset_index(drop=True)

    # Chuẩn hóa giá trị cờ lịch sử vỡ nợ về Y/N
    if "cb_person_default_on_file" in cleaned.columns:
        cleaned["cb_person_default_on_file"] = (
            cleaned["cb_person_default_on_file"].astype(str).str.strip().str.upper()
        )

    report["final_rows"] = int(len(cleaned))
    report["total_removed"] = report["initial_rows"] - report["final_rows"]
    return cleaned, report


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Transformer tạo đặc trưng tài chính thực tế chuẩn ngân hàng.
    Học median của loan_int_rate và person_emp_length từ tập Train để tránh
    rò rỉ dữ liệu khi tính tỷ lệ gánh nặng lãi vay ước tính.
    """

    def __init__(self) -> None:
        self.int_rate_median_: float = 11.0
        self.emp_len_median_: float = 4.0

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "CreditFeatureEngineer":
        df = X.copy()
        if "loan_int_rate" in df.columns and df["loan_int_rate"].notna().any():
            self.int_rate_median_ = float(df["loan_int_rate"].median())
        if "person_emp_length" in df.columns and df["person_emp_length"].notna().any():
            self.emp_len_median_ = float(df["person_emp_length"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        income_safe = np.maximum(df["person_income"].astype(float), 1.0)
        loan_safe = np.maximum(df["loan_amnt"].astype(float), 1.0)
        int_rate_filled = df["loan_int_rate"].astype(float).fillna(self.int_rate_median_)

        # 1. Tỷ lệ nợ trên thu nhập hiệu chỉnh (Adjusted DTI)
        df["adjusted_dti"] = loan_safe / income_safe

        # 2. Tỷ lệ gánh nặng lãi vay ước tính hằng năm
        df["interest_burden_ratio"] = (loan_safe * (int_rate_filled / 100.0)) / income_safe

        # 3. Khả năng bao phủ khoản vay bằng thu nhập
        df["income_to_loan_ratio"] = income_safe / loan_safe

        # 4. Tỷ lệ chiều dài lịch sử tín dụng trên số năm trưởng thành
        adult_years = np.maximum(df["person_age"].astype(float) - 18.0, 1.0)
        df["credit_hist_to_age_ratio"] = (
            df["cb_person_cred_hist_length"].astype(float) / adult_years
        )

        # 5. Nhóm độ tuổi
        df["age_group"] = pd.cut(
            df["person_age"].astype(float),
            bins=[0, 25, 35, 45, 60, 120],
            labels=["18-25", "26-35", "36-45", "46-60", "60+"],
            include_lowest=True,
        ).astype(str)

        # 6. Nhóm thâm niên làm việc
        emp_series = df["person_emp_length"].astype(float)
        emp_group = pd.cut(
            emp_series,
            bins=[-0.1, 1.0, 3.0, 5.0, 10.0, 100.0],
            labels=["<1 năm", "1-3 năm", "3-5 năm", "5-10 năm", "10+ năm"],
            include_lowest=True,
        ).astype("object")
        emp_group = emp_group.where(emp_series.notna(), "Không rõ").astype(str)
        df["emp_length_group"] = emp_group

        return df


# =============================================================================
# 3. INFORMATION VALUE (IV) & WEIGHT OF EVIDENCE (WoE)
# =============================================================================

def classify_iv_power(iv: float) -> str:
    """Phân loại sức mạnh dự báo của biến theo chuẩn thẻ điểm ngân hàng (Siddiqi)."""
    if iv < 0.02:
        return "Không có giá trị dự báo"
    if iv < 0.10:
        return "Yếu"
    if iv < 0.30:
        return "Trung bình"
    if iv < 0.50:
        return "Mạnh"
    return "Rất mạnh (kiểm tra rò rỉ)"


def calculate_woe_iv(
    df: pd.DataFrame,
    feature: str,
    target: str = TARGET_COL,
    bins: int = 10,
) -> Tuple[pd.DataFrame, float]:
    """
    Tính bảng phân bổ WoE và tổng chỉ số IV cho một biến đầu vào.
    - Biến số: chia nhóm phân vị (pd.qcut) + nhóm riêng cho giá trị thiếu (Missing).
    - Biến phân loại: giữ nguyên từng nhóm + nhóm Missing nếu có.
    """
    tmp = pd.DataFrame({"x": df[feature], "y": df[target].astype(int)})

    if pd.api.types.is_numeric_dtype(tmp["x"]) and tmp["x"].nunique(dropna=True) > bins:
        non_null = tmp["x"].dropna()
        binned = pd.qcut(non_null, q=bins, duplicates="drop").astype(str)
        tmp["bin"] = "Missing"
        tmp.loc[non_null.index, "bin"] = binned
    else:
        tmp["bin"] = tmp["x"].astype("object").fillna("Missing").astype(str)

    grouped = (
        tmp.groupby("bin", observed=False)["y"]
        .agg(total="count", bad="sum")
        .reset_index()
    )
    grouped["good"] = grouped["total"] - grouped["bad"]

    total_good = max(grouped["good"].sum(), 1)
    total_bad = max(grouped["bad"].sum(), 1)

    # Làm mịn Laplace (+0.5) tránh log(0) khi một bin không có Bad hoặc Good
    grouped["dist_good"] = (grouped["good"] + 0.5) / (total_good + 0.5 * len(grouped))
    grouped["dist_bad"] = (grouped["bad"] + 0.5) / (total_bad + 0.5 * len(grouped))
    grouped["bad_rate"] = grouped["bad"] / np.maximum(grouped["total"], 1)
    grouped["woe"] = np.log(grouped["dist_good"] / grouped["dist_bad"])
    grouped["iv_component"] = (grouped["dist_good"] - grouped["dist_bad"]) * grouped["woe"]

    iv_value = float(grouped["iv_component"].sum())
    return grouped.sort_values("woe", ascending=False).reset_index(drop=True), iv_value


def compute_iv_summary(
    df: pd.DataFrame,
    features: List[str],
    target: str = TARGET_COL,
    bins: int = 10,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Tính tổng hợp IV cho toàn bộ tập đặc trưng và trả về chi tiết WoE từng biến."""
    rows = []
    woe_tables: Dict[str, pd.DataFrame] = {}
    for col in features:
        woe_df, iv_val = calculate_woe_iv(df, col, target=target, bins=bins)
        woe_tables[col] = woe_df
        rows.append(
            {
                "Biến đầu vào": col,
                "IV": round(iv_val, 4),
                "Sức mạnh dự báo": classify_iv_power(iv_val),
            }
        )
    summary = (
        pd.DataFrame(rows)
        .sort_values("IV", ascending=False)
        .reset_index(drop=True)
    )
    return summary, woe_tables


# =============================================================================
# 4. CHỈ SỐ ĐÁNH GIÁ CHUẨN RỦI RO NGÂN HÀNG (GINI, KS, PR-AUC, BRIER)
# =============================================================================

def compute_ks_statistic(
    y_true: np.ndarray, y_prob: np.ndarray
) -> Tuple[float, float]:
    """
    Tính chỉ số Kolmogorov-Smirnov (KS) đo khoảng cách tách biệt tối đa
    giữa phân phối tích lũy khách hàng vỡ nợ (TPR) và khách hàng tốt (FPR).
    Trả về: (ks_stat, ks_threshold).
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    diff = tpr - fpr
    idx = int(np.argmax(diff))
    return float(diff[idx]), float(thresholds[idx])


def compute_banking_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Tính trọn bộ chỉ số ML + chuyên ngành rủi ro tín dụng ngân hàng."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    gini = 2.0 * roc_auc - 1.0
    ks_stat, ks_thr = compute_ks_statistic(y_true_arr, y_prob_arr)
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))

    return {
        "Accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "Precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "ROC_AUC": roc_auc,
        "Gini": gini,
        "KS": ks_stat,
        "KS_Threshold": ks_thr,
        "PR_AUC": pr_auc,
        "Brier_Score": brier,
    }


# =============================================================================
# 5. TỐI ƯU NGƯỠNG CẮT THEO TỔN THẤT KỲ VỌNG (BASEL II/III EXPECTED LOSS)
# =============================================================================

def optimize_profit_threshold(
    y_true: np.ndarray,
    pd_probs: np.ndarray,
    ead: np.ndarray,
    int_rates: np.ndarray,
    lgd: float = 0.45,
    funding_spread_ratio: float = 0.35,
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, pd.DataFrame]:
    """
    Mô phỏng tối ưu ngưỡng cắt PD (Cut-off Threshold) nhằm tối đa hóa Lợi nhuận ròng:
    - Khi ngân hàng DUYỆT vay (pd_prob < threshold):
        + Nếu khách hàng trả đúng hạn (y_true == 0):
          Thu nhập lãi thuần (NII) = EAD * (loan_int_rate / 100) * (1 - funding_spread_ratio)
          (hoặc biên lãi thuần NIM tính từ lãi suất cho vay sau chi phí vốn).
        + Nếu khách hàng vỡ nợ (y_true == 1):
          Tổn thất thực tế = LGD * EAD (chuẩn Basel Foundation IRB: LGD = 45%).
    - Khi ngân hàng TỪ CHỐI vay (pd_prob >= threshold): Lợi nhuận = 0.

    Trả về: (best_threshold, simulation_df).
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    pd_arr = np.asarray(pd_probs, dtype=float)
    ead_arr = np.asarray(ead, dtype=float)
    rate_arr = pd.Series(int_rates).astype(float).fillna(np.nanmedian(int_rates)).to_numpy()

    # Biên lãi thuần NIM hiệu dụng trên khoản vay trả đúng hạn
    nim_rate = np.maximum((rate_arr / 100.0) * (1.0 - funding_spread_ratio), 0.01)

    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.91, 0.01), 2)

    records = []
    for thr in thresholds:
        approved = pd_arr < thr
        n_approved = int(approved.sum())
        approval_rate = n_approved / max(len(y_true_arr), 1)

        if n_approved == 0:
            net_profit = 0.0
            realized_loss = 0.0
            expected_loss = 0.0
            interest_income = 0.0
            approved_default_rate = 0.0
        else:
            good_approved = approved & (y_true_arr == 0)
            bad_approved = approved & (y_true_arr == 1)

            interest_income = float(np.sum(ead_arr[good_approved] * nim_rate[good_approved]))
            realized_loss = float(np.sum(ead_arr[bad_approved] * lgd))
            expected_loss = float(np.sum(pd_arr[approved] * lgd * ead_arr[approved]))
            net_profit = interest_income - realized_loss
            approved_default_rate = float(bad_approved.sum() / n_approved)

        records.append(
            {
                "threshold": float(thr),
                "approval_rate": approval_rate,
                "approved_count": n_approved,
                "approved_default_rate": approved_default_rate,
                "interest_income": interest_income,
                "realized_loss": realized_loss,
                "expected_loss": expected_loss,
                "net_profit": net_profit,
            }
        )

    sim_df = pd.DataFrame(records)
    best_row = sim_df.loc[sim_df["net_profit"].idxmax()]
    return float(best_row["threshold"]), sim_df


# =============================================================================
# 6. CHUYỂN ĐỔI THẺ ĐIỂM TÍN DỤNG (300–850) & BỘ MÁY QUYẾT ĐỊNH 3 TẦNG (LOS)
# =============================================================================

def pd_to_credit_score(
    pd_prob: np.ndarray | float,
    base_score: float = 600.0,
    base_odds: float = 50.0,
    pdo: float = 20.0,
    min_score: int = 300,
    max_score: int = 850,
) -> np.ndarray | int:
    """
    Quy đổi xác suất vỡ nợ (PD) sang Điểm tín dụng (300–850) theo công thức chuẩn ngành:
        Factor = PDO / ln(2)
        Offset = Base_Score - Factor * ln(Base_Odds)
        Odds   = (1 - PD) / PD
        Score  = Offset + Factor * ln(Odds)
    Mặc định: Base Score = 600 tại Odds = 50:1, PDO = 20.
    """
    is_scalar = np.ndim(pd_prob) == 0
    pd_clipped = np.clip(np.asarray(pd_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    odds = (1.0 - pd_clipped) / pd_clipped

    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)
    scores = np.rint(np.clip(offset + factor * np.log(odds), min_score, max_score)).astype(int)

    return int(scores) if is_scalar else scores


def assign_risk_grade(score: int) -> Tuple[str, str]:
    """Phân hạng rủi ro nội bộ A–E theo điểm tín dụng."""
    if score >= 620:
        return "A", "Rủi ro rất thấp (Ưu tiên)"
    if score >= 560:
        return "B", "Rủi ro thấp (Tiêu chuẩn)"
    if score >= 515:
        return "C", "Rủi ro trung bình (Vùng xám)"
    if score >= 470:
        return "D", "Rủi ro cao (Cảnh báo)"
    return "E", "Rủi ro rất cao (Từ chối)"


def calibrate_conformal_margin(
    y_val: np.ndarray,
    pd_val: np.ndarray,
    alpha: float = 0.15,
) -> float:
    """
    Tính bán kính bất định Conformal Prediction (Split Conformal) trên tập Validation
    dùng để xác định độ rộng vùng xám (Grey Zone) chuyển thẩm định viên.
    """
    y_arr = np.asarray(y_val, dtype=int)
    p_arr = np.asarray(pd_val, dtype=float)
    # Non-conformity score: |y - p|
    nonconformity = np.abs(y_arr - p_arr)
    n = len(nonconformity)
    q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / max(n, 1), 1.0)
    raw_q = float(np.quantile(nonconformity, q_level))
    # Giới hạn biên vùng xám thực tế trong [0.03, 0.10] cho vận hành LOS
    return float(np.clip(raw_q * 0.25, 0.03, 0.10))


class CreditDecisionEngine:
    """
    Bộ máy ra quyết định 3 tầng theo chuẩn LOS (Loan Origination System):
    - Tầng 1 (Auto-Approve): PD < approve_cutoff (Hạng A, B)
    - Tầng 2 (Manual Review / Grey Zone): approve_cutoff <= PD < reject_cutoff (Hạng C)
    - Tầng 3 (Auto-Reject): PD >= reject_cutoff (Hạng D, E)
    """

    def __init__(
        self,
        optimal_cutoff: float = 0.20,
        grey_zone_half_width: float = 0.05,
        lgd: float = 0.45,
        base_score: float = 600.0,
        base_odds: float = 50.0,
        pdo: float = 20.0,
    ) -> None:
        self.optimal_cutoff = float(optimal_cutoff)
        self.grey_zone_half_width = float(grey_zone_half_width)
        self.approve_cutoff = max(0.05, round(self.optimal_cutoff - self.grey_zone_half_width, 4))
        self.reject_cutoff = min(0.90, round(self.optimal_cutoff + self.grey_zone_half_width, 4))
        self.lgd = float(lgd)
        self.base_score = float(base_score)
        self.base_odds = float(base_odds)
        self.pdo = float(pdo)

    def evaluate_single(
        self,
        pd_prob: float,
        loan_amnt: float,
        loan_int_rate: float,
    ) -> Dict[str, Any]:
        """Đánh giá đầy đủ 1 hồ sơ vay và trả về quyết định 3 tầng."""
        pd_val = float(np.clip(pd_prob, 0.0, 1.0))
        score = int(
            pd_to_credit_score(
                pd_val,
                base_score=self.base_score,
                base_odds=self.base_odds,
                pdo=self.pdo,
            )
        )
        grade, grade_desc = assign_risk_grade(score)
        expected_loss = pd_val * self.lgd * float(loan_amnt)
        expected_nii = (1.0 - pd_val) * float(loan_amnt) * (float(loan_int_rate) / 100.0) * 0.65
        expected_net_profit = expected_nii - expected_loss

        if pd_val < self.approve_cutoff:
            decision = "Tự động phê duyệt (Auto-Approve)"
            decision_code = "AUTO_APPROVE"
            tier = "Tầng 1"
        elif pd_val < self.reject_cutoff:
            decision = "Chuyển thẩm định viên (Manual Review)"
            decision_code = "MANUAL_REVIEW"
            tier = "Tầng 2"
        else:
            decision = "Tự động từ chối (Auto-Reject)"
            decision_code = "AUTO_REJECT"
            tier = "Tầng 3"

        return {
            "pd": pd_val,
            "pd_pct": round(pd_val * 100.0, 2),
            "credit_score": score,
            "risk_grade": grade,
            "risk_grade_desc": grade_desc,
            "ead": float(loan_amnt),
            "lgd": self.lgd,
            "expected_loss": round(expected_loss, 2),
            "expected_net_profit": round(expected_net_profit, 2),
            "decision": decision,
            "decision_code": decision_code,
            "tier": tier,
            "approve_cutoff": self.approve_cutoff,
            "reject_cutoff": self.reject_cutoff,
        }

    def evaluate_batch(self, df: pd.DataFrame, pd_probs: np.ndarray) -> pd.DataFrame:
        """Chấm điểm hàng loạt cho danh sách hồ sơ."""
        results = []
        int_rates = df["loan_int_rate"].fillna(df["loan_int_rate"].median() if df["loan_int_rate"].notna().any() else 11.0)
        for pd_val, ead, rate in zip(pd_probs, df["loan_amnt"], int_rates):
            results.append(self.evaluate_single(float(pd_val), float(ead), float(rate)))
        res_df = pd.DataFrame(results)
        return pd.concat([df.reset_index(drop=True), res_df], axis=1)


# =============================================================================
# 7. GIẢI THÍCH MINH BẠCH (XAI) & MÃ LÝ DO TỪ CHỐI (ADVERSE ACTION REASONS)
# =============================================================================

FEATURE_LABELS_VI: Dict[str, str] = {
    "person_age": "Độ tuổi khách hàng",
    "person_income": "Thu nhập hằng năm",
    "person_emp_length": "Thâm niên công tác (năm)",
    "loan_amnt": "Số tiền đề nghị vay",
    "loan_int_rate": "Lãi suất khoản vay (%)",
    "loan_percent_income": "Tỷ lệ khoản vay trên thu nhập (LTI)",
    "cb_person_cred_hist_length": "Chiều dài lịch sử tín dụng (năm)",
    "adjusted_dti": "Tỷ lệ nợ trên thu nhập hiệu chỉnh (Adjusted DTI)",
    "interest_burden_ratio": "Tỷ lệ gánh nặng lãi vay trên thu nhập",
    "income_to_loan_ratio": "Hệ số bao phủ khoản vay bằng thu nhập",
    "credit_hist_to_age_ratio": "Tỷ lệ lịch sử tín dụng trên tuổi trưởng thành",
    "person_home_ownership": "Tình trạng sở hữu nhà ở",
    "loan_intent": "Mục đích vay vốn",
    "loan_grade": "Hạng khoản vay nội bộ",
    "cb_person_default_on_file": "Lịch sử nợ xấu tại CIC/Credit Bureau",
    "age_group": "Nhóm độ tuổi",
    "emp_length_group": "Nhóm thâm niên công tác",
}

RISK_REASON_TEMPLATES_VI: Dict[str, str] = {
    "loan_percent_income": "Tỷ lệ khoản vay trên thu nhập ở mức cao, gây áp lực dòng tiền trả nợ",
    "adjusted_dti": "Tỷ lệ tổng nợ trên thu nhập hiệu chỉnh vượt ngưỡng an toàn tín dụng",
    "interest_burden_ratio": "Gánh nặng chi phí lãi vay ước tính chiếm tỷ trọng lớn trong thu nhập",
    "loan_int_rate": "Mức lãi suất áp dụng cao phản ánh hồ sơ thuộc phân khúc rủi ro lớn",
    "person_income": "Mức thu nhập hằng năm chưa đủ cao so với quy mô nghĩa vụ nợ đề nghị",
    "loan_amnt": "Quy mô khoản vay đề nghị lớn so với năng lực tài chính hiện tại",
    "person_home_ownership": "Tình trạng nhà ở (thuê nhà/chưa sở hữu tài sản đảm bảo) làm tăng rủi ro tín dụng",
    "loan_grade": "Phân hạng khoản vay nội bộ nằm trong nhóm rủi ro cao",
    "cb_person_default_on_file": "Khách hàng có tiền sử chậm trả / nợ xấu ghi nhận trong lịch sử tín dụng",
    "loan_intent": "Mục đích sử dụng vốn thuộc nhóm có tỷ lệ vỡ nợ lịch sử cao hơn trung bình",
    "person_emp_length": "Thâm niên làm việc ngắn, tính ổn định nguồn thu nhập chưa cao",
    "emp_length_group": "Nhóm thâm niên công tác cho thấy mức độ ổn định việc làm còn hạn chế",
    "person_age": "Độ tuổi khách hàng nằm trong nhóm có biến động rủi ro trả nợ cao hơn",
    "age_group": "Nhóm độ tuổi có tỷ lệ rủi ro tín dụng cao hơn chuẩn danh mục",
    "cb_person_cred_hist_length": "Lịch sử tín dụng còn ngắn, thiếu dữ liệu chứng minh kỷ luật trả nợ dài hạn",
    "income_to_loan_ratio": "Hệ số bao phủ khoản vay bằng thu nhập ở mức thấp",
    "credit_hist_to_age_ratio": "Tỷ lệ thời gian có lịch sử tín dụng so với độ tuổi còn thấp",
}


def map_transformed_feature_to_base(feat_name: str) -> str:
    """Ánh xạ tên cột sau ColumnTransformer (num__ / cat__) về tên biến gốc."""
    clean = feat_name
    for prefix in ("num__", "cat__", "remainder__"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
            break

    # Kiểm tra trùng khớp trực tiếp hoặc tiền tố của biến phân loại One-Hot
    all_base = sorted(FEATURE_LABELS_VI.keys(), key=len, reverse=True)
    for base in all_base:
        if clean == base or clean.startswith(f"{base}_"):
            return base
    return clean


def extract_adverse_action_reasons(
    shap_values_1d: np.ndarray,
    transformed_feature_names: List[str],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """
    Tự động tổng hợp đóng góp SHAP theo từng biến gốc và trích xuất
    Top 3 Lý do từ chối / Cảnh báo rủi ro (Adverse Action Reason Codes)
    bằng tiếng Việt tự nhiên cho từng khách hàng cụ thể.
    """
    grouped_shap: Dict[str, float] = {}
    for fname, val in zip(transformed_feature_names, np.asarray(shap_values_1d, dtype=float)):
        base = map_transformed_feature_to_base(str(fname))
        grouped_shap[base] = grouped_shap.get(base, 0.0) + float(val)

    # Sắp xếp các yếu tố đẩy xác suất vỡ nợ (PD) tăng lên (SHAP > 0)
    risk_factors = sorted(
        [(k, v) for k, v in grouped_shap.items() if v > 0],
        key=lambda x: x[1],
        reverse=True,
    )

    if not risk_factors:
        # Nếu mọi yếu tố đều tích cực, chọn các yếu tố ít tích cực nhất để giải thích
        risk_factors = sorted(grouped_shap.items(), key=lambda x: x[1], reverse=True)

    reasons: List[Dict[str, Any]] = []
    for idx, (base_col, impact) in enumerate(risk_factors[:top_k], start=1):
        code = f"AA-{idx:02d}-{base_col.upper()[:8]}"
        label_vi = FEATURE_LABELS_VI.get(base_col, base_col)
        desc_vi = RISK_REASON_TEMPLATES_VI.get(
            base_col,
            f"Chỉ số '{label_vi}' làm tăng xác suất rủi ro vỡ nợ của hồ sơ",
        )
        reasons.append(
            {
                "reason_code": code,
                "feature": base_col,
                "feature_vi": label_vi,
                "shap_impact": round(float(impact), 4),
                "description_vi": desc_vi,
            }
        )
    return reasons


# =============================================================================
# 8. QUẢN TRỊ RỦI RO MÔ HÌNH (MRM): PSI DRIFT & FAIRNESS AUDIT
# =============================================================================

def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = 10,
) -> Tuple[float, pd.DataFrame]:
    """
    Tính chỉ số ổn định quần thể PSI (Population Stability Index) giữa tập Train (expected)
    và tập Test/Production (actual).
    Ngưỡng chuẩn ngân hàng:
      - PSI < 0.10: Ổn định (Xanh)
      - 0.10 <= PSI < 0.25: Trôi nhẹ, cần theo dõi (Vàng)
      - PSI >= 0.25: Trôi nghiêm trọng, cần huấn luyện/hiệu chỉnh lại (Đỏ)
    """
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    breakpoints = np.unique(np.quantile(exp_arr, quantiles))
    if len(breakpoints) < 3:
        breakpoints = np.linspace(float(np.min(exp_arr)), float(np.max(exp_arr)) + 1e-6, bins + 1)

    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=breakpoints)
    act_counts, _ = np.histogram(act_arr, bins=breakpoints)

    eps = 1e-6
    exp_pct = np.maximum(exp_counts / max(len(exp_arr), 1), eps)
    act_pct = np.maximum(act_counts / max(len(act_arr), 1), eps)

    psi_bins = (act_pct - exp_pct) * np.log(act_pct / exp_pct)
    total_psi = float(np.sum(psi_bins))

    labels = [
        f"Bin {i + 1}"
        for i in range(len(exp_counts))
    ]
    detail_df = pd.DataFrame(
        {
            "Nhóm phân vị": labels,
            "Tỷ trọng Train (%)": np.round(exp_pct * 100.0, 2),
            "Tỷ trọng Test (%)": np.round(act_pct * 100.0, 2),
            "PSI thành phần": np.round(psi_bins, 5),
        }
    )
    return total_psi, detail_df


def interpret_psi(psi_value: float) -> str:
    """Diễn giải trạng thái ổn định mô hình theo chuẩn MRM."""
    if psi_value < 0.10:
        return "Ổn định (Không có dấu hiệu trôi dữ liệu)"
    if psi_value < 0.25:
        return "Cảnh báo nhẹ (Cần theo dõi xu hướng phân bố)"
    return "Cảnh báo đỏ (Trôi dữ liệu nghiêm trọng - Cần hiệu chỉnh lại mô hình)"


def run_fairness_audit(
    df_eval: pd.DataFrame,
    y_true: np.ndarray,
    pd_probs: np.ndarray,
    approve_cutoff: float,
    group_col: str = "age_group",
) -> pd.DataFrame:
    """
    Kiểm toán công bằng mô hình (Fairness Audit) giữa các nhóm độ tuổi:
    So sánh Tỷ lệ duyệt vay, Tỷ lệ vỡ nợ thực tế, Accuracy, ROC-AUC và
    Chỉ số Disparate Impact (DI >= 0.80 theo quy tắc 4/5).
    """
    eval_df = df_eval.copy().reset_index(drop=True)
    if group_col not in eval_df.columns and "person_age" in eval_df.columns:
        eval_df[group_col] = pd.cut(
            eval_df["person_age"].astype(float),
            bins=[0, 25, 35, 45, 60, 120],
            labels=["18-25", "26-35", "36-45", "46-60", "60+"],
            include_lowest=True,
        ).astype(str)

    eval_df["_y_true"] = np.asarray(y_true, dtype=int)
    eval_df["_pd"] = np.asarray(pd_probs, dtype=float)
    eval_df["_approved"] = (eval_df["_pd"] < approve_cutoff).astype(int)
    eval_df["_y_pred"] = (eval_df["_pd"] >= approve_cutoff).astype(int)

    rows = []
    for grp, sub in eval_df.groupby(group_col, observed=False):
        if len(sub) == 0:
            continue
        acc = float(accuracy_score(sub["_y_true"], sub["_y_pred"]))
        auc = (
            float(roc_auc_score(sub["_y_true"], sub["_pd"]))
            if sub["_y_true"].nunique() > 1
            else np.nan
        )
        rows.append(
            {
                "Nhóm độ tuổi": str(grp),
                "Số hồ sơ": int(len(sub)),
                "Tỷ lệ duyệt vay (%)": round(float(sub["_approved"].mean()) * 100.0, 2),
                "Tỷ lệ vỡ nợ thực tế (%)": round(float(sub["_y_true"].mean()) * 100.0, 2),
                "PD dự báo TB (%)": round(float(sub["_pd"].mean()) * 100.0, 2),
                "Accuracy (%)": round(acc * 100.0, 2),
                "ROC-AUC": round(auc, 4) if not np.isnan(auc) else np.nan,
            }
        )

    audit_df = pd.DataFrame(rows)
    if not audit_df.empty:
        max_app = max(float(audit_df["Tỷ lệ duyệt vay (%)"].max()), 1e-6)
        audit_df["Disparate Impact (DI)"] = np.round(
            audit_df["Tỷ lệ duyệt vay (%)"] / max_app, 3
        )
        audit_df["Đánh giá (Quy tắc 4/5)"] = np.where(
            audit_df["Disparate Impact (DI)"] >= 0.80,
            "Đạt chuẩn",
            "Cần rà soát chênh lệch",
        )
    return audit_df


def build_confusion_matrix_dict(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> Dict[str, int]:
    """Trả về ma trận nhầm lẫn dạng dict dễ tuần tự hóa JSON."""
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(np.asarray(y_true, dtype=int), y_pred).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
