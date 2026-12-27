"""
Dịch vụ REST API Chấm điểm Tín dụng & Định giá theo Rủi ro chuẩn tích hợp LOS
(FastAPI + Pydantic v2 + Basel II/III + Risk-Based Pricing + XAI SHAP)

Endpoints:
  - GET  /health       : Kiểm tra trạng thái dịch vụ & metadata mô hình
  - POST /score        : Chấm điểm 1 hồ sơ thời gian thực (PD, Score 300-850, LOS 3 tầng, RBP, Top 3 SHAP)
  - POST /batch-score  : Chấm điểm hàng loạt theo lô (tối đa 5.000 hồ sơ/request)
  - POST /stress-test  : Mô phỏng Stress Testing (+lãi suất, -thu nhập, Downturn LGD) qua API

Chạy cục bộ:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload
Tài liệu Swagger UI tương tác:
    http://localhost:8000/docs
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from credit_risk_utils import (
    CreditDecisionEngine,
    extract_adverse_action_reasons,
)

# =============================================================================
# CẤU HÌNH & TRẠNG THÁI MÔ HÌNH TOÀN CỤC
# =============================================================================

BUNDLE_CANDIDATES = [
    Path("artifacts/credit_risk_bundle.joblib"),
    Path(__file__).resolve().parent / "artifacts" / "credit_risk_bundle.joblib",
]

GRADE_INCOME_MULTIPLIER: Dict[str, float] = {
    "A": 12.0,
    "B": 10.0,
    "C": 6.0,
    "D": 3.0,
    "E": 0.0,
}

STATE: Dict[str, Any] = {
    "bundle": None,
    "engine": None,
    "shap_explainer": None,
    "shap_kind": None,
    "bundle_path": None,
}


def _init_shap_explainer(estimator: Any, background: np.ndarray):
    est_name = type(estimator).__name__.lower()
    if any(k in est_name for k in ("lgbm", "xgb", "catboost", "forest", "tree", "gradientboosting")):
        return shap.TreeExplainer(estimator), "tree"
    if "logistic" in est_name or "linear" in est_name:
        return shap.LinearExplainer(estimator, background), "linear"
    return shap.Explainer(estimator.predict_proba, background), "generic"


def _load_bundle_into_state() -> None:
    for cand in BUNDLE_CANDIDATES:
        if cand.is_file():
            bundle = joblib.load(cand)
            cfg = bundle["decision_engine_config"]
            engine = CreditDecisionEngine(
                optimal_cutoff=cfg["optimal_cutoff"],
                grey_zone_half_width=cfg["grey_zone_half_width"],
                lgd=cfg["lgd"],
                base_score=cfg["base_score"],
                base_odds=cfg["base_odds"],
                pdo=cfg["pdo"],
            )
            explainer, kind = _init_shap_explainer(
                bundle["base_estimator"], bundle["shap_background"]
            )
            STATE["bundle"] = bundle
            STATE["engine"] = engine
            STATE["shap_explainer"] = explainer
            STATE["shap_kind"] = kind
            STATE["bundle_path"] = str(cand.resolve())
            return
    raise FileNotFoundError(
        "Không tìm thấy artifacts/credit_risk_bundle.joblib. "
        "Hãy chạy train_pipeline.py trước khi khởi động API."
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_bundle_into_state()
    yield
    STATE.clear()


app = FastAPI(
    title="Credit Risk Scoring & LOS Decision Engine API",
    description=(
        "Dịch vụ REST API chấm điểm tín dụng chuẩn Ngân hàng (Basel II/III Expected Loss, "
        "Probability Calibration, Scorecard 300–850, Risk-Based Pricing, Stress Testing & XAI SHAP)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# =============================================================================
# PYDANTIC V2 SCHEMAS (KIỂM TRA DỮ LIỆU ĐẦU VÀO NGHIÊM NGẶT)
# =============================================================================

class LoanApplication(BaseModel):
    application_id: Optional[str] = Field(default=None, description="Mã hồ sơ từ hệ thống LOS (tùy chọn)")
    person_age: int = Field(..., ge=18, le=90, description="Độ tuổi khách hàng (18–90)")
    person_income: float = Field(..., gt=0, description="Thu nhập hằng năm")
    person_home_ownership: Literal["RENT", "MORTGAGE", "OWN", "OTHER"] = Field(
        ..., description="Tình trạng sở hữu nhà ở"
    )
    person_emp_length: Optional[float] = Field(
        default=None, ge=0, le=70, description="Thâm niên làm việc (năm)"
    )
    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ] = Field(..., description="Mục đích vay vốn")
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"] = Field(
        ..., description="Hạng khoản vay nội bộ"
    )
    loan_amnt: float = Field(..., gt=0, description="Số tiền đề nghị vay (EAD)")
    loan_int_rate: float = Field(..., gt=0, le=50, description="Lãi suất khoản vay (%/năm)")
    loan_percent_income: Optional[float] = Field(
        default=None,
        gt=0,
        le=5.0,
        description="Tỷ lệ khoản vay trên thu nhập (tự tính nếu bỏ trống)",
    )
    cb_person_default_on_file: Literal["Y", "N"] = Field(
        ..., description="Lịch sử nợ xấu tại CIC/Credit Bureau (Y/N)"
    )
    cb_person_cred_hist_length: int = Field(
        ..., ge=0, le=60, description="Chiều dài lịch sử tín dụng (năm)"
    )
    tenor_months: int = Field(default=36, ge=6, le=240, description="Kỳ hạn vay (tháng) dùng cho Risk-Based Pricing")
    existing_monthly_debt: float = Field(default=0.0, ge=0, description="Nghĩa vụ trả nợ hiện có mỗi tháng")
    include_shap: bool = Field(default=True, description="Có trích xuất Top 3 Lý do từ chối (SHAP) hay không")

    @model_validator(mode="after")
    def fill_lti_and_validate_emp(self) -> "LoanApplication":
        if self.loan_percent_income is None:
            self.loan_percent_income = round(
                float(np.clip(self.loan_amnt / max(self.person_income, 1.0), 0.01, 5.0)), 4
            )
        if self.person_emp_length is not None and self.person_emp_length > (self.person_age - 15):
            raise ValueError(
                f"person_emp_length ({self.person_emp_length}) không hợp lệ so với độ tuổi ({self.person_age})."
            )
        return self


class BatchScoreRequest(BaseModel):
    applications: List[LoanApplication] = Field(..., min_length=1, max_length=5000)


class StressTestRequest(BaseModel):
    applications: List[LoanApplication] = Field(..., min_length=1, max_length=5000)
    rate_shock_pct: float = Field(default=2.0, ge=0.0, le=10.0, description="Mức tăng lãi suất (%)")
    income_shock_pct: float = Field(default=15.0, ge=0.0, le=50.0, description="Mức giảm thu nhập (%)")
    downturn_lgd: float = Field(default=0.45, ge=0.1, le=0.95, description="LGD trong kịch bản suy thoái")


# =============================================================================
# HÀM NGHIỆP VỤ PHỤ TRỢ (RISK-BASED PRICING & SHAP)
# =============================================================================

def _compute_rbp(
    pd_prob: float,
    risk_grade: str,
    annual_income: float,
    existing_monthly_debt: float,
    tenor_months: int,
    lgd: float,
    cof_pct: float = 5.5,
    opex_pct: float = 1.5,
    target_margin_pct: float = 2.0,
) -> Dict[str, Any]:
    el_spread_pct = round(pd_prob * lgd * 100.0, 2)
    suggested_rate_pct = round(min(cof_pct + opex_pct + target_margin_pct + el_spread_pct, 28.0), 2)

    monthly_income = annual_income / 12.0
    limit_by_grade = monthly_income * GRADE_INCOME_MULTIPLIER.get(risk_grade, 0.0)

    avail_emi = max(monthly_income * 0.45 - existing_monthly_debt, 0.0)
    r = (suggested_rate_pct / 100.0) / 12.0
    if avail_emi <= 0:
        limit_by_dti = 0.0
    elif r <= 0:
        limit_by_dti = avail_emi * tenor_months
    else:
        limit_by_dti = avail_emi * ((1 + r) ** tenor_months - 1) / (r * (1 + r) ** tenor_months)

    return {
        "suggested_rate_pct": suggested_rate_pct,
        "el_spread_pct": el_spread_pct,
        "recommended_max_limit": round(min(limit_by_grade, limit_by_dti), 2),
    }


def _compute_shap_reasons(df_one: pd.DataFrame, top_k: int = 3) -> List[Dict[str, Any]]:
    bundle = STATE["bundle"]
    explainer = STATE["shap_explainer"]
    kind = STATE["shap_kind"]

    x_trans = bundle["preprocessor"].transform(bundle["feature_engineer"].transform(df_one))
    if kind == "tree":
        raw_vals = explainer.shap_values(x_trans)
        if isinstance(raw_vals, list):
            sv = np.asarray(raw_vals[1][0], dtype=float)
        elif np.ndim(raw_vals) == 3:
            sv = np.asarray(raw_vals[0, :, 1], dtype=float)
        else:
            sv = np.asarray(raw_vals[0], dtype=float)
    elif kind == "linear":
        sv = np.asarray(explainer.shap_values(x_trans)[0], dtype=float)
    else:
        exp = explainer(x_trans)
        sv = np.asarray(exp.values[0, :, 1] if exp.values.ndim == 3 else exp.values[0], dtype=float)

    return extract_adverse_action_reasons(sv, bundle["transformed_feature_names"], top_k=top_k)


def _apps_to_dataframe(apps: List[LoanApplication]) -> pd.DataFrame:
    rows = []
    for a in apps:
        rows.append(
            {
                "person_age": a.person_age,
                "person_income": a.person_income,
                "person_home_ownership": a.person_home_ownership,
                "person_emp_length": a.person_emp_length,
                "loan_intent": a.loan_intent,
                "loan_grade": a.loan_grade,
                "loan_amnt": a.loan_amnt,
                "loan_int_rate": a.loan_int_rate,
                "loan_percent_income": a.loan_percent_income,
                "cb_person_default_on_file": a.cb_person_default_on_file,
                "cb_person_cred_hist_length": a.cb_person_cred_hist_length,
            }
        )
    return pd.DataFrame(rows)


def _require_ready() -> None:
    if STATE.get("bundle") is None or STATE.get("engine") is None:
        raise HTTPException(status_code=503, detail="Mô hình chưa sẵn sàng trên server.")


# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    """Kiểm tra trạng thái dịch vụ và thông tin phiên bản mô hình đang chạy."""
    _require_ready()
    bundle = STATE["bundle"]
    return {
        "status": "healthy",
        "model_name": bundle["best_model_name"],
        "calibration_method": bundle["calibration_method"],
        "trained_at": bundle["created_at"],
        "decision_thresholds": bundle["decision_engine_config"],
        "psi_train_vs_test": round(float(bundle["psi"]["value"]), 5),
    }


@app.post("/score", tags=["Scoring"])
def score_single(application: LoanApplication) -> Dict[str, Any]:
    """Chấm điểm thời gian thực 1 hồ sơ vay chuẩn tích hợp hệ thống LOS."""
    _require_ready()
    t0 = time.perf_counter()

    bundle = STATE["bundle"]
    engine: CreditDecisionEngine = STATE["engine"]

    df_one = _apps_to_dataframe([application])
    pd_prob = float(bundle["calibrated_model"].predict_proba(df_one)[0, 1])
    res = engine.evaluate_single(
        pd_prob=pd_prob,
        loan_amnt=application.loan_amnt,
        loan_int_rate=application.loan_int_rate,
    )
    rbp = _compute_rbp(
        pd_prob=pd_prob,
        risk_grade=res["risk_grade"],
        annual_income=application.person_income,
        existing_monthly_debt=application.existing_monthly_debt,
        tenor_months=application.tenor_months,
        lgd=engine.lgd,
    )
    reasons = _compute_shap_reasons(df_one, top_k=3) if application.include_shap else []
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "request_id": str(uuid.uuid4()),
        "application_id": application.application_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "latency_ms": latency_ms,
        "scoring": res,
        "risk_based_pricing": rbp,
        "adverse_action_reasons": reasons,
    }


@app.post("/batch-score", tags=["Scoring"])
def score_batch(payload: BatchScoreRequest) -> Dict[str, Any]:
    """Chấm điểm hàng loạt theo lô cho danh sách hồ sơ từ hệ thống LOS."""
    _require_ready()
    t0 = time.perf_counter()

    bundle = STATE["bundle"]
    engine: CreditDecisionEngine = STATE["engine"]
    apps = payload.applications

    df_batch = _apps_to_dataframe(apps)
    pd_probs = bundle["calibrated_model"].predict_proba(df_batch)[:, 1]
    scored_df = engine.evaluate_batch(df_batch, pd_probs)

    results = []
    for idx, app_item in enumerate(apps):
        row = scored_df.iloc[idx]
        rbp = _compute_rbp(
            pd_prob=float(row["pd"]),
            risk_grade=str(row["risk_grade"]),
            annual_income=app_item.person_income,
            existing_monthly_debt=app_item.existing_monthly_debt,
            tenor_months=app_item.tenor_months,
            lgd=engine.lgd,
        )
        results.append(
            {
                "application_id": app_item.application_id,
                "pd_pct": float(row["pd_pct"]),
                "credit_score": int(row["credit_score"]),
                "risk_grade": str(row["risk_grade"]),
                "expected_loss": float(row["expected_loss"]),
                "decision_code": str(row["decision_code"]),
                "decision": str(row["decision"]),
                "suggested_rate_pct": rbp["suggested_rate_pct"],
                "recommended_max_limit": rbp["recommended_max_limit"],
            }
        )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "request_id": str(uuid.uuid4()),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "latency_ms": latency_ms,
        "portfolio_summary": {
            "total_applications": len(results),
            "auto_approve_rate_pct": round(float((scored_df["decision_code"] == "AUTO_APPROVE").mean() * 100.0), 2),
            "manual_review_rate_pct": round(float((scored_df["decision_code"] == "MANUAL_REVIEW").mean() * 100.0), 2),
            "auto_reject_rate_pct": round(float((scored_df["decision_code"] == "AUTO_REJECT").mean() * 100.0), 2),
            "mean_pd_pct": round(float(scored_df["pd_pct"].mean()), 2),
            "total_ead": round(float(scored_df["ead"].sum()), 2),
            "total_expected_loss": round(float(scored_df["expected_loss"].sum()), 2),
        },
        "results": results,
    }


@app.post("/stress-test", tags=["Risk Management"])
def run_stress_test(payload: StressTestRequest) -> Dict[str, Any]:
    """Chạy mô phỏng Stress Testing vĩ mô (Basel II/III) trên danh sách hồ sơ."""
    _require_ready()
    t0 = time.perf_counter()

    bundle = STATE["bundle"]
    engine: CreditDecisionEngine = STATE["engine"]
    cfg = bundle["decision_engine_config"]

    df_base = _apps_to_dataframe(payload.applications)
    df_stress = df_base.copy()
    income_factor = max(1.0 - payload.income_shock_pct / 100.0, 0.1)
    df_stress["person_income"] = df_stress["person_income"].astype(float) * income_factor
    df_stress["loan_int_rate"] = df_stress["loan_int_rate"].astype(float) + payload.rate_shock_pct
    df_stress["loan_percent_income"] = np.clip(
        df_stress["loan_amnt"].astype(float) / np.maximum(df_stress["person_income"].astype(float), 1.0),
        0.01,
        5.0,
    )

    pd_base = bundle["calibrated_model"].predict_proba(df_base)[:, 1]
    pd_stress = bundle["calibrated_model"].predict_proba(df_stress)[:, 1]

    base_scored = engine.evaluate_batch(df_base, pd_base)
    stress_engine = CreditDecisionEngine(
        optimal_cutoff=cfg["optimal_cutoff"],
        grey_zone_half_width=cfg["grey_zone_half_width"],
        lgd=payload.downturn_lgd,
        base_score=cfg["base_score"],
        base_odds=cfg["base_odds"],
        pdo=cfg["pdo"],
    )
    stress_scored = stress_engine.evaluate_batch(df_stress, pd_stress)

    el_base = float(base_scored["expected_loss"].sum())
    el_stress = float(stress_scored["expected_loss"].sum())

    return {
        "request_id": str(uuid.uuid4()),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "scenario": {
            "rate_shock_pct": payload.rate_shock_pct,
            "income_shock_pct": payload.income_shock_pct,
            "downturn_lgd": payload.downturn_lgd,
        },
        "baseline": {
            "mean_pd_pct": round(float(base_scored["pd_pct"].mean()), 2),
            "total_expected_loss": round(el_base, 2),
            "auto_approve_rate_pct": round(float((base_scored["decision_code"] == "AUTO_APPROVE").mean() * 100.0), 2),
        },
        "stressed": {
            "mean_pd_pct": round(float(stress_scored["pd_pct"].mean()), 2),
            "total_expected_loss": round(el_stress, 2),
            "additional_provision_needed": round(el_stress - el_base, 2),
            "el_increase_pct": round(((el_stress - el_base) / max(el_base, 1.0)) * 100.0, 2),
            "auto_approve_rate_pct": round(float((stress_scored["decision_code"] == "AUTO_APPROVE").mean() * 100.0), 2),
        },
    }