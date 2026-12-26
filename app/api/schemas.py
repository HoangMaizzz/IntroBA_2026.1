"""Pydantic v2 request and response schemas for the Fraud Scoring API."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    """Strictly pre-authorization transaction & session telemetry payload."""

    type: Literal["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"] = "TRANSFER"
    amount: float = Field(..., ge=0.0, description="Transaction monetary amount")
    oldbalanceOrg: float = Field(..., ge=0.0, description="Sender balance before authorization")
    oldbalanceDest: float = Field(..., ge=0.0, description="Recipient balance before authorization")
    account_age_days: Optional[float] = Field(
        default=180.0, description="Customer account age in days (<0 or None treated as missing sentinel)"
    )
    is_new_device: int = Field(default=0, ge=0, le=1)
    browser_family: Optional[str] = Field(default="Chrome")
    channel: str = Field(default="mobile_app")
    billing_country: str = Field(default="US")
    shipping_country: str = Field(default="US")
    shipping_billing_mismatch: int = Field(default=0, ge=0, le=1)
    ip_country: Optional[str] = Field(default="US")
    ip_to_billing_distance_km: Optional[float] = Field(default=25.0)
    failed_payment_attempts_24h: int = Field(default=0, ge=0)
    prior_tx_count_24h: Optional[int] = Field(default=None, ge=0)
    time_since_last_tx_hours: Optional[float] = Field(default=None, ge=0.0)
    tx_hour_of_day: int = Field(default=14, ge=0, le=23)
    is_first_customer_tx: int = Field(default=0, ge=0, le=1, description="1 if this is the customer's first transaction")

    # None denotes unavailable history. An explicit zero denotes known empty history.
    device_id: Optional[str] = Field(default=None)
    nameDest: Optional[str] = Field(default=None)
    dev_hist_tx_count: Optional[float] = Field(default=None, ge=0.0)
    dev_hist_amount_mean: Optional[float] = Field(default=None, ge=0.0)
    dev_tx_prev_step: Optional[float] = Field(default=None, ge=0.0)
    prior_tx_count_1h: Optional[int] = Field(default=None, ge=0, description="Earlier payments by this customer in the last hour")
    device_age_hours: Optional[float] = Field(default=None, ge=0.0, description="Hours since this customer first used the device")
    dev_other_customers: Optional[int] = Field(default=None, ge=0, description="Other customers seen on the device before")
    cust_hist_tx_count: Optional[int] = Field(default=None, ge=0, description="Past payments by this customer")
    cust_hist_amount_mean: Optional[float] = Field(default=None, ge=0.0, description="Mean amount of those payments")
    dest_hist_tx_count: float = Field(default=0.0, ge=0.0)
    dest_hist_amount_mean: float = Field(default=0.0, ge=0.0)


class PredictRequest(BaseModel):
    """Single-transaction scoring request."""

    transaction: TransactionRequest
    model_name: Optional[Literal["xgb", "dl_tabular_resnet_focal", "gbdt_dl_blend"]] = None
    tau_review: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    tau_block: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    log_to_queue: bool = True


class BatchPredictRequest(BaseModel):
    """Batch transaction scoring request."""

    transactions: List[TransactionRequest]
    model_name: Optional[Literal["xgb", "dl_tabular_resnet_focal", "gbdt_dl_blend"]] = None
    tau_review: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    tau_block: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    log_to_queue: bool = False


class RiskFactor(BaseModel):
    """Single SHAP feature attribution for real-time explanation."""

    feature: str
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]
    feature_value: str


class PredictResponse(BaseModel):
    """Real-time scoring response with 3-tier decision and multi-model comparison."""

    tx_id: str
    model_name: str
    raw_probability: float
    calibrated_probability: float
    decision: Literal["AUTO_APPROVE", "MANUAL_REVIEW", "AUTO_BLOCK"]
    tau_review_used: float
    tau_block_used: float
    expected_dollar_risk: float
    expected_loss_usd: float
    priority_score: float
    suggested_route: Optional[Literal["approve", "otp", "review_and_otp", "block"]] = None
    comparison_scores: Dict[str, float]
    top_risk_factors: List[RiskFactor]
    latency_ms: float
    history_available: bool


class DispositionRequest(BaseModel):
    """Analyst review disposition update."""

    disposition: Literal["CONFIRMED_FRAUD", "FALSE_POSITIVE"]
    analyst_note: str = ""


class QueueItem(BaseModel):
    """Persisted transaction record in the analyst review queue."""

    tx_id: str
    created_at: str
    model_name: str
    amount: float
    tx_type: str
    channel: str
    calibrated_prob: float
    decision: str
    expected_dollar_risk: float
    expected_loss_usd: float
    priority_score: float
    waited_hours: float
    sla_breached: bool
    disposition: str
    analyst_note: str
    reviewed_at: Optional[str]
    payload: Dict
    top_risk_factors: List[RiskFactor]
    comparison_scores: Dict[str, float]


class OpsStatsResponse(BaseModel):
    """Live operational KPIs computed over logged transactions."""

    total_scored: int
    auto_approve_count: int
    manual_review_count: int
    auto_block_count: int
    pending_review_count: int
    confirmed_fraud_count: int
    false_positive_count: int
    review_rate_pct: float
    auto_block_rate_pct: float
    reviewed_precision_pct: float
    pending_exposure_usd: float
    confirmed_fraud_usd: float
    released_legit_usd: float
    auto_blocked_usd: float
    oldest_pending_at: Optional[str] = None
