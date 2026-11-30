from datetime import datetime
from typing import Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class PltvInstance(BaseModel):
    """Raw conversion-moment business fields available at first_loan_time.

    Naive datetimes are interpreted as WIB (Asia/Jakarta, UTC+7) to match
    BigQuery DATETIME columns. Timezone-aware ISO-8601 datetimes are
    automatically converted to WIB.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "uid": 100001234,
                "os": "android",
                "media_source": "googleadwords_int",
                "campaign": "UATAS_3.0_pLTV 4_US$OLD_ID",
                "install_time": "2026-11-28 09:05:12",
                "register_time": "2026-11-28 09:07:30",
                "first_loan_time": "2026-11-28 09:42:15",
                "first_loan_amount": 1000000,
                "first_contract_repay": 1305000,
                "first_n_periods": 3,
                "first_tenor_days": 90,
                "first_period_amt": 920000,
                "login_cnt_pre_loan": 0,
                "apply_cnt_pre_loan": 1,
                "total_events_pre_loan": 4,
                "first_ocr_time": "2026-11-28 09:10:00",
                "first_bind_card_time": "2026-11-28 09:13:20",
                "first_apply_time": "2026-11-28 09:15:05",
            }
        }
    )

    # Optional correlation identifier echoed in the response
    uid: Optional[Union[int, str]] = Field(
        default=None,
        description="Optional UATAS user ID echoed back in the response for caller correlation.",
    )

    # Required first-loan contract & conversion timestamps
    first_loan_amount: float = Field(
        ..., gt=0, description="First disbursed non-rollover loan principal in IDR."
    )
    first_contract_repay: float = Field(
        ..., gt=0, description="Contract total repayment amount for the first loan in IDR."
    )
    install_time: datetime = Field(
        ..., description="APP install timestamp (WIB naive or ISO-8601 with offset)."
    )
    register_time: datetime = Field(
        ..., description="APP registration timestamp (WIB naive or ISO-8601 with offset)."
    )
    first_loan_time: datetime = Field(
        ..., description="First disbursement timestamp (WIB naive or ISO-8601 with offset)."
    )

    # Optional attribution fields
    os: Optional[str] = Field(default=None, description="User OS (e.g. android, ios).")
    media_source: Optional[str] = Field(
        default=None, description="AppsFlyer media_source (null -> unattributed)."
    )
    campaign: Optional[str] = Field(
        default=None, description="AppsFlyer campaign name (null -> unattributed)."
    )

    # Optional first-loan schedule fields (defaults reflect CashCash 3-period 90d loan)
    first_n_periods: int = Field(
        default=3, ge=1, description="Number of repayment periods in the first loan."
    )
    first_tenor_days: Optional[float] = Field(
        default=90.0, ge=0, description="Total loan tenor in calendar days."
    )
    first_period_amt: Optional[float] = Field(
        default=None,
        ge=0,
        description="Period-1 scheduled repayment amount in IDR (used to compute first_period_amt_ratio).",
    )
    first_period_amt_ratio: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
        description="Optional direct override for first_period_amt / first_contract_repay.",
    )

    # Optional pre-loan funnel events (<= first_loan_time)
    login_cnt_pre_loan: int = Field(
        default=0, ge=0, description="Count of login events at or before first_loan_time."
    )
    apply_cnt_pre_loan: int = Field(
        default=1, ge=0, description="Count of apply events at or before first_loan_time."
    )
    total_events_pre_loan: int = Field(
        default=4, ge=0, description="Total user_events count at or before first_loan_time."
    )
    first_ocr_time: Optional[datetime] = Field(
        default=None, description="Timestamp of first OCR event (<= first_loan_time)."
    )
    first_bind_card_time: Optional[datetime] = Field(
        default=None, description="Timestamp of first bind_card event (<= first_loan_time)."
    )
    first_apply_time: Optional[datetime] = Field(
        default=None, description="Timestamp of first apply event (<= first_loan_time)."
    )


class PltvPrediction(BaseModel):
    uid: Optional[Union[int, str]] = None
    pltv: float = Field(
        ..., description="Predicted 180-day net cashflow in IDR, rounded to 2 decimal places."
    )
    pltv_non_negative: float = Field(
        ..., description="max(0, pltv) in IDR, ready for Google Ads VBB conversion value upload."
    )
    currency: str = Field(default="IDR")
    model_version: str


class BatchPredictRequest(BaseModel):
    instances: list[PltvInstance] = Field(
        ..., min_length=1, max_length=1000, description="Batch of 1 to 1000 conversion instances."
    )


class BatchPredictResponse(BaseModel):
    predictions: list[PltvPrediction]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    n_features: int
    campaign_vocab_size: int
