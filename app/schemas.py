from datetime import datetime
from typing import Any, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PltvInstance(BaseModel):
    """Raw conversion-moment business fields available at first_loan_time.

    All 18 fields are required (omitting any field or passing unknown extra keys
    returns HTTP 422). Five fields that may genuinely be absent in production
    (`media_source`, `campaign`, `first_ocr_time`, `first_bind_card_time`,
    `first_apply_time`) accept explicit `null` (blank strings are normalized to
    `null`).

    Naive datetimes are interpreted as WIB (Asia/Jakarta, UTC+7) to match
    BigQuery DATETIME columns. Timezone-aware ISO-8601 datetimes are
    automatically converted to WIB.
    """

    model_config = ConfigDict(
        extra="forbid",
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
        },
    )

    # Required correlation identifier echoed in the response
    uid: Union[int, str] = Field(
        ...,
        description="Required UATAS user ID echoed back in the response for caller correlation.",
    )

    # Required first-loan contract & conversion timestamps (non-null)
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

    # Required attribution fields (`os` non-null; `media_source`/`campaign` nullable)
    os: str = Field(
        ..., min_length=1, description="User OS (e.g. android, ios). Lowercased on server."
    )
    media_source: Optional[str] = Field(
        ...,
        description=(
            "AppsFlyer media_source. Key is required; pass explicit null when unattributed "
            "(mapped to 'unattributed')."
        ),
    )
    campaign: Optional[str] = Field(
        ...,
        description=(
            "AppsFlyer campaign name. Key is required; pass explicit null when unattributed "
            "(mapped to 'unattributed')."
        ),
    )

    # Required first-loan repayment schedule fields (non-null)
    first_n_periods: int = Field(
        ..., ge=1, description="Number of repayment periods in the first loan."
    )
    first_tenor_days: float = Field(
        ..., ge=0, description="Total loan tenor in calendar days."
    )
    first_period_amt: float = Field(
        ...,
        ge=0,
        description="Period-1 scheduled repayment amount in IDR (used to compute first_period_amt_ratio).",
    )

    # Required pre-loan funnel events (<= first_loan_time)
    # Counts are non-null; timestamps are required keys that accept explicit null when absent.
    login_cnt_pre_loan: int = Field(
        ..., ge=0, description="Count of login events at or before first_loan_time."
    )
    apply_cnt_pre_loan: int = Field(
        ..., ge=0, description="Count of apply events at or before first_loan_time."
    )
    total_events_pre_loan: int = Field(
        ..., ge=0, description="Total user_events count at or before first_loan_time."
    )
    first_ocr_time: Optional[datetime] = Field(
        ...,
        description=(
            "Timestamp of first OCR event (<= first_loan_time). Key is required; "
            "pass explicit null if no OCR event was recorded."
        ),
    )
    first_bind_card_time: Optional[datetime] = Field(
        ...,
        description=(
            "Timestamp of first bind_card event (<= first_loan_time). Key is required; "
            "pass explicit null if no bind_card event was recorded."
        ),
    )
    first_apply_time: Optional[datetime] = Field(
        ...,
        description=(
            "Timestamp of first apply event (<= first_loan_time). Key is required; "
            "pass explicit null if no apply event was recorded."
        ),
    )

    @field_validator("uid", mode="before")
    @classmethod
    def _validate_uid(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("uid must be an integer or non-empty string, not boolean.")
        if isinstance(v, str):
            stripped = v.strip()
            if not stripped:
                raise ValueError("uid must not be blank.")
            return stripped
        return v

    @field_validator("os", mode="before")
    @classmethod
    def _validate_os(cls, v: Any) -> Any:
        if isinstance(v, str):
            stripped = v.strip()
            if not stripped:
                raise ValueError("os must not be blank.")
            return stripped
        return v

    @field_validator(
        "media_source",
        "campaign",
        "first_ocr_time",
        "first_bind_card_time",
        "first_apply_time",
        mode="before",
    )
    @classmethod
    def _blank_str_to_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v


class PltvPrediction(BaseModel):
    uid: Union[int, str] = Field(
        ..., description="UATAS user ID echoed back from the request."
    )
    pltv: float = Field(
        ...,
        description=(
            "Calibrated predicted 180-day net cashflow in IDR (isotonic map from "
            "pltv_calibration), rounded to 2 decimal places. Equals pltv_raw when calibrated=false."
        ),
    )
    pltv_raw: float = Field(
        ...,
        description="Uncalibrated pltv_model output in IDR; matches BigQuery dataform.user_pltv.pltv.",
    )
    pltv_non_negative: float = Field(
        ..., description="max(0, pltv) in IDR (calibrated), ready for Google Ads VBB conversion value upload."
    )
    calibrated: bool = Field(..., description="Whether a calibration map was applied.")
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
    calibration_bins: int
