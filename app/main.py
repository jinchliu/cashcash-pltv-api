import logging
import os
import secrets
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.predictor import PltvPredictor
from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PltvInstance,
    PltvPrediction,
)

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

_predictor: Optional[PltvPredictor] = None
_expected_api_key: Optional[str] = None
_allow_unauth_local: bool = False


def _verify_api_key(api_key: Optional[str] = Security(api_key_header)) -> None:
    if _allow_unauth_local:
        return
    if not _expected_api_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server API key is not configured.",
        )
    if not api_key or not secrets.compare_digest(api_key, _expected_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


def _get_predictor() -> PltvPredictor:
    if _predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded yet.",
        )
    return _predictor


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _predictor, _expected_api_key, _allow_unauth_local

    # Support both Cloud Run (MODEL_URI) and Vertex AI (AIP_STORAGE_URI).
    artifact_uri = os.environ.get("MODEL_URI") or os.environ.get("AIP_STORAGE_URI")
    if not artifact_uri:
        raise RuntimeError("MODEL_URI (or AIP_STORAGE_URI) environment variable must be set.")

    model_version = os.environ.get("MODEL_VERSION")
    _expected_api_key = os.environ.get("PLTV_API_KEY", "").strip() or None
    _allow_unauth_local = (
        os.environ.get("ALLOW_UNAUTHENTICATED_LOCAL", "false").lower() == "true"
    )

    if not _allow_unauth_local and not _expected_api_key:
        raise RuntimeError(
            "PLTV_API_KEY must be set unless ALLOW_UNAUTHENTICATED_LOCAL=true."
        )

    _predictor = PltvPredictor.from_uri(
        artifact_uri=artifact_uri,
        model_version=model_version,
    )
    logger.info("Service ready (model_version=%s)", _predictor.model_version)
    yield
    _predictor = None


app = FastAPI(
    title="CashCash Conversion pLTV Prediction API",
    version="1.0.0",
    description=(
        "Online 180-day conversion pLTV prediction service for 24h-disbursed new APP users. "
        "Replicates BigQuery ML pltv_model preprocessing, encoding, and mean-centering 1-to-1."
    ),
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health(predictor: PltvPredictor = Depends(_get_predictor)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_version=predictor.model_version,
        n_features=predictor.n_features,
        campaign_vocab_size=predictor.campaign_vocab_size,
        calibration_bins=predictor.calibration_bins,
    )


@app.post(
    "/predict",
    response_model=BatchPredictResponse,
    dependencies=[Depends(_verify_api_key)],
    tags=["prediction"],
)
def predict_batch(
    payload: BatchPredictRequest,
    predictor: PltvPredictor = Depends(_get_predictor),
) -> BatchPredictResponse:
    predictions = predictor.predict(payload.instances)
    return BatchPredictResponse(
        predictions=predictions,
        model_version=predictor.model_version,
    )


@app.post(
    "/predict/single",
    response_model=PltvPrediction,
    dependencies=[Depends(_verify_api_key)],
    tags=["prediction"],
)
def predict_single(
    payload: PltvInstance,
    predictor: PltvPredictor = Depends(_get_predictor),
) -> PltvPrediction:
    return predictor.predict([payload])[0]
