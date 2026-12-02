# CashCash Conversion pLTV Prediction API

Online prediction service (FastAPI + XGBoost on Google Cloud Run, `asia-southeast1`) serving the trained BigQuery ML conversion pLTV model (`uts-claude-sgp.dataform.pltv_model`).

- **Population:** New APP users whose first non-rollover loan is disbursed within 24 hours of install.
- **Target:** Predicted 180-day net cashflow in IDR at `first_loan_time` (zero post-disbursement wait).
- **Parity:** Replicates `definitions/ml/pltv/pltv_features.sqlx` feature derivations, frozen `campaign` vocabulary target encoding, BQML `LABEL_ENCODING`, and mean-centering (`+ train_mean_clipped`) 1-to-1.
- **Vertex AI compatible:** Container honors both Cloud Run (`PORT`, `MODEL_URI`) and Vertex AI (`AIP_HTTP_PORT`, `AIP_STORAGE_URI`) conventions.

## Endpoints

| Method & Path | Auth | Purpose |
| :--- | :--- | :--- |
| `GET /health` | None | Health check + active `model_version` & feature count |
| `POST /predict/single` | `X-API-Key` | Predict pLTV for a single disbursement event |
| `POST /predict` | `X-API-Key` | Batch predict (`{"instances": [...]}` -> `{"predictions": [...]}`), 1–1000 rows |
| `GET /docs` | None | Interactive Swagger UI (click **Authorize** to enter `X-API-Key`) |

## Quickstart: calling the API

Retrieve the API key from GCP Secret Manager:

```bash
API_KEY=$(gcloud secrets versions access latest --secret=cashcash-pltv-api-key --project=uts-claude-sgp)
```

Call `/predict/single`:

```bash
curl -sS -X POST "${SERVICE_URL}/predict/single" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${API_KEY}" \
  -d '{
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
    "first_apply_time": "2026-11-28 09:15:05"
  }'
```

Response:

```json
{
  "uid": 100001234,
  "pltv": 189197.45,
  "pltv_raw": 532841.12,
  "pltv_non_negative": 189197.45,
  "calibrated": true,
  "currency": "IDR",
  "model_version": "v20261130"
}
```

> **Timestamp convention:** Naive datetimes (`"2026-11-28 09:42:15"`) are treated as WIB (`Asia/Jakarta`, UTC+7). ISO-8601 strings with explicit timezone offsets (e.g. `+07:00` or `Z`) are converted to WIB automatically.
>
> **Required fields & nullability:** All 18 request fields are required (omitting any field or passing unknown extra keys returns HTTP 422). Only `media_source`, `campaign`, `first_ocr_time`, `first_bind_card_time`, and `first_apply_time` accept explicit `null` when genuinely unattributed or absent (blank strings are normalized to `null`).

## Local development

Python 3.11 is pinned via `.python-version` to match the Cloud Run `python:3.11-slim` image. On macOS, XGBoost also requires Homebrew `libomp`:

```bash
brew install libomp
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt

MODEL_URI="gs://uts-claude-sgp-pltv-models-sg/pltv/v20261130" \
ALLOW_UNAUTHENTICATED_LOCAL=true \
uvicorn app.main:app --reload --port 8080
```

## Monthly retrain & rollout workflow

1. Retrain in Dataform (`dataform run --tags train` in the `cashcash` repo).
2. Export the new model & frozen metadata to GCS:
   ```bash
   ./scripts/export_model.sh vYYYYMMDD
   ```
3. Roll out the new model version on Cloud Run (or update `MODEL_URI` without rebuilding the image):
   ```bash
   ./scripts/deploy.sh vYYYYMMDD
   ```
   To switch model versions **without rebuilding the container image**:
   ```bash
   gcloud run services update cashcash-pltv-api \
     --project=uts-claude-sgp \
     --region=asia-southeast1 \
     --update-env-vars="MODEL_URI=gs://uts-claude-sgp-pltv-models-sg/pltv/vYYYYMMDD,MODEL_VERSION=vYYYYMMDD"
   ```
4. Verify 100-row parity against BigQuery `user_pltv`:
   ```bash
   python3 scripts/verify_parity.py --url "${SERVICE_URL}"
   ```
