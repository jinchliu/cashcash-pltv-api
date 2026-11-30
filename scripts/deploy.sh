#!/usr/bin/env bash
set -euo pipefail

# Deploy CashCash Conversion pLTV FastAPI service to Cloud Run (asia-southeast1).
#
# Usage:
#   ./scripts/deploy.sh [v20261127]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VERSION="${1:-v20261127}"
PROJECT="${PROJECT:-uts-claude-sgp}"
REGION="${REGION:-asia-southeast1}"
SERVICE="${SERVICE:-cashcash-pltv-api}"
RUNTIME_SA="${RUNTIME_SA:-cashcash-pltv@uts-claude-sgp.iam.gserviceaccount.com}"
MODEL_URI="${MODEL_URI:-gs://uts-claude-sgp-pltv-models-sg/pltv/${VERSION}}"
API_KEY_SECRET="${API_KEY_SECRET:-cashcash-pltv-api-key:latest}"
MIN_INSTANCES="${MIN_INSTANCES:-0}"
MAX_INSTANCES="${MAX_INSTANCES:-5}"

echo "Deploying ${SERVICE} (${VERSION}) to ${PROJECT} / ${REGION}..."
gcloud run deploy "${SERVICE}" \
  --source="${APP_ROOT}" \
  --project="${PROJECT}" \
  --region="${REGION}" \
  --service-account="${RUNTIME_SA}" \
  --allow-unauthenticated \
  --min-instances="${MIN_INSTANCES}" \
  --max-instances="${MAX_INSTANCES}" \
  --cpu=1 \
  --memory=512Mi \
  --concurrency=80 \
  --timeout=30s \
  --set-env-vars="MODEL_URI=${MODEL_URI},MODEL_VERSION=${VERSION}" \
  --set-secrets="PLTV_API_KEY=${API_KEY_SECRET}"

URL="$(gcloud run services describe "${SERVICE}" --project="${PROJECT}" --region="${REGION}" --format='value(status.url)')"
echo ""
echo "Deployed successfully:"
echo "  Service URL: ${URL}"
echo "  Health:      ${URL}/health"
echo "  Swagger UI:  ${URL}/docs"
echo "  Predict:     POST ${URL}/predict  (Header: X-API-Key)"
