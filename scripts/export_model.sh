#!/usr/bin/env bash
set -euo pipefail

# Export BigQuery ML pltv_model + frozen metadata to US staging bucket,
# then sync to the Singapore bucket used by Cloud Run.
#
# Usage:
#   ./scripts/export_model.sh v20261127

VERSION="${1:-v$(date +%Y%m%d)}"
PROJECT="${PROJECT:-uts-claude-sgp}"
BQ_DATASET="${BQ_DATASET:-dataform}"
US_BUCKET="${US_BUCKET:-gs://uts-claude-sgp-pltv-export-us}"
SG_BUCKET="${SG_BUCKET:-gs://uts-claude-sgp-pltv-models-sg}"

US_PREFIX="${US_BUCKET}/pltv/${VERSION}"
SG_PREFIX="${SG_BUCKET}/pltv/${VERSION}"

echo "Exporting ${PROJECT}.${BQ_DATASET}.pltv_model -> ${US_PREFIX}"
gcloud storage rm -r "${US_PREFIX}" 2>/dev/null || true

bq query --use_legacy_sql=false --location=US "
EXPORT MODEL \`${PROJECT}.${BQ_DATASET}.pltv_model\`
OPTIONS(uri = '${US_PREFIX}/model/');

EXPORT DATA OPTIONS(
  uri = '${US_PREFIX}/metadata/campaign_vocabulary-*.json',
  format = 'JSON',
  overwrite = true
) AS
SELECT * FROM \`${PROJECT}.${BQ_DATASET}.pltv_campaign_vocabulary\`;

EXPORT DATA OPTIONS(
  uri = '${US_PREFIX}/metadata/priors-*.json',
  format = 'JSON',
  overwrite = true
) AS
SELECT * FROM \`${PROJECT}.${BQ_DATASET}.pltv_priors\`;

EXPORT DATA OPTIONS(
  uri = '${US_PREFIX}/metadata/calibration-*.json',
  format = 'JSON',
  overwrite = true
) AS
SELECT bin, users_cnt, avg_pred, avg_actual, calibrated_value
FROM \`${PROJECT}.${BQ_DATASET}.pltv_calibration\`;
"

echo "Syncing ${US_PREFIX} -> ${SG_PREFIX}"
gcloud storage rm -r "${SG_PREFIX}" 2>/dev/null || true
gcloud storage cp -r "${US_PREFIX}/*" "${SG_PREFIX}/"

echo "Done. Exported artifact URI: ${SG_PREFIX}"
