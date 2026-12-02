import bisect
import glob
import json
import logging
import os
import re
import shutil
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import numpy as np
import xgboost as xgb
from google.cloud import storage

from app.schemas import PltvInstance, PltvPrediction

logger = logging.getLogger(__name__)

WIB_TZ = ZoneInfo("Asia/Jakarta")
SPECIAL_CAMPAIGNS = frozenset({"unattributed", "other_campaign"})


def _to_wib_naive(dt: datetime) -> datetime:
    """Normalize a datetime to naive WIB (Asia/Jakarta, UTC+7).

    Matches BigQuery DATETIME semantics where stored timestamps are WIB without
    timezone offsets. Timezone-aware inputs are converted to WIB first.
    """
    if dt.tzinfo is not None:
        return dt.astimezone(WIB_TZ).replace(tzinfo=None)
    return dt


def _bq_datetime_diff_minute(a: datetime, b: datetime) -> int:
    """Replicate BigQuery DATETIME_DIFF(a, b, MINUTE) whole minute boundary semantics."""
    a_trunc = a.replace(second=0, microsecond=0)
    b_trunc = b.replace(second=0, microsecond=0)
    return int((a_trunc - b_trunc).total_seconds() // 60)


def _bq_datetime_diff_second(a: datetime, b: datetime) -> int:
    """Replicate BigQuery DATETIME_DIFF(a, b, SECOND) whole second boundary semantics."""
    a_trunc = a.replace(microsecond=0)
    b_trunc = b.replace(microsecond=0)
    return int((a_trunc - b_trunc).total_seconds())


def _bq_dayofweek(dt: datetime) -> int:
    """Replicate BigQuery EXTRACT(DAYOFWEEK FROM dt): Sunday=1 .. Saturday=7."""
    return ((dt.weekday() + 1) % 7) + 1


def _bq_round_2(val: float) -> float:
    """Replicate BigQuery ROUND(val, 2) half-away-from-zero rounding."""
    return float(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _download_gcs_prefix(gcs_uri: str, dest_dir: Path) -> Path:
    """Download all objects under a gs://bucket/prefix URI into dest_dir."""
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got: {gcs_uri}")

    without_scheme = gcs_uri[len("gs://") :].rstrip("/")
    parts = without_scheme.split("/", 1)
    bucket_name = parts[0]
    prefix = parts[1] + "/" if len(parts) > 1 and parts[1] else ""

    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blobs = list(client.list_blobs(bucket, prefix=prefix))
    if not blobs:
        raise FileNotFoundError(f"No artifacts found under {gcs_uri}")

    downloaded = 0
    for blob in blobs:
        if blob.name.endswith("/"):
            continue
        rel_path = blob.name[len(prefix) :] if prefix else blob.name
        target = dest_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(target))
        downloaded += 1

    logger.info("Downloaded %d artifact files from %s to %s", downloaded, gcs_uri, dest_dir)
    return dest_dir


class PltvPredictor:
    """Loads exported BQML pltv_model + frozen metadata and runs parity-exact inference."""

    def __init__(
        self,
        booster: xgb.Booster,
        model_metadata: dict[str, Any],
        categorical_label_vocab: dict[int, dict[str, float]],
        campaign_vocab: dict[str, float],
        priors: dict[str, float],
        model_version: str,
        calibration: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        self._booster = booster
        self._feature_names: list[str] = list(model_metadata["feature_names"])
        self._feature_index_map: dict[str, int] = {
            name: idx for idx, name in enumerate(self._feature_names)
        }
        self._categorical_label_vocab = categorical_label_vocab
        self._campaign_vocab = campaign_vocab
        self._exact_campaigns: frozenset[str] = frozenset(
            c for c in campaign_vocab.keys() if c not in SPECIAL_CAMPAIGNS
        )
        self._train_mean_clipped: float = float(priors["train_mean_clipped"])
        self._train_mean_te_base: float = float(priors["train_mean_te_base"])
        self.model_version = model_version
        # Calibration knots (avg_pred -> calibrated_value), sorted by avg_pred.
        knots = sorted(
            (float(r["avg_pred"]), float(r["calibrated_value"])) for r in (calibration or [])
        )
        self._calib_x: list[float] = [k[0] for k in knots]
        self._calib_y: list[float] = [k[1] for k in knots]

    @property
    def calibration_bins(self) -> int:
        return len(self._calib_x)

    @property
    def is_calibrated(self) -> bool:
        return len(self._calib_x) >= 2

    def _calibrate(self, raw: float) -> float:
        """Map a raw pLTV to calibrated pLTV using the pltv_calibration isotonic knots.

        - Between knots: linear interpolation of calibrated_value over avg_pred.
        - Below the first knot: flat at the first calibrated_value (low end is compressed).
        - Above the last knot: scale raw by the last knot's calibrated/avg_pred ratio so
          ranking among top users is preserved.
        """
        if not self.is_calibrated:
            return raw
        xs, ys = self._calib_x, self._calib_y
        if raw <= xs[0]:
            return ys[0]
        if raw >= xs[-1]:
            return raw * (ys[-1] / xs[-1]) if xs[-1] > 0 else ys[-1]
        hi = bisect.bisect_right(xs, raw)
        lo = hi - 1
        x0, x1, y0, y1 = xs[lo], xs[hi], ys[lo], ys[hi]
        if x1 == x0:
            return y1
        return y0 + (y1 - y0) * (raw - x0) / (x1 - x0)

    @property
    def n_features(self) -> int:
        return len(self._feature_names)

    @property
    def campaign_vocab_size(self) -> int:
        return len(self._campaign_vocab)

    @classmethod
    def from_uri(
        cls,
        artifact_uri: str,
        model_version: Optional[str] = None,
        cache_dir: str = "/tmp/pltv_model_artifacts",
    ) -> "PltvPredictor":
        cleaned_uri = artifact_uri.rstrip("/")
        inferred_version = model_version or cleaned_uri.rsplit("/", 1)[-1] or "unknown"

        if cleaned_uri.startswith("gs://"):
            local_root = _download_gcs_prefix(cleaned_uri, Path(cache_dir))
        else:
            local_root = Path(cleaned_uri)
            if not local_root.exists():
                raise FileNotFoundError(f"Local artifact directory not found: {local_root}")

        model_dir = local_root / "model"
        if not (model_dir / "model.bst").exists():
            # Fallback if artifact_uri points directly to model dir
            model_dir = local_root

        booster = xgb.Booster(model_file=str(model_dir / "model.bst"))

        assets_dir = model_dir / "assets"
        with open(assets_dir / "model_metadata.json", "r", encoding="utf-8") as f:
            model_metadata = json.load(f)

        categorical_label_vocab: dict[int, dict[str, float]] = {}
        for txt_path in glob.glob(str(assets_dir / "*.txt")):
            match = re.search(r"(\d+)_categorical_label\.txt$", txt_path) or re.search(
                r"(\d+)\.txt$", txt_path
            )
            if match:
                feat_idx = int(match.group(1))
                with open(txt_path, "r", encoding="utf-8") as f:
                    labels = f.read().splitlines()
                categorical_label_vocab[feat_idx] = {
                    label: float(i) for i, label in enumerate(labels)
                }

        metadata_dir = local_root / "metadata"
        campaign_vocab: dict[str, float] = {}
        vocab_files = sorted(glob.glob(str(metadata_dir / "campaign_vocabulary*.json")))
        if not vocab_files:
            raise FileNotFoundError(
                f"No campaign_vocabulary*.json files found under {metadata_dir}"
            )
        for vf in vocab_files:
            with open(vf, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    campaign_vocab[str(rec["campaign"])] = float(rec["campaign_val_te"])

        priors_files = sorted(glob.glob(str(metadata_dir / "priors*.json")))
        if not priors_files:
            raise FileNotFoundError(f"No priors*.json files found under {metadata_dir}")
        priors: Optional[dict[str, float]] = None
        with open(priors_files[0], "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    priors = json.loads(line)
                    break
        if priors is None:
            raise ValueError(f"Empty priors file: {priors_files[0]}")

        # Optional isotonic calibration map exported from dataform.pltv_calibration.
        calibration: list[dict[str, Any]] = []
        for cf in sorted(glob.glob(str(metadata_dir / "calibration*.json"))):
            with open(cf, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        calibration.append(json.loads(line))
        if calibration and len(calibration) < 2:
            raise ValueError("Calibration map must contain at least 2 bins.")
        ys = [float(r["calibrated_value"]) for r in sorted(calibration, key=lambda r: float(r["avg_pred"]))]
        if any(b < a for a, b in zip(ys, ys[1:])):
            raise ValueError("Calibration map calibrated_value must be non-decreasing in avg_pred.")

        logger.info(
            "Loaded PltvPredictor version=%s features=%d vocab=%d train_mean_clipped=%.2f calibration_bins=%d",
            inferred_version,
            len(model_metadata["feature_names"]),
            len(campaign_vocab),
            float(priors["train_mean_clipped"]),
            len(calibration),
        )
        if not calibration:
            logger.warning("No calibration*.json found under %s; returning raw pLTV as pltv.", metadata_dir)
        return cls(
            booster=booster,
            model_metadata=model_metadata,
            categorical_label_vocab=categorical_label_vocab,
            campaign_vocab=campaign_vocab,
            priors=priors,
            model_version=inferred_version,
            calibration=calibration,
        )

    def _build_feature_row(self, inst: PltvInstance) -> dict[str, Any]:
        """Mirror definitions/ml/pltv/pltv_features.sqlx 1-to-1."""
        install_dt = _to_wib_naive(inst.install_time)
        reg_dt = _to_wib_naive(inst.register_time)
        loan_dt = _to_wib_naive(inst.first_loan_time)

        ocr_dt = _to_wib_naive(inst.first_ocr_time) if inst.first_ocr_time else None
        bind_dt = _to_wib_naive(inst.first_bind_card_time) if inst.first_bind_card_time else None
        apply_dt = _to_wib_naive(inst.first_apply_time) if inst.first_apply_time else None

        os_val = inst.os.lower()
        media_source_val = (
            inst.media_source if inst.media_source is not None else "unattributed"
        )

        if inst.campaign is None or inst.campaign == "unattributed":
            campaign_val = "unattributed"
        elif inst.campaign in self._exact_campaigns:
            campaign_val = inst.campaign
        else:
            campaign_val = "other_campaign"

        campaign_val_te = self._campaign_vocab.get(campaign_val, self._train_mean_te_base)

        loan_amt = float(inst.first_loan_amount)
        contract_repay = float(inst.first_contract_repay)
        markup_rate = (contract_repay - loan_amt) / loan_amt if loan_amt != 0.0 else None

        period_amt_ratio: Optional[float] = (
            float(inst.first_period_amt) / contract_repay if contract_repay != 0.0 else None
        )

        mins_to_ocr = (
            max(_bq_datetime_diff_second(ocr_dt, reg_dt) / 60.0, 0.0)
            if ocr_dt is not None
            else None
        )
        mins_to_bind_card = (
            max(_bq_datetime_diff_second(bind_dt, reg_dt) / 60.0, 0.0)
            if bind_dt is not None
            else None
        )
        mins_to_first_apply = (
            max(_bq_datetime_diff_second(apply_dt, reg_dt) / 60.0, 0.0)
            if apply_dt is not None
            else None
        )
        mins_ocr_to_bind_card = (
            max(_bq_datetime_diff_second(bind_dt, ocr_dt) / 60.0, 0.0)
            if (ocr_dt is not None and bind_dt is not None)
            else None
        )
        mins_bind_to_apply = (
            max(_bq_datetime_diff_second(apply_dt, bind_dt) / 60.0, 0.0)
            if (bind_dt is not None and apply_dt is not None)
            else None
        )
        mins_apply_to_loan = (
            max(_bq_datetime_diff_second(loan_dt, apply_dt) / 60.0, 0.0)
            if apply_dt is not None
            else None
        )

        return {
            "os": os_val,
            "media_source": media_source_val,
            "campaign": campaign_val,
            "campaign_val_te": campaign_val_te,
            "first_loan_amount": loan_amt,
            "first_contract_repay": contract_repay,
            "first_markup_rate": markup_rate,
            "first_n_periods": float(inst.first_n_periods),
            "first_tenor_days": float(inst.first_tenor_days),
            "first_period_amt_ratio": period_amt_ratio,
            "first_loan_hour_wib": float(loan_dt.hour),
            "first_loan_dayofweek_wib": float(_bq_dayofweek(loan_dt)),
            "reg_hour_wib": float(reg_dt.hour),
            "reg_dayofweek_wib": float(_bq_dayofweek(reg_dt)),
            "install_to_reg_hours": max(
                _bq_datetime_diff_minute(reg_dt, install_dt) / 60.0, 0.0
            ),
            "install_to_loan_hours": max(
                _bq_datetime_diff_minute(loan_dt, install_dt) / 60.0, 0.0
            ),
            "reg_to_loan_hours": max(
                _bq_datetime_diff_minute(loan_dt, reg_dt) / 60.0, 0.0
            ),
            "login_cnt_pre_loan": float(inst.login_cnt_pre_loan),
            "apply_cnt_pre_loan": float(inst.apply_cnt_pre_loan),
            "total_events_pre_loan": float(inst.total_events_pre_loan),
            "mins_to_ocr": mins_to_ocr,
            "mins_to_bind_card": mins_to_bind_card,
            "mins_to_first_apply": mins_to_first_apply,
            "mins_ocr_to_bind_card": mins_ocr_to_bind_card,
            "mins_bind_to_apply": mins_bind_to_apply,
            "mins_apply_to_loan": mins_apply_to_loan,
        }

    def _encode_rows(self, feature_rows: list[dict[str, Any]]) -> np.ndarray:
        """Encode feature dicts into float64 matrix matching BQML XGBoost predictor."""
        n_rows = len(feature_rows)
        n_cols = len(self._feature_names)
        matrix = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

        for r_idx, row in enumerate(feature_rows):
            for feat_name in self._feature_names:
                c_idx = self._feature_index_map[feat_name]
                val = row.get(feat_name)
                if c_idx in self._categorical_label_vocab:
                    if val is None:
                        continue
                    vocab = self._categorical_label_vocab[c_idx]
                    encoded = vocab.get(str(val))
                    if encoded is not None:
                        matrix[r_idx, c_idx] = encoded
                else:
                    if val is not None:
                        matrix[r_idx, c_idx] = float(val)

        return matrix

    def predict(self, instances: list[PltvInstance]) -> list[PltvPrediction]:
        feature_rows = [self._build_feature_row(inst) for inst in instances]
        encoded = self._encode_rows(feature_rows)
        dmatrix = xgb.DMatrix(encoded, missing=np.nan)
        centered_preds = self._booster.predict(dmatrix)

        results: list[PltvPrediction] = []
        for inst, centered in zip(instances, centered_preds):
            raw_pltv = _bq_round_2(float(centered) + self._train_mean_clipped)
            pltv = _bq_round_2(self._calibrate(raw_pltv))
            results.append(
                PltvPrediction(
                    uid=inst.uid,
                    pltv=pltv,
                    pltv_raw=raw_pltv,
                    pltv_non_negative=max(0.0, pltv),
                    calibrated=self.is_calibrated,
                    currency="IDR",
                    model_version=self.model_version,
                )
            )
        return results
