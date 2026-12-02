#!/usr/bin/env python3
"""End-to-end verification of the deployed Cloud Run pLTV API against BigQuery user_pltv.

Checks:
  1. GET /health returns 200 and expected feature count.
  2. Auth enforcement: missing or invalid X-API-Key returns 401.
  3. 100-row parity: raw business fields sent to POST /predict pltv_raw matches BigQuery
     uts-claude-sgp.dataform.user_pltv.pltv within <= 0.01 IDR.
  4. POST /predict/single (warm latency stats + strict schema validation & explicit-null handling).
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request


SAMPLE_QUERY = """
WITH first_loans AS (
  SELECT
    o.uid,
    o.loan_time AS first_loan_time,
    CAST(o.loan_amount AS FLOAT64) AS first_loan_amount,
    CAST(o.total_repay_amount AS FLOAT64) AS first_contract_repay,
    ARRAY_LENGTH(JSON_QUERY_ARRAY(o.repayment_plan)) AS first_n_periods,
    (
      SELECT MAX(DATETIME_DIFF(PARSE_DATETIME('%Y-%m-%d %H:%M:%S', JSON_VALUE(p, '$.due_time')), o.loan_time, DAY))
      FROM UNNEST(JSON_QUERY_ARRAY(o.repayment_plan)) AS p
    ) AS first_tenor_days,
    (
      SELECT SUM(IF(CAST(JSON_VALUE(p, '$.period') AS INT64) = 1, CAST(JSON_VALUE(p, '$.amount') AS FLOAT64), 0.0))
      FROM UNNEST(JSON_QUERY_ARRAY(o.repayment_plan)) AS p
    ) AS first_period_amt,
    ROW_NUMBER() OVER (PARTITION BY o.uid ORDER BY o.loan_time ASC, o.order_no ASC) AS rn
  FROM `uts-claude-sgp.dataform.stg_orders` AS o
  WHERE o.is_disbursed = TRUE
    AND NOT o.is_rollover
    AND o.loan_amount > 0
),
sampled AS (
  SELECT
    u.uid,
    u.os,
    u.media_source,
    u.campaign,
    FORMAT_DATETIME('%Y-%m-%dT%H:%M:%S', u.install_time) AS install_time,
    FORMAT_DATETIME('%Y-%m-%dT%H:%M:%S', u.register_time) AS register_time,
    FORMAT_DATETIME('%Y-%m-%dT%H:%M:%S', fl.first_loan_time) AS first_loan_time,
    fl.first_loan_time AS first_loan_dt,
    fl.first_loan_amount,
    fl.first_contract_repay,
    fl.first_n_periods,
    fl.first_tenor_days,
    fl.first_period_amt,
    CAST(p.pltv AS FLOAT64) AS bq_pltv
  FROM `uts-claude-sgp.dataform.user_pltv` AS p
  INNER JOIN `uts-claude-sgp.dataform.stg_users` AS u USING (uid)
  INNER JOIN first_loans AS fl ON p.uid = fl.uid AND fl.rn = 1
  ORDER BY FARM_FINGERPRINT(CAST(u.uid AS STRING))
  LIMIT 100
),
ev AS (
  SELECT
    s.uid,
    COUNTIF(e.event_name = 'login') AS login_cnt_pre_loan,
    COUNTIF(e.event_name = 'apply') AS apply_cnt_pre_loan,
    COUNT(e.event_no) AS total_events_pre_loan,
    FORMAT_DATETIME('%Y-%m-%dT%H:%M:%S', MIN(IF(e.event_name = 'ocr', e.event_time, NULL))) AS first_ocr_time,
    FORMAT_DATETIME('%Y-%m-%dT%H:%M:%S', MIN(IF(e.event_name = 'bind_card', e.event_time, NULL))) AS first_bind_card_time,
    FORMAT_DATETIME('%Y-%m-%dT%H:%M:%S', MIN(IF(e.event_name = 'apply', e.event_time, NULL))) AS first_apply_time
  FROM sampled AS s
  LEFT JOIN `uts-claude-sgp.dataform.stg_user_events` AS e
    ON s.uid = e.uid
    AND e.event_time <= s.first_loan_dt
  GROUP BY s.uid
)
SELECT
  s.uid,
  s.os,
  s.media_source,
  s.campaign,
  s.install_time,
  s.register_time,
  s.first_loan_time,
  s.first_loan_amount,
  s.first_contract_repay,
  s.first_n_periods,
  s.first_tenor_days,
  s.first_period_amt,
  ev.login_cnt_pre_loan,
  ev.apply_cnt_pre_loan,
  ev.total_events_pre_loan,
  ev.first_ocr_time,
  ev.first_bind_card_time,
  ev.first_apply_time,
  s.bq_pltv
FROM sampled AS s
INNER JOIN ev USING (uid)
ORDER BY s.uid
"""


def http_json(url: str, method: str = "GET", body=None, headers=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return resp.status, json.loads(resp.read().decode("utf-8")), elapsed_ms
    except urllib.error.HTTPError as e:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return e.code, parsed, elapsed_ms


def get_secret(project: str, secret_name: str) -> str:
    return subprocess.check_output(
        [
            "gcloud",
            "secrets",
            "versions",
            "access",
            "latest",
            f"--secret={secret_name}",
            f"--project={project}",
        ],
        text=True,
    ).strip()


def fetch_bq_sample() -> list[dict]:
    out = subprocess.check_output(
        ["bq", "query", "--use_legacy_sql=false", "--format=json", "--max_rows=100", SAMPLE_QUERY],
        text=True,
    )
    rows = json.loads(out)
    cleaned = []
    for r in rows:
        cleaned.append(
            {
                "uid": int(r["uid"]),
                "os": r.get("os"),
                "media_source": r.get("media_source"),
                "campaign": r.get("campaign"),
                "install_time": r["install_time"],
                "register_time": r["register_time"],
                "first_loan_time": r["first_loan_time"],
                "first_loan_amount": float(r["first_loan_amount"]),
                "first_contract_repay": float(r["first_contract_repay"]),
                "first_n_periods": int(r["first_n_periods"]),
                "first_tenor_days": float(r["first_tenor_days"]) if r.get("first_tenor_days") is not None else None,
                "first_period_amt": float(r["first_period_amt"]) if r.get("first_period_amt") is not None else None,
                "login_cnt_pre_loan": int(r["login_cnt_pre_loan"]),
                "apply_cnt_pre_loan": int(r["apply_cnt_pre_loan"]),
                "total_events_pre_loan": int(r["total_events_pre_loan"]),
                "first_ocr_time": r.get("first_ocr_time"),
                "first_bind_card_time": r.get("first_bind_card_time"),
                "first_apply_time": r.get("first_apply_time"),
                "bq_pltv": float(r["bq_pltv"]),
            }
        )
    return cleaned


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="Base Cloud Run service URL")
    parser.add_argument("--project", default="uts-claude-sgp")
    parser.add_argument("--secret", default="cashcash-pltv-api-key")
    args = parser.parse_args()

    base = args.url.rstrip("/")
    api_key = get_secret(args.project, args.secret)

    # 1. Health check (also warms up the Cloud Run instance)
    code, body, ms = http_json(f"{base}/health")
    print(f"[1/5] GET /health -> HTTP {code} ({ms:.0f} ms): {body}")
    assert code == 200 and body.get("status") == "ok" and body.get("n_features") == 26

    # 2. Fetch 100 real users from BigQuery
    rows = fetch_bq_sample()
    assert len(rows) == 100, f"Expected 100 rows, got {len(rows)}"
    instances = [{k: v for k, v in r.items() if k != "bq_pltv"} for r in rows]

    # 3. Auth checks
    c_no_key, _, _ = http_json(f"{base}/predict", method="POST", body={"instances": [instances[0]]})
    c_bad_key, _, _ = http_json(
        f"{base}/predict",
        method="POST",
        body={"instances": [instances[0]]},
        headers={"X-API-Key": "invalid-key"},
    )
    print(f"[2/5] Auth check -> missing key: HTTP {c_no_key}, invalid key: HTTP {c_bad_key}")
    assert c_no_key == 401 and c_bad_key == 401

    # 4. 100-row batch parity check
    code, resp, batch_ms = http_json(
        f"{base}/predict",
        method="POST",
        body={"instances": instances},
        headers={"X-API-Key": api_key},
    )
    assert code == 200, f"Batch predict failed: HTTP {code} {resp}"
    preds = resp["predictions"]
    assert len(preds) == 100

    diffs = []
    mismatches = []
    for row, pred in zip(rows, preds):
        diff = abs(pred["pltv_raw"] - row["bq_pltv"])
        diffs.append(diff)
        if diff > 0.01:
            mismatches.append((row["uid"], row["bq_pltv"], pred["pltv_raw"], diff))

    max_diff = max(diffs)
    mean_diff = statistics.mean(diffs)
    print(
        f"[3/5] 100-row batch POST /predict -> HTTP {code} ({batch_ms:.0f} ms) | "
        f"max_abs_diff={max_diff:.6f} IDR, mean_abs_diff={mean_diff:.6f} IDR, mismatches(>0.01)={len(mismatches)}"
    )
    if mismatches:
        print("Mismatches:", mismatches[:5])
        return 1

    # 5. Warm single-request latency (10 calls) + minimal payload check
    latencies = []
    for inst in instances[:10]:
        c, r, l_ms = http_json(
            f"{base}/predict/single",
            method="POST",
            body=inst,
            headers={"X-API-Key": api_key},
        )
        assert c == 200
        latencies.append(l_ms)
    latencies_sorted = sorted(latencies)
    p50 = statistics.median(latencies_sorted)
    p95 = latencies_sorted[int(0.95 * (len(latencies_sorted) - 1))]
    print(
        f"[4/5] 10x warm POST /predict/single -> p50={p50:.0f} ms, p95={p95:.0f} ms, max={max(latencies_sorted):.0f} ms"
    )

    incomplete_payload = {
        "uid": instances[0]["uid"],
        "os": instances[0]["os"],
        "media_source": instances[0]["media_source"],
        "campaign": instances[0]["campaign"],
        "install_time": instances[0]["install_time"],
        "register_time": instances[0]["register_time"],
        "first_loan_time": instances[0]["first_loan_time"],
        "first_loan_amount": instances[0]["first_loan_amount"],
        "first_contract_repay": instances[0]["first_contract_repay"],
    }
    c_inc, r_inc, _ = http_json(
        f"{base}/predict/single",
        method="POST",
        body=incomplete_payload,
        headers={"X-API-Key": api_key},
    )
    assert c_inc == 422, f"Expected 422 for incomplete payload, got HTTP {c_inc}: {r_inc}"

    nullable_payload = {
        **instances[0],
        "media_source": None,
        "campaign": None,
        "first_ocr_time": None,
        "first_bind_card_time": None,
        "first_apply_time": None,
    }
    c_null, r_null, ms_null = http_json(
        f"{base}/predict/single",
        method="POST",
        body=nullable_payload,
        headers={"X-API-Key": api_key},
    )
    print(
        f"[5/5] Strict validation -> incomplete: HTTP {c_inc}, "
        f"explicit nulls: HTTP {c_null} ({ms_null:.0f} ms): {r_null}"
    )
    assert c_null == 200 and r_null["pltv_non_negative"] >= 0

    print("\nALL CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
