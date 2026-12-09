"""Task 6: drift detection, alerting and the retraining policy.

Drift is checked on two per-request features that are logged without storing images:
the mean and the standard deviation of the normalized input. The reference distribution is the
same features computed on the training images (model/reference.npz, written by build_reference.py).

    python -m service.monitoring                  # check the last 500 requests in logs/requests.jsonl
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

LAB_DIR = Path(__file__).resolve().parents[1]
KS_P_ALERT = 0.01
PSI_ALERT = 0.2
FEATURES = ("input_mean", "input_std")


def psi(reference, current, bins=10, eps=1e-4):
    """Population stability index with bins at the reference deciles."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def read_log(path, last=None):
    path = Path(path)
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows[-last:] if last else rows


def check_drift(records, reference, min_requests=50):
    """records: request-log rows; reference: {feature: 1-D array}. Returns a report dict."""
    report = {"time": time.time(), "n_requests": len(records), "features": {}, "alert": False}
    if len(records) < min_requests:
        report["status"] = f"not enough requests ({len(records)} < {min_requests})"
        return report
    for f in FEATURES:
        cur = np.array([r[f] for r in records])
        ks = ks_2samp(reference[f], cur)
        p = psi(reference[f], cur)
        alert = bool(ks.pvalue < KS_P_ALERT or p > PSI_ALERT)
        report["features"][f] = {"ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue), "psi": p,
                                 "current_mean": float(cur.mean()), "reference_mean": float(reference[f].mean()),
                                 "alert": alert}
        report["alert"] |= alert
    report["status"] = "DRIFT ALERT" if report["alert"] else "ok"
    return report


def raise_alert(report, alerts_path):
    """Alerting = an append-only alerts log + a loud line on stderr (a real system would page / send to Slack)."""
    alerts_path = Path(alerts_path)
    alerts_path.parent.mkdir(parents=True, exist_ok=True)
    with open(alerts_path, "a") as f:
        f.write(json.dumps(report) + "\n")
    bad = [k for k, v in report["features"].items() if v["alert"]]
    print(f"ALERT: input drift on {bad} "
          + ", ".join(f"{k}: KS p={v['ks_p']:.1e}, PSI={v['psi']:.2f}" for k, v in report["features"].items()))


# ---------- retraining policy ----------

RETRAIN_CONSECUTIVE_DRIFT_DAYS = 3
RETRAIN_ACCURACY_DROP = 0.05


def should_retrain(daily_drift_alerts, reference_accuracy, current_accuracy=None):
    """daily_drift_alerts: list of booleans, one per day, most recent last (True = at least one drift alert
    that day). current_accuracy: accuracy on freshly labelled production samples, if available.

    Retrain if drift was alerted on 3 consecutive days, or accuracy dropped by more than 5 percentage
    points (absolute) below the accuracy at deployment.
    """
    reasons = []
    recent = daily_drift_alerts[-RETRAIN_CONSECUTIVE_DRIFT_DAYS:]
    if len(recent) == RETRAIN_CONSECUTIVE_DRIFT_DAYS and all(recent):
        reasons.append(f"drift alert on {RETRAIN_CONSECUTIVE_DRIFT_DAYS} consecutive days")
    if current_accuracy is not None and reference_accuracy - current_accuracy > RETRAIN_ACCURACY_DROP:
        reasons.append(f"accuracy dropped {reference_accuracy - current_accuracy:.3f} "
                       f"(> {RETRAIN_ACCURACY_DROP})")
    return {"retrain": bool(reasons), "reasons": reasons}


def load_reference(path=LAB_DIR / "model" / "reference.npz"):
    d = np.load(path)
    return {f: d[f] for f in FEATURES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(LAB_DIR / "logs" / "requests.jsonl"))
    ap.add_argument("--alerts", default=str(LAB_DIR / "logs" / "alerts.jsonl"))
    ap.add_argument("--window", type=int, default=500)
    args = ap.parse_args()
    report = check_drift(read_log(args.log, args.window), load_reference())
    print(json.dumps(report, indent=2))
    if report["alert"]:
        raise_alert(report, args.alerts)


if __name__ == "__main__":
    main()
