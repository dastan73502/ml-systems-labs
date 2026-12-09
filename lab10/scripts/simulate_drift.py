"""Task 6: drift demonstration.

Phase 1: 500 requests with real test images         -> monitor says ok.
Phase 2: 500 requests with the same images shifted   -> monitor raises an alert
         (brightness +0.5 in normalized units, i.e. about +45/255 per pixel, as from a new camera
         or lighting; the images are still valid inputs, so the API accepts them).
Requests go through the real app (TestClient), so they land in logs/requests.jsonl exactly as in
production. The monitor report for each phase is written to results/drift_report.json and alerts to
logs/alerts.jsonl.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
LOG = LAB / "logs" / "requests.jsonl"
ALERTS = LAB / "logs" / "alerts.jsonl"
SHIFT = 0.5


def main():
    for p in (LOG, ALERTS):
        if p.exists():
            p.unlink()
    os.environ["REQUEST_LOG"] = str(LOG)
    from fastapi.testclient import TestClient
    import service.app as app_module
    from service.monitoring import check_drift, load_reference, raise_alert, read_log, should_retrain
    from service.preprocess import normalize
    from service.schema import NORM_MAX

    images = np.load(LAB / "tests" / "data" / "test_1000.npz")["images"]
    reference = load_reference()
    reports = []
    with TestClient(app_module.app) as client:
        for phase, shift, idx in (("normal", 0.0, range(0, 500)), ("shifted", SHIFT, range(500, 1000))):
            confs = []
            for i in idx:
                x = np.minimum(normalize(images[i]) + shift, NORM_MAX)
                r = client.post("/predict", json={"image": x.tolist()})
                assert r.status_code == 200
                confs.append(r.json()["confidence"])
            report = check_drift(read_log(LOG, 500), reference)
            report["phase"] = phase
            report["mean_confidence"] = float(np.mean(confs))
            reports.append(report)
            print(f"{phase}: {report['status']}  " + ", ".join(
                f"{k}: KS p={v['ks_p']:.2e} PSI={v['psi']:.3f}" for k, v in report["features"].items())
                + f"  mean confidence {report['mean_confidence']:.3f}")
            if report["alert"]:
                raise_alert(report, ALERTS)
    # retraining policy applied to a simulated history: today is the first day with a drift alert,
    # no fresh labels yet -> keep watching; if the alert repeats on 2 more days -> retrain
    card = json.loads((LAB / "model" / "model_card.json").read_text())
    acc = card["lab8_test_accuracy_10k"]
    reports.append({"policy": {
        "today (1st drift day)": should_retrain([False, False, True], acc),
        "after 3 drift days": should_retrain([True, True, True], acc),
        "labelled sample shows -6 points": should_retrain([False], acc, acc - 0.06),
    }})
    (LAB / "results").mkdir(exist_ok=True)
    (LAB / "results" / "drift_report.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
