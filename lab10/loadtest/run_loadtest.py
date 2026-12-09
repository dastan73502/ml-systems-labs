"""Task 4: run Locust at concurrency [1, 10, 50, 100] against a local uvicorn and collect p50/p95/p99.

Starts its own server (1 uvicorn worker, ORT 1 intra-op thread) with a separate request log, so the
load test does not pollute logs/requests.jsonl.
"""
import csv
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
RESULTS = LAB / "results"
USERS = [1, 10, 50, 100]
DURATION = os.environ.get("LOCUST_DURATION", "30s")
PORT = 8765


def wait_ready(url, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except OSError:
            time.sleep(0.3)
    raise RuntimeError("server did not start")


def main():
    RESULTS.mkdir(exist_ok=True)
    env = {**os.environ, "REQUEST_LOG": str(RESULTS / "loadtest_requests.jsonl"), "ORT_THREADS": "1"}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "service.app:app", "--port", str(PORT),
                               "--log-level", "warning"], cwd=LAB, env=env)
    rows = []
    try:
        wait_ready(f"http://127.0.0.1:{PORT}/health")
        for u in USERS:
            prefix = RESULTS / f"locust_u{u}"
            subprocess.run(["locust", "-f", str(LAB / "loadtest" / "locustfile.py"), "--headless", "-u", str(u),
                            "-r", str(u), "-t", DURATION, "--host", f"http://127.0.0.1:{PORT}",
                            "--csv", str(prefix), "--only-summary", "--loglevel", "WARNING"],
                           cwd=LAB, check=True)
            with open(f"{prefix}_stats.csv") as f:
                agg = next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")
            rows.append({"users": u, "requests": int(agg["Request Count"]), "failures": int(agg["Failure Count"]),
                         "rps": float(agg["Requests/s"]), "p50_ms": float(agg["50%"]),
                         "p95_ms": float(agg["95%"]), "p99_ms": float(agg["99%"]),
                         "mean_ms": float(agg["Average Response Time"])})
            print(rows[-1], flush=True)
    finally:
        server.terminate()
        server.wait()

    # server-side model time from the request log (validation + ONNX run, no HTTP/JSON)
    log = [json.loads(line) for line in (RESULTS / "loadtest_requests.jsonl").read_text().splitlines()]
    server_ms = sorted(r["latency_ms"] for r in log)
    q = lambda p: server_ms[max(0, int(round(p / 100 * len(server_ms))) - 1)]   # noqa: E731
    offline = json.loads((LAB.parent / "lab09" / "results" / "runtimes.json").read_text())["b1"]
    summary = {"rows": rows, "duration": DURATION,
               "server_side_ms": {"p50": q(50), "p95": q(95), "p99": q(99), "n": len(server_ms)},
               "lab09_offline_ort_b1_p50_ms": offline["mean_of_p50"]["onnxruntime"],
               "lab09_offline_ort_b1_p95_ms": sum(offline["series_p95_ms"]["onnxruntime"]) / 5}
    (RESULTS / "loadtest.json").write_text(json.dumps(summary, indent=2))
    lines = [f"Locust {DURATION} per level, closed loop (no wait time), 1 uvicorn worker, ORT 1 thread, "
             "client and server on the same 2-vCPU machine.", "",
             "| users | requests | failures | req/s | p50, ms | p95, ms | p99, ms |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['users']} | {r['requests']:,} | {r['failures']} | {r['rps']:.0f} | {r['p50_ms']:.0f} | "
                     f"{r['p95_ms']:.0f} | {r['p99_ms']:.0f} |")
    s = summary["server_side_ms"]
    lines += ["", "| where measured | p50, ms | p95, ms |", "|---|---:|---:|",
              f"| Lab 9 offline, ONNX Runtime batch 1 | {summary['lab09_offline_ort_b1_p50_ms']:.3f} | "
              f"{summary['lab09_offline_ort_b1_p95_ms']:.3f} |",
              f"| inside the service (validation + ONNX), all load levels | {s['p50']:.3f} | {s['p95']:.3f} |",
              f"| Locust client, 1 user | {rows[0]['p50_ms']:.0f} | {rows[0]['p95_ms']:.0f} |"]
    (RESULTS / "loadtest.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
