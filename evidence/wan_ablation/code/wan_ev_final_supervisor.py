#!/usr/bin/env python3
"""Gate and monitor the 48935 Wan Ev_final replay without touching old runs."""

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/VF_ABLATION_WAN_EV_FINAL_SUPPLEMENT_20260923")
RECEIPTS = ROOT / "receipts"
CODE = ROOT / "code"
LOGS = ROOT / "logs"
ARMS = ("raw", "uniform", "horizon", "order", "structured", "structured_state")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_status(stage, **fields):
    record = {"schema": "wan.Ev_final.supervisor.v1", "stage": stage,
              "updated_unix": time.time(), **fields}
    tmp = ROOT / "SUPERVISOR_STATUS.json.tmp"
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(ROOT / "SUPERVISOR_STATUS.json")


def check_receipt(path, idx, source_hash=None):
    x = json.loads(path.read_text())
    if x["status"] != "PASS" or x["occurrence_id"] != idx or x["target_count"] != 41:
        raise RuntimeError(f"bad receipt identity/count: {path}")
    if x["anchors"] != [0, 1, 2, 3, 4, 7, 15, 27, 42]:
        raise RuntimeError(f"anchor mismatch: {path}")
    if x["donor_cond_dit_calls"] != 50 or x["donor_uncond_dit_calls"] != 50:
        raise RuntimeError(f"donor CFG count mismatch: {path}")
    if x["additional_observer_dit_calls"] != 0 or x["shadow_predictor_dit_calls"] != 0:
        raise RuntimeError(f"extra DiT calls: {path}")
    if not x["shadow_states_independent"] or x["shadow_outputs_written_to_donor"]:
        raise RuntimeError(f"shadow writeback/isolation mismatch: {path}")
    if len(x["rows"]) != 41 or sorted(row["step"] for row in x["rows"]) != [i for i in range(50) if i not in x["anchors"]]:
        raise RuntimeError(f"duplicate/missing target: {path}")
    if idx == 0 and not x["old_observer_prompt0_step5_core_golden_pass"]:
        raise RuntimeError("original observer golden mismatch")
    if x["source_hashes"]["replay_sha256"] != sha256(CODE / "wan_ev_final_replay.py"):
        raise RuntimeError("runner changed during replay")
    if source_hash is not None and x["source_hashes"] != source_hash:
        raise RuntimeError("mixed source/config hashes")
    for row in x["rows"]:
        if set(row["Ev_final"]) != set(ARMS) or set(row["Ev_core_replay"]) != set(ARMS):
            raise RuntimeError(f"missing arm at {path} step {row['step']}")
        if not all(math.isfinite(float(v)) and float(v) >= 0 for v in row["Ev_final"].values()):
            raise RuntimeError(f"nonfinite Ev_final: {path}")
    return x


def pid_running(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().split()[2]
        return stat != "Z"
    except FileNotFoundError:
        return False


def wait_for_smoke(pid, timeout_sec=2700):
    deadline = time.time() + timeout_sec
    receipt = RECEIPTS / "0000.json"
    while time.time() < deadline:
        if receipt.exists():
            rec = check_receipt(receipt, 0)
            return rec
        if not pid_running(pid):
            raise RuntimeError("smoke worker ended without a valid receipt")
        write_status("SMOKE_RUNNING", smoke_pid=pid)
        time.sleep(30)
    raise TimeoutError("smoke exceeded 45 minutes")


def launch(gpu, start, end):
    log = (LOGS / f"full_gpu{gpu}.log").open("w")
    p = subprocess.Popen(
        ["bash", str(CODE / "run_wan_ev_final.sh"), str(gpu), str(start), str(end)],
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    return p


def main():
    smoke_pid = int(os.environ["EV_FINAL_SMOKE_PID"])
    model_integrity = json.loads((ROOT / "config/MODEL_TRANSFER_INTEGRITY.json").read_text())
    if model_integrity["status"] != "PASS" or model_integrity["file_count"] != 41:
        raise RuntimeError("checkpoint transfer integrity not passed")
    smoke = wait_for_smoke(smoke_pid)
    write_status("SMOKE_PASS", smoke_pid=smoke_pid,
                 smoke_receipt_sha256=sha256(RECEIPTS / "0000.json"))
    workers = {0: launch(0, 0, 16), 1: launch(1, 16, 32)}
    write_status("FULL32_RUNNING", smoke_pid=smoke_pid,
                 worker_pids={str(g): p.pid for g, p in workers.items()},
                 completed_receipts=1)
    while True:
        counts = len(list(RECEIPTS.glob("[0-9][0-9][0-9][0-9].json")))
        status = {str(g): p.poll() for g, p in workers.items()}
        write_status("FULL32_RUNNING", smoke_pid=smoke_pid,
                     worker_pids={str(g): p.pid for g, p in workers.items()},
                     worker_exit=status, completed_receipts=counts)
        if all(code is not None for code in status.values()):
            if any(code != 0 for code in status.values()):
                raise RuntimeError(f"full worker failed: {status}")
            break
        time.sleep(60)
    expected = {f"{i:04d}.json" for i in range(32)}
    actual = {p.name for p in RECEIPTS.glob("*.json")}
    if actual != expected:
        raise RuntimeError(f"missing/unexpected receipts: {sorted(expected ^ actual)}")
    source_hash = smoke["source_hashes"]
    for idx in range(32):
        check_receipt(RECEIPTS / f"{idx:04d}.json", idx, source_hash)
    write_status("FULL32_INTEGRITY_PASS", completed_receipts=32,
                 worker_pids={str(g): p.pid for g, p in workers.items()})
    with (LOGS / "summarize.log").open("w") as f:
        proc = subprocess.run(
            ["/root/miniconda3/envs/spectrum/bin/python", str(CODE / "wan_ev_final_summarize.py"),
             "--replay-dir", str(RECEIPTS),
             "--old-table", str(ROOT / "config/OLD_TABLE3_READBACK_UNVERIFIED.json"),
             "--out", str(ROOT / "summary")],
            stdout=f, stderr=subprocess.STDOUT,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"summarizer failed with exit {proc.returncode}")
    table = json.loads((ROOT / "summary/TABLE3_WITH_EV_FINAL.json").read_text())
    write_status("COMPLETE_PRELIMINARY", completed_receipts=32,
                 table_status=table["status"], paper_eligible=table["paper_eligible"],
                 summary_sha256=sha256(ROOT / "summary/TABLE3_WITH_EV_FINAL.json"))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write_status("BLOCKED", error=str(exc))
        raise
