"""Inspect current source/lock and the captured host runner without importing any model."""
import argparse
import hashlib
import json
from pathlib import Path

REVISION = "4791a1100e0cf97f7ed5c55c12dd71dce13f9dd3"
LOCK = "4c6f5bac01e929f4b918393bb9208f3634fb61811eb9e89874f3c49c1c4c5cfb"


def audit(model, runner):
    raw = (model / "native-model-lock.json").read_bytes()
    lock = json.loads(raw)
    if hashlib.sha256(raw).hexdigest() != LOCK or lock["revision"] != REVISION:
        raise ValueError("staged lock identity differs")
    missing = [name for name, pin in lock["files"].items()
               if not (model / name).is_file() or (model / name).stat().st_size != pin["bytes"]]
    source = runner.read_bytes()
    return {"model": lock["model_id"], "revision": REVISION, "lock_sha256": LOCK,
            "listed": len(lock["files"]), "missing_or_wrong_size": missing,
            "listed_file_bytes": sum(x["bytes"] for x in lock["files"].values()) if not missing else None,
            "weight_bytes_rehashed": False, "historical_runner_sha256": hashlib.sha256(source).hexdigest(),
            "historical_runner_supplies_owner": b"admission = OwnedAdmission(" in source,
            "historical_runner_targets_native95": b"from ps_ltx25_native95.contracts" in source,
            "historical_runner_enforces_pg0101": b'signature["pg_version"] == "0.10.1"' in source}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("historical_runner", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.model, args.historical_runner), sort_keys=True))
