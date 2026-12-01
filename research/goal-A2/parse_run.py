"""Read product commits and verify finished-media/score evidence for one training seed."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean

from score.media import prepare
from score.score_pair import evaluate


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(record):
    path = Path(record["path"])
    if path.stat().st_size != record["bytes"] or sha(path) != record["sha256"]:
        raise ValueError(f"file identity changed: {path}")
    return path


def parse(prod, out=None):
    prod = Path(prod)
    pins = read(prod / "backends/ltx25-native/src/ps_ltx25_native/current_core.json")
    result = {"core_commit": pins["commit"], "particlegan": pins["particlegan"]}
    if out is None:
        return result
    from tempfile import TemporaryDirectory

    root = Path(out)
    run = read(root / "cases.json")
    config = read(verify(run["config"]))
    opts = config["options"]
    training = root / "training"
    latest = read(training / "LATEST.json")
    commit = read(verify(latest["COMMIT"]))
    if (commit["selection"] != "raw" or commit["ema_decay"] is not None or opts["ema_decay"] is not None
            or commit["completed_steps"] != latest["completed_steps"] or latest["completed_steps"] not in (32, 64)):
        raise ValueError("expected a complete registered RAW training budget")
    raw = verify(commit["RAW"])
    cache = Path(opts["cache_dir"]) / "index.json"
    if sha(cache) != opts["cache_index_sha256"]:
        raise ValueError("teacher cache fingerprint changed")
    raw_history = {}
    for step in range(latest["completed_steps"] + 1):
        c = read(training / f"COMMIT-{step:06d}.json")
        if c["completed_steps"] != step or c["ema_decay"] is not None or c["selection"] != "raw":
            raise ValueError("invalid RAW history")
        raw_history[step] = sha(verify(c["RAW"]))
    if run["panel"] not in ("development", "held-out"):
        raise ValueError("unknown panel")
    with (prod / "research/goal-A2/panels" / (run["panel"] + ".tsv")).open() as stream:
        panel = {r["id"]: r for r in csv.DictReader(stream, delimiter="\t") if r["concept"] == run["concept"]}
    if len(panel) != 6 or panel.keys() != run["cases"].keys():
        raise ValueError("all six frozen cases for one concept required")
    calibration = read(verify(run["calibration"]))
    metrics, clips, schedules = {}, {}, {}
    for case_id, case in run["cases"].items():
        row = panel[case_id]
        media, phases = {}, {}
        with TemporaryDirectory() as tmp:
            for side in ("off", "on", "off_control"):
                decode = read(verify(case[side]))
                phase = read(verify(decode["phase"]))
                req = phase["request"]
                if (not decode["decoder_owner_closed"] or not phase["native_owner_closed"]
                        or not phase["complete_native_joint_sampling"] or req != decode["request"]
                        or phase["RAW"]["sha256"] != commit["RAW"]["sha256"] or req["prompt"] != row["prompt"]
                        or (side == "off_control") != (req["seed"] != int(row["render_seed"]))
                        or (side != "on" and req["strength"] != 0)):
                    raise ValueError("mismatched native phase or comparison")
                media[side] = prepare(verify(decode["output"]), Path(tmp) / side)
                phases[side] = phase
        obs = read(verify(case["readings"]))
        if obs["concept"] != row["concept"] or obs["speech"] != (row["speech"] == "yes"):
            raise ValueError("readings do not match frozen concept/speech flag")
        metrics[case_id] = evaluate(media["off"], media["on"], media["off_control"], obs, calibration)
        clips[case_id] = {side: value["clip_sha256"] for side, value in media.items()}
        phase = phases["on"]
        schedules[case_id] = phase.get("strength_schedule", {"profile": "constant", "strength": phase["request"]["strength"]})
    off, on = ([fmean(row[k] for row in metrics.values())] for k in ("off", "on"))
    result.update(training_seeds=[opts["seed"]], teacher_cache_sha256=sha(cache), raw_sha256=sha(raw),
                  per_update_raw_sha256=raw_history, model_lock_sha256=opts["model_lock_sha256"],
                  actual_optimizer_rates=commit["actual_optimizer_rates"], completed_steps=latest["completed_steps"],
                  strength_schedule=schedules, clip_sha256=clips, metrics=metrics,
                  score={"name": "effect", "per_seed": [on[0]-off[0]], "off": off, "on": on})
    return result
