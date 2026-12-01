"""Evaluate a matched triple against frozen, media-bound readings, entirely offline."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
RUBRIC = json.loads((HERE / "rubric.json").read_text())
RUBRIC_HASH = hashlib.sha256((HERE / "rubric.json").read_bytes()).hexdigest()


def unit(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("missing or invalid unit-scale decision")
    return value


def separation(rows):
    if len(rows) != 6 or len({row["pair"] for row in rows}) != 6:
        raise ValueError("six distinct labeled calibration pairs required")
    return sum(unit(row["broken"]) > unit(row["good"]) for row in rows)


def transcript(text):
    if not isinstance(text, str):
        raise ValueError("missing Whisper transcript")
    return re.findall(r"[\w']+", text.casefold())


def evaluate(ref, on, control, observations, calibration):
    if observations["rubric_sha256"] != RUBRIC_HASH or calibration["rubric_sha256"] != RUBRIC_HASH:
        raise ValueError("rubric identity changed")
    clips = [x["clip_sha256"] for x in (ref, on, control)]
    if observations["clips"] != clips or observations["concept"] not in RUBRIC["concept"]:
        raise ValueError("match numbered OFF, ON and OFF control media to the readings")
    if not all(separation(calibration[name]) >= 5 for name in ("temporal", "audio")):
        raise ValueError("uncalibrated instrument")
    frames = observations["frames"]
    if set(frames) != {"1", "9", "17"}:
        raise ValueError("require exactly the registered frames")
    off_values, on_values, damages, checks = [], [], [], []
    for n in ("1", "9", "17"):
        row = frames[n]
        if row["image_sha256"] != [ref["frames"][n], on["frames"][n]]:
            raise ValueError("frame identity changed")
        off_values.append(unit(row["off"]))
        on_values.append(unit(row["on"]))
        damages.append(unit(row["damage"]))
        checks.extend(unit(row["frame_checks"][key]) for key in RUBRIC["frame_checks"])
    if any(0.5 <= v < 0.8 for v in checks) and max(checks) < 0.8:
        raise ValueError("unresolved frame integrity")
    delta, variation = [], []
    for channel in range(2):
        levels = [x["rms_dbfs"][channel] for x in (ref, on, control)]
        if any(type(v) not in (float, int) or not math.isfinite(v) for v in levels):
            raise ValueError("undefined channel dB difference")
        delta.append(abs(levels[1] - levels[0]))
        variation.append(abs(levels[2] - levels[0]))
    if type(observations["speech"]) is not bool:
        raise ValueError("panel speech flag required")
    speech_ok = True
    if observations["speech"]:
        off_words, on_words = (transcript(observations["transcripts"][key]) for key in ("off", "on"))
        speech_ok = bool(off_words) and off_words == on_words
    sound = unit(observations["audio_change"])
    sound_control = unit(observations["audio_control_change"])
    return {"off": fmean(off_values), "on": fmean(on_values),
            "effect": fmean(on_values) - fmean(off_values), "damage": fmean(damages),
            "temporal_off": unit(observations["temporal_off"]),
            "temporal": unit(observations["temporal_on"]), "audio_db_delta": delta,
            "audio_db_control": variation, "audio_change": sound, "audio_control_change": sound_control,
            "audio_pass": speech_ok and sound <= sound_control and all(a <= b for a, b in zip(delta, variation)),
            "frame_integrity": "fail" if max(checks) >= 0.8 else "pass"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("off", "on", "off_control", "readings", "calibration"):
        ap.add_argument(name, type=Path)
    paths = vars(ap.parse_args()).values()
    print(json.dumps(evaluate(*(json.loads(p.read_text()) for p in paths)), allow_nan=False))
