"""Recompute the published matched rate tie and fixed-schedule gains from their records."""
import json
import math
import subprocess
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "backends/ltx25-native/docs"
OLD = "ffc51b2df3c0644c6cd763fda8cb43f55c59436b"


def scheduled():
    development = json.loads((DOCS / "warm-sunset-raw3-seed7-scheduled-strength.json").read_text())
    record = json.loads((DOCS / "warm-sunset-raw3-two-case-scheduled-strength.json").read_text())
    assert development["raw_sha256"] == record["raw_sha256"]
    held = record["heldout"]["arms"]
    summary = {}
    for name, expected in record["mean_gains"].items():
        a = development["arms"][name]
        b = held[name]
        assert a["whole_AV"] == b["whole_AV"] == {"video": "pass", "audio": "pass"}
        gain = b["intensity"] - held["shared-off"]["intensity"]
        assert math.isclose(gain, b["effect_gain"], abs_tol=1e-15)
        assert math.isclose(expected, fmean([a["effect_gain"], gain]), abs_tol=1e-15)
        summary[name] = {"seed7": a["effect_gain"], "seed2307": gain, "mean": expected,
                         "strengths": b["effective_strengths"]}
    return {"raw_sha256": record["raw_sha256"], "schedule_gains": summary,
            "sigmas": record["actual_sigmas"], "earlier_unresolved": record["earlier_unresolved_seed"]}


if __name__ == "__main__":
    old = "backends/ltx25-native95/recipes/warm-sunset-RAW32-provisional.json"
    recipe = json.loads(subprocess.check_output(["git", "-C", str(ROOT), "show", f"{OLD}:{old}"]))
    compared = recipe["comparison"]
    gains = {name: compared[name + "_ON_mean"] - compared["shared_OFF_mean"] for name in ("G001", "G012")}
    assert all(gain == compared[name + "_mean_gain"] for name, gain in gains.items())
    assert gains["G001"] == gains["G012"] and recipe["selected_unique_rate"] is None
    print(json.dumps({"source": OLD, "archived_rate_comparison": {
                          "gains": gains, "number_of_cases": compared["matched_cases"],
                          "saved_horizon": compared["saved_horizon"], "raw_update": compared["completed_updates_per_arm"],
                          "shared_OFF": compared["shared_OFF_mean"], "profile": recipe["dependencies"]["PG_version"],
                          "fixed_actual_D": recipe["fixed_actual_D"], "selected_rate": recipe["selected_unique_rate"]},
                      "archived_fixed_schedule": scheduled()}, sort_keys=True))
