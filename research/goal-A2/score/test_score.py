"""Regression checks for matched AV evidence; all numeric decisions here are invented fixtures."""
import csv
from pathlib import Path
from unittest import TestCase

from score_pair import RUBRIC, RUBRIC_HASH, evaluate, separation
from parse_run import parse

ROOT = Path(__file__).resolve().parents[3]


class OfflineScore(TestCase):
    def setUp(self):
        self.cal = {"rubric_sha256": RUBRIC_HASH}
        for k in ("temporal", "audio"):
            self.cal[k] = [{"pair": str(i), "good": 0.1, "broken": 0.9} for i in range(6)]
        self.media = [{"clip_sha256": role, "frames": {str(i): role + str(i) for i in (1, 9, 17)},
                       "rms_dbfs": [-20 + n, -21 + n]} for n, role in enumerate(("off", "on", "control"))]
        self.obs = {"clips": ["off", "on", "control"], "rubric_sha256": RUBRIC_HASH, "concept": "smile",
                    "speech": True, "transcripts": {"off": "Wait.", "on": "wait"}, "temporal_off": 0,
                    "temporal_on": 0.1, "audio_change": 0.1, "audio_control_change": 0.2, "frames": {}}
        for i in ("1", "9", "17"):
            self.obs["frames"][i] = {"image_sha256": ["off" + i, "on" + i], "off": 0.2, "on": 0.5,
                                     "damage": 0.1, "frame_checks": dict.fromkeys(RUBRIC["frame_checks"], 0.1)}

    def evaluate(self):
        return evaluate(*self.media, self.obs, self.cal)

    def test_paired_score_and_audio_control(self):
        self.assertAlmostEqual(self.evaluate()["effect"], 0.3)
        self.assertTrue(self.evaluate()["audio_pass"])
        self.media[1]["rms_dbfs"][1] = -2
        self.assertFalse(self.evaluate()["audio_pass"])

    def test_unmeasured_and_reversed_media(self):
        self.obs["frames"]["9"]["on"] = None
        with self.assertRaises(ValueError):
            self.evaluate()
        self.obs["clips"].reverse()
        with self.assertRaisesRegex(ValueError, "numbered"):
            self.evaluate()

    def test_calibration_ties_and_missing_speech(self):
        self.obs["transcripts"]["off"] = ""
        self.assertFalse(self.evaluate()["audio_pass"])
        for r in self.cal["audio"][:2]:
            r["broken"] = r["good"]
        self.assertEqual(separation(self.cal["audio"]), 4)
        with self.assertRaisesRegex(ValueError, "uncalibrated"):
            self.evaluate()

    def test_registration_and_pins(self):
        self.assertEqual(parse(ROOT, None)["particlegan"], "0.11.1")
        seen = set()
        for panel in ("development", "held-out"):
            with (ROOT / "research/goal-A2/panels" / (panel + ".tsv")).open() as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual(len(rows), 12)
            for concept in ("smile", "chiaroscuro"):
                groups = [r["group"] for r in rows if r["concept"] == concept]
                self.assertCountEqual(groups, ["people"] * 3 + ["scene"] * 3)
            for r in rows:
                self.assertTrue(seen.isdisjoint([r["id"], r["prompt"], r["render_seed"]]))
                seen.update([r["id"], r["prompt"], r["render_seed"]])

    def test_heldout_decision_and_off(self):
        from copy import deepcopy
        from qualification import compare, exact_off
        record = {**self.evaluate(), "effect_zero": 0.0, "effect_half": 0.15, "off_exact": "pass"}
        base = {seed: {k: dict(record) for k in range(6)} for seed in (1, 2, 3)}
        arm = deepcopy(base)
        for rows in arm.values():
            for row in rows.values():
                row["effect"] += 0.06
        self.assertTrue(compare(base, arm, panel="held-out", development_sd=0.02)["passes"])
        arm[1][0]["audio_pass"] = False
        self.assertFalse(compare(base, arm, panel="held-out", development_sd=0.02)["passes"])
        identity = {"decoded_video_sha256": "a", "audio_pcm_sha256": "b"}
        different = {**identity, "audio_pcm_sha256": "c"}
        self.assertEqual(exact_off(identity, identity, different), "fail")
        self.assertEqual(exact_off(identity, different, identity), "unmeasured")
