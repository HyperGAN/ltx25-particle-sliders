"""Registered per-concept decision for complete three-seed matched result sets."""
from math import isfinite
from statistics import fmean, stdev


def exact_off(base, repeated_base, zero):
    fields = ("decoded_video_sha256", "audio_pcm_sha256")
    if any(base[k] != repeated_base[k] for k in fields):
        return "unmeasured"
    return "pass" if all(base[k] == zero[k] for k in fields) else "fail"


def compare(base, candidate, *, panel, development_sd):
    """Each mapping is keyed by training seed, then by registered prompt id."""
    if panel not in ("development", "held-out") or not isfinite(development_sd) or development_sd < 0:
        raise ValueError("require a frozen panel and development baseline SD")
    if set(base) != {1, 2, 3} or set(candidate) != set(base):
        raise ValueError("three distinct registered training seeds required")
    threshold = max(0.05 if panel == "development" else 0.04, development_sd)
    gains, damages, temporals, baseline, monotone = [], [], [], [], []
    audio_ok, off_ok, integrity_ok = True, True, True
    cases = set(base[1])
    if len(cases) != 6:
        raise ValueError("six registered prompts for each concept")
    for seed in sorted(base):
        if set(base[seed]) != cases or set(candidate[seed]) != cases:
            raise ValueError("unmatched cases")
        left, right = base[seed], candidate[seed]
        def mean(rows, field):
            vals = [rows[k][field] for k in cases]
            if any(type(v) not in (float, int) or not isfinite(v) for v in vals):
                raise ValueError("missing reading")
            return fmean(vals)
        baseline.append(mean(left, "effect"))
        gains.append(mean(right, "effect") - baseline[-1])
        damages.append(mean(right, "damage") - mean(left, "damage"))
        temporals.append(mean(right, "temporal") - mean(left, "temporal"))
        monotone.append(mean(right, "effect_zero") <= mean(right, "effect_half") <= mean(right, "effect"))
        for k in cases:
            for record in (left[k], right[k]):
                if type(record["audio_pass"]) is not bool:
                    raise ValueError("audio preservation unmeasured")
                if record["off_exact"] not in ("pass", "fail") or record["frame_integrity"] not in ("pass", "fail"):
                    raise ValueError("unresolved OFF or frame integrity")
                off_ok &= record["off_exact"] == "pass"
                integrity_ok &= record["frame_integrity"] == "pass"
            audio_ok &= not left[k]["audio_pass"] or right[k]["audio_pass"]
    if panel == "development" and abs(stdev(baseline) - development_sd) > 1e-12:
        raise ValueError("development SD differs from registered baseline")
    ordering = sum(value > 0 for value in gains)
    passes = (fmean(gains) >= threshold and ordering >= 2 and max(fmean(damages), fmean(temporals)) <= 0.05
              and audio_ok and integrity_ok and off_ok and sum(monotone) >= 2)
    return {"seed_order": [1, 2, 3], "effect_gains": gains, "threshold": threshold,
            "ordering": ordering, "damage_deltas": damages, "temporal_deltas": temporals,
            "monotone_seeds": sum(monotone), "audio_preserved": audio_ok, "passes": passes}
