"""Prepare blind temporal/audio decisions from six hash-verified historical native clips."""
import argparse
import hashlib
import io
import json
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from media import digest, prepare
from score_pair import RUBRIC_HASH, separation, unit

DOCS = Path(__file__).resolve().parents[3] / "backends/ltx25-native/docs"


def collect(roots, out):
    seven = json.loads((DOCS / "warm-sunset-raw3-seed7-scheduled-strength.json").read_text())["arms"]
    held = json.loads((DOCS / "warm-sunset-raw3-two-case-scheduled-strength.json").read_text())["heldout"]["arms"]
    arms = [(7, name, seven[name], "on_sha256") for name in ("early", "late")]
    arms += [(2307, name, held[name], "mp4_sha256") for name in ("shared-off", "constant", "early", "late")]
    by_hash = {}
    for root in roots:
        for path in sorted(root.rglob("*.mp4")):
            with path.open("rb") as stream:
                by_hash.setdefault(hashlib.file_digest(stream, "sha256").hexdigest(), path)
    out.mkdir(parents=True, exist_ok=False)
    items, key = {}, {}
    for index, (seed, arm, row, field) in enumerate(arms):
        sha = row[field]
        if row["whole_AV"] != {"video": "pass", "audio": "pass"}:
            raise ValueError("archive lacks independent AV checks")
        root = out / sha
        source = prepare(by_hash[sha], root)
        if source["clip_sha256"] != sha:
            raise ValueError("archive changed during extraction")
        first = Image.open(root / "frame-1.png").convert("RGB")
        last = Image.open(root / "frame-17.png").convert("RGB")
        # Deliberate endpoint jumps in lighting, geometry or composition.
        corrupted = (ImageOps.invert(last), ImageOps.flip(last),
                     Image.new("RGB", last.size, (0, 0, 0)))[index % 3]
        with wave.open(str(root / "audio.wav"), "rb") as wav:
            samples = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").reshape(-1, 2)
        ticks = np.arange(len(samples)) / 48000
        tone = np.broadcast_to(np.rint(10000 * np.sin(2 * np.pi * (240 + index * 120) * ticks))
                               .astype("<i2")[:, None], samples.shape)
        damaged_audio = (tone, np.zeros_like(samples), np.sign(samples).astype("<i2") * 12000)[index % 3]
        pair = f"{seed}-{arm}"
        key[pair] = {name: {} for name in ("audio", "temporal")}
        for label, frame, mix in (("good", last, samples), ("broken", corrupted, damaged_audio)):
            combined = Image.new("RGB", (first.width * 2, first.height))
            combined.paste(first, (0, 0))
            combined.paste(frame, (first.width, 0))
            image_bytes = io.BytesIO()
            combined.save(image_bytes, format="PNG")
            wav_bytes = io.BytesIO()
            with wave.open(wav_bytes, "wb") as wav:
                wav.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
                wav.writeframes(b"".join((samples.tobytes(), bytes(4800 * 4), mix.tobytes())))
            for name, suffix, data in (("temporal", "png", image_bytes.getvalue()),
                                       ("audio", "wav", wav_bytes.getvalue())):
                identity = digest(data)
                path = out / f"{identity}.{suffix}"
                path.write_bytes(data)
                items[identity] = {"task": name, "file": path.name}
                key[pair][name][label] = identity
    (out / "blind.json").write_text(json.dumps(items, sort_keys=True, indent=2))
    (out / "key.json").write_text(json.dumps(key, sort_keys=True, indent=2))
    print(json.dumps({"source_clips": len(arms), "blinded_decisions": len(items),
                      "source_seeds": [7, 2307], "key_sha256": digest((out/"key.json").read_bytes()),
                      "blind_sha256": digest((out/"blind.json").read_bytes()), "observed_decisions": 0}))


def qualify(folder, readings):
    key = json.loads((folder / "key.json").read_text())
    blind = json.loads((folder / "blind.json").read_text())
    if set(readings["values"]) != set(blind) or readings["rubric_sha256"] != RUBRIC_HASH:
        raise ValueError("require exactly the 24 media-bound decisions on the frozen rubric")
    result = {"rubric_sha256": RUBRIC_HASH}
    for name in ("temporal", "audio"):
        rows = []
        for pair, info in key.items():
            scores = {}
            for label, sha in info[name].items():
                if blind[sha]["task"] != name or digest((folder / blind[sha]["file"]).read_bytes()) != sha:
                    raise ValueError("calibration challenge changed")
                scores[label] = unit(readings["values"][sha])
            rows.append(dict(pair=pair, **scores))
        result[name] = rows
        result[name + "_ordered"] = separation(rows)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("out", type=Path)
    prep.add_argument("roots", type=Path, nargs="+")
    read = sub.add_parser("qualify")
    read.add_argument("folder", type=Path)
    read.add_argument("readings", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        collect(args.roots, args.out)
    else:
        qualify(args.folder, json.loads(args.readings.read_text()))
