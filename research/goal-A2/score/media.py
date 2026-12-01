"""Extract the three registered frames and the original stereo signal. No model calls."""
import argparse
import hashlib
import json
import math
import subprocess
import wave
from pathlib import Path

import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def decode(path, args):
    return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-threads", "1",
                                    "-filter_threads", "1", "-i", str(path), *args, "-"])


def prepare(path, out):
    streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames",
        "-show_streams", "-of", "json", str(path)]))["streams"]
    video, = [s for s in streams if s["codec_type"] == "video"]
    audio, = [s for s in streams if s["codec_type"] == "audio"]
    if (int(video["nb_read_frames"]), video["width"], video["height"], video["avg_frame_rate"],
            audio["channels"], int(audio["sample_rate"])) != (17, 768, 512, "24/1", 2, 48000):
        raise ValueError("expected native 768x512, 17 frames at 24 fps and stereo 48 kHz")
    out.mkdir(parents=True, exist_ok=False)
    result = {"clip_sha256": digest(path.read_bytes()), "frames": {}}
    for number in (1, 9, 17):
        png = decode(path, ["-map", "0:v:0", "-vf", f"select=eq(n\\,{number-1})", "-frames:v", "1",
                            "-c:v", "png", "-threads", "1", "-f", "image2pipe"])
        if not png.startswith(b"\x89PNG"):
            raise ValueError("missing decoded frame")
        (out / f"frame-{number}.png").write_bytes(png)
        result["frames"][str(number)] = digest(png)
    pcm = decode(path, ["-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "f32le"])
    values = np.frombuffer(pcm, dtype="<f4").reshape(-1, 2)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("invalid decoded audio")
    rms = np.sqrt(np.mean(values.astype(np.float64) ** 2, axis=0))
    result.update(audio_pcm_sha256=digest(pcm), audio_samples_per_channel=len(values),
                  rms_dbfs=[20 * math.log10(v) if v > 0 else None for v in rms])
    with wave.open(str(out / "audio.wav"), "wb") as wav:
        wav.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        wav.writeframes(np.rint(np.clip(values, -1, 1) * 32767).astype("<i2").tobytes())
    result["audio_wav_sha256"] = digest((out / "audio.wav").read_bytes())
    result["decoded_video_sha256"] = digest(decode(path, ["-map", "0:v:0", "-pix_fmt", "rgb24",
                                                               "-threads", "1", "-f", "rawvideo"]))
    (out / "media.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clip", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    print(json.dumps(prepare(args.clip, args.out), sort_keys=True))
