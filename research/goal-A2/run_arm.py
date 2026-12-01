"""Enter a registered native operation with the admission supplied by the host runner."""
import argparse
import json
from pathlib import Path


def main(argv=None, *, admission=None):
    from ps_ltx25_execution.admission import DECODER, STORAGE, checked
    from ps_ltx25_execution import cli

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, required=True, help="training seed")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path, help="host-bound SessionConfig JSON")
    parser.add_argument("--operation", choices=("train", "sample-latents", "decode"), default="train")
    parser.add_argument("--stop-after", type=int, default=1)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--render-seed", type=int)
    parser.add_argument("--strength", type=float)
    parser.add_argument("--phase-record", type=Path)
    args = parser.parse_args(argv)
    checked(admission, DECODER if args.operation == "decode" else STORAGE)()
    if args.config is None:
        parser.error("an admitted operation requires its bound session config")
    config = json.loads(args.config.read_text())
    options = config["options"]
    if not args.arm or args.arm not in config["cohort"]:
        parser.error("session cohort must identify the registered arm")
    if (options["seed"] != args.seed or options["ema_decay"] is not None
            or config["backend"] != "ltx25_native_video"):
        parser.error("wrong backend, training seed or weight EMA")
    cmd = [args.operation, "--config", str(args.config), "--output", str(args.out)]
    if args.operation == "train":
        cmd += ["--stop-after", str(args.stop_after)]
        if args.resume:
            cmd += ["--resume", str(args.resume)]
    elif args.operation == "sample-latents":
        if None in (args.raw, args.prompt, args.render_seed, args.strength):
            parser.error("render requires RAW, prompt, render seed and strength")
        cmd += ["--raw", str(args.raw), "--prompt", args.prompt, "--seed",
                str(args.render_seed), "--strength", str(args.strength)]
    else:
        if args.phase_record is None:
            parser.error("decode requires the latent phase record")
        cmd += ["--phase-record", str(args.phase_record)]
    cli.main(cmd, admission=admission)


if __name__ == "__main__":
    main()
