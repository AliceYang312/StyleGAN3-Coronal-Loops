"""Run one fresh training job and evaluate its final EMA checkpoint."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from local_utils import (environment_report, find_checkpoint, require_cuda,
                         validate_split, write_json)

ROOT = Path(__file__).resolve().parent
PROFILES = {
    "baseline": ("data_train_test_gray", 8, 11, 1.0),
    "graded-r7": ("data_graded_mask_r7_sigma1.5", 9, 11, 1.05),
}


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PROFILES, default="baseline",
                   help="baseline: README settings; graded-r7: old test.py settings, requires preprocessed data")
    p.add_argument("--data", type=Path, help="Training split containing images/ and masks/")
    p.add_argument("--test-data", type=Path, help="Held-out split containing images/ and masks/")
    p.add_argument("--outdir", type=Path, default=ROOT / "training-runs/local",
                   help="Parent for a new isolated run on every invocation")
    p.add_argument("--kimg", type=positive_int, default=100)
    p.add_argument("--batch", type=positive_int, default=4)
    p.add_argument("--batch-gpu", type=positive_int, default=2)
    p.add_argument("--mbstd-group", type=positive_int, default=2)
    p.add_argument("--test-batch", type=positive_int, default=2)
    p.add_argument("--workers", type=positive_int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tick", type=positive_int, default=4)
    p.add_argument("--snap", type=positive_int, default=10)
    p.add_argument("--cutoff-start", type=int)
    p.add_argument("--cutoff-end", type=int)
    p.add_argument("--cutoff-scale", type=float)
    p.add_argument("--dry-run", action="store_true", help="Validate all pairs and run train.py --dry-run; no CUDA needed")
    p.add_argument("--smoke-test", action="store_true", help="Real CUDA training for 1 kimg, checkpoint reload, and four test pairs")
    p.add_argument("--check-only", action="store_true", help="Print environment and check CUDA/toolchain prerequisites; no compilation")
    return p


def training_command(args, data, test_data, outdir):
    return [sys.executable, str(ROOT / "train.py"),
            f"--outdir={outdir}", "--cfg=stylegan3-t", f"--data={data}",
            f"--test-data={test_data}", "--gpus=1", f"--batch={args.batch}",
            f"--batch-gpu={args.batch_gpu}", f"--mbstd-group={args.mbstd_group}",
            "--gamma=8", "--metrics=none", "--aug=noaug",
            f"--kimg={args.kimg}", f"--tick={args.tick}", f"--snap={args.snap}",
            f"--seed={args.seed}", f"--workers={args.workers}",
            f"--cutoff-start={args.cutoff_start}", f"--cutoff-end={args.cutoff_end}",
            f"--cutoff-scale={args.cutoff_scale}", f"--desc=local-{args.profile}"]


def run_command(command):
    print("+ " + shlex.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.check_only:
        report = environment_report()
        import json
        print(json.dumps(report, indent=2))
        require_cuda(report)
        print("CUDA/toolchain prerequisites found; run --smoke-test to verify compilation and training.")
        return
    if args.seed < 0 or args.seed >= 2**32:
        p.error("--seed must be in [0, 2**32)")
    if args.batch % args.batch_gpu or args.batch_gpu % args.mbstd_group:
        p.error("--batch must be divisible by --batch-gpu, and --batch-gpu by --mbstd-group")
    folder, start, end, scale = PROFILES[args.profile]
    for key, default in (("cutoff_start", start), ("cutoff_end", end), ("cutoff_scale", scale)):
        if getattr(args, key) is None:
            setattr(args, key, default)
    if not 0 <= args.cutoff_start <= args.cutoff_end <= 14 or not 0.01 <= args.cutoff_scale < float("inf"):
        p.error("cutoff requires 0 <= start <= end <= 14 and finite scale >= 0.01")
    if args.smoke_test:
        args.kimg = args.tick = args.snap = 1
    data = (args.data or ROOT / folder / "train").expanduser().resolve()
    test_data = (args.test_data or ROOT / folder / "test").expanduser().resolve()
    if data == test_data:
        p.error("Training and test splits must be different directories")
    train_info = validate_split(data)
    test_info = validate_split(test_data, train_info["resolution"])
    print(f"Validated {train_info['count']} train + {test_info['count']} test pairs "
          f"at {train_info['resolution']}x{train_info['resolution']}.", flush=True)
    outdir = args.outdir.expanduser().resolve()
    if args.dry_run:
        command = training_command(args, data, test_data, outdir / "DRY-RUN" / "training")
        run_command(command + ["--dry-run"])
        print("No training or inference executed. A real run will evaluate its own final checkpoint.")
        return
    report = environment_report()
    require_cuda(report)
    import training.training_loop  # noqa: F401
    import training.networks_stylegan3  # noqa: F401
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(tempfile.mkdtemp(prefix=f"{stamp}-{args.profile}-", dir=outdir))
    command = training_command(args, data, test_data, run / "training")
    write_json(run / "environment.json", report)
    (run / "requirements-observed.txt").write_text("".join(
        f"{name}=={version}\n" for name, version in report["packages"].items()), encoding="utf-8")
    manifest = {"profile": args.profile, "smoke_test": args.smoke_test,
                "train": train_info, "test": test_info, "train_command": command,
                "status": "training"}
    write_json(run / "pipeline.json", manifest)
    try:
        run_command(command)
        checkpoint = find_checkpoint(run / "training", args.kimg)
        test_command = [sys.executable, str(ROOT / "test.py"), f"--network={checkpoint}",
                        f"--test-data={test_data}", f"--outdir={run / 'test-results'}",
                        f"--batch-gpu={args.test_batch}", f"--seed={args.seed}"]
        if args.smoke_test:
            test_command.append("--max-samples=4")
        manifest.update(status="testing", checkpoint=str(checkpoint), test_command=test_command)
        write_json(run / "pipeline.json", manifest)
        run_command(test_command)
        manifest["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        write_json(run / "pipeline.json", manifest)
    print(f"Training + testing completed: {run}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, ImportError, subprocess.CalledProcessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
