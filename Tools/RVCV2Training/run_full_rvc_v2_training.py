#!/usr/bin/env python3
"""Run the upstream full RVC v2 F0 training pipeline.

This intentionally delegates training to the official RVC implementation.
It does not substitute the lightweight ONNX speaker-vector adaptation graph.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rvc-root", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument("--sample-rate", type=int, choices=(40000, 48000), default=40000)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--pretrained-dir", type=Path)
    p.add_argument("--index-dir", type=Path)
    p.add_argument("--skip-preprocess", action="store_true")
    p.add_argument("--skip-f0", action="store_true")
    p.add_argument("--skip-hubert", action="store_true")
    p.add_argument("--skip-index", action="store_true")
    p.add_argument("--full-checkpoints", action="store_true",
                   help="Keep every large G/D checkpoint instead of only the latest.")
    p.add_argument("--fp32", action="store_true",
                   help="Disable mixed precision for feature extraction and training.")
    return p.parse_args()


def run(command: list[str], cwd: Path, env: dict[str, str]) -> None:
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def main() -> None:
    args = parse_args()
    root = args.rvc_root.expanduser().resolve()
    dataset = args.dataset.expanduser().resolve()
    if not root.is_dir() or not (root / "train" / "train.py").is_file():
        raise SystemExit("--rvc-root must point to an official RVC checkout containing train/train.py")
    if not dataset.is_dir():
        raise SystemExit("--dataset must be an existing directory containing this speaker's audio files")
    if not args.experiment or any(c in args.experiment for c in "/\\"):
        raise SystemExit("--experiment must be a simple folder name")
    if args.batch_size < 1 or args.epochs < 1 or args.save_every < 1 or args.workers < 1:
        raise SystemExit("batch-size, epochs, save-every, and workers must be positive")

    sr_name = "40k" if args.sample_rate == 40000 else "48k"
    pretrained = (args.pretrained_dir or root / "assets" / "pretrained_v2").expanduser().resolve()
    generator = pretrained / f"f0G{sr_name}.pth"
    discriminator = pretrained / f"f0D{sr_name}.pth"
    for required in (generator, discriminator):
        if not required.is_file():
            raise SystemExit(f"Missing official pretrained checkpoint: {required}")

    experiment_dir = root / "logs" / args.experiment
    experiment_dir.mkdir(parents=True, exist_ok=True)
    index_dir = (args.index_dir or root / "assets" / "indices").expanduser().resolve()
    index_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    py = sys.executable
    device = args.device
    use_half = not args.fp32

    if not args.skip_preprocess:
        run([py, "train/preprocess.py", str(dataset), str(args.sample_rate),
             str(args.workers), str(experiment_dir), "False", "3.7"], root, env)

    if not args.skip_f0:
        if device == "cuda":
            run([py, "train/dataset/extract_f0.py", "cuda", "1", "0",
                 str(args.gpu_id), str(experiment_dir), str(use_half)], root, env)
        else:
            run([py, "train/dataset/extract_f0.py", "cpu", str(experiment_dir),
                 str(args.workers), "rmvpe"], root, env)

    if not args.skip_hubert:
        if device == "cuda":
            run([py, "train/dataset/extract_hubert_feature.py",
                 f"cuda:{args.gpu_id}", "1", "0", str(args.gpu_id),
                 str(experiment_dir), "v2", str(use_half)], root, env)
        else:
            run([py, "train/dataset/extract_hubert_feature.py", "cpu", "1", "0",
                 str(experiment_dir), "v2", "False"], root, env)

    config = root / "configs" / "v2" / f"{sr_name}.json"
    if not config.is_file():
        raise SystemExit(f"Missing official RVC v2 config: {config}")
    filelist = experiment_dir / "filelist.txt"
    if not filelist.is_file() or not filelist.read_text(encoding="utf-8").strip():
        raise SystemExit("RVC filelist.txt is missing or empty; preprocessing/extraction did not finish")

    command = [py, "train/train.py", "-e", args.experiment,
               "-sr", sr_name, "-f0", "1", "-bs", str(args.batch_size),
               "-te", str(args.epochs), "-se", str(args.save_every),
               "-pg", str(generator), "-pd", str(discriminator),
               "-l", "0" if args.full_checkpoints else "1",
               "-c", "0", "-sw", "1", "-v", "v2"]
    if device == "cuda":
        command.extend(["-g", str(args.gpu_id)])
    run(command, root, env)

    if not args.skip_index:
        run([py, "train/train_index.py", args.experiment, "v2",
             str(index_dir), "8", "single"], root, env)

    report = {
        "format": "SwiftPKGforRVC.FullRVCv2TrainingRun",
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "rvc_root": str(root),
        "experiment": args.experiment,
        "sample_rate": args.sample_rate,
        "device": device,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "official_generator_checkpoint": generator.name,
        "official_discriminator_checkpoint": discriminator.name,
        "training_entrypoint": "official train/train.py",
        "objective": "official RVC v2 generator/discriminator adversarial training",
        "index_directory": str(index_dir) if not args.skip_index else None,
        "inference_export_next_step": "Tools/RVCV2Training/export_rvc_v2_checkpoint.py",
    }
    report_path = experiment_dir / "swiftpkgrvc_full_training.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Full RVC v2 training pipeline completed. Run report: {report_path}")


if __name__ == "__main__":
    main()
