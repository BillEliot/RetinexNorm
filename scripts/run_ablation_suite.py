"""Build and optionally execute the locked multi-seed ablation command suite."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import ABLATION_SPECS, load_config, validate_ablation_config


DEFAULT_ABLATIONS = tuple(name for name in ABLATION_SPECS if name != "full_k5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run locked RetinexNorm ablations")
    parser.add_argument("--stage", choices=("train", "evaluate", "summarize", "all"), default="all")
    parser.add_argument("--ablations", nargs="+", default=list(DEFAULT_ABLATIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    parser.add_argument(
        "--launcher",
        choices=("python", "torchrun"),
        default="python",
        help="Training launcher. Use torchrun explicitly for distributed training.",
    )
    parser.add_argument("--nproc_per_node", default="auto")
    parser.add_argument("--torchrun", default="torchrun")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--execute", action="store_true", help="Execute commands; otherwise print a dry run.")
    parser.add_argument("--overwrite_output", action="store_true")
    parser.add_argument(
        "--allow_fewer_seeds",
        action="store_true",
        help="Allow summarize/all with fewer than three seeds for engineering checks.",
    )
    return parser.parse_args()


def _config_map() -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for path in sorted((PROJECT_ROOT / "configs" / "ablations").glob("*.yaml")):
        config = load_config(path)
        protocol = validate_ablation_config(config, path)
        if protocol is not None:
            mapping[protocol["id"]] = path
    return mapping


def _run(command: list[str], execute: bool) -> None:
    print(subprocess.list2cmdline(command), flush=True)
    if execute:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def _output_root(config_path: Path) -> Path:
    config = load_config(config_path)
    root = Path(config["logging"]["output_dir"])
    return root if root.is_absolute() else PROJECT_ROOT / root


def main() -> None:
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must be unique")
    requires_multiseed = args.stage in ("summarize", "all")
    if requires_multiseed and len(args.seeds) < 3 and not args.allow_fewer_seeds:
        raise ValueError(
            "Paper summaries require at least three seeds. "
            "Train/evaluate individual seeds separately, then summarize with all seeds."
        )

    configs = _config_map()
    unknown = sorted(set(args.ablations) - set(configs))
    if unknown:
        raise ValueError(f"Unknown ablation ids: {unknown}; available={sorted(configs)}")

    for ablation_id in args.ablations:
        config_path = configs[ablation_id]
        config_arg = str(config_path.relative_to(PROJECT_ROOT))
        output_root = _output_root(config_path)
        run_dirs = [output_root / "ablations" / ablation_id / f"seed_{seed}" for seed in args.seeds]

        if args.stage in ("train", "all"):
            for seed in args.seeds:
                train_args = [
                    "scripts/train.py",
                    "--config", config_arg,
                    "--seed", str(seed),
                    "--run_name", f"ablations/{ablation_id}/seed_{seed}",
                ]
                if args.launcher == "torchrun":
                    command = [args.torchrun, f"--nproc_per_node={args.nproc_per_node}", *train_args]
                else:
                    command = [args.python, *train_args]
                if args.overwrite_output:
                    command.append("--overwrite_output")
                _run(command, args.execute)

        if args.stage in ("evaluate", "all"):
            for run_dir in run_dirs:
                checkpoint = run_dir / "checkpoints" / "best_model.pt"
                if args.execute and not checkpoint.is_file():
                    raise FileNotFoundError(f"Missing best checkpoint: {checkpoint}")
                _run(
                    [
                        args.python,
                        "scripts/evaluate.py",
                        "--config", config_arg,
                        "--checkpoint", str(checkpoint),
                        "--split", "test",
                        "--target_split", "test",
                        "--output_dir", str(run_dir / "test_eval"),
                    ],
                    args.execute,
                )

        if args.stage in ("summarize", "all"):
            metrics = [str(run_dir / "test_eval" / "metrics.json") for run_dir in run_dirs]
            if args.execute:
                missing = [path for path in metrics if not Path(path).is_file()]
                if missing:
                    raise FileNotFoundError(f"Missing evaluation metrics: {missing}")
            _run(
                [
                    args.python,
                    "scripts/summarize_multiseed.py",
                    "--metrics_files", *metrics,
                    "--output_dir", str(output_root / "ablations" / ablation_id / "multiseed_summary"),
                ],
                args.execute,
            )

    if not args.execute:
        print("Dry run only. Add --execute after checking the commands.")


if __name__ == "__main__":
    main()
