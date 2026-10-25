"""Validate the locked one-factor RetinexNorm ablation configurations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import ABLATION_SPECS, load_config, validate_ablation_config
from utils.reproducibility import canonical_json_hash, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit RetinexNorm ablation configs")
    parser.add_argument("--config_dir", default="configs/ablations")
    parser.add_argument("--output", default="outputs/ablation_config_audit.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_dir = Path(args.config_dir)
    config_paths = sorted(config_dir.glob("*.yaml"))
    if not config_paths:
        raise FileNotFoundError(f"No YAML configs found in {config_dir}")

    records: list[dict] = []
    seen: set[str] = set()
    for path in config_paths:
        config = load_config(path)
        protocol = validate_ablation_config(config, path)
        if protocol is None:
            raise ValueError(f"Not a RetinexNorm ablation config: {path}")
        ablation_id = protocol["id"]
        if ablation_id in seen:
            raise ValueError(f"Duplicate ablation id: {ablation_id}")
        seen.add(ablation_id)
        records.append(
            {
                "id": ablation_id,
                "display_name": config["experiment"].get("display_name", ablation_id),
                "config": str(path),
                "resolved_config_hash": canonical_json_hash(config),
                "changes": protocol["changes"],
            }
        )

    missing = sorted(set(ABLATION_SPECS) - seen)
    unexpected = sorted(seen - set(ABLATION_SPECS))
    if missing or unexpected:
        raise ValueError(f"Ablation suite mismatch: missing={missing}, unexpected={unexpected}")

    payload = {
        "status": "pass",
        "reference": "configs/default.yaml",
        "n_configs": len(records),
        "ablations": records,
    }
    write_json(args.output, payload)
    print(f"Ablation config audit passed: {len(records)} configs")
    for record in records:
        print(f"  {record['id']}: {record['changes'] or 'full model reference'}")
    print(f"Audit saved to: {args.output}")


if __name__ == "__main__":
    main()
