#!/usr/bin/env python
"""Run the full training pipeline and print held-out metrics."""
from __future__ import annotations

import argparse
import json

from drug_pipeline.logging_conf import setup_logging
from drug_pipeline.pipeline.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train drug-sensitivity models.")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-db", action="store_true", help="Skip seeding Postgres.")
    args = parser.parse_args()

    setup_logging()
    manifest = run_training(
        test_fraction=args.test_fraction, seed=args.seed, seed_db=not args.no_db
    )
    print("\n=== Held-out metrics ===")
    print(json.dumps(manifest["metrics"], indent=2))


if __name__ == "__main__":
    main()
