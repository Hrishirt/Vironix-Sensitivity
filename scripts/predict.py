#!/usr/bin/env python
"""Command-line single prediction (handy for smoke-testing the model)."""
from __future__ import annotations

import argparse
import json

from drug_pipeline.api.service import get_service
from drug_pipeline.logging_conf import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict drug sensitivity.")
    parser.add_argument("--cell-line", required=True)
    parser.add_argument("--smiles", required=True)
    parser.add_argument("--model", choices=["gbm", "mlp"], default="gbm")
    parser.add_argument("--drug-name", default=None)
    parser.add_argument("--no-summary", action="store_true")
    args = parser.parse_args()

    setup_logging()
    svc = get_service()
    result = svc.predict(
        cell_line=args.cell_line,
        smiles=args.smiles,
        model=args.model,
        drug_name=args.drug_name,
        include_summary=not args.no_summary,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
