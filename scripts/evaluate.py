#!/usr/bin/env python
"""Run the research-grade evaluation suite and build the Markdown report.

Steps: cross-validated benchmark (baselines + GBM, two regimes), per-drug
correlation, optional known drug-target recovery, then compose the report.
"""
from __future__ import annotations

import argparse

from drug_pipeline.logging_conf import setup_logging
from drug_pipeline.pipeline.evaluate import run_evaluation
from drug_pipeline.pipeline.report import build_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate drug-sensitivity models.")
    parser.add_argument("--n-splits", type=int, default=4)
    parser.add_argument("--max-rows", type=int, default=60000,
                        help="Subsample (cell-line x drug) pairs for tractable CV.")
    parser.add_argument("--no-gbm", action="store_true", help="Skip GBM in CV (faster).")
    parser.add_argument("--targets", action="store_true",
                        help="Also run SHAP known drug-target recovery (needs artifacts).")
    parser.add_argument("--target-cells", type=int, default=25)
    args = parser.parse_args()

    setup_logging()
    run_evaluation(n_splits=args.n_splits, run_gbm=not args.no_gbm, max_rows=args.max_rows)
    if args.targets:
        from drug_pipeline.explain.known_associations import run_known_association_check

        run_known_association_check(n_cell_lines=args.target_cells)
    path = build_report()
    print(f"\nReport written to: {path}")


if __name__ == "__main__":
    main()
