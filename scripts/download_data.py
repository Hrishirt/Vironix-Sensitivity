#!/usr/bin/env python
"""Download raw GDSC datasets into ``data/raw``."""
from __future__ import annotations

import argparse

from drug_pipeline.data.download import download_all
from drug_pipeline.logging_conf import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GDSC raw data.")
    parser.add_argument("--force", action="store_true", help="Re-download even if present.")
    args = parser.parse_args()

    setup_logging()
    files = download_all(force=args.force)
    print("Downloaded:")
    for field, path in files.__dict__.items():
        print(f"  {field}: {path}")


if __name__ == "__main__":
    main()
