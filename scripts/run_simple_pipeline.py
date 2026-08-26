#!/usr/bin/env python3
"""Run OCRio's minimal layout/text/formula pipeline on one image."""

from __future__ import annotations

import argparse
import json

from src.pipeline import get_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Path to an image document")
    parser.add_argument("--output", help="Optional JSON output path")
    args = parser.parse_args()

    result = get_pipeline().predict(args.image)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
