#!/usr/bin/env python3
"""Report TIFF shape, dtype, compression tags, and optional pixel hash."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import tifffile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--hash", action="store_true", help="read pixels and print SHA256")
    args = parser.parse_args()

    with tifffile.TiffFile(args.path) as tif:
        series = tif.series[0]
        compressions = sorted({page.compression.name for page in tif.pages})
        print(f"path: {args.path}")
        print(f"size_bytes: {args.path.stat().st_size}")
        print(f"series_shape: {series.shape}")
        print(f"series_dtype: {series.dtype}")
        print(f"pages: {len(tif.pages)}")
        print(f"compression_tags: {','.join(compressions)}")
        print(f"is_bigtiff: {tif.is_bigtiff}")

        if args.hash:
            data = series.asarray()
            digest = hashlib.sha256(data.tobytes()).hexdigest()
            print(f"pixel_sha256: {digest}")


if __name__ == "__main__":
    main()
