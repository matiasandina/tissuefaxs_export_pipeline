#!/usr/bin/env python3
"""Rewrite a TIFF with LZW compression and verify pixel identity."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import tifffile


def sha256_pixels(data) -> str:
    return hashlib.sha256(data.tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--no-imagej", action="store_true", help="write plain TIFF instead of ImageJ TIFF")
    args = parser.parse_args()

    with tifffile.TiffFile(args.input) as tif:
        series = tif.series[0]
        data = series.asarray()
        axes = getattr(series, "axes", None)

    before = sha256_pixels(data)
    if axes == "IYX" and data.ndim == 3 and data.shape[0] <= 8:
        axes = "CYX"
    metadata = {"axes": axes} if axes else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        tifffile.imwrite(
            args.output,
            data,
            compression="lzw",
            imagej=not args.no_imagej,
            metadata=metadata,
            bigtiff=data.nbytes >= 4 * 1024**3,
        )
    except Exception as exc:
        if args.no_imagej:
            raise
        print(f"imagej_lzw_write_failed: {type(exc).__name__}: {exc}")
        print("retrying_as_plain_tiff: True")
        tifffile.imwrite(
            args.output,
            data,
            compression="lzw",
            metadata=metadata,
            bigtiff=data.nbytes >= 4 * 1024**3,
        )

    with tifffile.TiffFile(args.output) as tif:
        written = tif.series[0].asarray()
        compressions = sorted({page.compression.name for page in tif.pages})

    after = sha256_pixels(written)
    print(f"input: {args.input}")
    print(f"output: {args.output}")
    print(f"input_size_bytes: {args.input.stat().st_size}")
    print(f"output_size_bytes: {args.output.stat().st_size}")
    print(f"compression_tags: {','.join(compressions)}")
    print(f"pixel_sha256_before: {before}")
    print(f"pixel_sha256_after: {after}")
    print(f"pixels_identical: {before == after}")
    if before != after:
        raise SystemExit("ERROR: pixels changed during compression")


if __name__ == "__main__":
    main()
