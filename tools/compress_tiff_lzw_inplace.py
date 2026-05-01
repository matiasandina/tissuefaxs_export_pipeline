#!/usr/bin/env python3
"""Atomically replace a TIFF with an LZW-compressed copy after verification."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import tifffile


def sha256_pixels(data) -> str:
    return hashlib.sha256(data.tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--keep-backup",
        action="store_true",
        help="keep the original as <path>.uncompressed.bak instead of deleting it",
    )
    parser.add_argument(
        "--no-imagej",
        action="store_true",
        help="write plain TIFF instead of ImageJ TIFF",
    )
    args = parser.parse_args()

    path = args.path
    tmp = path.with_name(path.name + ".lzw.tmp")
    backup = path.with_name(path.name + ".uncompressed.bak")

    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        data = series.asarray()
        axes = getattr(series, "axes", None)
        before_compressions = sorted({page.compression.name for page in tif.pages})

    if axes == "IYX" and data.ndim == 3 and data.shape[0] <= 8:
        axes = "CYX"
    metadata = {"axes": axes} if axes else None
    before_hash = sha256_pixels(data)

    try:
        tifffile.imwrite(
            tmp,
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
            tmp,
            data,
            compression="lzw",
            metadata=metadata,
            bigtiff=data.nbytes >= 4 * 1024**3,
        )

    with tifffile.TiffFile(tmp) as tif:
        written = tif.series[0].asarray()
        after_compressions = sorted({page.compression.name for page in tif.pages})

    after_hash = sha256_pixels(written)
    if before_hash != after_hash:
        tmp.unlink(missing_ok=True)
        raise SystemExit("ERROR: pixels changed during LZW compression")
    if after_compressions != ["LZW"]:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"ERROR: expected LZW compression, got {after_compressions}")

    original_size = path.stat().st_size
    compressed_size = tmp.stat().st_size

    if args.keep_backup:
        os.replace(path, backup)
        os.replace(tmp, path)
    else:
        os.replace(tmp, path)

    print(f"path: {path}")
    print(f"original_compression_tags: {','.join(before_compressions)}")
    print(f"new_compression_tags: {','.join(after_compressions)}")
    print(f"original_size_bytes: {original_size}")
    print(f"compressed_size_bytes: {compressed_size}")
    print(f"pixels_identical: True")
    if args.keep_backup:
        print(f"backup: {backup}")


if __name__ == "__main__":
    main()
