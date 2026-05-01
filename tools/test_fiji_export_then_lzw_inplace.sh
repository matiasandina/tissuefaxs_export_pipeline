#!/bin/bash
# One-file test for the practical batch route:
# Fiji reads .tfcyto series 0, rotates 180 degrees, saves TIFF, then Python
# atomically rewrites that TIFF with LZW compression after pixel verification.
#
# Usage:
#   FIJI_DIR=/home/mandina/Fiji \
#     bash tools/test_fiji_export_then_lzw_inplace.sh "/path/to/Region 001.tfcyto"
#
# Optional:
#   OUT=/tmp/region001_rotated_lzw_channels.tiff

set -euo pipefail

TFCYTO="${1:?Usage: $0 <path-to-Region.tfcyto>}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIJI_DIR="${FIJI_DIR:-/home/mandina/Fiji}"
FIJI_BIN="${FIJI_BIN:-${FIJI_DIR}/fiji-linux-x64}"
MACRO="${ROOT_DIR}/tools/export_tfcyto.ijm"
OUT="${OUT:-/tmp/$(basename "${TFCYTO%.tfcyto}")_rotated_lzw_channels.tiff}"

if [[ ! -f "$TFCYTO" ]]; then
    echo "ERROR: input not found: $TFCYTO" >&2
    exit 1
fi

if [[ ! -x "$FIJI_BIN" ]]; then
    if [[ -x "${FIJI_DIR}/ImageJ-linux64" ]]; then
        FIJI_BIN="${FIJI_DIR}/ImageJ-linux64"
    else
        echo "ERROR: Fiji binary not found. Set FIJI_DIR or FIJI_BIN." >&2
        exit 1
    fi
fi

rm -f "$OUT" "$OUT.lzw.tmp"
mkdir -p "$(dirname "$OUT")"

echo "Input:  $TFCYTO"
echo "Output: $OUT"
echo "Fiji:   $FIJI_BIN"
echo

echo "== 1. Fiji export + rotate =="
"$FIJI_BIN" --headless -eval "runMacro(\"${MACRO}\", \"${TFCYTO}|${OUT}\");"

if [[ ! -s "$OUT" ]]; then
    echo "ERROR: Fiji did not create output TIFF: $OUT" >&2
    exit 1
fi

echo
echo "== 2. Report pre-compression TIFF =="
uv run python "${ROOT_DIR}/tools/tiff_report.py" "$OUT"

echo
echo "== 3. LZW-compress in place with pixel verification =="
uv run python "${ROOT_DIR}/tools/compress_tiff_lzw_inplace.py" "$OUT"

echo
echo "== 4. Report final TIFF =="
uv run python "${ROOT_DIR}/tools/tiff_report.py" "$OUT" --hash

echo
echo "Done. Success criterion: final compression_tags should be LZW."
