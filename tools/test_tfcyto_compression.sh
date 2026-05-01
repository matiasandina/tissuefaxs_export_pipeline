#!/bin/bash
# Test compression options on one .tfcyto before any batch export.
#
# Usage:
#   bash tools/test_tfcyto_compression.sh "/path/to/Region 001.tfcyto"
#
# Optional:
#   FIJI_DIR=/home/mandina/Fiji
#   OUT_DIR=/tmp/tfcyto_compression_test

set -euo pipefail

TFCYTO="${1:?Usage: $0 <path-to-Region.tfcyto>}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIJI_DIR="${FIJI_DIR:-/home/mandina/Fiji}"
FIJI_BIN="${FIJI_BIN:-${FIJI_DIR}/fiji-linux-x64}"
OUT_DIR="${OUT_DIR:-/tmp/tfcyto_compression_test_$(date +%Y%m%d_%H%M%S)}"
MACRO="${ROOT_DIR}/tools/export_tfcyto.ijm"
BF_LZW_MACRO="${ROOT_DIR}/tools/export_tfcyto_bioformats_lzw.ijm"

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

mkdir -p "$OUT_DIR"
echo "Input: $TFCYTO"
echo "Output dir: $OUT_DIR"
echo "Fiji: $FIJI_BIN"
echo "Python: $(uv run python --version 2>&1)"
echo

IMAGEJ_TIFF="${OUT_DIR}/imagej-save-rotated.tiff"
FIJI_BF_LZW_TIFF="${OUT_DIR}/fiji-bioformats-exporter-rotated-lzw.ome.tiff"
POST_LZW_TIFF="${OUT_DIR}/postprocess-rotated-lzw.tiff"
BF_LZW_TIFF="${OUT_DIR}/bfconvert-source-series0-lzw.tiff"

echo "== 1. Fiji open/rotate, then Bio-Formats Exporter LZW =="
if [[ ! -f "$BF_LZW_MACRO" ]]; then
    echo "SKIP: missing macro ${BF_LZW_MACRO}"
else
    set +e
    "$FIJI_BIN" --headless -eval "runMacro(\"${BF_LZW_MACRO}\", \"${TFCYTO}|${FIJI_BF_LZW_TIFF}\");"
    status=$?
    set -e
    if [[ "$status" -eq 0 && -s "$FIJI_BF_LZW_TIFF" ]]; then
        uv run python "${ROOT_DIR}/tools/tiff_report.py" "$FIJI_BF_LZW_TIFF" --hash
    else
        echo "FIJI_BIOFORMATS_EXPORTER_LZW_FAILED: exit_status=${status}"
        if [[ ! -s "$FIJI_BF_LZW_TIFF" ]]; then
            echo "FIJI_BIOFORMATS_EXPORTER_LZW_OUTPUT_MISSING: $FIJI_BF_LZW_TIFF"
        fi
        echo "This is the expected failure mode if the headless Bio-Formats Exporter GUI path still hits the local VerifyError."
    fi
fi
echo

echo "== 2. Fiji macro export using ImageJ saveAs(Tiff) =="
"$FIJI_BIN" --headless -eval "runMacro(\"${MACRO}\", \"${TFCYTO}|${IMAGEJ_TIFF}\");"
uv run python "${ROOT_DIR}/tools/tiff_report.py" "$IMAGEJ_TIFF" --hash
echo

echo "== 3. Python tifffile LZW rewrite of the rotated TIFF =="
uv run python "${ROOT_DIR}/tools/compress_tiff_lzw.py" "$IMAGEJ_TIFF" "$POST_LZW_TIFF"
uv run python "${ROOT_DIR}/tools/tiff_report.py" "$POST_LZW_TIFF" --hash
echo

echo "== 4. Direct Bio-Formats source export with LZW, if bfconvert is available =="
BFCONVERT="${BFCONVERT:-}"
if [[ -z "$BFCONVERT" ]]; then
    for candidate in \
        "${FIJI_DIR}/bfconvert" \
        "${FIJI_DIR}/bftools/bfconvert" \
        "${FIJI_DIR}/plugins/bio-formats/bfconvert" \
        "$(command -v bfconvert || true)"
    do
        if [[ -n "$candidate" && -x "$candidate" ]]; then
            BFCONVERT="$candidate"
            break
        fi
    done
fi

if [[ -z "$BFCONVERT" ]]; then
    echo "SKIP: bfconvert not found. Install bftools or set BFCONVERT=/path/to/bfconvert."
else
    echo "bfconvert: $BFCONVERT"
    "$BFCONVERT" -overwrite -series 0 -compression LZW "$TFCYTO" "$BF_LZW_TIFF"
    uv run python "${ROOT_DIR}/tools/tiff_report.py" "$BF_LZW_TIFF" --hash
fi
echo

echo "Done. Review compression_tags and file sizes above before running sbatch."
