#!/bin/bash
#SBATCH --job-name=txf-export
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=24

set -euo pipefail

FILE_LIST_INPUT="${1:?Usage: sbatch --array=1-N jobs/export_tfcyto.sbatch /abs/path/to/tfcyto_file_list.txt}"
if [[ -f "$FILE_LIST_INPUT" ]]; then
    FILE_LIST="$(readlink -f "$FILE_LIST_INPUT")"
else
    FILE_LIST="$FILE_LIST_INPUT"
fi

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs

MACRO="$(pwd)/tools/export_tfcyto.ijm"
COMPRESS_LZW="${COMPRESS_LZW:-0}"

FIJI_CANDIDATES=(
    "${HOME}/Fiji/fiji-linux-x64"
    "${FIJI_DIR:-}/fiji-linux-x64"
)

FIJI_BIN=""
for candidate in "${FIJI_CANDIDATES[@]}"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
        FIJI_BIN="$candidate"
        break
    fi
done

if [[ -z "$FIJI_BIN" ]]; then
    echo "Fiji not found. Checked:" >&2
    printf '  %s\n' "${FIJI_CANDIDATES[@]}" >&2
    exit 1
fi
echo "Using Fiji: ${FIJI_BIN}"
echo "Using file list: ${FILE_LIST}"

if [[ ! -f "$FILE_LIST" ]]; then
    echo "File list not found: ${FILE_LIST}" >&2
    exit 1
fi

# Read the line for this array task
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$FILE_LIST")

if [[ -z "$LINE" ]]; then
    echo "No entry at line ${SLURM_ARRAY_TASK_ID} in ${FILE_LIST}" >&2
    exit 1
fi

INPUT=$(echo "$LINE" | cut -d'|' -f1)
OUTPUT=$(echo "$LINE" | cut -d'|' -f2)

echo "Task ${SLURM_ARRAY_TASK_ID}: ${INPUT} → ${OUTPUT}"

# Create output directory if needed
mkdir -p "$(dirname "$OUTPUT")"

# Run Fiji headless
"$FIJI_BIN" --headless -eval "runMacro(\"${MACRO}\", \"${LINE}\");"

if [[ "$COMPRESS_LZW" == "1" || "$COMPRESS_LZW" == "true" || "$COMPRESS_LZW" == "TRUE" ]]; then
    echo "Compressing with LZW and verifying pixel identity..."
    uv run python tools/compress_tiff_lzw_inplace.py "$OUTPUT"
else
    echo "Compression disabled (set COMPRESS_LZW=1 to enable LZW post-process)."
fi

echo "Done: ${OUTPUT}"
