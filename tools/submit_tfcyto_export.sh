#!/bin/bash
# Submit one or more SLURM array jobs for a saved .tfcyto export file list.
#
# Examples:
#   bash tools/submit_tfcyto_export.sh jobs/tfcyto_file_list.txt
#   bash tools/submit_tfcyto_export.sh --chunk-size 20 --max-parallel 6 jobs/tfcyto_file_list.txt
#   bash tools/submit_tfcyto_export.sh --dry-run jobs/tfcyto_file_list.txt

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash tools/submit_tfcyto_export.sh [options] <file-list>

Options:
  --chunk-size N     Split the manifest into jobs of at most N lines each.
                     Default: 0 (submit one array job for the full file list)
  --max-parallel N   Use at most N concurrent array tasks per submitted job.
                     Default: 8
  --job-name NAME    Override the SLURM job name. Default: txf-export
  --dry-run          Print what would be submitted without calling sbatch.
  -h, --help         Show this help text.

Notes:
  - The file list must already exist and contain one line per task:
      /path/to/input.tfcyto|/path/to/output_channels.tiff
  - This wrapper resolves the file list to an absolute path before submit.
  - SLURM array bounds must be known at submission time, so this wrapper is
    the correct place to compute them.
EOF
}

CHUNK_SIZE=0
MAX_PARALLEL=8
JOB_NAME="txf-export"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --chunk-size)
            CHUNK_SIZE="${2:?Missing value for --chunk-size}"
            shift 2
            ;;
        --max-parallel)
            MAX_PARALLEL="${2:?Missing value for --max-parallel}"
            shift 2
            ;;
        --job-name)
            JOB_NAME="${2:?Missing value for --job-name}"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
        *)
            if [[ -n "${FILE_LIST_INPUT:-}" ]]; then
                echo "Only one file list may be provided." >&2
                exit 1
            fi
            FILE_LIST_INPUT="$1"
            shift
            ;;
    esac
done

if [[ -z "${FILE_LIST_INPUT:-}" ]]; then
    usage >&2
    exit 1
fi

if [[ ! -f "$FILE_LIST_INPUT" ]]; then
    echo "File list not found: $FILE_LIST_INPUT" >&2
    exit 1
fi

if ! [[ "$MAX_PARALLEL" =~ ^[0-9]+$ ]] || [[ "$MAX_PARALLEL" -lt 1 ]]; then
    echo "--max-parallel must be a positive integer." >&2
    exit 1
fi

if ! [[ "$CHUNK_SIZE" =~ ^[0-9]+$ ]] || [[ "$CHUNK_SIZE" -lt 0 ]]; then
    echo "--chunk-size must be a non-negative integer." >&2
    exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FILE_LIST="$(readlink -f "$FILE_LIST_INPUT")"
LINE_COUNT="$(wc -l < "$FILE_LIST")"

if [[ "$LINE_COUNT" -eq 0 ]]; then
    echo "File list is empty: $FILE_LIST" >&2
    exit 1
fi

submit_one() {
    local list_path="$1"
    local n_lines="$2"
    local cmd=(
        sbatch
        "--job-name=${JOB_NAME}"
        "--array=1-${n_lines}%${MAX_PARALLEL}"
        "${ROOT_DIR}/jobs/export_tfcyto.sbatch"
        "$list_path"
    )

    printf 'Submitting %s (%s tasks)\n' "$list_path" "$n_lines"
    printf 'Command:'
    printf ' %q' "${cmd[@]}"
    printf '\n'

    if [[ "$DRY_RUN" -eq 0 ]]; then
        "${cmd[@]}"
    fi
}

if [[ "$CHUNK_SIZE" -eq 0 || "$LINE_COUNT" -le "$CHUNK_SIZE" ]]; then
    submit_one "$FILE_LIST" "$LINE_COUNT"
    exit 0
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
CHUNK_DIR="${ROOT_DIR}/jobs/file_lists/$(basename "${FILE_LIST%.txt}")_chunks_${STAMP}"
mkdir -p "$CHUNK_DIR"

split -d -l "$CHUNK_SIZE" --additional-suffix=.txt "$FILE_LIST" "${CHUNK_DIR}/part_"

for chunk in "${CHUNK_DIR}"/part_*.txt; do
    chunk_lines="$(wc -l < "$chunk")"
    submit_one "$chunk" "$chunk_lines"
done
