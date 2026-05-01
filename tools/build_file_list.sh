#!/bin/bash
# Build a file list of .tfcyto -> output TIFF mappings for the sbatch array job.
#
# Usage:
#   bash tools/build_file_list.sh > jobs/tfcyto_file_list.txt
#   bash tools/build_file_list.sh --histology-root /path/to/histology \
#     --output-dir /path/to/exported_tif --layout by-subject
#
# Output format (one line per file, pipe-separated):
#   /path/to/Region 001.tfcyto|/path/to/exported_tif/sub-MLAxxx_task-slideNN_desc-expression_Region 001_channels.tiff
#
# Only includes "Region NNN.tfcyto" files (skips project-level .tfcyto files).

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash tools/build_file_list.sh [options]

Options:
  --histology-root PATH   Root directory to scan for Region *.tfcyto files.
                          Required unless HISTOLOGY_ROOT is already set.
  --output-dir PATH       Directory where exported TIFFs should be written.
                          Default: <histology-root>/exported_tif
  --layout MODE           Output layout: flat or by-subject. Default: flat
  --help                  Show this help text.

Examples:
  bash tools/build_file_list.sh > jobs/tfcyto_file_list.txt
  HISTOLOGY_ROOT=/path/to/histology bash tools/build_file_list.sh
  bash tools/build_file_list.sh --histology-root /path/to/histology --layout by-subject
EOF
}

HISTOLOGY_ROOT="${HISTOLOGY_ROOT:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
LAYOUT="${LAYOUT:-flat}"
SUBJECT_RE='(sub-[A-Za-z0-9]+)'

nearest_subject_ancestor() {
    local path="$1"
    local current
    current="$(dirname "$path")"

    while [[ "$current" != "/" && "$current" != "." ]]; do
        local base
        base="$(basename "$current")"
        if [[ "$base" =~ ^sub-[A-Za-z0-9]+_ ]]; then
            printf '%s\n' "$base"
            return
        fi
        current="$(dirname "$current")"
    done

    return 1
}

subject_output_dir_name() {
    local stem="$1"
    local subject_id="$2"

    if [[ -n "$subject_id" ]]; then
        printf '%s\n' "${subject_id#sub-}"
        return
    fi

    # Fall back to the export stem if the expected subject token is absent.
    printf '%s\n' "$stem"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --histology-root)
            HISTOLOGY_ROOT="${2:?Missing value for --histology-root}"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="${2:?Missing value for --output-dir}"
            shift 2
            ;;
        --layout)
            LAYOUT="${2:?Missing value for --layout}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -z "$HISTOLOGY_ROOT" ]]; then
    echo "Histology root is required. Pass --histology-root PATH or set HISTOLOGY_ROOT." >&2
    exit 1
fi

if [[ ! -d "$HISTOLOGY_ROOT" ]]; then
    echo "Histology root does not exist: $HISTOLOGY_ROOT" >&2
    exit 1
fi

if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="${HISTOLOGY_ROOT}/exported_tif"
fi

case "$LAYOUT" in
    flat|by-subject)
        ;;
    *)
        echo "--layout must be one of: flat, by-subject" >&2
        exit 1
        ;;
esac

find "${HISTOLOGY_ROOT}"/20*/ -name "Region *.tfcyto" -type f 2>/dev/null | sort | while read -r tfcyto; do
    export_stem="$(nearest_subject_ancestor "$tfcyto" || basename "$(dirname "$tfcyto")")"
    region=$(basename "$tfcyto" .tfcyto)
    subject_id="$(printf '%s\n' "$export_stem" | grep -oE "$SUBJECT_RE" | head -n 1 || true)"

    out_name="${export_stem}_${region}_channels.tiff"
    if [[ "$LAYOUT" == "by-subject" ]]; then
        subject_dir="$(subject_output_dir_name "$export_stem" "$subject_id")"
        out_path="${OUTPUT_DIR}/${subject_dir}/${out_name}"
    else
        out_path="${OUTPUT_DIR}/${out_name}"
    fi

    if [[ -f "$out_path" ]]; then
        echo "# SKIP (exists): ${out_path}" >&2
        continue
    fi

    echo "${tfcyto}|${out_path}"
done
