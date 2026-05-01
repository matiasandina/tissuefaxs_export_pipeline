# Tools

This directory mixes two kinds of utilities:
- stable operator tools you are likely to run again
- ad hoc inspection or test scripts that are useful when debugging TIFF export behavior

All examples below assume `uv sync` has already been run at repo root and that commands
are launched from the repo root.

## Next Export Cheat Sheet

Build the pending manifest:

```bash
bash tools/build_file_list.sh \
  --histology-root /path/to/histology \
  --output-dir /path/to/histology/exported_tif \
  --layout by-subject \
  > jobs/tfcyto_file_list.txt
```

Review the first few lines:

```bash
sed -n '1,20p' jobs/tfcyto_file_list.txt
wc -l jobs/tfcyto_file_list.txt
```

Submit:

```bash
bash tools/submit_tfcyto_export.sh jobs/tfcyto_file_list.txt
```

The current expected by-subject layout is:

```text
exported_tif/MLA316/sub-MLA316_task-slide01_desc-expression_Region 001_channels.tiff
```

Generated manifests are intentionally ignored by git:
- `jobs/tfcyto_file_list.txt`
- `jobs/file_lists/`

## Core Operators

## build_file_list.sh
Build a pending `.tfcyto -> *_channels.tiff` manifest for SLURM export.

Use this when:
- you have a histology tree containing `Region *.tfcyto`
- you want to skip regions that are already exported
- you want outputs either flat or grouped by subject folder

Key behavior:
- requires `--histology-root` or `HISTOLOGY_ROOT`
- defaults output to `<histology-root>/exported_tif`
- `--layout by-subject` writes to `MLA###/` folders
- output names are derived from the nearest `sub-..._task-...` ancestor, not arbitrary inner folders

Example:

```bash
bash tools/build_file_list.sh \
  --histology-root /path/to/histology \
  --output-dir /path/to/histology/exported_tif \
  --layout by-subject \
  > jobs/tfcyto_file_list.txt
```

## submit_tfcyto_export.sh
Submit one or more SLURM array jobs from a saved manifest.

Use this when:
- the manifest already exists
- you want the wrapper to compute array bounds safely
- you may want chunking for large exports

Examples:

```bash
bash tools/submit_tfcyto_export.sh jobs/tfcyto_file_list.txt
bash tools/submit_tfcyto_export.sh --chunk-size 20 --max-parallel 6 jobs/tfcyto_file_list.txt
bash tools/submit_tfcyto_export.sh --dry-run jobs/tfcyto_file_list.txt
```

## export_tfcyto.ijm
Headless Fiji macro used by the SLURM export job.

What it does:
- opens `.tfcyto` with Bio-Formats
- reads series 0
- flips vertically and horizontally to achieve 180 degree rotation
- saves a multi-channel TIFF

You usually do not run this directly; `jobs/export_tfcyto.sbatch` passes each
`input|output` line into the macro.

## install_fiji.sh
Bootstrap Fiji plus Bio-Formats on a cluster account without root.

Use this when:
- the cluster does not already have a working Fiji install
- `jobs/export_tfcyto.sbatch` cannot find `ImageJ-linux64` or `fiji-linux-x64`

Example:

```bash
bash tools/install_fiji.sh
```

## status_table.py
Generate an at-a-glance table showing whether exports, rotated TIFFs, and RGB composites
exist for each region in a TissueFAXS project. Writes terminal, HTML, and CSV output.

Usage:
- single day folder:
  `uv run python tools/status_table.py /path/to/yyyymmdd`
- parent folder with multiple day folders:
  `uv run python tools/status_table.py /path/to/histology --scan-root`

It now recognizes both:
- `<day>/<day>_exported_tif`
- `<day>/exported_tif`

and both:
- flat export files
- by-subject export folders like `exported_tif/MLA316/...`

Example output:

```text
TissueFAXS export status
yyyymmdd | subject_id | project_folder | relative_image_path | exported | rotated | RGBs
```

## TIFF Helpers

## tiff_report.py
Print TIFF metadata and optionally a content hash.

Use this when:
- you want a fast report on dimensions, dtype, pages, compression, or hashes
- you are comparing pre/post compression outputs

Examples:

```bash
uv run python tools/tiff_report.py /path/to/file.tiff
uv run python tools/tiff_report.py /path/to/file.tiff --hash
```

## check_tiff.py
Quick TIFF sanity check helper.

Use this for:
- confirming a file opens cleanly
- spot-checking a suspicious export

## inspect_tiff.py
Broader TIFF inspection helper for one file or a glob of files.

Use this for:
- quick manual inspection during debugging
- checking shapes/pages across a set of TIFFs

## compress_tiff_lzw.py
Write a new LZW-compressed TIFF from an existing TIFF.

Example:

```bash
uv run python tools/compress_tiff_lzw.py in.tiff out_lzw.tiff
```

## compress_tiff_lzw_inplace.py
Replace an existing TIFF with an LZW-compressed version after verification.

Use this when:
- you want to keep the filename fixed
- you trust the script to verify before replacing the original

Example:

```bash
uv run python tools/compress_tiff_lzw_inplace.py /path/to/file.tiff
```

## Fiji and Compression Tests

## test_fiji_tfcyto.sh
Minimal smoke test that opens one `.tfcyto` through Fiji/Bio-Formats.

Use this when:
- you are checking whether Fiji can read the file at all
- cluster installation looks suspicious

## test_fiji_export_then_lzw_inplace.sh
Single-file end-to-end smoke test for:
- Fiji export
- TIFF inspection
- in-place LZW compression
- post-compression verification

This is the fastest realistic test before launching a larger array job.

Example:

```bash
bash tools/test_fiji_export_then_lzw_inplace.sh "/path/to/Region 001.tfcyto"
```

## test_tfcyto_compression.sh
More detailed comparison harness for compression behavior across different export paths.

Use this when:
- you are comparing ImageJ save behavior against Bio-Formats save behavior
- you want hashes and reports for multiple candidate outputs

## test_tfcyto.ijm
Small Fiji macro used for macro-level `.tfcyto` testing.

## Miscellaneous Debug Scripts

## test.py
Per-plane zero or near-zero statistics helper.

## test_dims.py
Small script for writing a clean OME-TIFF and re-reading metadata.

These are useful during TIFF debugging, but they are not part of the standard operator flow.
