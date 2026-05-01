# process_tissue_faxs

## Why this exists
TissueFAXS exports OME-TIFF regions, but the exported regions are often rotated 180°. This repo provides a small pipeline to:

1) validate exports
2) rotate multi‑channel tiles, and 
3) create overview composites and montages for quick visual QC.

There is also a validated direct `.tfcyto` route:

1) read `.tfcyto` directly in Fiji/Bio-Formats
2) export full-resolution rotated multi-page TIFFs
3) create downstream QC/analysis products from those TIFFs

## Pipeline overview
- `00-validator.py`: Validate per-region TIFF exports for consistent shapes and physical pixel size.
- `01-rotate_all_regions.py`: Rotate multi‑channel `*_channels.tiff` tiles by 180° and write pyramidal TIFFs.
- `02-make_overviews.py`: Create per‑tile RGB composites, optional split‑channel views, and per‑subject montages.

## Repo layout
- `00-validator.py`, `01-rotate_all_regions.py`, `02-make_overviews.py`: entrypoints.
- `src/`: shared helpers (TIFF IO, pyramids, metadata).
- `jobs/`: SLURM batch wrappers.
- `tools/`: one-off inspection helpers (including status reporting).

## Setup
- Sync the repo environment:
  - `uv sync`

All Python examples below assume `uv run python ...`.

## Inputs, outputs, assumptions
### Inputs
- Exports should be OME‑TIFFs. Rotation and overview steps expect `*_channels.tiff` files with channels stacked as `(C, Y, X)`.
- Subject IDs are inferred from filenames via `^sub-[A-Za-z0-9]+_`.
- Region labels are inferred via `Region <num>` in the filename.

### Outputs
- Rotated tiles are written to the directory passed with `--output_dir` (or in‑place if omitted).
- Overview composites are written under the `--out-jpegs` directory, in a subfolder per subject ID.
- Split‑channel views (if enabled) are written alongside composites as `<basename>_split.<fmt>`.
- Montages are written to the `--out-montages` directory as `Montage_<subject>.<fmt>`.
**Warning:** rotation currently writes QuPath‑style pyramidal TIFFs without OME metadata, so physical pixel sizes and other OME metadata are not preserved.

## Typical workflow
1) Validate exports:
   - `uv run python 00-validator.py /path/to/exports`
2) Rotate tiles:
   - `uv run python 01-rotate_all_regions.py --input_dir /path/to/exports --output_dir /path/to/rotated`
3) Create overviews:
   - `uv run python 02-make_overviews.py /path/to/rotated --config config.yaml`

## `.tfcyto` workflow
The validated path is:

1) export `.tfcyto` series 0 through Fiji/Bio-Formats using `tools/export_tfcyto.ijm`
2) write full-resolution rotated `*_channels.tiff`
3) skip `01-rotate_all_regions.py` because rotation already happened in Fiji
4) run `02-make_overviews.py` or other downstream analysis on the exported TIFFs

Key commands:

```bash
# build pending export list
bash tools/build_file_list.sh \
  --histology-root /path/to/histology \
  > jobs/tfcyto_file_list.txt

# target a specific histology tree explicitly
bash tools/build_file_list.sh \
  --histology-root /lab/solexa_hrvatin/mandina/agrp_telc/histology \
  --output-dir /lab/solexa_hrvatin/mandina/agrp_telc/histology/exported_tif \
  > jobs/tfcyto_file_list.txt

# write exports into per-subject folders under the target dir
bash tools/build_file_list.sh \
  --histology-root /lab/solexa_hrvatin/mandina/agrp_telc/histology \
  --output-dir /lab/solexa_hrvatin/mandina/agrp_telc/histology/exported_tif \
  --layout by-subject \
  > jobs/tfcyto_file_list.txt

# single-file smoke test
TFCYTO="/path/to/Region 001.tfcyto"
bash tools/test_fiji_export_then_lzw_inplace.sh "$TFCYTO"

# production export
N=$(wc -l < jobs/tfcyto_file_list.txt)
sbatch --array="1-${N}%8" jobs/export_tfcyto.sbatch jobs/tfcyto_file_list.txt

# or let the wrapper compute counts and submit safely
bash tools/submit_tfcyto_export.sh jobs/tfcyto_file_list.txt
```

Notes:
- default batch export is uncompressed full-resolution TIFF
- optional post-process LZW compression exists via `COMPRESS_LZW=1`, but it is off by default
- only region-level `.tfcyto` files should be exported; project-level `.tfcyto` containers should be skipped
- the batch wrapper checks common Fiji install locations and also honors `FIJI_DIR` if needed
- `tools/build_file_list.sh` now requires an explicit `--histology-root` argument or `HISTOLOGY_ROOT` env var
- `tools/build_file_list.sh` is where output paths are decided; the Fiji macro itself just follows the `input|output` manifest
- `--layout by-subject` creates paths like `exported_tif/MLA316/sub-MLA316_task-slide01_desc-expression_Region 001_channels.tiff`
- remote submit over SSH is just `ssh <host> 'cd /path/to/repo && bash tools/submit_tfcyto_export.sh /abs/path/to/file_list.txt'`

## Run locally
- Validate:
  - `uv run python 00-validator.py /path/to/input_dir`
- Rotate:
  - `uv run python 01-rotate_all_regions.py --input_dir /path/to/input_dir --output_dir /path/to/out`
- Make overviews:
  - `uv run python 02-make_overviews.py /path/to/rotated --out-jpegs /path/to/JPEGs --out-montages /path/to/montages --split-view --label basename`
- Status report (single day folder):
  - `uv run python tools/status_table.py /path/to/yyyymmdd`
- Status report (parent folder containing yyyymmdd):
  - `uv run python tools/status_table.py /path/to/parent --scan-root`
  - Outputs are written as `tissuefaxs_status.html` and `tissuefaxs_status.csv` in the target directory.

### Config file for 02 (recommended)
You can use a YAML config to keep defaults in one place. CLI flags always override the config.

1) Copy the template:
   - `cp config_template.yaml config.yaml`
2) Edit `config.yaml` as needed.
3) Run:
   - `uv run python 02-make_overviews.py /path/to/rotated --config config.yaml`

Example for DAPI+signal (blue + red, no green):
```yaml
ch_blue: 0
ch_red: 1
ch_green: -1
split_view: true
label: basename
```

### Debug single tile (02)
- Use `--only` with a filename glob:
  - `uv run python 02-make_overviews.py /path/to/rotated --only "*Region 001*" --out-jpegs /path/to/JPEGs --out-montages /path/to/montages`

## Run with SLURM (sbatch)
Batch jobs are in `jobs/`. They forward all arguments after `--` to the Python script.

Examples:
- Validate:
  - `sbatch jobs/00-validator.sbatch /path/to/input_dir`
- Rotate:
  - `sbatch jobs/01-rotate_all_regions.sbatch --input_dir /path/to/input_dir --output_dir /path/to/out`
- Make overviews:
  - `sbatch jobs/02-make_overviews.sbatch /path/to/rotated --out-jpegs /path/to/JPEGs --out-montages /path/to/montages --split-view --label basename`
- Make overviews (with config):
  - `sbatch jobs/02-make_overviews.sbatch /path/to/rotated --config config.yaml`

### uv environment for batch jobs
The `.tfcyto` export batch wrapper uses `uv run python` for optional post-processing. The legacy Python SLURM jobs still assume a synced repo environment in the submit directory.

## Key options for 02
- `--config <path>`: load YAML config; CLI flags override config values.
- `--split-view`: save side‑by‑side channel 0/1 views next to composites.
- `--label {basename,region,none}`: choose label text burned onto tiles.
- `--only "<glob>"`: process a single tile or subset for debugging.
- `--tile-max-side`: downscale large tiles before saving.

## Script reference
### 00-validator.py
Validates each region for:
- consistent spatial dimensions across channel files
- consistent physical pixel sizes (OME metadata)
- presence of at least one non-RGB scientific channel

### 01-rotate_all_regions.py
Rotates each `*_channels.tiff` by 180 degrees and writes pyramidal TIFFs.
Key options:
- `--input_dir`: directory with `*_channels.tiff` tiles (required)
- `--output_dir`: output directory (if omitted, overwrites in place)
- `--dry-run`: print actions only
**Warning:** output uses QuPath‑style pyramidal TIFFs without OME metadata, so OME physical sizes are not preserved.

### 02-make_overviews.py
Creates RGB composites and montages for QC.
Key options:
- `--config`: YAML file with defaults
- `--out-jpegs`, `--out-montages`: output directories
- `--ch-blue`, `--ch-red`, `--ch-green`: channel mapping to RGB
- `--split-view`: save channel 0/1 split view

## Known limitations
- The subject ID regex is strict. If your filenames differ, update `SUBJECT_RE` in `02-make_overviews.py`.
- Label `basename` can be long; use `--label region` if you prefer shorter labels.
- This repo currently stops at export, validation, and QC views. Subject-level interpretation such as `hit / unilateral / bilateral / miss / undetectable` is downstream analysis and should be specified explicitly rather than inferred from default montage output.

## What belongs here vs downstream
Belongs in this repo:
- `.tfcyto` to TIFF export
- validation of exported TIFF structure
- standard QC composites, split views, and montages
- light helper scripts for inspecting TIFF sizes/shapes/channels

Downstream and still to be specified:
- experiment-specific expression scoring (`hit`, `unilateral`, `bilateral`, `miss`, `undetectable`)
- subject-level brightness/contrast tuning rules for difficult TeLC cases
- representative example selection, crops, and final figure-ready panels
- whether multipage TIFFs remain the long-term storage format or whether a derived lighter-weight review format is introduced
