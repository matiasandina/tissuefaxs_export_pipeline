#!/bin/bash
# Install Fiji + Bio-Formats 8.5 on the cluster (Ubuntu 24 partition)
# Usage: ssh into cluster, then run:
#   bash /path/to/install_fiji.sh
#
# No root needed — installs to ~/Fiji.app

set -euo pipefail

FIJI_DIR="$HOME/Fiji.app"
FIJI_URL="https://downloads.imagej.net/fiji/latest/fiji-latest-linux64-jdk.zip"

# ── Step 1: Download Fiji ──────────────────────────────────────────
if [[ -d "$FIJI_DIR" ]]; then
    echo "Fiji already exists at $FIJI_DIR — skipping download."
    echo "  (delete it and re-run if you want a fresh install)"
else
    echo "Downloading Fiji..."
    cd /tmp
    curl -fSL -o fiji.zip "$FIJI_URL"
    echo "Extracting to $HOME..."
    unzip -q fiji.zip -d "$HOME"
    rm fiji.zip
    echo "Fiji installed to $FIJI_DIR"
fi

FIJI_BIN="$FIJI_DIR/ImageJ-linux64"

if [[ ! -x "$FIJI_BIN" ]]; then
    echo "ERROR: $FIJI_BIN not found or not executable after install." >&2
    exit 1
fi

echo "Fiji binary: $FIJI_BIN"
echo ""

# ── Step 2: Enable Bio-Formats update site ─────────────────────────
# Fiji's updater can be driven headless.
echo "Enabling Bio-Formats update site..."
"$FIJI_BIN" --headless --update add-update-site "Bio-Formats" \
    "https://sites.imagej.net/Bio-Formats/" 2>&1 || true

echo "Updating Fiji (this downloads Bio-Formats jars)..."
"$FIJI_BIN" --headless --update update 2>&1

echo ""
echo "Bio-Formats update site enabled and updated."
echo ""

# ── Step 3: Verify Bio-Formats version ─────────────────────────────
echo "Checking Bio-Formats version..."
"$FIJI_BIN" --headless --run /dev/stdin <<'MACRO'
run("Bio-Formats Macro Extensions");
Ext.getVersionNumber(version);
print("Bio-Formats version: " + version);
MACRO

echo ""
echo "=== Installation complete ==="
echo "Fiji binary: $FIJI_BIN"
echo ""
echo "Next: run the smoke test with:"
echo "  bash tools/test_fiji_tfcyto.sh <path-to-one-tfcyto-file>"
