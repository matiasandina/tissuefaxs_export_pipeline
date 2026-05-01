#!/bin/bash
# Smoke test: open a .tfcyto file with Bio-Formats in Fiji headless
# and report what it sees (series count, channels, dimensions).
#
# Usage:
#   bash tools/test_fiji_tfcyto.sh "/path/to/Region 001.tfcyto"

set -euo pipefail

FIJI_BIN="${FIJI_DIR:-$HOME/Fiji.app}/ImageJ-linux64"
TFCYTO="${1:?Usage: $0 <path-to-tfcyto-file>}"

if [[ ! -f "$TFCYTO" ]]; then
    echo "ERROR: File not found: $TFCYTO" >&2
    exit 1
fi

if [[ ! -x "$FIJI_BIN" ]]; then
    echo "ERROR: Fiji not found at $FIJI_BIN (set FIJI_DIR to override)" >&2
    exit 1
fi

echo "Testing Bio-Formats read of: $TFCYTO"
echo "Using Fiji at: $FIJI_BIN"
echo ""

# Write a temporary macro
MACRO_FILE=$(mktemp /tmp/test_tfcyto_XXXXXX.ijm)
cat > "$MACRO_FILE" <<'ENDMACRO'
// Bio-Formats smoke test for .tfcyto
arg = getArgument();
print("=== Bio-Formats .tfcyto Smoke Test ===");
print("Input file: " + arg);

run("Bio-Formats Macro Extensions");
Ext.setId(arg);

Ext.getSeriesCount(nSeries);
print("Series count: " + nSeries);

for (s = 0; s < nSeries; s++) {
    Ext.setSeries(s);
    Ext.getSeriesName(name);
    Ext.getSizeX(sizeX);
    Ext.getSizeY(sizeY);
    Ext.getSizeC(sizeC);
    Ext.getSizeZ(sizeZ);
    Ext.getSizeT(sizeT);
    Ext.getPixelType(pixType);

    print("  Series " + s + ": " + name);
    print("    Dimensions: " + sizeX + " x " + sizeY +
          " | C=" + sizeC + " Z=" + sizeZ + " T=" + sizeT);
    print("    Pixel type: " + pixType);

    // Print channel names
    for (c = 0; c < sizeC; c++) {
        Ext.getMetadataValue("getChannelName", chName);
        print("    Channel " + c + ": " + chName);
    }
}

Ext.close();
print("=== Smoke test passed ===");
ENDMACRO

echo "Running macro..."
"$FIJI_BIN" --headless --run "$MACRO_FILE" "$TFCYTO" 2>&1

rm -f "$MACRO_FILE"
echo ""
echo "Done. If you saw series/channel info above, Bio-Formats can read .tfcyto."
