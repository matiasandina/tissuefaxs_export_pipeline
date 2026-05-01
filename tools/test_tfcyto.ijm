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
}

Ext.close();
print("=== Smoke test passed ===");
