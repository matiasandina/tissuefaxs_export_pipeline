// export_tfcyto.ijm
// Opens a .tfcyto file (Series 0 = full res) via Bio-Formats macro extensions,
// rotates 180°, saves as multi-channel TIFF.
//
// Argument format: "input_path|output_path"

arg = getArgument();
parts = split(arg, "|");
if (parts.length != 2) {
    exit("Expected argument: input_path|output_path");
}

input = parts[0];
output = parts[1];

print("[1/6] Parsing arguments...");
print("  Input:  " + input);
print("  Output: " + output);

print("[2/6] Initializing Bio-Formats...");
run("Bio-Formats Macro Extensions");
Ext.setId(input);
Ext.setSeries(0);
Ext.getSizeX(sizeX);
Ext.getSizeY(sizeY);
Ext.getSizeC(sizeC);
print("  Dimensions: " + sizeX + " x " + sizeY + " C=" + sizeC);

print("[3/6] Reading image data (this may take a minute)...");
t0 = getTime();
Ext.openImagePlus(input);
t1 = getTime();
print("  Read complete in " + (t1 - t0) / 1000 + " sec");
print("  Image: " + getTitle() + " slices=" + nSlices);

Ext.close();

print("[4/6] Flipping vertically...");
run("Flip Vertically", "stack");

print("[5/6] Flipping horizontally...");
run("Flip Horizontally", "stack");

print("[6/6] Saving TIFF (LZW)...");
t2 = getTime();
run("Input/Output...", "jpeg=85 gif=-1 file=.csv use_file save compression=LZW");
saveAs("Tiff", output);
t3 = getTime();
print("  Save complete in " + (t3 - t2) / 1000 + " sec");

close("*");
print("Done.");
