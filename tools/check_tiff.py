#!/usr/bin/env python3
import sys, tifffile
t = tifffile.TiffFile(sys.argv[1])
print("Shape:", t.asarray().shape, "Dtype:", t.asarray().dtype)
