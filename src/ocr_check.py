"""Debug helper: OCR a single frame and print what Gemma 3n reads.

Usage:
    python src/ocr_check.py data/frames/<video>/f_00004.jpg
    python src/ocr_check.py data/frames/<video>/f_00004.jpg --full

By default it OCRs only the cropped caption band (same as the pipeline).
Pass --full to OCR the whole frame instead, and --save to write the
cropped image next to the original for visual inspection.
"""
import sys
from pathlib import Path

from PIL import Image

import ocr


def main():
    args = [a for a in sys.argv[1:]]
    if not args:
        print(__doc__)
        sys.exit(1)
    frame = Path(args[0])
    full = "--full" in args
    save = "--save" in args
    if not frame.exists():
        print(f"no such file: {frame}")
        sys.exit(1)

    img = Image.open(frame).convert("RGB")
    region = img if full else ocr._crop_caption(img)
    print(f"frame: {frame}")
    print(f"size: {img.size}  region: {region.size}  "
          f"({'full frame' if full else 'caption band'})")

    if save:
        out = frame.with_name(frame.stem + "_region.jpg")
        region.save(out)
        print(f"saved region -> {out}")

    out = ocr.ocr_image(region)
    print("\n--- OCR result ---")
    print(repr(out))


if __name__ == "__main__":
    main()
