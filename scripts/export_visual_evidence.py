"""Export real RGB, NIR, mask, and Telea images for the final presentation."""

from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from hair_removal import apply_inpainting, generate_hair_mask


def main() -> None:
    aligned = PROJECT_ROOT / "glucosense-mobicom25-main" / "datasets" / "MobileDatasets" / "GooglePixel4XL" / "aligned"
    output = PROJECT_ROOT / "results" / "glucosense_subid10_pilot" / "visual_evidence"
    output.mkdir(parents=True, exist_ok=True)

    rgb_bgr = cv2.imread(str(aligned / "SUBID10_IMG5_RGB.png"), cv2.IMREAD_COLOR)
    nir = cv2.imread(str(aligned / "SUBID10_IMG5_NIR.png"), cv2.IMREAD_UNCHANGED)
    if rgb_bgr is None or nir is None:
        raise FileNotFoundError("SUBID10 IMG5 RGB/NIR files are required")
    if nir.ndim == 3:
        nir = nir[:, :, 0]

    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    mask = generate_hair_mask(rgb)
    cleaned_rgb = apply_inpainting(rgb, mask)
    cleaned_nir = apply_inpainting(nir, mask)

    cv2.imwrite(str(output / "IMG5_raw_RGB.png"), rgb_bgr)
    cv2.imwrite(str(output / "IMG5_raw_NIR.png"), nir)
    cv2.imwrite(str(output / "IMG5_hair_mask.png"), mask)
    cv2.imwrite(str(output / "IMG5_Telea_RGB.png"), cv2.cvtColor(cleaned_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output / "IMG5_Telea_NIR.png"), cleaned_nir)


if __name__ == "__main__":
    main()
