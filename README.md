# Mitigating Physical Image Obstructions for GlucoSense

This repository contains my final-project experiment on hair-obstruction removal for the released GlucoSense RGB/NIR wrist-image pipeline.

## Research question

Can classical hair segmentation and OpenCV Telea inpainting improve glucose predictions from RGB and near-infrared wrist images?

## What I implemented

1. Detect likely hair pixels with grayscale conversion, Gaussian smoothing, Black-Hat morphology, Otsu thresholding, and dilation.
2. Apply the resulting binary mask to the aligned RGB and NIR wrist images.
3. Repair masked pixels with OpenCV `INPAINT_TELEA` using a 3-pixel radius.
4. Run both raw and cleaned image pairs through the same released MST++ spectral reconstruction model and released XGBoost regression model.
5. Compare predictions with the released glucose labels using MARD, MAE, RMSE, and Clarke Error Grid zones.

## Repository layout

- `hair_removal.py`: reusable hair-mask and Telea-inpainting functions.
- `scripts/run_glucosense_pilot.py`: final paired raw-versus-cleaned GlucoSense pilot.
- `scripts/export_visual_evidence.py`: exports raw RGB/NIR, masks, and cleaned images for presentation figures.
- `results/glucosense_subid10_pilot/metrics.json`: final aggregate metrics.
- `results/glucosense_subid10_pilot/predictions.csv`: per-image predictions and mask coverage.

## Data and model setup

The released wrist images, label workbook, MST++ weights, and XGBoost weights are intentionally excluded because they are downloaded project materials. Place the released GlucoSense package in:

```text
glucosense-mobicom25-main/
```

The runner expects these paths inside that package:

```text
datasets/MobileDatasets/GooglePixel4XL/aligned/
datasets/MobileDatasets/label_files/labels_GooglePixel.xlsx
reconstruction/Models/mst_AWB_940_t50.pth
regression/Models/xgboost_pixel4xl.pth
```

## Run

Install the dependencies in `requirements.txt`, then run:

```powershell
python scripts/run_glucosense_pilot.py --device cpu
```

## Result

This eight-image SUBID10 exploratory pilot did not support the hypothesis.

| Metric | Raw input | Telea-cleaned input |
| --- | ---: | ---: |
| MARD | 15.60% | 17.85% |
| MAE | 20.19 mg/dL | 23.28 mg/dL |
| RMSE | 21.60 mg/dL | 25.35 mg/dL |
| Clarke Zone A | 75.0% | 62.5% |

The method removed visible hair but worsened model outputs. This is an exploratory paired comparison, not clinical validation: the released XGBoost artifact does not contain its original fitted feature scaler, and the released subset is not the confidential clinical cohort used in the GlucoSense paper.

## References

- N. Sharma, M. Bebawy, Y. Y. Ng, and M. Hefeeda, [*GlucoSense: Non-Invasive Glucose Monitoring using Mobile Devices*](https://doi.org/10.1145/3680207.3723472), ACM MobiCom 2025. [Official PDF](https://www2.cs.sfu.ca/~mhefeeda/Papers/mobicom25_GlucoSense.pdf)
- [Official GlucoSense code and released materials](https://github.com/mariam-bebawy/glucosense-mobicom25)
- A. Telea, *An Image Inpainting Technique Based on the Fast Marching Method*, 2004.
- N. Otsu, *A Threshold Selection Method from Gray-Level Histograms*, 1979.
