"""Run the GlucoSense hair-removal pilot on downloaded Google Pixel 4 XL pairs.

This runner keeps the official reconstruction and regression weights unchanged.
The released XGBoost pickle does not include the feature RobustScaler used during
training.  A test-image scaler is therefore available only as an explicitly
labelled exploratory fallback; it must never be described as clinical validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import re
import sys
from pathlib import Path
from typing import Iterable

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import RobustScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT / "glucosense-mobicom25-main"
ARCH_ROOT = REPO_ROOT / "reconstruction" / "evaluate_mobile"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ARCH_ROOT))

from architecture.MST_Plus_Plus import MST_Plus_Plus  # noqa: E402
from hair_removal import apply_inpainting, generate_hair_mask  # noqa: E402


MGDL_PER_MMOL = 18.0182
EXPECTED_FEATURES = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--images",
        type=Path,
        default=REPO_ROOT
        / "datasets"
        / "MobileDatasets"
        / "GooglePixel4XL"
        / "aligned",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO_ROOT
        / "datasets"
        / "MobileDatasets"
        / "label_files"
        / "labels_GooglePixel.xlsx",
    )
    parser.add_argument(
        "--reconstruction-model",
        type=Path,
        default=REPO_ROOT / "reconstruction" / "Models" / "mst_AWB_940_t50.pth",
    )
    parser.add_argument(
        "--regression-model",
        type=Path,
        default=REPO_ROOT / "regression" / "Models" / "xgboost_pixel4xl.pth",
    )
    parser.add_argument(
        "--subject-id", type=int, default=10
    )
    parser.add_argument("--margin", type=int, default=100)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument(
        "--ensemble",
        default="single",
        choices=("single", "mean8"),
        help="Use the released eight-view mean only when adequate compute is available.",
    )
    parser.add_argument(
        "--feature-scaler",
        default="test_raw_proxy",
        choices=("test_raw_proxy",),
        help=(
            "The official XGBoost pickle was released without the fitted feature "
            "RobustScaler. This fallback fits a scaler using unlabeled raw test "
            "pixels and labels the output exploratory."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "glucosense_subid10_pilot",
    )
    return parser.parse_args()


def validate_paths(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required input(s):\n" + "\n".join(missing))


def read_labels(path: Path, subject_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_sheets = pd.read_excel(path, sheet_name=None)
    required_sheets = {"train", "test"}
    if not required_sheets.issubset(all_sheets):
        raise ValueError(f"Expected {required_sheets} sheets in {path.name}")
    columns = {
        "Subject ID",
        "Img No.(x4 cameras)",
        "Glucose",
        "xmin",
        "ymin",
        "xmax",
        "ymax",
    }
    for sheet in required_sheets:
        if not columns.issubset(all_sheets[sheet].columns):
            raise ValueError(f"Unexpected columns in '{sheet}' sheet")
    train = all_sheets["train"].copy()
    test = all_sheets["test"].copy()
    selected = test.loc[test["Subject ID"].eq(subject_id)].copy()
    selected = selected.sort_values("Img No.(x4 cameras)").reset_index(drop=True)
    if selected.empty:
        raise ValueError(f"No held-out labels for subject {subject_id}")
    return train, selected


def image_path(images: Path, image_number: int, modality: str) -> Path:
    candidates = list(images.glob(f"*IMG{image_number}_{modality}.png"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {modality} image for IMG{image_number}; found {len(candidates)}"
        )
    return candidates[0]


def load_rgb_nir(images: Path, image_number: int) -> tuple[np.ndarray, np.ndarray]:
    rgb_bgr = cv2.imread(str(image_path(images, image_number, "RGB")), cv2.IMREAD_COLOR)
    nir = cv2.imread(str(image_path(images, image_number, "NIR")), cv2.IMREAD_UNCHANGED)
    if rgb_bgr is None or nir is None:
        raise ValueError(f"Could not read image pair {image_number}")
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    if nir.ndim == 3:
        nir = nir[:, :, 0]
    if rgb.shape[:2] != nir.shape[:2]:
        raise ValueError(f"RGB/NIR dimensions differ for IMG{image_number}")
    return rgb, nir


def padded_crop(
    rgb: np.ndarray, nir: np.ndarray, row: pd.Series, margin: int
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int], tuple[int, int]]:
    height, width = rgb.shape[:2]
    xmin, ymin, xmax, ymax = (int(row[key]) for key in ("xmin", "ymin", "xmax", "ymax"))
    x0, y0 = max(0, xmin - margin), max(0, ymin - margin)
    x1, y1 = min(width, xmax + margin + 1), min(height, ymax + margin + 1)
    rgb_crop, nir_crop = rgb[y0:y1, x0:x1], nir[y0:y1, x0:x1]
    original_height, original_width = rgb_crop.shape[:2]
    side = int(np.ceil(max(original_height, original_width) / 8) * 8)
    pad_h = side - original_height
    pad_w = side - original_width
    if pad_h or pad_w:
        rgb_crop = cv2.copyMakeBorder(rgb_crop, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        nir_crop = cv2.copyMakeBorder(nir_crop, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    roi = (xmin - x0, ymin - y0, xmax - x0 + 1, ymax - y0 + 1)
    return rgb_crop, nir_crop, roi, (original_height, original_width)


def normalize(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    low, high = float(array.min()), float(array.max())
    if high <= low:
        raise ValueError("Cannot min-max normalise a constant image")
    return (array - low) / (high - low)


def build_input(rgb: np.ndarray, nir: np.ndarray) -> np.ndarray:
    return np.transpose(np.dstack((normalize(rgb), normalize(nir))), (2, 0, 1))[None].copy()


def load_reconstruction_model(path: Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    state = {key.replace("module.", ""): value for key, value in state.items()}
    input_channels = int(state["conv_in.weight"].shape[1])
    output_channels = int(state["conv_out.weight"].shape[0])
    if input_channels != 4 or output_channels != EXPECTED_FEATURES:
        raise ValueError(
            f"Unexpected reconstruction model shape: {input_channels} input / {output_channels} output channels"
        )
    model = MST_Plus_Plus(in_channels=input_channels, out_channels=output_channels).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def reconstruct(
    model: torch.nn.Module, array: np.ndarray, device: torch.device, ensemble: str
) -> np.ndarray:
    tensor = torch.from_numpy(array).float().to(device)
    transformed_inputs: list[torch.Tensor] = []
    transforms: list[tuple[bool, bool, bool]] = []
    augmentation_flags = (
        ((False, False, False),)
        if ensemble == "single"
        else tuple(
            (flip_x, flip_y, transpose)
            for flip_x in (False, True)
            for flip_y in (False, True)
            for transpose in (False, True)
        )
    )
    for flip_x, flip_y, transpose in augmentation_flags:
        item = tensor.clone()
        if flip_x:
            item = torch.flip(item, [3])
        if flip_y:
            item = torch.flip(item, [2])
        if transpose:
            item = torch.transpose(item, 2, 3)
        transformed_inputs.append(item)
        transforms.append((flip_x, flip_y, transpose))
    with torch.no_grad():
        batched_output = model(torch.cat(transformed_inputs, dim=0))
    transformed: list[torch.Tensor] = []
    for output, (flip_x, flip_y, transpose) in zip(batched_output.split(1), transforms):
        if transpose:
            output = torch.transpose(output, 2, 3)
        if flip_y:
            output = torch.flip(output, [2])
        if flip_x:
            output = torch.flip(output, [3])
        transformed.append(output)
    cube = torch.stack(transformed).mean(0).squeeze(0).cpu().numpy()
    return np.clip(np.transpose(cube, (1, 2, 0)), 0.0, 1.0)


def signatures(cube: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    xmin, ymin, xmax, ymax = roi
    patch = cube[ymin:ymax, xmin:xmax, :]
    if patch.shape[:2] != (ymax - ymin, xmax - xmin) or patch.size == 0:
        raise ValueError("Reconstructed ROI is outside the cropped cube")
    rows = patch.reshape(-1, patch.shape[-1])
    low = rows.min(axis=1, keepdims=True)
    high = rows.max(axis=1, keepdims=True)
    return (rows - low) / np.maximum(high - low, np.finfo(np.float32).eps)


def clarke_zone(reference: float, prediction: float) -> str:
    if (reference <= 70 and prediction <= 70) or 0.8 * reference <= prediction <= 1.2 * reference:
        return "A"
    if (reference >= 180 and prediction <= 70) or (reference <= 70 and prediction >= 180):
        return "E"
    if ((70 <= reference <= 290) and prediction >= reference + 110) or (
        130 <= reference <= 180 and prediction <= 1.4 * reference - 182
    ):
        return "C"
    if (reference >= 240 and 70 <= prediction <= 180) or (
        reference <= 175 / 3 and 70 <= prediction <= 180
    ) or (175 / 3 <= reference <= 70 and prediction >= 1.2 * reference):
        return "D"
    return "B"


def metric_summary(reference: np.ndarray, prediction: np.ndarray) -> dict[str, object]:
    zones = [clarke_zone(float(ref), float(pred)) for ref, pred in zip(reference, prediction)]
    counts = {zone: zones.count(zone) for zone in "ABCDE"}
    return {
        "n_images": int(reference.size),
        "mard_percent": float(np.mean(np.abs(prediction - reference) / reference) * 100),
        "mae_mgdl": float(np.mean(np.abs(prediction - reference))),
        "rmse_mgdl": float(np.sqrt(np.mean((prediction - reference) ** 2))),
        "clarke_counts": counts,
        "clarke_percent": {zone: float(counts[zone] / len(zones) * 100) for zone in "ABCDE"},
    }


def save_ceg(reference: np.ndarray, raw: np.ndarray, cleaned: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for ax, values, title, color in (
        (axes[0], raw, "Raw", "#d55e00"),
        (axes[1], cleaned, "Hair-cleaned", "#0072b2"),
    ):
        ax.scatter(reference, values, color=color, s=48, zorder=3)
        ax.plot([0, 400], [0, 400], "--", color="0.35", linewidth=1)
        ax.plot([0, 70], [0, 70], color="0.35", linewidth=1)
        ax.plot([70, 400], [56, 320], color="0.35", linewidth=1)
        ax.plot([0, 175 / 3], [70, 70], color="0.35", linewidth=1)
        ax.plot([175 / 3, 400 / 1.2], [70, 400], color="0.35", linewidth=1)
        ax.set_title(title)
        ax.set_xlim(0, 400)
        ax.set_ylim(0, 400)
        ax.set_xlabel("Reference glucose (mg/dL)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Predicted glucose (mg/dL)")
    fig.suptitle("Exploratory Clarke Error Grid — SUBID10 held-out pairs")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_montage(rows: list[dict[str, object]], path: Path) -> None:
    fig, axes = plt.subplots(len(rows), 3, figsize=(11, 3.2 * len(rows)))
    if len(rows) == 1:
        axes = np.array([axes])
    for axis_row, item in zip(axes, rows):
        axis_row[0].imshow(item["raw_rgb"])
        axis_row[0].set_title(f"IMG {item['image_number']}: raw")
        axis_row[1].imshow(item["mask"], cmap="magma", vmin=0, vmax=255)
        axis_row[1].set_title(f"Hair mask: {item['mask_fraction'] * 100:.1f}%")
        axis_row[2].imshow(item["clean_rgb"])
        axis_row[2].set_title("Telea inpainted")
        for axis in axis_row:
            axis.axis("off")
    fig.suptitle("Hair detection and removal inputs")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    validate_paths((args.images, args.labels, args.reconstruction_model, args.regression_model))
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    train, test = read_labels(args.labels, args.subject_id)
    available_rows = []
    for _, row in test.iterrows():
        image_number = int(row["Img No.(x4 cameras)"])
        try:
            image_path(args.images, image_number, "RGB")
            image_path(args.images, image_number, "NIR")
        except FileNotFoundError:
            continue
        available_rows.append(row)
    test = pd.DataFrame(available_rows).reset_index(drop=True)
    if test.empty:
        raise FileNotFoundError("None of the held-out RGB/NIR pairs are present in the image directory")
    print(f"Evaluating {len(test)} available held-out image pairs for SUBID{args.subject_id}")
    model = load_reconstruction_model(args.reconstruction_model, device)
    with args.regression_model.open("rb") as handle:
        regressor = pickle.load(handle)
    if getattr(regressor, "n_features_in_", EXPECTED_FEATURES) != EXPECTED_FEATURES:
        raise ValueError("Regression model does not expect 50 spectral features")

    samples: list[dict[str, object]] = []
    raw_feature_sets: list[np.ndarray] = []
    for _, row in test.iterrows():
        image_number = int(row["Img No.(x4 cameras)"])
        rgb, nir = load_rgb_nir(args.images, image_number)
        mask = generate_hair_mask(rgb)
        clean_rgb = apply_inpainting(rgb, mask)
        clean_nir = apply_inpainting(nir, mask)
        raw_rgb_crop, raw_nir_crop, roi, original_shape = padded_crop(rgb, nir, row, args.margin)
        clean_rgb_crop, clean_nir_crop, _, _ = padded_crop(clean_rgb, clean_nir, row, args.margin)
        raw_cube = reconstruct(model, build_input(raw_rgb_crop, raw_nir_crop), device, args.ensemble)
        print(f"Reconstructed raw IMG {image_number}", flush=True)
        clean_cube = reconstruct(model, build_input(clean_rgb_crop, clean_nir_crop), device, args.ensemble)
        print(f"Reconstructed cleaned IMG {image_number}", flush=True)
        raw_cube = raw_cube[: original_shape[0], : original_shape[1]]
        clean_cube = clean_cube[: original_shape[0], : original_shape[1]]
        raw_signatures = signatures(raw_cube, roi)
        clean_signatures = signatures(clean_cube, roi)
        raw_feature_sets.append(raw_signatures)
        samples.append(
            {
                "image_number": image_number,
                "reference_mmol_l": float(row["Glucose"]),
                "reference_mgdl": float(row["Glucose"] * MGDL_PER_MMOL),
                "raw_signatures": raw_signatures,
                "clean_signatures": clean_signatures,
                "raw_rgb": raw_rgb_crop[: original_shape[0], : original_shape[1]],
                "clean_rgb": clean_rgb_crop[: original_shape[0], : original_shape[1]],
                "mask": mask,
                "mask_fraction": float((mask > 0).mean()),
            }
        )

    # The saved model lacks the training feature scaler. Fit an unlabeled raw-test
    # proxy once, then apply that *same* transform to raw and cleaned signatures.
    feature_scaler = RobustScaler().fit(np.concatenate(raw_feature_sets, axis=0))
    train_glucose_mgdl = train["Glucose"].to_numpy(dtype=float) * MGDL_PER_MMOL
    target_scaler = RobustScaler().fit(train_glucose_mgdl.reshape(-1, 1))
    records: list[dict[str, object]] = []
    for sample in samples:
        raw_scaled = feature_scaler.transform(sample["raw_signatures"])
        clean_scaled = feature_scaler.transform(sample["clean_signatures"])
        raw_prediction = target_scaler.inverse_transform(
            np.array([[regressor.predict(raw_scaled).mean()]])
        )[0, 0]
        clean_prediction = target_scaler.inverse_transform(
            np.array([[regressor.predict(clean_scaled).mean()]])
        )[0, 0]
        records.append(
            {
                "subject_id": args.subject_id,
                "image_number": sample["image_number"],
                "reference_mmol_l": sample["reference_mmol_l"],
                "reference_mgdl": sample["reference_mgdl"],
                "raw_prediction_mgdl": float(raw_prediction),
                "cleaned_prediction_mgdl": float(clean_prediction),
                "hair_mask_percent": sample["mask_fraction"] * 100,
            }
        )

    output_csv = args.output / "predictions.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    reference = np.array([record["reference_mgdl"] for record in records])
    raw = np.array([record["raw_prediction_mgdl"] for record in records])
    cleaned = np.array([record["cleaned_prediction_mgdl"] for record in records])
    metrics = {
        "analysis_scope": "EXPLORATORY ONLY — feature RobustScaler missing from released model artifact",
        "reconstruction_mode": args.ensemble,
        "feature_scaler": "RobustScaler fit on unlabeled raw held-out pixels, then reused unchanged for cleaned pixels",
        "target_scaler": "RobustScaler fit on released label workbook's official training partition",
        "subject_id": args.subject_id,
        "raw": metric_summary(reference, raw),
        "hair_cleaned": metric_summary(reference, cleaned),
        "mean_prediction_change_mgdl": float(np.mean(cleaned - raw)),
        "mean_hair_mask_percent": float(np.mean([record["hair_mask_percent"] for record in records])),
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_ceg(reference, raw, cleaned, args.output / "clarke_error_grid.png")
    save_montage(samples, args.output / "hair_removal_montage.png")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
