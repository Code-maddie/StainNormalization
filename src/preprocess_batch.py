#!/usr/bin/env python3
"""
Manifest-driven stain normalization preprocessing for Malaria and PCam.

Conditions:
    raw, reinhard, macenko

The active CSV manifests define the experimental cohort.
Existing valid outputs are skipped unless --overwrite is specified.

Run from the repository root using the histology38 environment.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# Ensure the repository root is importable when this file is run directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.normalization import stainNorm_Reinhard, stainNorm_Macenko


IMAGE_SIZE = (96, 96)
CONDITIONS = ("raw", "reinhard", "macenko")

DEFAULT_MANIFEST_DIR = Path("data/manifests")
DEFAULT_REFERENCE_DIR = Path("data/reference_selection")


def load_rgb(path):
    """Load an image as an independent RGB uint8 array."""
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.uint8)


def resize_malaria(image):
    """Reproduce the verified original Malaria resizing procedure."""
    with Image.fromarray(image, mode="RGB") as pil_image:
        resized = pil_image.resize(
            IMAGE_SIZE,
            resample=Image.Resampling.BILINEAR
        )
        return np.array(resized, dtype=np.uint8)


def save_rgb(array, path):
    """Atomically save an RGB 96x96 PNG."""
    if array.shape != (96, 96, 3):
        raise ValueError(
            "Expected image shape (96, 96, 3), got {}".format(array.shape)
        )

    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(path.name + ".tmp")

    try:
        Image.fromarray(array).save(temporary_path, format="PNG")
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def valid_existing_output(path):
    """Return True only for readable RGB 96x96 outputs."""
    if not path.is_file():
        return False

    try:
        with Image.open(path) as image:
            image.load()
            return image.mode == "RGB" and image.size == IMAGE_SIZE
    except Exception:
        return False


def load_manifests(dataset, manifest_dir, splits):
    """Load the active split manifests without altering their records."""
    if dataset == "malaria":
        filenames = {
            "train": "malaria_train.csv",
            "val": "malaria_val.csv",
            "test": "malaria_test.csv",
        }
    elif dataset == "pcam":
        filenames = {
            "train": "pcam_train.csv",
            "val": "pcam_val.csv",
            "test": "pcam_test.csv",
        }
    else:
        raise ValueError("Unsupported dataset: {}".format(dataset))

    frames = []

    for split in splits:
        path = manifest_dir / filenames[split]
        if not path.is_file():
            raise FileNotFoundError("Manifest not found: {}".format(path))

        frame = pd.read_csv(path)
        if frame.empty:
            raise ValueError("Manifest is empty: {}".format(path))

        frame["_manifest_split"] = split
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)

    if dataset == "malaria":
        required = {"filepath", "filename", "label", "split"}
        missing = required - set(combined.columns)
        if missing:
            raise ValueError("Malaria manifest missing columns: {}".format(missing))

        if combined["filename"].duplicated().any():
            raise ValueError("Duplicate Malaria filenames across selected manifests.")

        for _, row in combined.iterrows():
            if str(row["split"]) != str(row["_manifest_split"]):
                raise ValueError(
                    "Malaria split mismatch for {}".format(row["filename"])
                )

            label = str(row["label"])
            if label not in ("Parasitized", "Uninfected"):
                raise ValueError("Unexpected Malaria label: {}".format(label))

    else:
        required = {"image_id", "label", "split"}
        missing = required - set(combined.columns)
        if missing:
            raise ValueError("PCam manifest missing columns: {}".format(missing))

        if combined["image_id"].duplicated().any():
            raise ValueError("Duplicate PCam image IDs across selected manifests.")

        for _, row in combined.iterrows():
            expected_split = (
                "validation"
                if str(row["_manifest_split"]) == "val"
                else str(row["_manifest_split"])
            )
            if str(row["split"]) != expected_split:
                raise ValueError(
                    "PCam split mismatch for {}".format(row["image_id"])
                )

            if int(row["label"]) not in (0, 1):
                raise ValueError("Unexpected PCam label.")

    return combined


def validate_pcam_exclusions(manifest, manifest_dir):
    """Ensure excluded PCam IDs never enter the active processing cohort."""
    exclusion_path = manifest_dir / "pcam_macenko_excluded.json"

    if not exclusion_path.is_file():
        raise FileNotFoundError(
            "PCam exclusion record missing: {}".format(exclusion_path)
        )

    with exclusion_path.open("r", encoding="utf-8") as handle:
        exclusions = json.load(handle)

    excluded_ids = {
        str(item["image_id"])
        for item in exclusions.get("exclusions", [])
    }

    if len(excluded_ids) != len(exclusions.get("exclusions", [])):
        raise ValueError("Duplicate IDs in PCam exclusion record.")

    active_ids = set(manifest["image_id"].astype(str))
    overlap = active_ids & excluded_ids

    if overlap:
        raise ValueError(
            "Excluded PCam IDs found in active manifest: {}".format(
                sorted(overlap)
            )
        )

    return len(excluded_ids)


def source_and_output_paths(dataset, row, source_root, output_root, condition):
    """Resolve paths according to the verified dataset folder structures."""
    split = str(row["_manifest_split"])

    if dataset == "malaria":
        label = str(row["label"])
        filename = str(row["filename"])

        source_path = source_root / "malaria" / label / filename
        output_path = (
            output_root / "malaria" / condition /
            split / label / filename
        )

    else:
        image_id = str(row["image_id"])
        label = int(row["label"])
        class_name = "non_tumor" if label == 0 else "tumor"

        original_split = str(row["original_split"])
        source_split = (
            "validation" if original_split == "valid" else original_split
        )
        output_split = (
            "validation" if split == "val" else split
        )

        source_path = (
            source_root / "pcam" / source_split /
            class_name / (image_id + ".png")
        )
        output_path = (
            output_root / "pcam" / condition /
            output_split / class_name / (image_id + ".png")
        )

    return source_path, output_path


def prepare_normalizers(dataset, reference_dir, conditions):
    """Fit each requested normalizer once on its frozen dataset reference."""
    normalizers = {}

    if "reinhard" not in conditions and "macenko" not in conditions:
        return normalizers

    reference_path = reference_dir / (
        "reference_malaria.png" if dataset == "malaria"
        else "reference_pcam.png"
    )

    if not reference_path.is_file():
        raise FileNotFoundError(
            "Frozen reference image not found: {}".format(reference_path)
        )

    reference = load_rgb(reference_path)

    if reference.shape != (96, 96, 3):
        raise ValueError(
            "Reference must be RGB 96x96: {}".format(reference_path)
        )

    if "reinhard" in conditions:
        normalizer = stainNorm_Reinhard.normalizer()
        normalizer.fit(reference.copy())
        normalizers["reinhard"] = normalizer

    if "macenko" in conditions:
        normalizer = stainNorm_Macenko.normalizer()
        normalizer.fit(reference.copy())
        normalizers["macenko"] = normalizer

    return normalizers


def process_dataset(
    dataset,
    manifest,
    source_root,
    output_root,
    conditions,
    normalizers,
    overwrite=False,
    dry_run=False,
):
    """Process all manifest records and return detailed result records."""
    results = []

    for index, row in manifest.iterrows():
        if dataset == "malaria":
            identifier = str(row["filename"])
        else:
            identifier = str(row["image_id"])

        source_path, _ = source_and_output_paths(
            dataset, row, source_root, output_root, "raw"
        )

        for condition in conditions:
            _, output_path = source_and_output_paths(
                dataset, row, source_root, output_root, condition
            )

            record = {
                "dataset": dataset,
                "image_id": identifier,
                "split": str(row["_manifest_split"]),
                "label": str(row["label"]),
                "condition": condition,
                "status": None,
                "error": "",
            }

            try:
                if not source_path.is_file():
                    raise FileNotFoundError(
                        "Source image missing: {}".format(source_path)
                    )

                if valid_existing_output(output_path) and not overwrite:
                    record["status"] = "skipped_valid"
                    results.append(record)
                    continue

                if output_path.exists() and not overwrite:
                    raise FileExistsError(
                        "Existing output is invalid; use --overwrite "
                        "only after reviewing it: {}".format(output_path)
                    )

                if dry_run:
                    record["status"] = "dry_run"
                    results.append(record)
                    continue

                source = load_rgb(source_path)

                if dataset == "malaria":
                    source = resize_malaria(source)

                if source.shape != (96, 96, 3):
                    raise ValueError(
                        "Input is not RGB 96x96 after dataset preprocessing: "
                        "{} {}".format(source_path, source.shape)
                    )

                if condition == "raw":
                    output = source.copy()
                else:
                    output = normalizers[condition].transform(source.copy())

                save_rgb(output, output_path)
                record["status"] = "generated"

            except Exception as exc:
                record["status"] = "error"
                record["error"] = "{}: {}".format(
                    type(exc).__name__, str(exc)
                )

            results.append(record)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Manifest-driven Malaria and PCam preprocessing."
    )
    parser.add_argument(
        "--dataset", choices=("malaria", "pcam"), required=True
    )
    parser.add_argument(
        "--source-root", type=Path, required=True,
        help="Drive source_images directory."
    )
    parser.add_argument(
        "--output-root", type=Path, required=True,
        help="Drive normalized_images directory."
    )
    parser.add_argument(
        "--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR
    )
    parser.add_argument(
        "--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR
    )
    parser.add_argument(
        "--splits", nargs="+",
        choices=("train", "val", "test"),
        default=("train", "val", "test")
    )
    parser.add_argument(
        "--conditions", nargs="+",
        choices=CONDITIONS,
        default=CONDITIONS
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Explicitly allow replacement of existing outputs."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate paths and manifest records without writing images."
    )
    parser.add_argument(
        "--log-csv", type=Path, default=None,
        help="Optional path for a CSV processing log."
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s"
    )

    repo_root = Path(__file__).resolve().parents[1]

    manifest_dir = (
        args.manifest_dir if args.manifest_dir.is_absolute()
        else repo_root / args.manifest_dir
    )
    reference_dir = (
        args.reference_dir if args.reference_dir.is_absolute()
        else repo_root / args.reference_dir
    )

    manifest = load_manifests(
        args.dataset, manifest_dir, args.splits
    )

    logging.info(
        "%s: loaded %d active manifest records across %s",
        args.dataset, len(manifest), args.splits
    )

    if args.dataset == "pcam":
        excluded_count = validate_pcam_exclusions(manifest, manifest_dir)
        logging.info(
            "PCam exclusion validation passed: %d excluded IDs checked",
            excluded_count
        )

    # Fast dry-run: validate structure without iterating over every image.
    if args.dry_run:
        print("\nFAST DRY-RUN STRUCTURAL VALIDATION")
        print("Dataset:", args.dataset)
        print("Manifest records:", len(manifest))
        print("Split counts:")
        print(manifest["_manifest_split"].value_counts().sort_index().to_string())
        print("Conditions:", ", ".join(args.conditions))

        if args.dataset == "malaria":
            required_source_dirs = [
                args.source_root / "malaria" / label
                for label in ("Parasitized", "Uninfected")
            ]
        else:
            original_splits = set(manifest["original_split"].astype(str))
            source_split_names = {
                "validation" if value == "valid" else value
                for value in original_splits
            }
            required_source_dirs = [
                args.source_root / "pcam" / split
                for split in sorted(source_split_names)
            ]

        for source_dir in required_source_dirs:
            if not source_dir.is_dir():
                raise FileNotFoundError(
                    "Required source directory missing: {}".format(source_dir)
                )
            print("Source directory verified:", source_dir)

        reference_required = any(
            condition in args.conditions
            for condition in ("reinhard", "macenko")
        )
        if reference_required:
            reference_name = (
                "reference_malaria.png" if args.dataset == "malaria"
                else "reference_pcam.png"
            )
            reference_path = reference_dir / reference_name
            if not reference_path.is_file():
                raise FileNotFoundError(
                    "Frozen reference missing: {}".format(reference_path)
                )
            with Image.open(reference_path) as reference:
                if reference.mode != "RGB" or reference.size != IMAGE_SIZE:
                    raise ValueError(
                        "Invalid frozen reference: {}".format(reference_path)
                    )
            print("Frozen reference verified:", reference_path.name)

        for condition in args.conditions:
            output_condition_dir = args.output_root / args.dataset / condition
            print(
                "{} output directory exists: {}".format(
                    condition, output_condition_dir.is_dir()
                )
            )

        print("\nFAST DRY-RUN COMPLETED. No images read or written.")
        return 0

    normalizers = prepare_normalizers(
        args.dataset, reference_dir, args.conditions
    )

    results = process_dataset(
        dataset=args.dataset,
        manifest=manifest,
        source_root=args.source_root,
        output_root=args.output_root,
        conditions=args.conditions,
        normalizers=normalizers,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )

    results_df = pd.DataFrame(results)

    print("\nPROCESSING SUMMARY")
    print("Dataset:", args.dataset)
    print("Manifest records:", len(manifest))
    print("Conditions:", ", ".join(args.conditions))
    print("Dry run:", args.dry_run)
    print("Overwrite:", args.overwrite)

    print("\nStatus counts:")
    print(results_df["status"].value_counts(dropna=False).to_string())

    print("\nCondition/status counts:")
    print(
        pd.crosstab(
            results_df["condition"], results_df["status"]
        ).to_string()
    )

    errors = results_df[results_df["status"] == "error"]
    if not errors.empty:
        print("\nERROR DETAILS:")
        print(errors.to_string(index=False))

    if args.log_csv is not None:
        log_path = args.log_csv
        if not log_path.is_absolute():
            log_path = repo_root / log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(log_path, index=False)
        print("\nLog saved:", log_path)

    if not errors.empty:
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
