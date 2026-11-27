"""Build the image index CSVs for the CBIS-DDSM Mass subset (cropped ROIs).

Replaces db_preprocess.py / db_preprocess_test.py:
  * non-interactive (no input() prompt),
  * resolves the cropped-ROI JPEG from dicom_info.csv (SeriesDescription ==
    "cropped images") instead of the "smallest image in the folder" heuristic
    (the two agree on 1696/1696 rows; metadata is just explicit and faster),
  * keeps patient_id / view / abnormality id so train/val can be split by
    patient (prevents CC/MLO views of the same lesion leaking into val).

Labels: 0 = MALIGNANT, 1 = BENIGN (incl. BENIGN_WITHOUT_CALLBACK) — same as before.

Usage: python build_index.py [--archive ./archive] [--out ./data]
"""
import argparse
import os

import pandas as pd

LABEL_MAP = {"MALIGNANT": 0, "BENIGN": 1, "BENIGN_WITHOUT_CALLBACK": 1}


def build(archive: str, split: str, crop_lookup: dict) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(archive, "csv", f"mass_case_description_{split}_set.csv"))
    uid = df["cropped image file path"].str.split("/").str[2].str.strip()
    out = pd.DataFrame(
        {
            "patient_id": df["patient_id"],
            "view": df["image view"],
            "side": df["left or right breast"],
            "abnormality_id": df["abnormality id"],
            "pathology": df["pathology"].map(LABEL_MAP),
            "path": uid.map(crop_lookup),
        }
    )
    missing = out["path"].isna().sum()
    if missing:
        print(f"[{split}] WARNING: {missing} rows without a cropped JPEG, dropped")
    out = out.dropna(subset=["path"]).reset_index(drop=True)
    assert out["path"].map(os.path.exists).all(), "some resolved JPEGs do not exist"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="./archive")
    ap.add_argument("--out", default="./data")
    args = ap.parse_args()

    info = pd.read_csv(os.path.join(args.archive, "csv", "dicom_info.csv"))
    crops = info[info["SeriesDescription"] == "cropped images"]
    crop_lookup = dict(
        zip(
            crops["SeriesInstanceUID"],
            crops["image_path"].str.replace("CBIS-DDSM/", args.archive.rstrip("/") + "/", regex=False),
        )
    )

    os.makedirs(args.out, exist_ok=True)
    frames = {}
    for split in ["train", "test"]:
        frames[split] = build(args.archive, split, crop_lookup)
        path = os.path.join(args.out, f"{split}_index.csv")
        frames[split].to_csv(path, index=False)
        d = frames[split]
        print(
            f"[{split}] {len(d)} images, {d.patient_id.nunique()} patients, "
            f"malignant={int((d.pathology == 0).sum())} benign={int((d.pathology == 1).sum())} -> {path}"
        )
    overlap = set(frames["train"].patient_id) & set(frames["test"].patient_id)
    print(f"patients in both official train and test: {len(overlap)}")


if __name__ == "__main__":
    main()
