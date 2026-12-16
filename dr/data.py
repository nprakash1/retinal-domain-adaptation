"""Photos, labels and splits.

APTOS 2019 (training, validation, test)     data/APTOS2019/{train,val,test}/<grade folder>/*.png
DeepDRiD (test only, different hospitals)   data/DeepDRiD/repo/regular_fundus_images/...

    python -m dr.data split       # audit APTOS and rewrite splits/split_seed0.csv
    python -m dr.data deepdrid    # crop DeepDRiD to the same 256 px format and write its label table
"""
import argparse
import hashlib
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage
from sklearn.model_selection import train_test_split

GRADE_FROM_FOLDER = {"anodr": 0, "bmilddr": 1, "cmoderatedr": 2, "dseveredr": 3, "eproliferativedr": 4}
APTOS, DEEPDRID = Path("data/APTOS2019"), Path("data/DeepDRiD")
SPLIT_FILE, DEEPDRID_FILE = Path("splits/split_seed0.csv"), Path("splits/deepdrid.csv")
SIZE = 256  # both datasets are stored at 256 x 256


# --- APTOS ------------------------------------------------------------------
def list_aptos(root=APTOS):
    """One row per photo. label = 1 for any diabetic retinopathy (grade 1-4)."""
    rows = [{"image_id": p.stem, "path": str(p), "grade": GRADE_FROM_FOLDER[p.parent.name]}
            for p in sorted(Path(root).glob("*/*/*.png"))]
    if not rows:
        raise FileNotFoundError(f"No photos under {root}. Unzip APTOS2019.zip into data/ first.")
    df = pd.DataFrame(rows).sort_values("image_id", ignore_index=True)
    return df.assign(label=(df["grade"] >= 1).astype(int))


def make_splits(df, seed=0):
    """80/10/10 split, stratified by grade. Identical photos (same 'group') always stay together."""
    groups = df.groupby("group")["grade"].max()
    train, rest = train_test_split(groups, test_size=0.2, stratify=groups, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest, random_state=seed)
    split_of = {g: name for name, part in (("train", train), ("val", val), ("test", test)) for g in part.index}
    return df.assign(split=df["group"].map(split_of))


def load_aptos(root=APTOS, split_file=SPLIT_FILE):
    """Photos on disk joined with the committed split."""
    df = list_aptos(root)
    out = df.merge(pd.read_csv(split_file)[["image_id", "split"]], on="image_id", validate="one_to_one")
    if len(out) != len(df):
        raise ValueError(f"{len(df) - len(out)} photos in {root} are missing from {split_file}")
    return out


def write_split():
    df = list_aptos()
    df["group"] = pd.factorize(pd.Series([hashlib.md5(read_photo(p).tobytes()).hexdigest() for p in df["path"]]))[0]
    df = make_splits(df)
    print(pd.crosstab(df["split"], df["grade"], margins=True))
    df[["image_id", "group", "split"]].to_csv(SPLIT_FILE, index=False)


# --- DeepDRiD ---------------------------------------------------------------
def _read_xlsx(path):
    """First sheet of a simple .xlsx file, so that we do not need an Excel package."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        shared = ["".join(t.text or "" for t in s.iter(f"{{{ns['m']}}}t"))
                  for s in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)]
        rows = []
        for r in ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{{{ns['m']}}}row"):
            cells = [(c.get("t"), c.find("m:v", ns)) for c in r.findall("m:c", ns)]
            rows.append([shared[int(v.text)] if t == "s" else v.text for t, v in cells if v is not None])
    return pd.DataFrame(rows[1:], columns=rows[0])


def deepdrid_labels(root=DEEPDRID / "repo/regular_fundus_images"):
    """One row per photo: grade of that eye, and the quality ratings given by DeepDRiD's doctors.

    good_quality  1 = good enough to diagnose, 0 = not good enough
    clarity       1 (worst) to 10 (best);  artifact  0 (none) to 10 (covers the centre)
    """
    root, parts = Path(root), []
    for part in ("training", "validation"):
        d = pd.read_csv(root / f"regular-fundus-{part}/regular-fundus-{part}.csv")
        parts.append(d.assign(grade=d["left_eye_DR_Level"].fillna(d["right_eye_DR_Level"])))
    folder = root / "Online-Challenge1&2-Evaluation"
    parts.append(_read_xlsx(folder / "Challenge1_labels.xlsx").rename(columns={"DR_Levels": "grade"})
                 .merge(_read_xlsx(folder / "Challenge2_labels.xlsx"), on="image_id", validate="one_to_one"))
    d = pd.concat(parts, ignore_index=True)[["image_id", "grade", "Overall quality", "Clarity", "Artifact"]]
    d.columns = ["image_id", "grade", "good_quality", "clarity", "artifact"]
    d = d.astype({c: float for c in d.columns[1:]}).astype({c: int for c in d.columns[1:]})
    d["patient"] = d["image_id"].str.extract(r"^(\d+)_")[0].astype(int)
    d = d[d["grade"] <= 4]  # 5 means "cannot be graded"
    return d.assign(label=(d["grade"] >= 1).astype(int)).sort_values("image_id", ignore_index=True)


def crop_retina(img, size=SIZE):
    """Crop to the retina, pad to a square with black, resize. Gives DeepDRiD the framing of our APTOS copy."""
    a = np.asarray(img.convert("RGB"))
    step = max(1, min(a.shape[:2]) // 256)  # find the retina on a small copy: the largest bright region, not corner text
    regions, _ = ndimage.label(ndimage.binary_closing(a[::step, ::step].max(axis=2) > 18, iterations=2))
    largest = np.bincount(regions.ravel())[1:].argmax() + 1
    rows, cols = ndimage.find_objects(regions)[largest - 1]
    a = a[rows.start * step:rows.stop * step, cols.start * step:cols.stop * step]
    n = max(a.shape[:2])
    square = np.zeros((n, n, 3), np.uint8)
    top, left = (n - a.shape[0]) // 2, (n - a.shape[1]) // 2
    square[top:top + a.shape[0], left:left + a.shape[1]] = a
    return Image.fromarray(square).resize((size, size), Image.Resampling.LANCZOS)


def prepare_deepdrid():
    labels = deepdrid_labels()
    paths = {p.stem: p for p in (DEEPDRID / "repo/regular_fundus_images").rglob("*.jpg")}
    out = DEEPDRID / "images256"
    out.mkdir(exist_ok=True)
    for name in labels["image_id"]:
        with Image.open(paths[name]) as im:
            crop_retina(im).save(out / f"{name}.png")
    labels.to_csv(DEEPDRID_FILE, index=False)
    print(len(labels), "photos,", labels["patient"].nunique(), "patients")
    print(pd.crosstab(labels["good_quality"], labels["grade"], margins=True))


def load_deepdrid():
    df = pd.read_csv(DEEPDRID_FILE)
    return df.assign(path=[str(DEEPDRID / "images256" / f"{i}.png") for i in df["image_id"]])


# --- pixels -----------------------------------------------------------------
def read_photo(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        return np.array(im if im.size == (SIZE, SIZE) else im.resize((SIZE, SIZE), Image.Resampling.LANCZOS))


def load_pixels(paths):
    """uint8 tensor (N, 3, 256, 256). Everything fits in memory: 1,000 photos take 200 MB."""
    return torch.stack([torch.from_numpy(read_photo(p)).permute(2, 0, 1) for p in paths])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("split", "deepdrid"))
    {"split": write_split, "deepdrid": prepare_deepdrid}[parser.parse_args().what]()
