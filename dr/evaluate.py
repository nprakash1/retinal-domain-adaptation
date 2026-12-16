"""Run one trained model on every test condition and save its raw outputs.

    python -m dr.evaluate --recipe damage --backbone resnet18 --seed 0

results/aptos/<run>.csv     validation and test photos: clean, and under 7 problems x 3 levels
results/deepdrid/<run>.csv  2,000 photos from other hospitals, held out of source training

Outputs are logits (0 = 50%). Columns: <condition>, and where they apply
quality:<condition> (predicted damage) and adapted:<condition> (after re-estimating BatchNorm).
dr.report.robustness summarizes the baseline comparison.
"""
import argparse
from pathlib import Path

import torch
from torch import nn

from dr import data
from dr.damage import LEVELS, PROBLEMS, apply_problem
from dr.models import Detector, adapt_batchnorm, get_device
from dr.train import add_run_args, run_name

CONDITIONS = ["clean"] + [f"{p}{level}" for p in PROBLEMS for level in LEVELS]
BATCH = 64


def load_model(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = Detector(saved["backbone"], quality_head=saved["recipe"] == "damage_quality", pretrained=False)
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()


def make_batches(pixels, condition, device):
    """All photos under one condition, on the device."""
    out = []
    for i in range(0, len(pixels), BATCH):
        x = pixels[i:i + BATCH].to(device).float() / 255
        out.append(x if condition == "clean" else apply_problem(x, condition[:-1], int(condition[-1]), seed=i))
    return out


@torch.no_grad()
def outputs(model, batches):
    return torch.cat([model(x).float().cpu() for x in batches]).numpy()


def score(model, pixels, conditions, device):
    """{column: logits} for one set of photos."""
    columns, has_batchnorm = {}, any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    for condition in conditions:
        batches = make_batches(pixels, condition, device)
        out = outputs(model, batches)
        columns[condition] = out[:, 0]
        if out.shape[1] == 2:
            columns[f"quality:{condition}"] = out[:, 1]
        if has_batchnorm:
            columns[f"adapted:{condition}"] = outputs(adapt_batchnorm(model, batches), batches)[:, 0]
    return columns


def evaluate(recipe, backbone="resnet18", seed=0, checkpoints="checkpoints", results="results"):
    device, name = get_device(), run_name(recipe, backbone, seed)
    model = load_model(Path(checkpoints) / f"{name}.pt", device)

    def save(df, columns, folder):
        out = df[columns].reset_index(drop=True)
        parts = [score(model, data.load_pixels(g["path"]), CONDITIONS if folder == "aptos" else ["clean"], device)
                 for _, g in df.groupby("split", sort=False)]
        for column in parts[0]:
            out[column] = [v for part in parts for v in part[column]]
        path = Path(results) / folder / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False, float_format="%.3f")

    df = data.load_aptos()
    df = df[df["split"] != "train"].sort_values(["split", "image_id"], ascending=[False, True])  # val, then test
    save(df, ["image_id", "split", "grade", "label"], "aptos")
    save(data.load_deepdrid().assign(split="deepdrid"), ["image_id"], "deepdrid")  # last: marks the run as done


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_args(parser)
    evaluate(**vars(parser.parse_args()))
