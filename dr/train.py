"""Train one model.

    python -m dr.train --recipe damage --backbone resnet18 --seed 0

Every run gets the same photos, optimizer, learning rates and 15 epochs, and keeps the last epoch.
Only the recipe or the backbone differs. Validation labels are not used here.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dr import data
from dr.damage import INGREDIENTS, colour_jitter, damage, hide_edges
from dr.models import BACKBONES, Detector, get_device

# views        "one": half of the photos are damaged.  "two": every photo is seen mild and damaged.
# consistency  weight of the penalty for answering differently on the two views
RECIPES = {
    "standard": dict(ingredients=None),
    "colour_consistency": dict(ingredients="colour only", views="two", consistency=1.0),  # from the proposal
    "damage": dict(ingredients=INGREDIENTS),
    "damage_consistency": dict(ingredients=INGREDIENTS, views="two", consistency=1.0),
    "damage_edges": dict(ingredients=INGREDIENTS, edges=True),
    "damage_quality": dict(ingredients=INGREDIENTS, quality=True),
    # ablations
    "damage_two_views": dict(ingredients=INGREDIENTS, views="two"),
    **{f"without_{i}": dict(ingredients=tuple(j for j in INGREDIENTS if j != i)) for i in INGREDIENTS},
    **{f"only_{i}": dict(ingredients=(i,)) for i in INGREDIENTS},
}
BATCH, HEAD_EPOCHS, FINETUNE_EPOCHS = 32, 3, 12


def run_name(recipe, backbone, seed):
    return f"{backbone}-{recipe}-seed{seed}"


def random_geometry(x):
    """Random flips and a rotation of up to 10 degrees."""
    n = len(x)
    angle = torch.empty(n).uniform_(-10, 10) * math.pi / 180
    fx, fy = (torch.where(torch.rand(n) < 0.5, -1.0, 1.0) for _ in range(2))
    c, s, zero = torch.cos(angle), torch.sin(angle), torch.zeros(n)
    theta = torch.stack([torch.stack([c * fx, -s * fy, zero], 1), torch.stack([s * fx, c * fy, zero], 1)], 1)
    return F.grid_sample(x, F.affine_grid(theta.to(x.device), x.shape, align_corners=False), align_corners=False)


def consistency_loss(a, b):
    """Symmetric KL divergence between two predicted probabilities, given as logits."""
    return 0.5 * ((torch.sigmoid(a) - torch.sigmoid(b)) * (a - b)).mean()


def compute_loss(model, x, y, ingredients=None, views="one", consistency=0.0, edges=False, quality=False):
    """x: photos in [0, 1]; y: labels (N,)."""
    x = random_geometry(x)
    if edges:
        x = hide_edges(x)
    bce = F.binary_cross_entropy_with_logits
    if ingredients is None:
        return bce(model(colour_jitter(x, 0.1))[:, 0], y)
    if views == "two":
        changed = colour_jitter(x, 0.5) if ingredients == "colour only" else damage(x, ingredients)[0]
        a, b = model(torch.cat([colour_jitter(x, 0.1), changed]))[:, 0].chunk(2)
        loss = 0.5 * (bce(a, y) + bce(b, y))
        return loss + consistency * consistency_loss(a, b) if consistency else loss
    use = torch.rand(len(x), device=x.device) < 0.5
    changed, amount = damage(x, ingredients)
    out = model(torch.where(use[:, None, None, None], changed, colour_jitter(x, 0.1)))
    loss = bce(out[:, 0], y)
    return loss + bce(out[:, 1], amount * use) if quality else loss


def train(recipe, backbone="resnet18", seed=0, photos=None, checkpoints="checkpoints"):
    torch.manual_seed(seed)
    rng, device, options = np.random.default_rng(seed), get_device(), RECIPES[recipe]
    if photos is None:
        df = data.load_aptos()
        df = df[df["split"] == "train"]
        photos = data.load_pixels(df["path"]), torch.tensor(df["label"].to_numpy(), dtype=torch.float32)
    pixels, labels = photos
    model = Detector(backbone, quality_head=options.get("quality", False)).to(device)
    steps = len(pixels) // BATCH
    for epoch in range(HEAD_EPOCHS + FINETUNE_EPOCHS):
        if epoch in (0, HEAD_EPOCHS):
            head_only = epoch < HEAD_EPOCHS
            model.set_stage("head" if head_only else "finetune")
            optimizer = torch.optim.AdamW(model.param_groups(1e-3 if head_only else 3e-4, 1e-4), weight_decay=1e-4)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=steps * (HEAD_EPOCHS if head_only else FINETUNE_EPOCHS))
        model.train_mode()
        order, total, start = rng.permutation(len(pixels)), 0.0, time.time()
        for step in range(steps):
            i = torch.as_tensor(order[step * BATCH:(step + 1) * BATCH])
            loss = compute_loss(model, pixels[i].to(device).float() / 255, labels[i].to(device), **options)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.detach()
        mean_loss = float(total) / steps
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"loss became {mean_loss} in epoch {epoch}")
        print(f"  epoch {epoch:2d}  loss {mean_loss:.4f}  {time.time() - start:.0f}s", flush=True)
    path = Path(checkpoints) / f"{run_name(recipe, backbone, seed)}.pt"
    path.parent.mkdir(exist_ok=True)
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save({"recipe": recipe, "backbone": backbone, "seed": seed, "state_dict": state}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)  # never leave half a file behind
    return model.eval()


def add_run_args(parser):
    parser.add_argument("--recipe", choices=RECIPES, required=True)
    parser.add_argument("--backbone", choices=BACKBONES, default="resnet18")
    parser.add_argument("--seed", type=int, default=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_args(parser)
    train(**vars(parser.parse_args()))
