"""Photo damage. Two separate sets, so that testing is not just repeating what was trained on.

PROBLEMS  fixed test problems, three levels each (level 3 of jpeg and lowlight hides most lesions)
damage()  random training damage: blur, low resolution, noise, colour

Never used in training: jpeg, motion, haze, glare. The other three resemble a training ingredient:
defocus ~ blur, noise ~ noise, lowlight ~ colour (darker) + noise.

All functions take and return float batches (N, 3, 256, 256) in [0, 1].
"""
import io
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

INGREDIENTS = ("blur", "lowres", "noise", "colour")


def _filter(x, kernel):
    """Convolve every channel of x with one (odd, square) kernel."""
    k = (kernel / kernel.sum()).to(x.device, x.dtype).expand(3, 1, *kernel.shape)
    r = kernel.shape[-1] // 2
    return F.conv2d(F.pad(x, (r,) * 4, mode="reflect"), k, groups=3)


def _normal(x, seed):
    # Drawn on the CPU so that every model and every machine sees the same noise.
    return torch.randn(x.shape, generator=torch.Generator().manual_seed(seed)).to(x.device)


def _inside(x):
    """1 where there is retina, 0 on the black background."""
    return (x.amax(1, keepdim=True) > 0.04).float()


# --- test problems ----------------------------------------------------------
def _noise(x, level, seed):
    return x + (0.05, 0.10, 0.18)[level] * _normal(x, seed)


def _defocus(x, level, seed):
    r = (2, 4, 6)[level]
    y, z = torch.meshgrid(torch.arange(-r, r + 1), torch.arange(-r, r + 1), indexing="ij")
    return _filter(x, (y**2 + z**2 <= r * r).float())


def _motion(x, level, seed):
    return _filter(x, torch.eye((7, 13, 21)[level]))  # diagonal streak


def _jpeg(x, level, seed):
    out = []
    for im in (x * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy():
        buffer = io.BytesIO()
        Image.fromarray(im).save(buffer, "JPEG", quality=(20, 10, 5)[level])
        out.append(torch.from_numpy(np.array(Image.open(buffer))))
    return torch.stack(out).permute(0, 3, 1, 2).to(x.device).float() / 255


def _lowlight(x, level, seed):
    dark = x * (0.4, 0.25, 0.15)[level]
    return dark + torch.sqrt(dark / 300) * _normal(x, seed)  # less light, so grainier


def _haze(x, level, seed):
    """Cloudy lens or cataract: washed out and slightly soft."""
    a = (0.3, 0.5, 0.65)[level]
    veil = torch.tensor([0.75, 0.65, 0.55], device=x.device).view(1, 3, 1, 1)
    return torch.where(_inside(x) > 0, (1 - a) * _filter(x, torch.ones(3, 3)) + a * veil, x)


def _glare(x, level, seed):
    axis = torch.linspace(-1, 1, x.shape[-1], device=x.device)
    y, z = torch.meshgrid(axis, axis, indexing="ij")
    spot = torch.exp(-((y - 0.3) ** 2 + (z + 0.35) ** 2) / 0.12)
    return x + (0.4, 0.7, 1.0)[level] * spot * _inside(x)


PROBLEMS = {"defocus": _defocus, "noise": _noise, "lowlight": _lowlight,
            "jpeg": _jpeg, "motion": _motion, "haze": _haze, "glare": _glare}
UNSEEN = ("jpeg", "motion", "haze", "glare")
LEVELS = (1, 2, 3)


def apply_problem(x, name, level, seed=0):
    """Apply one test problem at level 1, 2 or 3. Same seed, same pixels."""
    return (PROBLEMS[name](x, level - 1, seed).clamp(0, 1) * 255).round() / 255


# --- training ---------------------------------------------------------------
def colour_jitter(x, strength):
    """Random brightness, contrast and saturation, each multiplied by a factor in 1 +- strength."""
    def factor():
        return torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(1 - strength, 1 + strength)
    x = x * factor()
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * factor() + mean
    grey = x.mean(1, keepdim=True)
    return ((x - grey) * factor() + grey).clamp(0, 1)


def damage(x, ingredients=INGREDIENTS):
    """Randomly damage each photo. Returns (photos, amount).

    Blur, low resolution and noise are each applied with probability 1/2 at a random strength s in [0, 1].
    amount = 1 - product of (1 - s): 0 for untouched detail, near 1 when little is left. It is the target
    of the photo-quality output.
    """
    x = colour_jitter(x, 0.5 if "colour" in ingredients else 0.1)
    photos, amounts = [], []
    for im in x:
        im, kept = im[None], 1.0
        use, s = (torch.rand(3) < 0.5).tolist(), torch.rand(3).tolist()
        if "blur" in ingredients and use[0]:
            sigma = 0.5 + 2.5 * s[0]
            t = torch.arange(-math.ceil(2 * sigma), math.ceil(2 * sigma) + 1).float()
            k = torch.exp(-t**2 / (2 * sigma**2))
            im, kept = _filter(im, k[:, None] * k[None]), kept * (1 - s[0])
        if "lowres" in ingredients and use[1]:
            n = round(224 - 160 * s[1])
            small = F.interpolate(im, n, mode="bilinear", align_corners=False)
            im, kept = F.interpolate(small, x.shape[-1], mode="bilinear", align_corners=False), kept * (1 - s[1])
        if "noise" in ingredients and use[2]:
            im, kept = im + 0.15 * s[2] * torch.randn_like(im), kept * (1 - s[2])
        photos.append(im)
        amounts.append(1 - kept)
    return torch.cat(photos).clamp(0, 1), torch.tensor(amounts, device=x.device)


def hide_edges(x, p=0.5):
    """With probability p, black out a random band at both ends of a photo (top and bottom, or the sides).

    In APTOS most healthy photos show the full circle and most DR photos are cut off at the top and bottom.
    Cutting photos at random, whatever their label, stops the outline from giving the answer away.
    """
    n, size = len(x), x.shape[-1]
    band = (torch.rand(n) < p) * torch.rand(n) * 0.175  # up to 17.5% at each end
    position = (torch.arange(size) + 0.5) / size
    keep = (torch.minimum(position, 1 - position) > band[:, None]).to(x.device, x.dtype)
    vertical = (torch.rand(n) < 0.5).to(x.device)[:, None, None, None]
    return x * torch.where(vertical, keep[:, None, :, None], keep[:, None, None, :])
