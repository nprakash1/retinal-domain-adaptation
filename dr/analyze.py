import pandas as pd
import numpy as np
from scipy.stats import rankdata
def auroc(y, score):
    """Probability that a random DR photo scores above a random healthy one (ties count half)."""
    y, ranks = np.asarray(y).astype(bool), rankdata(score)
    return (ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def choose_threshold(y, score):
    """Cut-off with the best balanced accuracy, halfway between two neighbouring scores."""
    y, s = np.asarray(y).astype(bool), np.asarray(score, float)
    values = np.unique(s)
    cuts = np.concatenate([[values[0] - 1], (values[1:] + values[:-1]) / 2])
    called = s[None] >= cuts[:, None]
    return float(cuts[np.argmax(called[:, y].mean(1) - called[:, ~y].mean(1))])


def balanced(correct, y):
    """Balanced accuracy from correctness per photo (last axis = photos)."""
    y = np.asarray(y).astype(bool)
    return (correct[..., y].mean(-1) + correct[..., ~y].mean(-1)) / 2


# --- loading ----------------------------------------------------------------
class Run:
    """Outputs of one trained model. Thresholds only ever come from validation photos."""

    def __init__(self, path, split, deepdrid):
        self.backbone, self.recipe, self.seed = path.stem.split("-")
        d = pd.read_csv(path)
        self.val, self.data = d[d["split"] == "val"], d[d["split"] == split]
        self.y = self.data["label"].to_numpy()
        real = pd.read_csv(path.parent.parent / "deepdrid" / path.name)
        self.real = deepdrid.merge(real, on="image_id", validate="one_to_one")
        self._cuts = {}

    def threshold(self, column):
        if column not in self._cuts:
            self._cuts[column] = choose_threshold(self.val["label"], self.val[column])
        return self._cuts[column]

    def correct(self, condition, prefix="", know_problem=False):
        """1 where the decision is right. know_problem: tune the threshold for this very problem instead."""
        cut = self.threshold(prefix + (condition if know_problem else "clean"))
        return ((self.data[prefix + condition] >= cut) == self.y).to_numpy().astype(float)

    def real_correct(self, prefix=""):
        return ((self.real[prefix + "clean"] >= self.threshold(prefix + "clean")) == self.real["label"]).to_numpy().astype(float)


