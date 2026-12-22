"""How easy is a model to fool, next to 24 well-known ones? No attack is run.

    wavefence resnet18                         # any classifier in torchvision
    wavefence resnet50:IMAGENET1K_V2           # with specific weights
"""
import argparse, json
from pathlib import Path

import torch

from caat.config import DEVICE, SEED
from caat.spectral_lipschitz import compute_sli
from experiments.e1_v3_meanlip import Scaled, images

KNOWN = Path(__file__).resolve().parent.parent / "results/evaluation/e1_v3_meanlip.json"


def place(mean_lip, rows):
    """(how many of the known models are harder to fool, the known model with the closest score)."""
    return sum(r["mean_lip"] < mean_lip for r in rows), min(rows, key=lambda r: abs(r["mean_lip"] - mean_lip))


def main():
    import torchvision
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("model"); a = p.parse_args()
    arch, _, weights = a.model.partition(":"); torch.manual_seed(SEED); rows = json.loads(KNOWN.read_text())["rows"]
    net = Scaled(torchvision.models.get_model(arch, weights=weights or "DEFAULT")).to(DEVICE).eval(); x, y = images(200)
    got = compute_sli(net, [(b.to(DEVICE), c.to(DEVICE)) for b, c in zip(x.split(25), y.split(25))], DEVICE, 32, epsilon=0.01, max_images=50, desc=a.model)["mean_lipschitz"]
    better, near = place(got, rows)
    print(f"{a.model}: MeanLip {got:.3f}, rank {better + 1} of {len(rows) + 1} (1 is the hardest to fool)\nClosest known model: {near['model']}, which keeps {near['robustness']:.0%} of its accuracy under weak PGD attacks")


if __name__ == "__main__": main()
