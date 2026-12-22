"""Does MeanLip predict robustness? The rules are in docs/PREREG_meanlip.md.

    python -m experiments.e1_v3_meanlip --shard 0/4       # one part; writes results/evaluation/e1_v3/<model>.json
    python -m experiments.e1_v3_meanlip --merge           # correlations over all models
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from caat.config import DATA_DIR, DEVICE, RESULTS_DIR, SEED
from caat.spectral_lipschitz import compute_sli

MODELS = ["alexnet", "vgg11", "vgg16", "vgg16_bn", "googlenet", "squeezenet1_1", "mobilenet_v2", "mobilenet_v3_large", "shufflenet_v2_x1_0", "mnasnet1_0",
          "resnet18", "resnet34", "resnet50:IMAGENET1K_V1", "resnet50:IMAGENET1K_V2", "resnext50_32x4d:IMAGENET1K_V1", "wide_resnet50_2:IMAGENET1K_V1",
          "densenet121", "efficientnet_b0", "regnet_y_400mf:IMAGENET1K_V1", "regnet_y_400mf:IMAGENET1K_V2", "convnext_tiny", "vit_b_32", "vit_b_16", "swin_t"]
CLASSES = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]          # ImageNette folders in order, as ImageNet classes
BUDGETS = [0.25, 0.5, 1.0]                                           # out of 255
OUT = Path(RESULTS_DIR) / "evaluation" / "e1_v3"
SCORES = {"mean_lip": -1, "mean_lip_over_margin": -1, "gradient_norm": -1, "clean": 1}      # the sign each should have


def images(n):
    import torchvision, torchvision.transforms as T
    root = Path(DATA_DIR) / "imagenette2-320"
    if not root.with_suffix(".ok").exists():                          # a download that was cut off gets noticed and done again
        torchvision.datasets.utils.download_and_extract_archive("https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz", str(DATA_DIR), md5="3df6f0d01a2c9592104656642f5e78a3"); root.with_suffix(".ok").touch()
    data = torchvision.datasets.ImageFolder(root / "val", T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()]))
    pick = torch.randperm(len(data), generator=torch.Generator().manual_seed(SEED))[:n].tolist()
    return torch.stack([data[i][0] for i in pick]), torch.tensor([CLASSES[data.targets[i]] for i in pick])


class Scaled(torch.nn.Module):
    """Takes ordinary 0 to 1 images."""
    def __init__(self, net):
        super().__init__(); self.net = net
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, x): return self.net((x - self.mean) / self.std)


def pgd(net, x, y, budget, steps=10):
    adv = (x + torch.empty_like(x).uniform_(-budget, budget)).clamp(0, 1)
    for _ in range(steps):
        adv.requires_grad_(); g, = torch.autograd.grad(F.cross_entropy(net(adv), y, reduction="sum"), adv)
        adv = torch.clamp(x + (adv.detach() + budget / 4 * g.sign() - x).clamp(-budget, budget), 0, 1)
    return adv


def measure(name, x, y):
    import torchvision
    arch, _, weights = name.partition(":"); torch.manual_seed(SEED); start = time.time()
    net = Scaled(torchvision.models.get_model(arch, weights=weights or "DEFAULT")).to(DEVICE).eval()
    for p in net.parameters(): p.requires_grad_(False)
    batches = [(a.to(DEVICE), b.to(DEVICE)) for a, b in zip(x.split(25), y.split(25))]
    norms, margins, right = [], [], []
    for a, b in batches:
        a = a.clone().requires_grad_(); o = net(a); right.append(o.argmax(1) == b)
        g, = torch.autograd.grad(F.cross_entropy(o, b, reduction="sum"), a); norms.append(g.flatten(1).norm(dim=1))
        top = o.detach().topk(2).values; margins.append(top[:, 0] - top[:, 1])
    lip = compute_sli(net, batches, DEVICE, 32, epsilon=0.01, max_images=50, desc=name)["mean_lipschitz"]
    clean = torch.cat(right).float().mean().item(); margin = torch.cat(margins).median().item()
    robust = {}
    for e in BUDGETS:
        ok = []
        for a, b in batches:
            adv = pgd(net, a, b, e / 255)
            with torch.no_grad(): ok.append((net(adv).argmax(1) == b).float())
        robust[str(e)] = torch.cat(ok).mean().item()
    return {"model": name, "clean": clean, "robust": robust, "robustness": float(np.mean(list(robust.values())) / clean), "mean_lip": float(lip),
            "margin": margin, "mean_lip_over_margin": float(lip) / margin, "gradient_norm": torch.cat(norms).mean().item(), "seconds": round(time.time() - start)}


def merge(rows, draws=10_000):
    """rho, bootstrap interval and verdict for every score."""
    rng = np.random.default_rng(SEED); target = np.array([r["robustness"] for r in rows]); out = {}
    samples = rng.integers(0, len(rows), (draws, len(rows)))
    for s, sign in SCORES.items():
        v = np.array([r[s] for r in rows]); rho = float(spearmanr(v, target).statistic)
        boot = [spearmanr(v[i], target[i]).statistic for i in samples if len(set(v[i])) > 1 and len(set(target[i])) > 1]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[s] = {"rho": round(rho, 3), "ci95": [round(float(lo), 3), round(float(hi), 3)], "passes": bool(sign * rho >= 0.5 and (lo > 0 or hi < 0))}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shard", default="0/1"); p.add_argument("--images", type=int, default=200); p.add_argument("--merge", action="store_true"); a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.merge:
        rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("*.json"))]; missing = len(MODELS) - len(rows)
        if missing: raise SystemExit(f"{missing} models still to do")
        got = {"rows": rows, "scores": merge(rows)}; (OUT.parent / "e1_v3_meanlip.json").write_text(json.dumps(got, indent=1)); print(json.dumps(got["scores"], indent=1)); return
    i, n = map(int, a.shard.split("/")); x, y = images(a.images)
    for name in MODELS[i::n]:
        f = OUT / f"{name.replace(':', '-')}.json"
        if not f.exists(): f.write_text(json.dumps(measure(name, x, y))); print(f.read_text(), flush=True)


if __name__ == "__main__": main()
