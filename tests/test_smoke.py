"""CPU smoke tests: the scoring pipeline runs end to end on a random ResNet18 and random images."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from caat.models import ResNet18_CIFAR
from caat.spectral_lipschitz import compute_gse, get_robustness_grade
from robuscan.report import page
from robuscan.scanner import scan_model

RESULTS = Path(__file__).parents[1] / "results/evaluation"


def test_gse_bounds():
    assert abs(compute_gse(np.ones(8))["gse"] - 1.0) < 1e-6
    assert compute_gse(np.eye(8)[0])["gse"] < 0.01


def test_grades_follow_the_attacks():
    """The three CIFAR-10 models with a known fate: the undefended one lost every image, the other two kept about half."""
    grade = {n: get_robustness_grade(json.loads((RESULTS / f"eval_{n}.json").read_text())["mean_lip"])["grade"] for n in ("clean", "pgd-at", "lat")}
    assert grade == {"clean": "F", "pgd-at": "A", "lat": "A"}
    assert [get_robustness_grade(x)["grade"] for x in (0.01, 0.06, 0.12, 0.3)] == ["A", "B", "C", "F"]


def test_scan_random_model():
    torch.manual_seed(0)
    model = ResNet18_CIFAR(num_classes=10).eval()
    data = TensorDataset(torch.randn(4, 3, 32, 32), torch.zeros(4, dtype=torch.long))
    res = scan_model(model, DataLoader(data, batch_size=4), torch.device("cpu"), n_bins=8, max_images=4)
    assert res["grade"] in {"A", "B", "C", "F"}
    assert 0.0 <= res["gse"] <= 1.0
    assert res["mean_lip"] > 0
    html = page(res, "<img src=x onerror=alert(1)>")
    assert res["zone"] in html and "<img" not in html
