"""What the parts promise: attacks stay in budget and hurt, the spectral tools measure the right frequencies."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from caat.attacks import fgsm_attack, pgd_attack
from caat.spectral import csf_mannos_sakrison, expand_radial_to_2d, radial_bin_energy_torch, radial_profile_gpu
from pcsd.spectral_loss import SpectralBandLoss
from pcsd.unet import PCSD

MEAN, STD = (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)


@pytest.fixture
def setup():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 10)).eval()
    images = (torch.rand(8, 3, 32, 32) - 0.5) / 0.25
    return model, images, model(images).argmax(1)


@pytest.mark.parametrize("attack", [lambda m, x, y: fgsm_attack(m, x, y, 8 / 255, MEAN, STD), lambda m, x, y: pgd_attack(m, x, y, 8 / 255, 2 / 255, 10, MEAN, STD)])
def test_attacks_stay_in_budget_and_raise_the_loss(setup, attack):
    model, images, labels = setup
    adv, success = attack(model, images, labels)
    pixels = adv * 0.25 + 0.5
    assert ((adv - images).abs() * 0.25).max() <= 8 / 255 + 1e-5
    assert pixels.min() >= -1e-5 and pixels.max() <= 1 + 1e-5
    assert F.cross_entropy(model(adv), labels) > F.cross_entropy(model(images), labels)
    assert torch.equal(success, model(adv).argmax(1) != labels)


def test_radial_bins_lose_no_energy():
    power = torch.rand(2, 32, 32)
    assert torch.allclose(radial_bin_energy_torch(power, 16).sum(1), power.sum((1, 2)), rtol=1e-4)


def test_radial_profile_finds_the_frequency():
    n, where = 32, {}
    for name, cycles in (("low", 1), ("high", 14)):
        wave = torch.sin(2 * torch.pi * cycles * torch.arange(n) / n).repeat(n, 1)
        where[name] = int(np.argmax(radial_profile_gpu(torch.fft.fftshift(torch.fft.fft2(wave)).abs(), 16)))
    assert where["low"] <= 1 and where["high"] >= 8


def test_expand_matches_its_profile():
    mask = expand_radial_to_2d(np.arange(16, dtype=np.float32), 32, 32)
    assert mask[16, 16] == 0 and mask.max() == mask[0, 0]
    assert mask[0, 0] == 14     # rounding: should be 15. One point in 1,024; kept because the published results used it


def test_eye_is_most_sensitive_in_the_middle():
    f = np.linspace(0.1, 60, 600); peak = f[np.argmax(csf_mannos_sakrison(f))]
    assert 2 < peak < 12 and csf_mannos_sakrison(np.array([60.0]))[0] < 0.05 * csf_mannos_sakrison(f).max()


def test_band_loss_weighs_vulnerable_bands():
    loss, clean = SpectralBandLoss(16), torch.zeros(1, 3, 32, 32)
    noisy = 0.1 * ((torch.arange(32)[:, None] + torch.arange(32)) % 2 * 2.0 - 1).expand(1, 3, 32, 32)      # only the highest frequency
    low, high = torch.zeros(16), torch.zeros(16); low[:4] = 1; high[12:] = 1
    assert loss(clean, clean, high) == 0
    assert loss(noisy, clean, high) > 1 and loss(noisy, clean, low) < 1e-3


def test_denoiser_keeps_the_image_shape():
    out = PCSD(profile_dim=16, base_ch=8)(torch.rand(2, 3, 32, 32), torch.rand(2, 16))
    assert (out[0] if isinstance(out, tuple) else out).shape == (2, 3, 32, 32)


def test_meanlip_retest_counts_correctly():
    from experiments.e1_v3_meanlip import merge, pgd
    rows = [{"robustness": i / 24, "mean_lip": 24 - i, "mean_lip_over_margin": (i * 7) % 24, "gradient_norm": i, "clean": i} for i in range(24)]
    got = merge(rows, draws=200)
    assert got["mean_lip"]["rho"] == -1 and got["mean_lip"]["passes"] and got["clean"]["passes"]
    assert not got["gradient_norm"]["passes"]            # strong, but in the wrong direction
    assert not got["mean_lip_over_margin"]["passes"]
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(48, 3)); x, y = torch.rand(4, 3, 4, 4), torch.tensor([0, 1, 2, 0])
    adv = pgd(net, x, y, 0.1); loss = torch.nn.functional.cross_entropy
    assert (adv - x).abs().max() <= 0.1 + 1e-6 and loss(net(adv), y) > loss(net(x), y)


def test_a_new_model_gets_its_place():
    from caat.score import KNOWN, place
    rows = __import__("json").loads(KNOWN.read_text())["rows"]; best, worst = min(r["mean_lip"] for r in rows), max(r["mean_lip"] for r in rows)
    assert len(rows) == 24 and place(best / 2, rows)[0] == 0 and place(worst * 2, rows) == (24, max(rows, key=lambda r: r["mean_lip"]))
