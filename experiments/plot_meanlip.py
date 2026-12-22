"""figures/meanlip.png from results/evaluation/e1_v3_meanlip.json."""
import json
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
d = json.loads((HERE / "results/evaluation/e1_v3_meanlip.json").read_text()); rows = d["rows"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True); fig.patch.set_facecolor("white")
for ax, key, title in zip(axes, ("mean_lip", "gradient_norm"), ("MeanLip", "Plain gradient norm")):
    ax.scatter([r[key] for r in rows], [100 * r["robustness"] for r in rows], s=46, color="#2563eb", edgecolor="white", linewidth=1, zorder=3)
    for r in rows:
        if r["model"] in ("alexnet", "vgg16", "resnet50-IMAGENET1K_V1", "resnet50:IMAGENET1K_V1", "resnet50:IMAGENET1K_V2", "swin_t", "vit_b_16", "convnext_tiny", "squeezenet1_1", "efficientnet_b0"):
            ax.annotate(r["model"].replace(":IMAGENET1K_", " ").lower(), (r[key], 100 * r["robustness"]), xytext=(6, 4), textcoords="offset points", fontsize=8, color="#475569")
    ax.set_title(f"{title}: rho = {d['scores'][key]['rho']:.2f}".replace("-", "\u2212"), loc="left", fontsize=11, color="#0f172a"); ax.set_xlabel(f"{title} (no attack needed)", color="#475569"); ax.grid(color="#e2e8f0", linewidth=.8); ax.tick_params(colors="#475569", length=0)
    for s in ax.spines.values(): s.set_visible(False)
axes[0].set_ylabel("accuracy kept under PGD, %", color="#475569"); fig.tight_layout(); fig.savefig(HERE / "figures/meanlip.png", dpi=150)
