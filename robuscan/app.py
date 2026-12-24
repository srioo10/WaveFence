"""RobuScan: upload a CIFAR-10 ResNet18 checkpoint and see how easy it is to fool, without attacking it. Start it with `robuscan`."""
import json
import os

import gradio as gr
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

from caat.config import CIFAR10_MEAN, CIFAR10_STD, DATA_DIR, DEVICE, N_BINS_SMALL
from caat.models import ResNet18_CIFAR
from robuscan.report import EMPTY, page
from robuscan.scanner import scan_model

IMAGES = 200


def images():
    data = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=False, download=True, transform=T.Compose([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)]))
    return DataLoader(Subset(data, range(IMAGES)), batch_size=16, shuffle=False)


def load(path):
    """The model in a checkpoint. Anything that isn't a CIFAR-10 ResNet18 is refused, because it would be graded with random weights."""
    weights = torch.load(path, map_location=DEVICE, weights_only=True)
    if not isinstance(weights, dict) or not weights:
        raise ValueError("there are no weights in this file")
    if not next(iter(weights)).startswith("model."):
        weights = {f"model.{k}": v for k, v in weights.items()}
    model = ResNet18_CIFAR(num_classes=10).to(DEVICE)
    missing = model.load_state_dict(weights, strict=False).missing_keys
    if missing:
        raise ValueError(f"this isn't a CIFAR-10 ResNet18, {len(missing)} of its weights are missing")
    return model.eval()


def scan(path, name, loader):
    if not path:
        raise gr.Error("Choose a checkpoint first.")
    try:
        result = scan_model(load(path), loader, DEVICE, n_bins=N_BINS_SMALL, max_images=IMAGES)
    except Exception as e:
        raise gr.Error(f"Can't scan it: {str(e)[:300]}")
    name = (name or "").strip()[:30] or "your model"
    numbers = {"model": name, "grade": result["grade"], "mean_lip": round(result["mean_lip"], 4), "gse": round(result["gse"], 4), "bands": [round(float(v), 4) for v in result["band_lipschitz"][:-1]]}
    return page(result, name), json.dumps(numbers, indent=1)


def build_app(loader):
    with gr.Blocks(title="RobuScan") as app:
        gr.Markdown("# RobuScan\nHow easy is your image classifier to fool? Upload it and find out, without attacking it.")
        with gr.Row():
            with gr.Column(scale=2, min_width=260):
                file = gr.File(label="CIFAR-10 ResNet18 checkpoint", file_types=[".pth", ".pt"], height=150)
                name = gr.Textbox(label="Name", value="your model", max_lines=1)
                button = gr.Button("Scan", variant="primary")
            with gr.Column(scale=5):
                report = gr.HTML(EMPTY)
                with gr.Accordion("All numbers", open=False):
                    numbers = gr.Code(language="json", show_label=False)
        button.click(lambda f, n: scan(f, n, loader), [file, name], [report, numbers])
    return app


def main():
    # localhost only: the app loads uploaded checkpoints, so don't expose it to the network by default
    build_app(images()).launch(share=False, server_name=os.environ.get("ROBUSCAN_HOST", "127.0.0.1"), server_port=int(os.environ.get("ROBUSCAN_PORT", 7860)))


if __name__ == "__main__":
    main()
