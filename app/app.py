"""Stain Shift Stress Test: interactive demo.

Upload an H&E tissue patch (or pick an example), move the stain sliders, and
watch how a normally trained ResNet-18 and a stain-augmented ResNet-18 change
their predictions.

Run locally:   python app/app.py
On Hugging Face Spaces: copy this folder (after experiments/export_demo.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # local checkout: use the repo's package

from stainshift import apply_stain_shift  # noqa: E402
from stainshift.data import CLASS_NAMES, Normalize  # noqa: E402
from stainshift.models import resnet18_64  # noqa: E402

MODEL_DIR = HERE / "models"
MODELS = {"Standard training": "resnet18_none_s0.pt", "Stain-augmented training": "resnet18_stain_s0.pt"}


def load():
    stats = json.loads((MODEL_DIR / "norm_stats.json").read_text())
    norm = Normalize(stats["mean"], stats["std"])
    models = {}
    for label, fname in MODELS.items():
        m = resnet18_64(pretrained=False)
        m.load_state_dict(torch.load(MODEL_DIR / fname, map_location="cpu"))
        models[label] = m.eval()
    return norm, models


NORM, NETS = load()


def to_input(img: np.ndarray) -> torch.Tensor:
    """Centre-crop to a square and resize to the 64 px the models were trained on."""
    h, w = img.shape[:2]
    s = min(h, w)
    img = img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    img = np.asarray(Image.fromarray(img).convert("RGB").resize((64, 64), Image.BICUBIC))
    return torch.from_numpy(img).permute(2, 0, 1).float().div(255)


@torch.no_grad()
def run(img, h_scale, e_scale, h_bias, e_bias):
    if img is None:
        return None, {}, {}
    x = to_input(img)
    xs = apply_stain_shift(x, h_scale, e_scale, h_bias, e_bias)
    outs = []
    for net in NETS.values():
        p = F.softmax(net(NORM(xs[None])), dim=1)[0]
        outs.append({CLASS_NAMES[i]: float(p[i]) for i in range(len(CLASS_NAMES))})
    view = (xs.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    view = np.asarray(Image.fromarray(view).resize((256, 256), Image.NEAREST))
    return view, outs[0], outs[1]


examples = sorted(str(p) for p in (HERE / "examples").glob("*.png"))

with gr.Blocks(title="Stain Shift Stress Test") as demo:
    gr.Markdown(
        "# Stain Shift Stress Test\n"
        "Hospitals stain tissue slightly differently. Move the sliders to simulate a different "
        "lab's **hematoxylin** (nuclei, purple-blue) and **eosin** (everything else, pink) and "
        "watch two colorectal-tissue classifiers react. Both are ResNet-18s trained on PathMNIST; "
        "the second saw random stain shifts during training.\n\n"
        "*Research demo only. Not for diagnosis.*")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(label="Tissue patch (H&E)", type="numpy", height=256)
            h_scale = gr.Slider(0.3, 1.7, value=1.0, step=0.05, label="Hematoxylin amount (×)")
            e_scale = gr.Slider(0.3, 1.7, value=1.0, step=0.05, label="Eosin amount (×)")
            with gr.Accordion("Offsets", open=False):
                h_bias = gr.Slider(-0.1, 0.1, value=0.0, step=0.01, label="Hematoxylin offset")
                e_bias = gr.Slider(-0.1, 0.1, value=0.0, step=0.01, label="Eosin offset")
            reset = gr.Button("Reset sliders")
        with gr.Column():
            shifted = gr.Image(label="What the model sees (64 px, shifted)", height=256)
            with gr.Row():
                out_a = gr.Label(label="Standard training", num_top_classes=3)
                out_b = gr.Label(label="Stain-augmented training", num_top_classes=3)
    if examples:
        gr.Examples(examples, inputs=inp, label="Examples from the PathMNIST test set")
    controls = [inp, h_scale, e_scale, h_bias, e_bias]
    for c in controls:
        c.change(run, controls, [shifted, out_a, out_b])
    reset.click(lambda: (1.0, 1.0, 0.0, 0.0), None, [h_scale, e_scale, h_bias, e_bias])

if __name__ == "__main__":
    demo.launch()
