---
title: Stain Shift Stress Test
emoji: 🔬
colorFrom: purple
colorTo: pink
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# Stain Shift Stress Test: demo

Move hematoxylin and eosin sliders on a colorectal tissue patch and compare a
normally trained ResNet-18 with a stain-augmented one.

## Run locally

```bash
python experiments/export_demo.py   # copies weights + examples into app/
python app/app.py
```

## Deploy to Hugging Face Spaces

1. Run `python experiments/export_demo.py`.
2. Create a new Gradio Space and upload the contents of `app/`
   (`app.py`, `requirements.txt`, `README.md`, `models/`, `examples/`, `stainshift/`).

Research demo only. Not for diagnosis.
