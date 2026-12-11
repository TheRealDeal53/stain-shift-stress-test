# Stain Shift Stress Test

**How much do pathology AI models break when tissue is stained slightly differently, the way it is at different hospitals? Can training fix it?**

An open-source tool (`stainshift`) and a pre-registered study on colorectal cancer histology (PathMNIST).

**Result:** stain augmentation raised ResNet-18's accuracy under simulated stain shift from 72.4% to 92.8%. On real images from an independent patient cohort (Kather 2016), it lifted accuracy from 20.5% to 41.2%, plain ColorJitter reached 62.6%, and combining the two reached 78.2% (exploratory).

![What the shifts look like](results/figures/fig1_examples.png)

---

## Why this matters

Pathologists diagnose disease from thin tissue slices stained with **H&E**: **hematoxylin** colours cell nuclei purple-blue and **eosin** colours cytoplasm and stroma pink. Every lab stains a little differently (chemical batches, staining time, scanners), so the same tissue can look more purple, more pink, paler or darker.

A model trained on one hospital's slides can quietly fail on another's. This *domain shift* is one of the main reasons medical AI is hard to deploy safely.

PathMNIST is a clean test bed for this. Its training images (NCT-CRC-HE-100K) were **colour-normalised** by the original authors, so a model trained on them has only seen one "standard" stain colour.

## Quick start

```bash
pip install git+https://github.com/TheRealDeal53/stain-shift-stress-test   # or: pip install -e .
```

```python
from stainshift import evaluate_under_shift, summarize

# my_test_loader yields (images, labels); images are RGB in [0, 1], NOT normalised.
# Pass your normalisation as `preprocess` so it runs after the stain shift.
results = evaluate_under_shift(my_model, my_test_loader, grid="default",
                               preprocess=my_normalize)
print(summarize(results))   # clean accuracy, robustness score, breaking points, worst class
```

Shift a single image:

```python
from stainshift import apply_stain_shift
paler = apply_stain_shift(image, h_scale=0.7, e_scale=0.9)   # numpy HxWx3 or torch (N,)3xHxW
```

Train with stain augmentation (works per image or on whole GPU batches):

```python
from stainshift import RandomStainShift
aug = RandomStainShift(scale=(0.7, 1.3), bias=(-0.02, 0.02))
x = aug(x)   # before normalisation
```

## What the tool does

1. **Stain shift.** Each RGB pixel is converted to optical density and unmixed into hematoxylin (H), eosin (E) and a residual channel with the Ruifrok & Johnston colour-deconvolution matrix (the one `skimage.color.rgb2hed` uses). H and E are rescaled and offset, `H' = α_H·H + β_H`, `E' = α_E·E + β_E`, then converted back. It's implemented in PyTorch, so it runs batched on the GPU, and it's tested to match scikit-image.
2. **Shift grid.** By default: H-only and E-only sweeps (α = 0.5 to 1.5, step 0.1), a 5 × 5 joint grid, and **brightness and contrast controls** to check whether a model reacts to stain specifically or to any colour change.
3. **Metrics per shift.** Accuracy, macro-F1, per-class recall, expected calibration error (ECE), NLL, and the *confidently wrong* rate (confidence > 0.9 but wrong).
4. **Summary.** Clean accuracy, **breaking point** (first α where accuracy falls below 90% of clean), **robustness score** (mean accuracy over the joint grid) and the worst class.

## The study

Hypotheses and every metric definition were **written down and committed before any model was trained**: see [`HYPOTHESES.md`](HYPOTHESES.md) and its git timestamp.

| | |
|---|---|
| Data | PathMNIST at 64 × 64: 89,996 train / 10,004 val / 7,180 test (test = different patients) |
| Models | SmallCNN from scratch (3 conv blocks); ImageNet-pretrained ResNet-18 (max-pool removed for 64 px); frozen **Phikon** pathology foundation model + linear probe (trained on a stratified 20k-image subset; swept over the stain grid) |
| Training | Adam, batch 128, ≤ 10 epochs with early stopping on validation accuracy, random flips, **3 seeds each** |
| Variants | no colour augmentation · torchvision-style ColorJitter · random stain shift (α ∈ [0.7, 1.3], β ∈ [−0.02, 0.02]; strength matched to ColorJitter, see [amendment](HYPOTHESES.md#amendment-1-2026-11-06-before-any-model-was-trained-on-real-data)) |
| Real stain variation | **Kather 2016** (independent cohort, never normalised) and **NCT-CRC-HE-100K-NONORM** (the training patches *before* normalisation) |

Experiments: **E1** baseline · **E2** shift sweep · **E3** augmentation · **E4** Grad-CAM · **E5** calibration · **E6** foundation model · **E7** real-world validation.

## Results

Mean over 3 seeds; full tables with ± std in [`results/RESULTS.md`](results/RESULTS.md).

| Model | Training | Clean acc | Robustness score | Kather 2016 (real) |
|---|---|---|---|---|
| SmallCNN | none | 87.1 | 65.8 | 14.1 |
| SmallCNN | stain | 91.9 | 88.9 | 40.7 |
| SmallCNN | ColorJitter | 91.3 | 88.1 | 60.7 |
| ResNet-18 | none | 92.9 | 72.4 | 20.5 |
| ResNet-18 | stain | 94.4 | 92.8 | 41.2 |
| ResNet-18 | ColorJitter | 95.6 | 90.6 | 62.6 |
| ResNet-18 | stain + ColorJitter* | 94.6 | 93.4 | 78.2 |
| Phikon (frozen) | none | 96.3 | 94.8 | 65.9 |
| Phikon (frozen) | stain | 97.3 | 96.7 | 75.4 |

\* Added after the pre-registered results were seen; exploratory.

- Without colour augmentation, models lose up to 27 points under stain shift and stay confidently wrong; temperature scaling fitted on clean data doesn't fix it.
- Stain augmentation wins on simulated shifts, but on real cross-cohort data generic ColorJitter does better. Real variation is more than dye amount.
- Simulated robustness predicts real-cohort accuracy fairly well (Spearman ρ = 0.74 across 30 models).

![Augmentation results](results/figures/fig4_augmentation.png)

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest                                      # tool tests
python experiments/download_data.py         # PathMNIST + external datasets (~13 GB with NONORM)
bash experiments/run_all.sh                 # trains 18 CNNs + 6 probes, runs E1–E7, writes results/
```

The full run takes several hours on an Apple M4 (MPS). Every step skips work that's already done.

## Repository layout

```
stainshift/          the installable package
  shift.py           apply_stain_shift, rgb_to_hed, hed_to_rgb
  augment.py         RandomStainShift, BatchColorJitter
  evaluate.py        evaluate_under_shift, make_grid, summarize, breaking_point, color_shift_magnitude
  metrics.py         macro-F1, per-class recall, ECE, reliability tables
  models.py          SmallCNN, resnet18_64, Phikon encoder + probe
  plots.py           robustness curves, heatmaps, confusion, reliability
  data.py            PathMNIST loader, fast in-memory TensorLoader
experiments/         train.py, sweep.py, foundation.py, calibration.py, gradcam.py,
                     real_shift.py, summarize.py, make_figures.py, run_all.sh
notebooks/           01_explore_data, 02_gradcam_demo
app/                 Gradio demo with stain sliders (Hugging Face Spaces ready)
results/             CSVs, figures, RESULTS.md
tests/               unit tests for the package
HYPOTHESES.md        pre-registration
```

## Interactive demo

```bash
python experiments/export_demo.py && python app/app.py
```

Move hematoxylin and eosin sliders on a tissue patch and watch a standard and a stain-augmented ResNet-18 disagree. See [`app/README.md`](app/README.md) to deploy it to Hugging Face Spaces.

## Limitations

- **Simulated shifts are only part of real variation.** Real differences between hospitals also include scanner optics and blur, tissue thickness, fixation and preparation artifacts. The Kather 2016 and NONORM tests address this partly, not fully.
- **Low resolution and one cancer type.** 64 × 64 patches from colorectal tissue from one centre's datasets. Whole-slide models used in clinics see far more context.
- **The colour-deconvolution matrix is fixed.** Ruifrok & Johnston's standard H&E vectors only approximate any particular lab's stains.
- **Kather 2016 needs a class mapping.** Its 8 classes don't match PathMNIST's 9 one-to-one (e.g. its "stroma" includes smooth muscle). The mapping is in `experiments/external_data.py`, and the "complex stroma" class is excluded.
- **NONORM overlaps with training.** Those are the training patches before normalisation, so absolute accuracy is inflated; only the gap to the normalised versions is meaningful.
- **MPS training isn't bit-for-bit deterministic.** Seeds fix initialisation and data order, but GPU kernels can differ slightly between runs.

## How this was built

I designed the study and its hypotheses, and wrote the code with the help of an AI coding assistant (Claude). I ran every experiment and checked every number in this README against the CSVs in `results/`.

## Citation

```bibtex
@software{stain_shift_stress_test_2026,
  title  = {Stain Shift Stress Test: measuring pathology classifier robustness to H\&E stain variation},
  year   = {2026},
  url    = {https://github.com/TheRealDeal53/stain-shift-stress-test}
}
```

Please also cite the data and methods this builds on:

- Yang et al. *MedMNIST v2*. Scientific Data, 2023.
- Kather et al. *Predicting survival from colorectal cancer histology slides using deep learning*. PLOS Medicine, 2019 (NCT-CRC-HE-100K, CRC-VAL-HE-7K, NONORM).
- Kather et al. *Multi-class texture analysis in colorectal cancer histology*. Scientific Reports, 2016.
- Ruifrok & Johnston. *Quantification of histochemical staining by color deconvolution*. Analytical and Quantitative Cytology and Histology, 2001.
- Tellez et al. *Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology*. Medical Image Analysis, 2019.
- Filiot et al. *Scaling self-supervised learning for histopathology with masked image modeling* (Phikon). medRxiv, 2023.
- Selvaraju et al. *Grad-CAM*. ICCV, 2017. Guo et al. *On calibration of modern neural networks*. ICML, 2017.
