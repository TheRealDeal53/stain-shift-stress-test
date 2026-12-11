# Pre-registered hypotheses and analysis plan

Written on 2026-11-05, before any model was trained or evaluated. The git
history of this file is the timestamp. Results that contradict these
hypotheses are reported as-is.

## Hypotheses

| ID | Hypothesis | Test |
|----|------------|------|
| H1 | Accuracy drops sharply once a stain changes by more than about ±30% (α outside 0.7–1.3). | Breaking point (first α where accuracy < 90% of clean) lies within 0.7–1.3 for the un-augmented models. |
| H2 | Hematoxylin shifts hurt more than eosin shifts, because nuclei carry most of the diagnostic signal. | Mean accuracy over the H-only sweep is lower than over the E-only sweep, by more than 2× the seed std. |
| H3 | Stain augmentation substantially reduces the drop. | Robustness score improves by ≥ 10 accuracy points vs. no augmentation, with ≤ 1 point clean-accuracy loss. |
| H4 | The pretrained ResNet-18 is more robust than the small CNN trained from scratch. | Higher robustness score, non-overlapping seed ranges. |
| H5 | Models stay confidently wrong under shift. | ECE rises as accuracy falls; temperature scaling fitted on clean validation data does not fix it. |
| H6 | A frozen pathology foundation model (Phikon) with a linear probe is more robust than both CNNs. | Higher robustness score than both un-augmented CNNs. |
| H7 | Simulated robustness predicts real-world stain robustness. | Across all trained models, robustness score correlates positively with accuracy on real, independently stained data (Kather 2016). |

## Definitions (fixed in advance)

- **Clean accuracy**: test accuracy with no shift.
- **Breaking point**: for each sweep direction (α < 1 and α > 1), the α
  closest to 1 at which accuracy falls below 90% of clean accuracy.
- **Robustness score**: mean accuracy over the 5 × 5 joint grid
  α_H, α_E ∈ {0.5, 0.75, 1.0, 1.25, 1.5}.
- **Shift size for the control comparison**: mean CIE76 ΔE between original
  and shifted test images. Stain shifts and brightness/contrast shifts are
  compared at matched ΔE, not matched α.
- **Seeds**: 0, 1, 2. Every number is reported as mean ± std over seeds.
- **Model selection**: best validation accuracy within 10 epochs, early
  stopping with patience 3. The test set is never used for any decision.

## Amendment 1 (2026-11-06, before any model was trained on real data)

**Stain-augmentation bias range changed from ±0.05 to ±0.02.** The scale
range (0.7–1.3) is unchanged.

Measured on 400 random PathMNIST images: the hematoxylin concentration
averages 0.024 (99th percentile 0.078), so a ±0.05 offset is about twice the
typical amount of stain. Mean colour change per augmented image:

| Augmentation | Mean ΔE | 95th pct ΔE |
|---|---|---|
| Stain, bias ±0.05 (original plan) | 28.2 | 54.7 |
| Stain, bias ±0.02 (**used**) | 13.5 | 26.5 |
| ColorJitter(0.3, 0.3, 0.3, 0.05) (**used**) | 12.8 | 22.5 |
| Strongest test shift (α_H = 0.5) | 7.6 | – |

With ±0.05, eosin offsets turn tissue green or magenta (ΔE up to 49), far
outside the test grid and far stronger than the ColorJitter baseline. ±0.02
makes the two augmentations equally strong on average, so E3 compares the
*kind* of colour change rather than its size. This was decided from image
statistics only; no model had been evaluated.

## Exploratory analysis 1 (2026-11-08, after the results were seen)

**Not pre-registered.** On Kather 2016, ColorJitter models (about 61%)
beat stain-augmented ones (about 41%), even though stain augmentation was
as good or better on the simulated shifts. Real cross-site differences
include more than dye amounts (brightness, saturation, scanner colour). To
test that explanation, one extra variant was trained with the same
settings: stain shift followed by ColorJitter ("Stain + ColorJitter"),
2 architectures × 3 seeds. It is reported separately and does not change
any verdict above.
