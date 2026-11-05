import numpy as np
import pytest
import torch
from skimage.color import hed2rgb, rgb2hed

from stainshift import apply_stain_shift, hed_to_rgb, rgb_to_hed
from stainshift.shift import HED_FROM_RGB, RGB_FROM_HED


def tissue_like(seed=0, n=None, size=32):
    """Pinkish-purple random images, roughly like H&E patches."""
    g = np.random.default_rng(seed)
    base = np.array([0.80, 0.55, 0.75])
    shape = (size, size, 3) if n is None else (n, size, size, 3)
    return np.clip(base + g.normal(0, 0.12, shape), 0.02, 1.0).astype(np.float32)


def test_matrices_match_skimage():
    from skimage.color import hed_from_rgb, rgb_from_hed

    np.testing.assert_allclose(RGB_FROM_HED, rgb_from_hed, atol=1e-12)
    np.testing.assert_allclose(HED_FROM_RGB, hed_from_rgb, atol=1e-12)


def test_no_shift_returns_same_image_numpy():
    img = tissue_like()
    np.testing.assert_allclose(apply_stain_shift(img), img, atol=1e-5)


def test_no_shift_returns_same_image_uint8():
    img = (tissue_like() * 255).astype(np.uint8)
    np.testing.assert_allclose(apply_stain_shift(img), img / 255.0, atol=1e-5)


def test_no_shift_returns_same_image_torch_batch():
    x = torch.from_numpy(tissue_like(n=4)).permute(0, 3, 1, 2)
    torch.testing.assert_close(apply_stain_shift(x), x, atol=1e-5, rtol=0)


@pytest.mark.parametrize("h,e,hb,eb", [(0.5, 1.5, 0, 0), (1.5, 0.5, 0.05, -0.05),
                                       (3.0, 3.0, 0.2, 0.2), (0.0, 0.0, -0.2, -0.2)])
def test_output_stays_in_unit_range(h, e, hb, eb):
    out = apply_stain_shift(tissue_like(), h, e, hb, eb)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out.dtype == np.float32


def test_matches_skimage_where_stains_are_positive():
    img = tissue_like(seed=1)
    hed = rgb2hed(img)
    hed_scaled = hed.copy()
    hed_scaled[..., 0] *= 0.7
    hed_scaled[..., 1] *= 1.3
    expected = hed2rgb(hed_scaled)
    ours = apply_stain_shift(img, h_scale=0.7, e_scale=1.3)

    # skimage clips negative stain values before shifting; we don't (see shift.py).
    raw = np.log(np.maximum(img, 1e-6)) / np.log(1e-6) @ HED_FROM_RGB
    positive = (raw >= 0).all(axis=-1)
    assert positive.mean() > 0.3
    np.testing.assert_allclose(ours[positive], expected[positive], atol=1e-4)


def test_hed_round_trip():
    x = torch.from_numpy(tissue_like(n=2)).permute(0, 3, 1, 2)
    torch.testing.assert_close(hed_to_rgb(rgb_to_hed(x)), x, atol=1e-5, rtol=0)


def test_scale_changes_only_the_target_stain():
    x = torch.from_numpy(tissue_like(n=2)).permute(0, 3, 1, 2)
    before = rgb_to_hed(x)
    after = rgb_to_hed(apply_stain_shift(x, h_scale=0.8))
    unclipped = (apply_stain_shift(x, h_scale=0.8) > 0).all(dim=1) & \
                (apply_stain_shift(x, h_scale=0.8) < 1).all(dim=1)
    torch.testing.assert_close(after[:, 0][unclipped], 0.8 * before[:, 0][unclipped], atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(after[:, 1][unclipped], before[:, 1][unclipped], atol=1e-4, rtol=1e-3)


def test_less_hematoxylin_means_less_blue_absorption():
    img = tissue_like()
    lighter = apply_stain_shift(img, h_scale=0.5)
    # Hematoxylin absorbs mostly red/green light; removing it brightens the image.
    assert lighter.mean() > img.mean()


def test_per_sample_parameters_match_individual_calls():
    x = torch.from_numpy(tissue_like(n=3)).permute(0, 3, 1, 2)
    hs = torch.tensor([0.6, 1.0, 1.4])
    batch = apply_stain_shift(x, h_scale=hs, e_bias=0.02)
    for i in range(3):
        single = apply_stain_shift(x[i], h_scale=float(hs[i]), e_bias=0.02)
        torch.testing.assert_close(batch[i], single, atol=1e-6, rtol=0)


def test_uint8_tensor_is_rejected():
    with pytest.raises(TypeError):
        apply_stain_shift(torch.zeros(3, 8, 8, dtype=torch.uint8))
