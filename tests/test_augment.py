import pytest
import torch
import torchvision.transforms.functional as TF

from stainshift import BatchColorJitter, RandomStainShift
from stainshift.augment import adjust_brightness, adjust_contrast, adjust_hue, adjust_saturation


def images(n=4, size=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, size, size, generator=g) * 0.8 + 0.1


def test_random_stain_shift_shape_and_range():
    x = images()
    out = RandomStainShift()(x)
    assert out.shape == x.shape
    assert out.min() >= 0 and out.max() <= 1


def test_random_stain_shift_single_image():
    x = images(1)[0]
    assert RandomStainShift()(x).shape == x.shape


def test_random_stain_shift_is_reproducible_with_generator():
    x = images()
    a = RandomStainShift(generator=torch.Generator().manual_seed(7))(x)
    b = RandomStainShift(generator=torch.Generator().manual_seed(7))(x)
    torch.testing.assert_close(a, b)


def test_random_stain_shift_p0_is_identity():
    x = images()
    torch.testing.assert_close(RandomStainShift(p=0.0)(x), x, atol=1e-5, rtol=0)


def test_random_stain_shift_varies_per_image():
    x = images(1).repeat(8, 1, 1, 1)
    out = RandomStainShift(generator=torch.Generator().manual_seed(0))(x)
    assert (out[0] - out[1]).abs().max() > 1e-3


@pytest.mark.parametrize("factor", [0.7, 1.0, 1.3])
def test_brightness_contrast_saturation_match_torchvision(factor):
    x = images(3)
    f = torch.full((3,), factor)
    for ours, theirs in [(adjust_brightness, TF.adjust_brightness),
                         (adjust_contrast, TF.adjust_contrast),
                         (adjust_saturation, TF.adjust_saturation)]:
        expected = torch.stack([theirs(img, factor) for img in x])
        torch.testing.assert_close(ours(x, f), expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("shift", [-0.05, 0.0, 0.05])
def test_hue_matches_torchvision(shift):
    x = images(3)
    expected = torch.stack([TF.adjust_hue(img, shift) for img in x])
    torch.testing.assert_close(adjust_hue(x, torch.full((3,), shift)), expected, atol=1e-4, rtol=0)


def test_batch_color_jitter_shape_and_range():
    x = images()
    out = BatchColorJitter(generator=torch.Generator().manual_seed(0))(x)
    assert out.shape == x.shape
    assert out.min() >= 0 and out.max() <= 1
