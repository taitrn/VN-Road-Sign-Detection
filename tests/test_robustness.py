import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")
from tools.robustness import CONDITIONS, content_box, degrade


def _letterboxed():
    image = np.full((64, 64, 3), 114, np.uint8)
    image[16:48] = np.random.default_rng(0).integers(0, 256, (32, 64, 3), dtype=np.uint8)
    return image


def test_only_the_content_is_degraded():
    image = _letterboxed()
    assert content_box(image) == (16, 48, 0, 64)
    for name, (kind, level) in CONDITIONS.items():
        out = degrade(image, kind, level, seed=3)
        assert out.shape == image.shape and out.dtype == np.uint8
        assert (out[:16] == 114).all() and (out[48:] == 114).all()
        assert (out == image).all() == (name == "clean")


def test_noise_is_reproducible():
    image = _letterboxed()
    assert (degrade(image, "noise", 25, 1) == degrade(image, "noise", 25, 1)).all()
    assert (degrade(image, "noise", 25, 1) != degrade(image, "noise", 25, 2)).any()
