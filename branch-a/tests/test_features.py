import numpy as np

from app.features import CLASS_DOWN, CLASS_NO_TRADE, CLASS_UP, direction_label, gaf_channels, make_examples


def test_gaf_has_two_square_finite_channels() -> None:
    image = gaf_channels(np.array([100.0, 101.0, 100.5, 102.0], dtype=np.float64))
    assert image.shape == (2, 4, 4)
    assert np.isfinite(image).all()


def test_direction_label_respects_dead_zone() -> None:
    assert direction_label(100.0, 100.05, 0.001) == CLASS_NO_TRADE
    assert direction_label(100.0, 100.2, 0.001) == CLASS_UP
    assert direction_label(100.0, 99.8, 0.001) == CLASS_DOWN


def test_examples_use_future_close_only_for_label() -> None:
    closes = np.arange(100.0, 110.0)
    images, labels = make_examples(closes, window_size=4, horizon=2, threshold=0.001)
    assert len(images) == len(closes) - 4 - 2 + 1
    assert labels[0] == CLASS_UP
