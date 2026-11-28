"""Fast checks of the helpers (no download: the models are built with random weights)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from src import smile as sm   # noqa: E402  (must come before TensorFlow)


@pytest.fixture(scope="module")
def data():
    return sm.load_images()


def test_data_shape_and_classes(data):
    images, labels, names, hashes = data
    assert images.shape == (2000, 64, 64, 3) and images.dtype == np.uint8
    assert np.bincount(labels).tolist() == [1000, 1000]
    assert len(names) == len(hashes) == 2000


def test_duplicates_are_counted(data):
    assert sm.duplicate_groups(data[3]) == (36, 36)


def test_split_is_stratified_disjoint_and_leak_free(data):
    _, labels, _, hashes = data
    train, val, test = sm.make_split(labels, hashes)
    assert len(set(train) | set(val) | set(test)) == 2000 == len(train) + len(val) + len(test)
    for part in (train, val, test):
        assert abs(labels[part].mean() - 0.5) < 0.01
    assert not ({hashes[i] for i in train} & {hashes[i] for i in test})
    assert not ({hashes[i] for i in train} & {hashes[i] for i in val})
    assert not ({hashes[i] for i in val} & {hashes[i] for i in test})
    again = sm.make_split(labels, hashes)
    assert all(np.array_equal(a, b) for a, b in zip((train, val, test), again))


def test_wilson_interval_and_confusion_and_bootstrap():
    low, high = sm.wilson_interval(255, 300)
    assert low < 0.85 < high and 0.80 < low and high < 0.89
    assert sm.confusion([0, 0, 1, 1], [0, 1, 1, 1]).tolist() == [[1, 1], [0, 2]]
    same = np.array([1, 0, 1, 1, 0] * 20)
    assert np.allclose(sm.bootstrap_accuracy_difference(same, same, resamples=50), 0.0)


def test_models_have_the_right_shapes_and_freezing():
    small = sm.build_small_cnn()
    assert small.output_shape == (None, 1)
    for size, features in ((64, 2048), (128, 8192)):
        base = sm.vgg16_base(size, weights=None)
        assert sm.vgg_features(base, np.zeros((3, 64, 64, 3), dtype=np.uint8)).shape == (3, features)
    model = sm.build_finetune_model(input_size=128, weights=None)
    n_trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    block5 = 3 * (512 * 512 * 9 + 512)                              # three 3 x 3 convolutions, 512 -> 512 filters
    head = (4 * 4 * 512) * 64 + 64 + 64 + 1                         # dense 64 on 8192 features, then one output unit
    assert n_trainable == block5 + head                             # nothing but block 5 and the head can change
    assert model.output_shape == (None, 1)
    out = model.predict(np.zeros((2, 64, 64, 3), dtype="float32"), verbose=0)
    assert out.shape == (2, 1) and np.all((out >= 0) & (out <= 1))
