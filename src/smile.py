"""Helpers shared by the notebooks: the data (read straight from the zip file of 2022), the split, the models and the figures.

Import this module before TensorFlow or Keras (it sets two environment variables that only work if TensorFlow is not loaded yet).
No image is ever written to disk or committed by this code; the pictures stay inside ``legacy/smile_detection_1000x2.zip``.
"""

import hashlib
import io
import os
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image

tf.get_logger().setLevel("ERROR")

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "legacy" / "smile_detection_1000x2.zip"
ASSETS = ROOT / "assets"
CLASSES = ("not smiling", "smiling")          # label 0 and label 1
SIZE = 64                                      # the pictures are 64 x 64 pixels, RGB


def set_seed(seed=SEED):
    """Fix every source of randomness we use, so reruns give the same numbers on a CPU."""
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def save_figure(fig, name):
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / name, dpi=110, bbox_inches="tight")


# ---------------------------------------------------------------- data and split
def load_images(path=ZIP):
    """Read every picture of the zip file. Returns (images uint8 (N, 64, 64, 3), labels (N,), names, content hashes).
    Label 1 = folder "Smiling", label 0 = folder "Non-smiling". The hash (md5 of the file bytes) identifies exact duplicate files."""
    images, labels, names, hashes = [], [], [], []
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.lower().endswith(".jpg"):
                continue
            raw = archive.read(name)
            images.append(np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")))
            labels.append(1 if name.split("/")[0] == "Smiling" else 0)
            names.append(name)
            hashes.append(hashlib.md5(raw).hexdigest())
    return np.stack(images), np.array(labels), names, hashes


def make_split(labels, hashes, fractions=(0.70, 0.15, 0.15), seed=SEED):
    """Split into train / validation / test **by group of identical files** and **stratified by class**.
    Files with the same bytes always land in the same part, so no exact duplicate leaks from training into the test set.
    Returns three index arrays (into the arrays returned by ``load_images``)."""
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for cls in (0, 1):
        groups = {}
        for index in np.where(labels == cls)[0]:
            groups.setdefault(hashes[index], []).append(index)
        keys = sorted(groups)
        rng.shuffle(keys)
        total = sum(len(groups[k]) for k in keys)
        edges = (fractions[0] * total, (fractions[0] + fractions[1]) * total)
        seen = 0
        for key in keys:
            part = 0 if seen < edges[0] else (1 if seen < edges[1] else 2)
            parts[part].extend(groups[key])
            seen += len(groups[key])
    return tuple(np.array(sorted(p)) for p in parts)


def duplicate_groups(hashes):
    """Number of groups of byte-identical files and the number of files that are extra copies."""
    counts = {}
    for h in hashes:
        counts[h] = counts.get(h, 0) + 1
    groups = [c for c in counts.values() if c > 1]
    return len(groups), sum(c - 1 for c in groups)


# ---------------------------------------------------------------- models
def augmentation():
    """Mild augmentation (the 2022 script also flipped faces upside down, which never happens in real photos)."""
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.05),
        keras.layers.RandomTranslation(0.08, 0.08),
        keras.layers.RandomZoom(0.1),
    ], name="augmentation")


def build_small_cnn(learning_rate=1e-3, augment=True):
    """The network of the 2022 script (two convolution blocks, a dense layer of 32), repaired: one sigmoid output with binary
    cross-entropy (the original ended in 2 softmax units while its labels had one column), pictures scaled to 0..1 inside the model."""
    layers = [keras.Input((SIZE, SIZE, 3)), keras.layers.Rescaling(1 / 255.0)]
    if augment:
        layers.append(augmentation())
    layers += [
        keras.layers.Conv2D(32, 3, activation="relu"), keras.layers.BatchNormalization(), keras.layers.MaxPool2D(),
        keras.layers.Conv2D(64, 3, activation="relu"), keras.layers.BatchNormalization(), keras.layers.MaxPool2D(),
        keras.layers.Flatten(),
        keras.layers.Dense(32, activation="relu"), keras.layers.BatchNormalization(),
        keras.layers.Dense(1, activation="sigmoid"),
    ]
    model = keras.Sequential(layers, name="small_cnn")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def vgg16_base(input_size=SIZE, weights="imagenet"):
    """VGG16 convolution layers (without the three big dense layers) for ``input_size`` x ``input_size`` colour pictures.
    VGG16 was trained on 224 x 224 pictures, so our 64 x 64 faces may be enlarged (see ``input_size`` below).
    The ImageNet weights are downloaded once by Keras (58 MB, checksum verified) into ~/.keras/models."""
    return keras.applications.VGG16(include_top=False, weights=weights, input_shape=(input_size, input_size, 3))


def vgg_features(base, images, batch_size=64):
    """Pass the pictures once through the frozen convolution layers (enlarged to the input size of ``base`` first).
    Returns an array (N, number of features): for 64 x 64 input 2 x 2 x 512 = 2048 numbers per picture, for 128 x 128 4 x 4 x 512 = 8192."""
    size = base.input_shape[1]
    out = []
    for start in range(0, len(images), batch_size):
        x = images[start:start + batch_size].astype("float32")
        if size != SIZE:
            x = np.array(keras.ops.image.resize(x, (size, size), interpolation="bilinear"))
        out.append(base.predict(keras.applications.vgg16.preprocess_input(x), verbose=0).reshape(len(x), -1))
    return np.concatenate(out)


def build_feature_head(n_features=2048, learning_rate=1e-3):
    """Step 1 of transfer learning: a small trainable head on top of the frozen VGG16 features."""
    model = keras.Sequential([
        keras.Input((n_features,)),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(1, activation="sigmoid"),
    ], name="head_on_frozen_features")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def build_finetune_model(trainable_from="block5_conv1", learning_rate=1e-5, input_size=SIZE, augment=True, weights="imagenet"):
    """Step 2 of transfer learning: the whole VGG16 + the same kind of head, with the layers *before* ``trainable_from`` frozen
    (they keep their ImageNet weights) and the later ones allowed to change a little (small learning rate)."""
    base = vgg16_base(input_size, weights)
    unlocked = False
    for layer in base.layers:
        if layer.name == trainable_from:
            unlocked = True
        layer.trainable = unlocked
    inputs = keras.Input((SIZE, SIZE, 3))
    x = augmentation()(inputs) if augment else inputs
    if input_size != SIZE:
        x = keras.layers.Resizing(input_size, input_size, name="enlarge")(x)
    x = keras.layers.Lambda(lambda t: keras.applications.vgg16.preprocess_input(t), name="vgg_preprocess")(x)
    x = base(x)
    x = keras.layers.Flatten()(x)
    x = keras.layers.Dropout(0.5)(x)
    x = keras.layers.Dense(64, activation="relu")(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs, name="vgg16_finetune")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="binary_crossentropy", metrics=["accuracy"])
    return model


# ---------------------------------------------------------------- evaluation
def wilson_interval(correct, total, z=1.96):
    """95% Wilson confidence interval for an accuracy (the share of correct answers) measured on ``total`` pictures."""
    p = correct / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return centre - half, centre + half


def confusion(y_true, y_pred):
    """[[true not smiling predicted not smiling, ... predicted smiling], [true smiling ..., ...]]"""
    matrix = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[int(t), int(p)] += 1
    return matrix


def bootstrap_accuracy_difference(correct_a, correct_b, resamples=2000, seed=SEED):
    """Paired bootstrap: resample the test pictures with replacement and compute accuracy(a) - accuracy(b) on every resample."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(correct_a, float), np.asarray(correct_b, float)
    n = len(a)
    index = rng.integers(0, n, size=(resamples, n))
    return a[index].mean(axis=1) - b[index].mean(axis=1)


# ---------------------------------------------------------------- figures (all drawn by code; no photograph is saved)
def plot_class_balance(counts_by_part):
    """counts_by_part: {"train": (n_not, n_smiling), ...}"""
    fig, ax = plt.subplots(figsize=(6, 3))
    parts = list(counts_by_part)
    x = np.arange(len(parts))
    not_s = [counts_by_part[p][0] for p in parts]
    smile = [counts_by_part[p][1] for p in parts]
    ax.bar(x - 0.2, not_s, 0.4, label=CLASSES[0], color="tab:gray")
    ax.bar(x + 0.2, smile, 0.4, label=CLASSES[1], color="tab:orange")
    for k in range(len(parts)):
        ax.text(x[k] - 0.2, not_s[k], str(not_s[k]), ha="center", va="bottom", fontsize=8)
        ax.text(x[k] + 0.2, smile[k], str(smile[k]), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(parts); ax.set_ylabel("pictures"); ax.legend(frameon=False)
    ax.set_title("Pictures per part and class", fontsize=10)
    return fig


def plot_mean_faces(images, labels):
    """The *average* picture of each class and the difference between them: aggregates that identify nobody."""
    mean_not, mean_smile = images[labels == 0].mean(axis=0), images[labels == 1].mean(axis=0)
    difference = (mean_smile - mean_not).mean(axis=2)
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.9))
    axes[0].imshow(mean_not.astype("uint8")); axes[0].set_title("average of 'not smiling'", fontsize=9)
    axes[1].imshow(mean_smile.astype("uint8")); axes[1].set_title("average of 'smiling'", fontsize=9)
    limit = np.abs(difference).max()
    shown = axes[2].imshow(difference, cmap="coolwarm", vmin=-limit, vmax=limit)
    axes[2].set_title("smiling minus not smiling", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.colorbar(shown, ax=axes[2], fraction=0.046)
    return fig


def plot_vgg16_idea(trainable_from=5):
    """VGG16 as five convolution blocks, and which blocks are frozen (keep the ImageNet weights) in each step of transfer learning."""
    blocks = ["block1\n64 filters", "block2\n128", "block3\n256", "block4\n512", "block5\n512"]
    steps = [("from scratch (no transfer)", [0] * 5), ("step 1: frozen features + new head", [1] * 5),
             ("step 2: unlock block 5", [1, 1, 1, 1, 0])]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for r, (title, frozen) in enumerate(steps):
        y = 2 - r
        for k, name in enumerate(blocks):
            color = "tab:blue" if frozen[k] else "tab:orange"
            if title.startswith("from scratch"):
                color = "tab:orange"
            ax.add_patch(plt.Rectangle((k * 1.25, y * 1.1), 1.1, 0.8, color=color, alpha=.85))
            ax.text(k * 1.25 + 0.55, y * 1.1 + 0.4, name, ha="center", va="center", fontsize=7, color="white")
        ax.add_patch(plt.Rectangle((6.5, y * 1.1), 1.4, 0.8, color="tab:orange", alpha=.85))
        ax.text(7.2, y * 1.1 + 0.4, "new head\n(always trained)", ha="center", va="center", fontsize=7, color="white")
        ax.text(-0.1, y * 1.1 + 0.4, title, ha="right", va="center", fontsize=8)
    ax.set_xlim(-4.2, 8); ax.set_ylim(-0.2, 3.5); ax.axis("off")
    ax.text(3.2, 3.3, "blue = frozen (ImageNet weights kept)   orange = trained on our smile pictures", ha="center", fontsize=8)
    return fig


def plot_curves(histories):
    """histories: {label: keras history dict}; validation loss and accuracy per epoch."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for label, h in histories.items():
        axes[0].plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], marker="o", ms=3, label=label)
        axes[1].plot(range(1, len(h["val_accuracy"]) + 1), h["val_accuracy"], marker="o", ms=3, label=label)
    axes[0].set_title("validation loss (lower is better)", fontsize=10); axes[1].set_title("validation accuracy", fontsize=10)
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(alpha=.3)
    axes[1].legend(frameon=False, fontsize=8)
    return fig


def plot_conclusion(names, accuracies, intervals):
    """One bar per model: test accuracy with its 95% Wilson interval."""
    fig, ax = plt.subplots(figsize=(8, 3.2))
    positions = np.arange(len(names))[::-1]
    colors = ["tab:gray", "tab:blue", "tab:orange", "tab:green"][:len(names)]
    for y, a, (lo, hi), c in zip(positions, accuracies, intervals, colors):
        ax.barh(y, a * 100, color=c, alpha=.9)
        ax.plot([lo * 100, hi * 100], [y, y], color="black", lw=1.5)
        ax.text(hi * 100 + 0.5, y, f"{a:.1%}", va="center", fontsize=9)
    ax.set_yticks(positions); ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(50, 102); ax.set_xlabel("accuracy on the test pictures (%); black line = 95% interval", fontsize=9)
    ax.grid(axis="x", alpha=.3)
    return fig
