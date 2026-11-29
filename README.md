# Smile or not? From a small CNN to transfer learning with VGG16

> **What this repository shows.** In 2022 I wrote two scripts to detect smiles in small face pictures; the project was named after VGG16, but VGG16 was never used and the network never trained.
> Here the idea is rebuilt as a path: **an honest split and a repaired baseline first (notebook 01), then transfer learning with VGG16 explained step by step (notebook 02)**, all on one split and one test set, with the uncertainty shown.

[![Open notebook 01 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maryammahmoudi1993/Smile_detection_deep_VGG16/blob/main/notebooks/01_the_data_the_split_and_a_baseline.ipynb)
[![Open notebook 02 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maryammahmoudi1993/Smile_detection_deep_VGG16/blob/main/notebooks/02_transfer_learning_with_vgg16_step_by_step.ipynb)

> **Status: complete for now.** Notebooks 01 and 02 are ready and checked by CI. Looking inside the fine-tuned model (which pixels matter) is **not** done here; the sibling project below shows how to do it and, above all, how to *test* a heat map.

**Part of one computer-vision story** with the sibling project [Face-Expression](https://github.com/maryammahmoudi1993/Face-Expression): that project asks the 7-class version of the question (angry, happy, sad ...) on synthetic cartoon faces and tests Grad-CAM with three checks (pointing, randomisation, occlusion). Smiling or not is its two-class special case; the lessons here (an honest split, transfer learning, intervals) and there (a fair model comparison, testing an explanation) belong together.

## Who this is for

Students who know what a neural network, a training loop and accuracy are, and want to see transfer learning done carefully on a small data set that fits on a laptop CPU. Time: about 20 minutes for notebook 01, about 30 for notebook 02 (the fine-tuning cell takes about 18 minutes on my machine).

## What you will learn

- How to split a data set by *groups of identical files* and by class so that a test result can be trusted, and why 300 test pictures give only a rough answer (95% intervals).
- What transfer learning is, with an analogy and the formulas explained (filters, sigmoid, cross-entropy): freeze a pre-trained network and train a new head (step 1), then fine-tune the last blocks with a tiny learning rate (step 2).
- How to compare a from-scratch baseline and transfer learning fairly, and what to conclude when the simple version of transfer learning *loses*.

## The pipeline in one picture

<p align="center">
  <img src="assets/02_vgg16_idea.png" alt="Three rows of boxes for the five blocks of VGG16 and a new head: from scratch everything is trained; in step 1 all blocks are frozen; in step 2 blocks 4 and 5 are unlocked" width="760"><br>
  <em>The strategies compared in notebook 02: blue = frozen ImageNet weights, orange = trained on our pictures.</em>
</p>

## How to run

```bash
git clone https://github.com/maryammahmoudi1993/Smile_detection_deep_VGG16.git
cd Smile_detection_deep_VGG16
python -m venv .venv && source .venv/bin/activate      # Python 3.13 was tested
pip install -r requirements.txt
python -m pytest -q                                   # smoke tests, then every notebook (about 30 minutes on a laptop, longer on a small machine)
jupyter lab notebooks/                                # or open the notebooks in Colab with the badges above
```

On Colab, TensorFlow is already installed; a notebook downloads the repository by itself. The VGG16 weights (58 MB) are downloaded by Keras on first use.

## Where each idea lives in the code

| Idea | Where |
|---|---|
| reading the pictures straight from the zip, nothing extracted | `load_images` in `src/smile.py` |
| split by group of identical files and by class | `make_split`, `duplicate_groups` |
| the repaired 2022 network | `build_small_cnn` |
| VGG16 without its dense layers, ImageNet weights | `vgg16_base` |
| step 1: frozen features and a new head | `vgg_features`, `build_feature_head` |
| step 2: fine-tuning the last blocks with a small learning rate | `build_finetune_model` |
| accuracy interval, paired bootstrap, confusion matrix | `wilson_interval`, `bootstrap_accuracy_difference`, `confusion` |
| figures (averages, never photographs) | `plot_mean_faces`, `plot_vgg16_idea`, `plot_curves`, `plot_conclusion` |

## Contents

| # | Notebook | You will learn | Status |
|---|---|---|---|
| 01 | [The data, an honest split and a baseline](notebooks/01_the_data_the_split_and_a_baseline.ipynb) | the data without showing faces, duplicates, the split, why the 2022 script could not train, a repaired baseline | ready |
| 02 | [Transfer learning with VGG16, step by step](notebooks/02_transfer_learning_with_vgg16_step_by_step.ipynb) | frozen features, fine-tuning, a fair comparison with intervals, a conclusion plot | ready |

Other folders: [`src/`](src) shared code, [`tests/`](tests) smoke tests and a test that runs every notebook, [`data/`](data) notes on the data (**read them**), [`legacy/`](legacy) the original 2022 files (untouched) and [`legacy/ABOUT.md`](legacy/ABOUT.md) what I notice in them today, [`assets/`](assets) figures with [credits](assets/CREDITS.md).

## Results so far

All numbers come from running the notebooks (seed 42, CPU, one training run per model). 2,000 pictures of 64 x 64 pixels, split 1,400 / 300 / 300 (train / validation / test), balanced classes; accuracy on the **300 test pictures** with a 95% Wilson interval.

| Model | Test accuracy | 95% interval |
|---|---|---|
| always answering "smiling" (a floor) | 50.0% | - |
| small CNN from scratch (the 2022 network, repaired) | 85.3% | 80.9% to 88.9% |
| VGG16 frozen + new head, 64 x 64 input | 76.0% | 70.9% to 80.5% |
| VGG16 frozen + new head, 128 x 128 input (pictures enlarged) | 80.0% | 75.1% to 84.1% |
| **VGG16 fine-tuned (blocks 4 and 5 unlocked), 128 x 128 input** | **91.0%** | 87.2% to 93.7% |

The fine-tuned model is +5.7 points ahead of the baseline (paired bootstrap over the test pictures: +1.7 to +9.7 points; ahead in 99% of 2,000 resamples). The frozen-feature models are *worse* than the baseline.

<p align="center">
  <img src="assets/02_conclusion.png" alt="Horizontal bars of test accuracy with 95% intervals: small CNN 85.3%, frozen VGG16 at 64 pixels 76.0%, frozen at 128 pixels 80.0%, fine-tuned 91.0%" width="720"><br>
  <em>One conclusion plot: transfer learning helps here only when the network may adapt.</em>
</p>

**What I tried to choose the settings (validation set only).** Before the notebooks I tried frozen features at input sizes 64, 96 and 128, and fine-tuning at 64 x 64 (block 5 only, learning rates 1e-5 and 3e-5) and at 128 x 128 (block 5 only, and blocks 4 and 5, learning rate 3e-5). The choices in the notebook (128 x 128, blocks 4 and 5, 3e-5) were the ones with the best validation loss (0.205, against 0.254 for block 5 only). In a *first* exploration at 64 x 64 my script also printed the test accuracy next to the validation accuracy, so the test pictures were seen once for the 64 x 64 runs; the 128 x 128 choices rest on the validation set, but the test numbers of the transfer models may be slightly optimistic. I did not repeat with other seeds.

## Then versus now

| | **Then (November 2022, in [`legacy/`](legacy))** | **Now** |
|---|---|---|
| Model | a two-block CNN (the name said VGG16, the code did not use it) | the same CNN as baseline, **and** VGG16 with ImageNet weights, frozen and fine-tuned |
| Training | the `fit` call was inside a comment: it never trained, no accuracy was ever measured | trained, with early stopping on a validation set |
| Labels / output layer | one label column but two softmax units: `fit` would raise a shape error | one sigmoid unit and binary cross-entropy |
| Face detection | MTCNN on pictures shrunk to 64 x 64, with swapped crop coordinates | not needed: the pictures are already face crops |
| Split | random, no seed; 36 pairs of identical files could end up in train and test | by group of identical files and by class, fixed seed |
| Augmentation | included vertical flips (upside-down faces) | flips left-right, small shifts, rotations and zooms |
| Evaluation | none | accuracy with confidence interval, confusion matrix, paired bootstrap |
| Reproducibility | no seed, Windows-only paths | seed 42, smoke tests, CI, runs on a CPU |

See [`legacy/ABOUT.md`](legacy/ABOUT.md) for the evidence behind each line.

## Ethics note: please read

- **These are pictures of real people.** As far as I can tell they come from web photographs and the people did not agree to this use. The notebooks therefore never show an individual photograph; the figures show averages and numbers.
- **Terms of the data are not verified.** The zip has no licence or source statement, and I could not trace its origin (see [`data/README.md`](data/README.md)). I added no new copy of any picture. The zip itself has been in this repository since 2022 and remains in its history; whether to remove it is a decision for the repository owner. Use the data for study and research only, and check the original terms before you reuse or redistribute it.
- **A smile classifier is not an emotion reader** (see also the ethics note of [Face-Expression](https://github.com/maryammahmoudi1993/Face-Expression), which deals with the broader problem of recognising expressions). It maps pixel patterns in small crops to a label that someone assigned. Smiling does not mean being happy, and models like this can fail unevenly across ages, skin tones, cameras, lighting, face shapes and cultures; I did not measure any of that because the data carry no such information, so no claim of fairness is made.
- **Do not use it for decisions about people** (hiring, monitoring, grading, surveillance). This is a teaching project on a small, unvetted data set.

## Limitations

- 2,000 small pictures, one split, 300 test pictures, one training run per model: differences of a few points can change with another seed or split; the intervals show only the uncertainty from the choice of test pictures.
- We do not know whether the same person appears in train and test (the file names carry no identity), which would make all numbers optimistic.
- The enlargement of 64 x 64 pictures to 128 x 128 adds no information; it only suits VGG16's filters.
- Settings were chosen on the validation set after several trials (above); the test numbers of the transfer models may be slightly optimistic.
- I did not look inside the models (for example with Grad-CAM); a high accuracy does not show *what* the network used. The sibling project [Face-Expression](https://github.com/maryammahmoudi1993/Face-Expression) shows Grad-CAM and how to test it on synthetic faces (there, the heat maps turned out to be only a rough guide); I have not repeated that on the real pictures here, because showing heat maps over real faces would mean showing the faces.

## Further reading

- Simonyan and Zisserman (2015), *Very Deep Convolutional Networks for Large-Scale Image Recognition*, <https://arxiv.org/abs/1409.1556> (VGG16).
- Yosinski, Clune, Bengio and Lipson (2014), *How transferable are features in deep neural networks?*, <https://arxiv.org/abs/1411.1792>.
- Deng et al. (2009), *ImageNet: A large-scale hierarchical image database*, CVPR 2009.
- Wilson (1927), *Probable inference, the law of succession, and statistical inference*, Journal of the American Statistical Association 22 (the interval used for accuracies).
- Barrett, Adolphs, Marsella, Martinez and Pollak (2019), *Emotional expressions reconsidered*, Psychological Science in the Public Interest 20(1) (why facial expressions are not a reliable sign of feelings).

## License

MIT, see [`LICENSE`](LICENSE) (this covers the code; it does not cover the pictures or the VGG16 weights, see above).
