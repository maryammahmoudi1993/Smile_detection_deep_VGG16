# About the 2022 files in this folder

These files are kept exactly as they were written (November 2022). Nothing in them was changed; they are the "then" of the "then versus now" comparison in the main README.

| File | What it is |
|---|---|
| `README.md` | the original description of the face-detection script |
| `smile_detection.py` | finds faces with MTCNN in the folder `smile_dataset_600`, crops them and saves the crops and labels with `pickle` |
| `smile_detection_CNN.py` | loads those pickles and defines a small convolutional network; the `fit` call is inside a comment, so it **never trains** |
| `smile_detection_1000x2.zip` | the pictures: 1,000 in the folder `Smiling` and 1,000 in `Non-smiling`, 64 x 64 pixels, colour (it is the only data file of the project; see [`../data/README.md`](../data/README.md)) |

## What I notice in them today

I checked each point by reading the code or by running a few lines; points I could not run are marked.

1. **No VGG16 anywhere.** The repository was named after VGG16, but neither script uses it: the network is a two-block convolutional network (32 and 64 filters).
2. **The training never runs.** In `smile_detection_CNN.py` the `fit` call and the saving of the model are inside a triple-quoted string. The script only builds the network and prints its summary, so no accuracy was ever measured.
3. **The labels do not match the output layer.** `LabelBinarizer` turns two classes into **one** column (checked: shape `(16, 1)`), but the last layer has two softmax units with `categorical_crossentropy`. Running `fit` on this combination raises `ValueError: Arguments target and output must have the same shape` (checked with a tiny model).
4. **Swapped coordinates in the crop.** MTCNN returns the box as `x, y, w, h` (x = column); the script crops `img[x:x+w, y:y+h]`, which takes *rows* from x (checked on a test array). The crop is therefore taken from the wrong place unless the box is square and centred.
5. **The face is searched in a picture shrunk to 64 x 64**, and the pictures of the zip are already face crops of that size, so the detection step is not needed for this data. The crops have different sizes, so `np.array(data, dtype=object)` makes a ragged array that cannot be given to the network (not run: the MTCNN package is not part of this environment).
6. **Leftover debugging code.** `print(data.shape)` is called on a Python list (checked: `AttributeError`) inside a bare `try ... except: pass`, so the error is silently swallowed; a new `MTCNN()` detector is created for every picture; the paths use Windows backslashes (`smile_dataset_600\\*\\*`, `split('\\')`), so the script does not run on Linux or macOS; the folder name in the script (`smile_dataset_600`) is not the folder in the zip.
7. **Random split without a seed**, and the zip contains **36 pairs of byte-identical pictures** (checked with md5), so a random split can put a picture in training and its copy in the test set.
8. **Augmentation that does not fit faces:** `vertical_flip=True` turns faces upside down; `ImageDataGenerator` is deprecated in current Keras; the learning rate 0.01 with `decay` is high for Adam with batch normalisation.

What the code did well: it kept the pipeline simple, normalised the pixels, and used batch normalisation and augmentation, which is a sensible idea for a small data set.
