# Data

The only data file of this project is [`../legacy/smile_detection_1000x2.zip`](../legacy/smile_detection_1000x2.zip) (5.2 MB), which was already in this repository since 2022.
The code reads the pictures **directly from the zip file**; nothing is extracted, copied or added, and **no picture is committed or saved anywhere else** (the figures in `assets/` are drawn from numbers and averages, never from individual photographs).

## What is in it (checked by running the code)

- 2,000 JPEG pictures, all 64 x 64 pixels, colour: 1,000 in the folder `Smiling` and 1,000 in `Non-smiling`.
- They are small crops of faces, mostly of adults, apparently taken from photographs found on the web (their appearance: very different lighting, poses and image quality).
- 36 pairs of files are byte-identical (all within the same class); the split keeps each pair in one part (see `src/smile.py`).
- Nothing in the zip says who is in the pictures; there are no names or identities in the file names (`file0001.jpg` ...).

## Origin and terms: **not verified**

- The zip contains **no licence, no README and no statement of origin**, and I could not trace the source from here (the environment has no access to image search or to the original download page).
- The file names and the 64 x 64 crop size resemble a public collection of smile / non-smile face crops, but that is only a resemblance; I do not claim it as the source.
- Consequently **I cannot say under which terms the pictures may be redistributed or reused.** Because of this uncertainty:
  - I added **no new copy of any picture**, and no figure shows a photograph;
  - the original zip (committed in 2022) is left untouched in `legacy/`; a Git repository keeps its history, so removing the file from the repository would not remove it from the past commits. If the origin turns out to forbid redistribution, the right step is for the repository owner to decide whether to remove it and rewrite history, which I did not do;
  - the notebooks run with the file as it is, for study and research only.
- The VGG16 weights are downloaded by Keras when a notebook runs (58 MB, checksum verified, stored in `~/.keras/models`, not in this repository); the Keras documentation states that they are released under the Creative Commons Attribution 4.0 licence (not verified at the source).

## Personal data and use

The pictures show real people who, as far as I can tell, did not agree to this use. See the ethics note in the main README.
