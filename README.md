# Leaf Image Processing

Digital Image Processing course project on PlantVillage apple leaves. It measures
how well classical color and texture descriptors separate three diseases (apple
scab, black rot and cedar apple rust) from the remaining classes.

**Final version:** [`notebooks/apple_leaf_lab.ipynb`](notebooks/apple_leaf_lab.ipynb).
The notebook text is in Portuguese. The file is large, so GitHub may not render it;
in that case, clone the repository and open it in VS Code or Jupyter.

## Final Pipeline

1. **Leaf mask:** 5x5 Gaussian filter (sigma 1), excess green (2G - R - B), Otsu
   threshold, 7x7 closing, 3x3 opening, filling of holes under 1,000 pixels and
   selection of the largest component.
2. **Color:** median saturation and value, warm HSV area, and low chromatic
   excess-green area, all measured inside the mask on the original photograph.
3. **Texture:** leaf aligned by PCA and scaled to 168 pixels; masked GLCM with 32
   gray levels, distances 1, 2 and 4, four directions and six properties
   (18 features).
4. **Classification:** one RBF SVM per disease, evaluated with 5x5 nested
   cross-validation. Byte-identical copies always stay in the same fold. Features,
   C and the decision threshold are chosen in the inner folds only.

## Final Results

Mean of the five outer folds, color and texture combined:

| Disease | Accuracy | Precision | Recall | F1 | ROC AUC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple scab | 90.3% | 81.8% | 66.0% | 72.9% | 0.936 | 0.820 |
| Black rot | 94.2% | 86.0% | 84.2% | 85.0% | 0.974 | 0.915 |
| Cedar apple rust | 98.6% | 91.4% | 92.4% | 91.9% | 0.994 | 0.964 |

Accuracy by feature group:

| Disease | Color | Texture | Both |
| --- | ---: | ---: | ---: |
| Apple scab | 80.8% | 86.0% | 90.3% |
| Black rot | 86.2% | 86.6% | 94.2% |
| Cedar apple rust | 94.4% | 94.9% | 98.6% |

Scab is the hardest class: 216 of its 630 photographs were missed. A model that
always answers "no" would already reach 80.1% accuracy for scab, 80.4% for black
rot and 91.3% for rust, so accuracy must be read together with recall.

The tables in [`outputs/final`](outputs/final) were exported from the saved output
of the notebook (three decimals):

- `summary.csv`: mean and standard deviation per disease and feature group.
- `folds.csv`: selected features, C, threshold and scores in each outer fold.
- `confusion_counts.csv`: pooled counts (VP, FN, FP and VN are TP, FN, FP and TN).
- `positive_answers.csv`: how many of the three classifiers answered "yes" per photograph.
- `warm_tone_flags.csv`: exploratory yes/no warm-color rules.

Other library versions can change individual predictions. A full rerun with the
pinned `requirements.txt` on Python 3.10 found 413 instead of 414 scab leaves and 86
instead of 85 black rot false positives; the other hits and errors were identical.
Newer scikit-learn releases assign photographs to folds differently: with version
1.10, scab recall rose to 72.4% and rust recall fell to 88.4%. Use the pinned
versions to reproduce the reported results.

**Limits.** Images were inspected during development and the full collection was
reused, so these results are exploratory. Grouping detects only identical files,
not different photographs of the same leaf. There are no annotated lesion masks and
no field photographs.

## Repository Structure

```text
DIP_Project/
  README.md
  requirements.txt
  LICENSE                     # MIT license for original code
  scripts/
    download_data.py          # Optional dataset download and SHA-256 verification
    image_processing.py       # Filtering, segmentation and feature extraction
    run_experiments.py        # Partitions, validation and held-out evaluation
    report_results.py         # Figures derived from saved experiment artifacts
    compare_texture_descriptors.py  # Development-only GLCM/LBP comparison
  notebooks/
    apple_leaf_lab.ipynb      # Final version: segmentation to classification
    apple_leaf_analysis.ipynb # Earlier demonstration and exploratory analysis
  data/
    samples/                  # Four demonstration images and their provenance
    download_manifest.json    # Pinned source, file sizes and SHA-256 checksums
    raw/                      # Optional full dataset; ignored by Git
  outputs/
    final/                    # Result tables of the final notebook
    glcm.csv                  # Detailed exploratory GLCM results
    glcm_summary.csv          # Per-class exploratory GLCM summary
```

`apple_leaf_lab.ipynb` is self-contained. The earlier notebook,
`apple_leaf_analysis.ipynb`, and the batch experiment in `scripts/` belong to a
previous stage of the project. They are kept for reference and are not the source
of the final results. There is no dependency on ImageJ or on a local
`leaf_analysis` package.

## Setup and Execution

Use Python 3.10 and the Python/Jupyter extensions in VS Code.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, create the environment with `py -3.10 -m venv .venv` and activate
it with `.venv\Scripts\Activate.ps1` in PowerShell (not verified on Windows).

To run the notebook:

1. Open the project folder and `notebooks/apple_leaf_lab.ipynb`.
2. Select the Python interpreter inside `.venv`.
3. Restart the kernel and run the notebook from top to bottom.
4. Save the notebook to retain its figures and tables.

The final notebook downloads the 3,171 original images on the first run if they are
not already in `data/raw/`. A complete run takes about 7 minutes.

For a terminal execution on Linux:

```bash
.venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/apple_leaf_lab.ipynb
```

To run the earlier batch experiment, first restore the full dataset, then use a new
output directory. Each protected stage refuses silent replacement:

```bash
python scripts/download_data.py
python scripts/download_data.py --verify-only
python -m scripts.run_experiments prepare --output outputs/reproduction
python -m scripts.report_results calibration --output outputs/reproduction
python -m scripts.run_experiments extract --output outputs/reproduction
python -m scripts.run_experiments select --output outputs/reproduction
python -m scripts.run_experiments evaluate --output outputs/reproduction
python -m scripts.report_results final --output outputs/reproduction
```

After feature extraction, GLCM and LBP can be compared separately using only
the five development folds, without reopening the held-out test:

```bash
python -m scripts.compare_texture_descriptors \
  --experiment outputs/reproduction \
  --output outputs/texture_comparison.csv
```

## Earlier Workflow and Configuration

This section describes the previous stage. The earlier notebook:

1. Loads one image per class and the embedded denoising snapshot.
2. Compares median, bilateral and Gaussian denoising.
3. Applies Sobel and Canny independently for contour inspection.
4. Applies GLCM to configured grayscale ROIs.

The earlier batch experiment:

1. Verifies image hashes, groups known duplicates and creates fixed calibration,
   development and test partitions.
2. Applies bilateral filtering.
3. Compares Otsu on HSV saturation, k-means on Lab `a/b`, and the full image.
4. Applies closing, hole filling and largest-component selection to masks.
5. Extracts six shape descriptors, RGB/HSV histograms and moments, six GLCM
   properties and a uniform LBP histogram.
6. Compares feature groups with SVM and Random Forest, selecting parameters only
   in the development folds before evaluating the held-out test.

GLCM uses grayscale intensity, not Canny's binary map. Masked GLCM counts only
pairs inside the selected region, while LBP uses only complete internal
neighborhoods. The additional descriptor comparison separates GLCM and LBP on
the existing development folds.

The notebook setup cell contains filter selection, Gaussian parameters, Canny
thresholds, ROI coordinates and GLCM levels/distances/angles.
`MOSTRAR_HISTORICOS=False` leaves the separate NLM/BM3D functions available
without executing those optional historical comparisons.

## Interpretation Limits of the Earlier Stage

- The frozen denoising snapshot is dated 2026-09-21 16:39 UTC. Its
  MSE/PSNR/SSIM values concern synthetic noise and do not establish the best
  filter for classification.
- The 64x64 notebook ROIs are exploratory, not annotated lesions. Their GLCM
  properties do not diagnose disease.
- Sobel and Canny show intensity transitions, not validated leaf or lesion masks.
- Otsu and k-means masks have no manually annotated reference for IoU/Dice.
- Image grouping detects exact and close copies but does not identify every
  photograph of the same biological leaf or acquisition session.
- Performance on the controlled collection does not demonstrate agronomic
  diagnosis or generalization to field photographs.

## Earlier Exploratory GLCM Results

The committed [summary CSV](outputs/glcm_summary.csv) contains the following
values (rounded to four decimals). Each row represents **one image and one
manually selected 64×64 ROI**, with 32 gray levels. Descriptors are averaged over
12 distance/angle combinations: distances 1, 2 and 4 pixels; angles 0°, 45°, 90°
and 135°. These are not averages over multiple images per class.

| Example class (n = 1 each) | Contrast | Dissimilarity | Homogeneity | Energy | ASM | Correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple scab | 3.0042 | 1.0032 | 0.6471 | 0.2450 | 0.0602 | 0.6416 |
| Black rot | 29.7860 | 3.7955 | 0.2986 | 0.0761 | 0.0058 | 0.7531 |
| Cedar apple rust | 0.5107 | 0.3568 | 0.8367 | 0.2862 | 0.0827 | 0.9188 |
| Healthy | 2.8014 | 0.9490 | 0.6632 | 0.2240 | 0.0503 | 0.6653 |

For these particular ROIs, black rot has the highest contrast (29.7860), while
cedar apple rust has the highest homogeneity (0.8367). These observations
describe selected regions; they do not establish disease-specific signatures,
classification accuracy or generalization. The [detailed CSV](outputs/glcm.csv)
provides all 48 descriptor rows.

## Images and Dataset

Only the **four demonstration images** in `data/samples/` are versioned as
dataset inputs. They are sufficient for the notebook demonstration. The
[sample notes](data/samples/README.md) document their provenance and SHA-256
checksums. The full dataset is restored to `data/raw/`, ignored by Git, and is
required for the final notebook and the batch experiment.

To restore the unaugmented apple subset using Python's standard library:

```bash
python scripts/download_data.py
python scripts/download_data.py --verify-only
```

Use `--subset with` for augmented images or `--subset all` for both subsets.
The script downloads a ZIP of the repository's pinned historical snapshot and
extracts only requested images after verifying sizes and SHA-256 hashes against
[the manifest](data/download_manifest.json). Already valid files are reused.
Use `--archive /path/to/snapshot.zip` to reuse a downloaded ZIP offline.

| Apple class | Without augmentation | With augmentation |
| --- | ---: | ---: |
| Healthy | 1,645 | 1,645 |
| Apple scab | 630 | 1,000 |
| Black rot | 621 | 1,000 |
| Cedar apple rust | 275 | 1,000 |
| **Total** | **3,171** | **4,645** |

These counts and checksums identify the project's preserved dataset, not an
independently verified copy of the upstream Mendeley archives. The reference
source is [Mendeley Data, version 1](https://data.mendeley.com/datasets/tywbtsjrjv/1),
DOI `10.17632/tywbtsjrjv.1`.

Approximately 111 MiB of images remain in earlier Git commits. Removing them
from the current tree prevents further routine tracking but does **not** shrink
existing history or normal full clones. A shallow clone avoids downloading that
history. Any future history rewrite must first migrate the pinned download to a
durable source and update the manifest.

## Attribution

Dataset distribution: ARUN PANDIAN J; GEETHARAMANI GOPAL (2019), *Data for:
Identification of Plant Leaf Diseases Using a 9-layer Deep Convolutional Neural
Network*, Mendeley Data, V1, DOI `10.17632/tywbtsjrjv.1`.

PlantVillage background: Hughes and Salathe (2015),
[*An open access repository of images on plant health to enable the development
of mobile disease diagnostics*](https://arxiv.org/abs/1511.08060).

## License

Original project code, including code cells in the notebook and scripts, is
licensed under the [MIT License](LICENSE). Third-party packages retain their own
licenses. Dataset images, including images embedded in notebook figures, are
**not covered by the project's MIT license**.

The referenced [Mendeley distribution](https://data.mendeley.com/datasets/tywbtsjrjv/1)
is marked **CC0 1.0**. The precise correspondence between inherited local images
and that distribution has not been independently verified; see the
[sample provenance notes](data/samples/README.md). This project does not grant
additional rights to third-party images.
