# AD-TesNet: Semantic-Guided Adaptive Deformable Transparent Prototype Learning for Remote Sensing Scene Classification

This repository presents the official implementation of
[Semantic-Guided Adaptive Deformable Transparent Prototype Learning for Remote Sensing Scene Classification](https://ieeexplore.ieee.org/document/11782282),
published at **CVAA 2026**.

![Figure 1. AD-TesNet architecture](assets/fig1.png)

*Figure 1. AD-TesNet architecture. SG-Gate scales intermediate detail from global
image semantics before it enters the single transparent embedding space. Each
basis concept then uses a local sampling pattern, while prototype pushing anchors
every basis to an unwarped training patch.*

Remote sensing scenes contain structures such as runways, rivers, and railway
tracks whose scale, orientation, and layout vary across images. AD-TesNet adapts
how each prototype gathers evidence from these structures. Its Semantic-Guided
Dynamic Dual Gate (SG-Gate) regulates intermediate structural detail using global
image semantics, and its deformable matching head gathers prototype-specific
samples around bounded local anchors. Both operate within one TesNet Grassmannian
embedding space, with prototypes projected to real, unwarped training patches so
that predictions remain traceable to image evidence.

> **Semantic-Guided Adaptive Deformable Transparent Prototype Learning for Remote Sensing Scene Classification**
>
> Cheng Chen, Zhenjiang Shen, Xiao Teng
>
> *2026 6th International Conference on Computer Vision, Application and Algorithm (CVAA), pp. 792–796, IEEE, 2026*
>
> [Paper](https://ieeexplore.ieee.org/document/11782282) |
> [DOI: 10.1109/cvaa71532.2026.11782282](https://doi.org/10.1109/cvaa71532.2026.11782282) |
> [BibTeX](citation.bib)

**Abstract:** Transparent prototype networks explain predictions by matching image regions to learned concepts, but fixed-grid evidence poorly represents overhead structures that vary in scale, orientation, and layout. We introduce AD-TesNet, which combines prototype-specific multi-point evidence acquisition and semantic-conditioned detail regulation within one TesNet Grassmannian embedding space while retaining projection to unwarped training patches. Under a 20 percent NWPU-RESISC45 development protocol, AD-TesNet reaches 92.45 percent accuracy and macro-F1 over three runs, improving TesNet by 2.15 and 2.16 points and closing 69 percent of the observed accuracy gap to ResNet-34. Factorial attribution identifies multi-point acquisition as the primary contributor and SG-Gate as its semantic regulator. AD-TesNet thereby improves the accuracy–interpretability tradeoff while preserving one inspectable concept space.

## Interpretable predictions

![Figure 3. Intrinsic evidence for correct and incorrect predictions](assets/fig3.png)

*Figure 3. Intrinsic evidence for a correct decision (top) and an error (bottom).
Red markers show weighted samples, and anchors are unwarped training patches.*

The top row shows a church correctly classified as a church; the bottom row shows
a church misclassified as a palace. Each row links the input image to the SG-Gate
response, the selected prototype's evidence and sampling locations, and its
projected training-patch anchor. The instance-specific scale `alpha` controls
detail strength, while `p` identifies the selected prototype. These examples make
the evidence used in both successful and failed predictions inspectable.

## Repository layout

```text
.
|-- adtesnet/                 Training, evaluation, and dataset utilities
|   |-- manifests/            Filename-level splits used in the paper
|   `-- scripts/              Preparation, visualization, and analysis tools
|-- assets/                   Paper figures for the README
|-- models/                   AD-TesNet, SG-Gate, deformable head, backbones
|-- results/                  Compact machine-readable paper results
|-- scripts/                  Reproduction shell scripts
|-- tests/                    Forward/backward contract test
|-- model.py                  TesNet model extended by AD-TesNet
|-- push.py                   Prototype projection utility
|-- CITATION.cff              Citation metadata
`-- THIRD_PARTY_NOTICE.md     Upstream provenance and licensing notice
```

Datasets, checkpoints, prototype images, logs, and run directories are not
tracked.

## Installation

Python 3.10 or newer and a CUDA-capable PyTorch installation are recommended.
The reported experiments used PyTorch 2.4 and torchvision 0.19.

```bash
git clone https://github.com/violet-eternal9/AD-TesNet.git
cd AD-TesNet
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

The contract test does not download pretrained weights:

```bash
python tests/test_modules.py --device cpu
# or
python tests/test_modules.py --device cuda
```

A successful run ends with `AD_TESNET_MODULE_TEST=PASS`.

## Datasets

Download the datasets from their official sources and arrange them as follows:

```text
data/
|-- NWPU-RESISC45/
|   |-- airplane/
|   |-- airport/
|   `-- ...                   45 class folders, 700 images per class
`-- RSI-CB256/
    |-- construction land/
    |   `-- ...
    `-- ...                   Original two-level class tree
```

- NWPU-RESISC45: <https://arxiv.org/abs/1703.00121>
- RSI-CB: <https://github.com/lehaifeng/RSI-CB>

By default, code reads `./data`. To store images elsewhere, set one environment
variable before running any command:

```bash
export ADTESNET_DATA_ROOT=/absolute/path/to/dataset-parent
```

The repository includes the exact filename-level manifests used in the paper:
three NWPU split seeds (`42`, `123`, and `2024`) and the fixed RSI-CB256 split.
Their SHA-256 digests are recorded in `MANIFEST_SHA256SUMS`.
To regenerate them from the original class trees:

```bash
python -m adtesnet.scripts.prepare_nwpu \
  --data-root "$ADTESNET_DATA_ROOT/NWPU-RESISC45" --seed 42

python -m adtesnet.scripts.prepare_rsicb \
  --data-root "$ADTESNET_DATA_ROOT" --seed 42
```

NWPU follows a 20% development protocol: 140 images per class enter the
development pool, of which 14 are reserved for validation, leaving 126 train,
14 validation, and 560 test images per class. RSI-CB256 uses a class-stratified
70/15/15 split.

Re-run the readability, dimension/channel, MD5, and perceptual-hash audit with:

```bash
python -m adtesnet.scripts.check_dataset_integrity
```

Reports are written to `outputs/dataset_integrity/` and are ignored by Git.

## Training

Run AD-TesNet on one NWPU split:

```bash
python -m adtesnet.train_advanced \
  --dataset nwpu_resisc45 \
  --model ad_tesnet \
  --gate-type semantic \
  --deformable-head \
  --variant full \
  --seed 42 \
  --split-seed 42 \
  --gpu 0 \
  --run-name paper-seed42
```

Run all three paper seeds:

```bash
bash scripts/reproduce_nwpu.sh 0
```

Run the matched controls:

```bash
python -m adtesnet.train_experiment --method resnet34 \
  --dataset nwpu_resisc45 --seed 42 --split-seed 42 --gpu 0

python -m adtesnet.train_experiment --method protopnet \
  --dataset nwpu_resisc45 --seed 42 --split-seed 42 --gpu 0

python -m adtesnet.train_baseline \
  --dataset nwpu_resisc45 --seed 42 --split-seed 42 --gpu 0
```

Run the 2x2 SG-Gate/deformable-head attribution experiment:

```bash
bash scripts/run_factorial_ablation.sh 0
```

Outputs are created under `runs/`, which is ignored by Git.

## Paper results

NWPU-RESISC45 results are means and sample standard deviations across the
three joint split-and-optimization runs used in the paper.

| Method | Accuracy (%) | Macro-F1 (%) |
| --- | ---: | ---: |
| ResNet-34 | 93.41 +/- 0.10 | 93.40 +/- 0.10 |
| ProtoPNet | 89.49 +/- 0.62 | 89.47 +/- 0.64 |
| TesNet | 90.30 +/- 0.38 | 90.29 +/- 0.37 |
| AD-TesNet | **92.45 +/- 0.22** | **92.45 +/- 0.22** |

The source summaries used to construct the paper tables are stored as JSON in
`results/`.

## Explanation evaluation

Given a completed run directory:

```bash
python -m adtesnet.scripts.evaluate_interpretability \
  --run-dir runs/<RUN_DIRECTORY> \
  --dataset nwpu_resisc45 \
  --split-seed 42 \
  --gpu 0 \
  --output outputs/interpretability.json

python -m adtesnet.scripts.visualize_adtesnet \
  --run-dir runs/<RUN_DIRECTORY> \
  --dataset nwpu_resisc45 \
  --split-seed 42 \
  --output outputs/evidence.pdf
```

## Reproducibility notes

- Model selection uses validation macro-F1; the test split is evaluated after
  checkpoint selection.
- Training and split seeds are recorded independently.
- The published manifests contain relative filenames only.
- ImageNet backbone weights are downloaded by PyTorch unless
  `--no-pretrained` is supplied.
- Full prototype projection currently requires CUDA because the upstream
  projection implementation moves prototype tensors to the GPU.

## Citation

If you use AD-TesNet in your research, please cite the associated paper:

```bibtex
@inproceedings{chen2026adtesnet,
  title     = {Semantic-Guided Adaptive Deformable Transparent Prototype Learning for Remote Sensing Scene Classification},
  author    = {Chen, Cheng and Shen, Zhenjiang and Teng, Xiao},
  booktitle = {2026 6th International Conference on Computer Vision, Application and Algorithm (CVAA)},
  year      = {2026},
  pages     = {792--796},
  publisher = {IEEE},
  doi       = {10.1109/cvaa71532.2026.11782282},
  url       = {https://ieeexplore.ieee.org/document/11782282}
}
```

Download the BibTeX entry from [citation.bib](citation.bib).
Citation metadata is also provided in [CITATION.cff](CITATION.cff).

Please also cite TesNet:

```bibtex
@inproceedings{wang2021tesnet,
  title     = {Interpretable Image Recognition by Constructing Transparent Embedding Space},
  author    = {Wang, Jiaqi and Liu, Huafeng and Wang, Xinyue and Jing, Liping},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages     = {895--904},
  year      = {2021}
}
```
