# Predicting Cell Movement for Low-Frame-Rate Tracking

Cell linking is a key step in cell tracking, where cells identified in one observation are linked to corresponding cells in the next. Under low-frame-rate imaging, increased cell displacement between observations makes cell linking more difficult. This repository predicts the movement direction of cells from image patches and incorporates the predicted direction into a Linear Assignment Problem (LAP)-based linking method.

![Overview](graphic.png)

## Code overview

The workflow is organized into three stages.

### 1. Data preparation

TrackMate XML annotations are converted into ground truth and lineage trees for each temporal gap. For each cell, the movement direction, angle, and displacement are computed, and image patches are extracted from the previous, current, and future frames.

### 2. Movement-direction prediction

Three architectures are included: **CNN**, **CNN-LSTM**, and **CNN-Transformer**. Each model predicts the movement direction as a class or as an angle, together with the displacement, using four image-patch configurations. Models are evaluated with three-fold cross-validation for each cell line.

### 3. Cell linking

The predicted direction is incorporated into LAP-based linking and compared with the distance-only LAP baseline. The displacement is estimated following four approaches: Ground truth, Model-based, Density-based, and Kalman filter. Linking performance is evaluated with recall.

## Installation

```bash
git clone https://github.com/Minagachloo/lfct-link.git
cd lfct-link
pip install -r requirements.txt
```

## Dataset

The code uses the [Low-Frame-Rate Cell Tracking (LFCT) dataset](https://davislab.github.io/LFCT-dataset/). Download the dataset and set `data_root` in `config.yaml` to a folder with this layout:

```
data_root/
├── Ground_Truth/<cell line>/FLD_<n>.xml
└── Seque/<cell line>/<magnification>/FLD_<n>/
```

Then prepare the ground truth, lineage trees, and image patches for each temporal gap:

```bash
python run.py --config config.yaml --steps lineage ground_truth patches
```

## Pretrained models

The pretrained models used in the paper are available on Zenodo (https://doi.org/10.5281/zenodo.24201509). There is one model for each temporal gap, cell line, and fold of the three-fold cross-validation, so each sequence is predicted by the model that did not see it during training. Download the models and place them in the `pretrained/` folder with this layout:

```
pretrained/
└── <gap>/<class or angle>/<architecture>/<cell line>/<fold>/<input>/best_model.pth
```

## Running the pretrained models

After preparing the dataset, predict the movement direction with the pretrained models, then run the linking:

```bash
python run.py --config config.yaml --steps predict
python run.py --config config.yaml --steps lap_data link comparison
```

## Training the models

After preparing the dataset, train the models with the same settings and three-fold cross-validation used in the paper, then run the linking:

```bash
python run.py --config config.yaml --steps train
python run.py --config config.yaml --steps lap_data link comparison
```

All training settings are in `config.yaml`.

## Steps

| Step | Description |
|---|---|
| `lineage` | Ground truth and lineage trees for each temporal gap |
| `ground_truth` | Movement direction, angle, and displacement of each cell |
| `patches` | Image patches for movement-direction prediction |
| `predict` | Prediction export with the pretrained models |
| `train` | Model training, evaluation, and prediction export |
| `lap_data` | Linking input from the predictions and lineage trees |
| `link` | Distance-only LAP and the four displacement approaches |
| `comparison` | Linking performance and summary table |

## Repository organization

- **`run.py`** — Runs the pipeline steps.
- **`config.yaml`** — Data paths, cell lines, temporal gaps, training, and linking settings.
- **`lfct_link/preprocessing/`** — Ground truth, lineage trees, and image patches.
- **`lfct_link/training/`** — Datasets, models, losses, metrics, training, and prediction with the pretrained models.
- **`lfct_link/linking/`** — Linking input, LAP approaches, and comparison.

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{gachloo2026predicting,
  title   = {Predicting Cell Movement for Low-Frame-Rate Tracking},
  author  = {Gachloo, Mina and Biswas, Tirthankar and Birtwistle, Marc R. and Iuricich, Federico},
  year    = {2026},
  note    = {Under review}
}
```

If you use the LFCT dataset or build on our work on low-frame-rate cell tracking, please also cite:

```bibtex
@article{gachloo2026lfct,
  title   = {{LFCT}: A Benchmark Dataset for Low-Frame-Rate Cell Tracking in Long-Term Live-Cell Microscopy},
  author  = {Gachloo, Mina and Biswas, Tirthankar and Lu, Xiaoming and Greene, Caroline M. and Hargett, Chandler K. and Simancik, Katelyn R. and Birtwistle, Marc R. and Iuricich, Federico},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.05.30.728955}
}

@inproceedings{gachloo2025lowframerate,
  title     = {Low-Frame-Rate Cell Tracking: Unmet Needs and Future Directions},
  author    = {Gachloo, Mina and Nangineedi, Akhila and Partovi, Mahsa and Alam, Fardifa Fathmiul and Chu, Tzu-Yu and Schvaneveldt, James and Lu, Xiaoming and Biswas, Tirthankar and Birtwistle, Marc R. and Iuricich, Federico},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  pages     = {4729--4738},
  year      = {2025}
}
```
