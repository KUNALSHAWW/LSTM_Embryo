# 🔬 LSTM_Embryo — Human Embryo Developmental Phase Classification

End-to-end deep learning pipeline that classifies time-lapse microscopy frames of human embryos into one of 16 chronological developmental phases using a **MobileNetV2 feature extractor + LSTM sequence model**.

> **Goal:** Predict the exact embryonic stage (`tPB2` → `tHB`) from a short temporal window of frames, respecting the strict biological order of development.

---

## 📌 Project Overview

This notebook implements a two-stage deep learning approach:

1. **Stage 1 — Spatial Feature Extraction:** A pre-trained, frozen `MobileNetV2` backbone extracts 1280-dim feature vectors from each embryo frame (224×224 RGB).
2. **Stage 2 — Temporal Modeling:** A stacked **LSTM** consumes sliding windows of 5 consecutive feature vectors and classifies the embryo phase at the last frame of the window.

The model is trained with a **combined loss** of weighted cross-entropy (effective-number class balancing) and an ordinal MSE loss that penalizes biologically implausible phase jumps.

---

## 🧬 Biological Phases (16 classes)

Embryo phases are ordered chronologically:

```
tPB2 → tPNa → tPNf → t2 → t3 → t4 → t5 → t6 → t7 → t8 → t9+ → tM → tSB → tB → tEB → tHB
```

| Index | Phase | Description |
|------:|-------|-------------|
| 0 | `tPB2` | Polar body 2 extrusion |
| 1 | `tPNa` | Pronuclear appearance |
| 2 | `tPNf` | Pronuclear fading |
| 3 | `t2` | 2-cell |
| 4 | `t3` | 3-cell |
| 5 | `t4` | 4-cell |
| 6 | `t5` | 5-cell |
| 7 | `t6` | 6-cell |
| 8 | `t7` | 7-cell |
| 9 | `t8` | 8-cell |
| 10 | `t9+` | 9+ cells |
| 11 | `tM` | Morula |
| 12 | `tSB` | Early blastocyst |
| 13 | `tB` | Blastocyst |
| 14 | `tEB` | Expanded blastocyst |
| 15 | `tHB` | Hatching blastocyst |

---

## 📂 Dataset

**Source:** [Kaggle — embryo-dataset by abhishekbuddiga06](https://www.kaggle.com/datasets/abhishekbuddiga06/embryo-dataset)  
(Also compatible with the original DONA dataset: `biomedia-mrcz/embryo-development-groupe-dona`)

**Expected layout:**

```
/kaggle/input/datasets/abhishekbuddiga06/embryo-dataset/
├── embryo_dataset/
│   └── embryo_dataset/
│       ├── AA83-7/
│       │   ├── AA83-7_001.jpg
│       │   ├── AA83-7_002.jpg
│       │   └── ...
│       ├── FM1017-5/
│       └── ...
└── embryo_dataset_annotations/
    └── embryo_dataset_annotations/
        ├── AA83-7_phases.csv
        ├── FM1017-5_phases.csv
        └── ...
```

Each CSV has columns `phase, start_frame, end_frame` (no header). Each row declares the developmental phase for a contiguous frame interval.

---

## 🏗️ Model Architecture

```text
┌─────────────────┐     ┌─────────────────────────────┐     ┌─────────────┐
│  Input frames   │ ──▶ │  MobileNetV2 (frozen)       │ ──▶ │  1280-dim   │
│  5 × 224×224×3  │     │  ImageNet pre-trained       │     │  features   │
└─────────────────┘     └─────────────────────────────┘     └──────┬──────┘
                                                                   │
                                                                   ▼
                                                          ┌─────────────────┐
                                                          │  EmbryoLSTM     │
                                                          │  2 layers       │
                                                          │  hidden = 256   │
                                                          │  dropout = 0.3  │
                                                          └────────┬────────┘
                                                                   │
                                                                   ▼
                                                          ┌─────────────────┐
                                                          │  Linear + Logits│
                                                          │  16 classes     │
                                                          └─────────────────┘
```

**Trainable parameters:** ~2.1 M (only LSTM + classifier head; backbone is frozen).

---

## ⚙️ Hyper-parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `SEQ_LEN` | 5 | Sliding window length |
| `IMG_SIZE` | 224 | Input image size |
| `FEAT_DIM` | 1280 | MobileNetV2 feature dimension |
| `HIDDEN_DIM` | 256 | LSTM hidden size |
| `NUM_LAYERS` | 2 | Stacked LSTM layers |
| `DROPOUT` | 0.3 | Regularization |
| `BATCH_SIZE` | 128 | Sequence batch size |
| `LR` | 3e-4 | Adam learning rate |
| `MAX_EPOCHS` | 40 | Upper training limit |
| `PATIENCE` | 7 | Early stopping patience |
| `ORD_WEIGHT` | 2.0 | Weight λ for ordinal MSE loss |
| `MAX_VIDEOS` | 200 | Subsampled videos for prototyping |
| `TRAIN_FRAC` | 0.70 | Video-wise training split |
| `VAL_FRAC` | 0.15 | Video-wise validation split |

**Splits are video-wise** to prevent data leakage — no embryo appears in two splits.

---

## 🔧 Requirements

```bash
pip install torch torchvision torchinfo numpy pandas matplotlib seaborn scikit-learn Pillow
```

**Recommended runtime:** GPU (NVIDIA T4 or better). The notebook is configured for Kaggle (`/kaggle/input` and `/kaggle/working`).

---

## 🚀 Usage

1. **Open the notebook** in Jupyter / Kaggle / VS Code:
   ```bash
   jupyter notebook LSTM_Embryo.ipynb
   ```

2. **Mount or place the dataset** at the expected `DATA_ROOT` path.

3. **Run cells sequentially.** The notebook will:
   - Parse annotation CSVs
   - Discover frames on disk
   - Cache MobileNetV2 features to RAM
   - Build sliding-window sequences
   - Train the LSTM classifier
   - Evaluate on the test set
   - Save checkpoints and plots

4. **Outputs** are written to `/kaggle/working/` (or update `FINAL_CKPT` / plot paths for local use):
   - `embryo_lstm_final.pt` — final model checkpoint
   - `best_embryo_lstm.pt` — best validation-loss checkpoint
   - `training_curves.png`
   - `confusion_matrix.png`
   - `ordinal_error.png`

---

## 📊 Results

Example run on a 200-video subset:

| Metric | Value |
|--------|-------|
| Test Accuracy | **31.04%** |
| Best Val Loss | 7.8478 |
| Best Epoch | 3 |
| Mean ordinal error | see `ordinal_error.png` |
| Within ±1 stage | see `ordinal_error.png` |

> ⚠️ The model is intentionally a **prototype baseline**. Accuracy is limited by the frozen backbone and small video subset.

---

## 🎯 Key Design Decisions

| Choice | Rationale |
|--------|-----------|
| **Frozen MobileNetV2** | Fast feature caching; prevents overfitting on limited embryo data. |
| **Sliding window `SEQ_LEN=5`** | Captures short-term temporal context without exploding memory. |
| **WeightedRandomSampler** | Handles severe class imbalance (e.g., `tHB` is extremely rare). |
| **Effective-number weights** | Down-weights over-represented phases, up-weights rare ones. |
| **Ordinal MSE loss** | Encourages predictions close in biological rank, not just correct class. |
| **Video-wise split** | Guarantees no leakage across train/val/test embryos. |
| **Early stopping + cosine warm restarts** | Stable LSTM training with automatic convergence detection. |

---

## 🐛 Troubleshooting

| Issue | Fix |
|-------|-----|
| `FileNotFoundError` on dataset | Update `DATA_ROOT` to match your local/Kaggle mount point. |
| CSV column names differ | Extend `RENAME_MAP` in Cell 3b. |
| Phase names differ | Update `PHASE_ORDER` to match your annotation strings. |
| Out-of-memory during caching | Reduce `MAX_VIDEOS` or lower `batch_size` in `cache_features()`. |
| Extremely imbalanced classes | Verify `WeightedRandomSampler` is active; increase `MAX_VIDEOS`. |
| Low final accuracy | Consider fine-tuning the backbone or using a stronger architecture (see below). |

---

## 🔭 Recommended Next Steps

1. **Fine-tune the backbone** — unfreeze the last blocks of MobileNetV2 with a low learning rate (`1e-5`).
2. **Bidirectional LSTM** — set `bidirectional=True` and double the classifier input.
3. **Transformer encoder** — replace LSTM with `nn.TransformerEncoder` + learned positional embeddings.
4. **Test-time augmentation (TTA)** — average predictions across multiple windows.
5. **Stronger backbone** — try `EfficientNet-B3` or `ConvNeXt-Tiny`.
6. **Full dataset** — remove `MAX_VIDEOS` cap and train on all available embryos.

---

## 📁 Files

- `LSTM_Embryo.ipynb` — main notebook containing the full pipeline (currently stored in `~/Downloads/`)
- `README.md` — this file

---

## 📜 License / Attribution

This project uses the publicly available embryo development dataset. The deep learning code is released for research and educational purposes. Please cite the original dataset authors when publishing results derived from this data.

---

## 🙋‍♂️ Author

Kunal Shaw — experiment built for learning and prototyping embryo developmental stage classification with PyTorch.
