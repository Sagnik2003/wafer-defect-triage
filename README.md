# Wafer-Map Defect Pattern Classification on WM-811K (CNN vs ViT)

After electrical wafer sort, every die on a wafer is marked pass or fail. The spatial pattern of the failing dies points to the process step that went wrong. An edge ring suggests edge-bead removal or edge etch. A scratch suggests CMP or wafer handling. A centre blob suggests deposition or CMP pressure non-uniformity.

This project classifies those patterns on the public **WM-811K** dataset (811,457 real wafer maps; Wu et al., *IEEE Trans. Semiconductor Manufacturing*, 2015). It compares a compact residual **CNN** with a small **Vision Transformer**, both trained from scratch in PyTorch. Everything is in a single notebook: [`wafer_defect_classification.ipynb`](wafer_defect_classification.ipynb).

## Results (held-out test set, split by lot)

| Model | Params | Accuracy | Macro-F1 | Defect detection recall | False-alarm rate on `none` |
|---|---|---|---|---|---|
| **CNN** | 2.80M | **97.9%** | **0.890** | **95.9%** | **1.1%** |
| ViT | 2.71M | 96.3% | 0.822 | 93.9% | 2.2% |
| CNN, random split (leaky) | 2.80M | 98.1% | 0.902 | 95.5% | 0.8% |

- **Defect detection recall:** the share of defective wafers predicted as any defect class rather than `none`.
- **False-alarm rate:** the share of clean wafers that were flagged as defective.
- **Why macro-F1:** 85% of labels are `none`, so plain accuracy looks good even for a weak model. Macro-F1 weights all nine classes equally.

![Confusion matrices](figures/07_confusion_matrices.png)

### Why the ViT lost
The ViT was trained from scratch on only about 18k defect wafers. Unlike a CNN, it doesn't assume that nearby pixels belong together or that a pattern means the same thing wherever it appears, so it has to learn both from data. With this little data it overfit: validation loss stopped improving by epoch 19, while the CNN was still improving at epoch 29.

The 8×8 patches also blur thin, local defects into a handful of tokens. The biggest gap is on Scratch (F1 0.46 vs 0.81). The ViT does better on Near-full, a defect that covers the whole wafer, where global attention helps.

![Per-class F1](figures/08_per_class_f1.png)

### Leakage: why the split is by lot
Wafers from the same lot share process conditions, so their maps look alike. With a random split, the same lot appears in both train and test, and test scores come out higher than they would on new lots: macro-F1 0.902 vs 0.890 with a lot split. All headline numbers above use the honest lot split.

### Model attention (Grad-CAM)
Grad-CAM on the CNN's last conv block shows where it looks for each pattern. For Edge-Ring it attends to the wafer rim, for Loc to the failing cluster, and for Scratch to the region around the scratch line. For Donut it attends to the empty centre, the part that separates a donut from a full-wafer failure.

![Grad-CAM](figures/09_gradcam.png)

## Method

| | |
|---|---|
| **Task** | 9 classes: `Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Near-full`, `Random`, `Scratch`, `none` (172,950 labeled wafers) |
| **Input** | Wafer maps come in 632 different sizes, from 6×3 to 300×205. Each is resized to 64×64: max-pooling when shrinking, so thin scratches survive, and nearest-neighbour when enlarging. It is encoded as 2 channels: on-wafer and failing die |
| **Split** | 70/15/15 by `lotName` (`GroupShuffleSplit`), so no lot appears in more than one split |
| **Imbalance** | `WeightedRandomSampler` with class probability ∝ √count, plus label smoothing 0.05 |
| **Augmentation** | Random 90° rotation and flip; a wafer pattern's class doesn't change with orientation |
| **CNN** | ResNet-style, 4 stages (32/64/128/256 channels), global average pooling, dropout |
| **ViT** | `timm` VisionTransformer, patch 8, dim 192, depth 6, 3 heads, drop-path 0.1 |
| **Training** | AdamW + OneCycleLR; the checkpoint with the best validation macro-F1 is kept |

The notebook also includes:
- EDA: class balance, mean failure map per class, yield loss by pattern.
- Training curves.
- t-SNE of the learned embeddings.
- A gallery of misclassified wafers.
- Inference on the 638,507 unlabeled wafers, about 61 s on one GPU.

## Run it

1. **Get the data.** Download `LSWMD.pkl` from [Kaggle: WM-811K wafer map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) and put it at `data/raw/LSWMD.pkl`. The data is not included in this repo.
2. **Install:**
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # GPU build
   pip install -r requirements.txt
   ```
3. **Run** `wafer_defect_classification.ipynb` from top to bottom.
   - The first cell sets `CUDA_VISIBLE_DEVICES`. Use `"0"` on a single-GPU machine.
   - Preprocessed arrays are cached in `data/processed/`, so later runs skip the resize step.
   - Model weights are written to `checkpoints/`. Trained weights are included, so you can load them with `torch.load` instead of retraining.

`LSWMD.pkl` is a Python 2 pickle. Before loading it, the notebook scans the pickle opcodes to check that it only references pandas, numpy and builtins. It then loads the file with pandas' compatibility unpickler.

## Repo layout
```
wafer_defect_classification.ipynb   # the full project, with outputs
figures/                            # all plots saved by the notebook, plus results.csv
requirements.txt
data/          (not tracked)        # raw pickle and preprocessed caches
checkpoints/                        # trained weights (CNN, ViT, leaky CNN), ~11 MB each
```

## Reference
M.-J. Wu, J.-S. R. Jang, J.-L. Chen, "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets," *IEEE Transactions on Semiconductor Manufacturing*, 28(1), 2015.
