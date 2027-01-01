# Conveyor Belt Damage Detection

Real-time defect detection system for conveyor belt maintenance using **YOLOv8** and **computer vision heuristics**.

> **Use Case**: Industrial predictive maintenance — automatically flag `scratch` and `edge_damage` defects from surveillance cameras operating 24/7.

![Detection Sample](docs/sample_detection_1.jpg)

## Problem

Conveyor belts in manufacturing plants suffer wear and tear. Manual inspection is:
- **Time-consuming**: Workers must visually scan kilometers of belt
- **Error-prone**: Defects missed during night shifts or low-contrast conditions  
- **Reactive**: Damage found too late, causing downtime

**Goal**: Build an automated system that flags defects in real-time from existing camera feeds.

## Challenge

The training data provides **no ground-truth damage labels** — only belt ROI (Region of Interest) polygon annotations. This means we cannot directly train a supervised model.

**Solution**: Generate pseudo-labels using computer vision heuristics, then train YOLOv8 on synthetic annotations.

## Dataset

- **Source**: Industrial conveyor belt surveillance footage (359 raw images: 306 train / 53 validation after splitting)
- **Resolution**: 3840×2160 (4K)
- **Conditions**: Day and night captures with varying lighting
- **Annotations**: Belt ROI polygons provided; damage labels generated via CV heuristics
- **Classes**: `scratch` (surface marks), `edge_damage` (belt edge tears/gouges)

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA PIPELINE                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Raw Images (3840×2160)    Belt ROI Polygons                   │
│         │                          │                            │
│         └──────────┬───────────────┘                            │
│                    ▼                                            │
│         ┌─────────────────────┐                                 │
│         │  Pseudo-Label Gen   │  CV heuristics:                 │
│         │  (prepare_data.py)  │  • Gradient magnitude analysis  │
│         │                     │  • Dark-region detection        │
│         │                     │  • Morphological filtering      │
│         └──────────┬──────────┘                                 │
│                    ▼                                            │
│         ┌─────────────────────┐                                 │
│         │  YOLOv8 Training    │  • Configurable input size      │
│         │  (train.py)         │  • Cosine LR + early stopping   │
│         │                     │  • Mosaic + Mixup augmentation  │
│         └──────────┬──────────┘                                 │
│                    ▼                                            │
│         ┌─────────────────────┐                                 │
│         │  Inference          │  Real-time detection:           │
│         │  (pipeline.py)      │  • YOLOv8 forward pass          │
│         │                     │  • Belt ROI filtering           │
│         │                     │  • NMS + confidence threshold   │
│         └─────────────────────┘                                 │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Validation Results

Metrics below are computed with `evaluate.py` on the held-out 53-image validation split (53 of 359 raw images; 306 train / 53 val) using the corrected pseudo-label dataset. `evaluate.py` performs class-agnostic greedy bounding-box matching across IoU thresholds 0.50–0.95 (step 0.05) and reports macro-averaged F1.

| Metric | Value |
|--------|-------|
| **mF1@0.5-0.95** | **0.3112** |
| F1 @ IoU=0.50 (deployment threshold) | 0.5025 |
| Precision @ IoU=0.50 | 0.8427 |
| Recall @ IoU=0.50 | 0.3580 |
| Validation Images | 53 |
| Ground-Truth Boxes | 419 |
| Total Predictions | 178 |

> **Historical baseline:** The original pre-fix model and pseudo-label split scored **0.677** F1 @ IoU=0.50 on the same 53-image validation split (mF1@0.5–0.95 = 0.5156, 152 GT boxes, 111 predictions). Those labels were affected by the polygon-scaling bug, so that score is superseded by the corrected results above and is reproducible only from the earlier commit history, not from the current `evaluate.py` run.

### Per-Threshold Performance

| IoU Threshold | F1 | Precision | Recall |
|---------------|-----|-----------|--------|
| 0.50 | 0.5025 | 0.8427 | 0.3580 |
| 0.55 | 0.4925 | 0.8258 | 0.3508 |
| 0.60 | 0.4858 | 0.8146 | 0.3461 |
| 0.65 | 0.4556 | 0.7640 | 0.3246 |
| 0.70 | 0.4188 | 0.7022 | 0.2983 |
| 0.75 | 0.3250 | 0.5449 | 0.2315 |
| 0.80 | 0.2211 | 0.3708 | 0.1575 |
| 0.85 | 0.1240 | 0.2079 | 0.0883 |
| 0.90 | 0.0670 | 0.1124 | 0.0477 |
| 0.95 | 0.0201 | 0.0337 | 0.0143 |

### Interpreting the Metrics

> **For this use case, IoU=0.50 is the deployment threshold.** The goal is to alert a human inspector about potential defects — tight pixel-perfect localization (IoU=0.90+) is not required. At the practical threshold of 0.50, the system achieves **F1=0.50** with **84% precision** and **36% recall**.
>
> The 84% precision is measured against CV-generated pseudo-labels using class-agnostic bounding-box matching; it does **not** mean that 84% of flagged regions are confirmed real damage. Precision here reflects agreement with noisy heuristic annotations, not verified ground truth, and every alert still requires human inspection.
> 
> The mF1@0.5-0.95 metric (0.31) averages across all thresholds including strict ones. The drop at higher IoU thresholds reflects the difficulty of precise bounding box localization with noisy CV-generated pseudo-labels, not a failure mode relevant to deployment.
>
> The bundled `model_weights/best.pt` was retrained as YOLOv8n at 320px for 12 epochs after fixing the polygon-scaling bug; higher-resolution/full-epoch training via `train.py` is expected to improve these results further.

## Technical Highlights

### 1. Pseudo-Label Generation
Since no damage annotations exist, I developed a CV pipeline to synthesize training data:

```python
# Scratch Detection: local standard deviation anomaly detection
local_std = np.sqrt(cv2.blur(enhanced**2, (31,31)) - cv2.blur(enhanced, (31,31))**2)
anomaly_mask = local_std > (mean + 2.5 * std)

# Edge Damage: Gradient + dark region analysis
sobel_x = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
dark_mask = img < percentile(edge_band, 4%)
```

### 2. Resolution Handling
Training and inference resolutions are configurable. `pipeline.py` and `evaluate.py` automatically read the training image size from the checkpoint metadata, and can be overridden with `--imgsz`:

```bash
python pipeline.py --image_dir path/to/images --output_dir results/ --imgsz 640
```

### 3. Confidence Threshold Selection
The default confidence threshold is `0.30` across `pipeline.py` and `evaluate.py`:

```bash
python evaluate.py --model model_weights/best.pt --data_yaml data.yaml --split val --conf 0.30
```

## Project Structure

```
belt_damage_detection/
├── prepare_data.py          # Pseudo-label generation + train/val split
├── train.py                 # YOLOv8 training with custom augmentations
├── pipeline.py              # Inference with optional TTA + belt ROI filtering
├── evaluate.py              # mF1@0.5-0.95 metric computation
├── data.yaml                # YOLO dataset configuration
├── LICENSE                  # MIT License
├── model_weights/
│   └── best.pt              # Trained model (5.9MB)
├── outputs/                 # 359 annotated raw images + JSON detections
├── dataset_v2/              # Prepared YOLO dataset
├── training_data/           # Raw images + belt ROI labels
└── docs/                    # Sample images for documentation
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run inference on new images
python pipeline.py --image_dir path/to/images --output_dir results/

# Evaluate the model on the validation split
python evaluate.py --model model_weights/best.pt --data_yaml data.yaml --split val

# Or reproduce training
python prepare_data.py
python train.py
```

## Tech Stack

- **Model**: YOLOv8n (Ultralytics; configurable via `train.py`)
- **Framework**: PyTorch
- **Computer Vision**: OpenCV (CLAHE, Sobel, morphological ops)
- **Evaluation**: Custom mF1@0.5-0.95 implementation

## Key Learnings

1. **Semi-supervised approach works**: CV heuristics can generate useful pseudo-labels when ground truth is unavailable
2. **Deployment threshold ≠ evaluation metric**: mF1@0.5-0.95 is a research benchmark; real systems use a single operating point (0.50 for this use case)
3. **Augmentation is critical**: Day/night variation requires strong color/brightness jittering

## Future Improvements

- [ ] Add temporal analysis (consecutive frame consistency)
- [ ] Implement active learning for label refinement
- [ ] Deploy as REST API for real-time monitoring
- [ ] Add defect severity classification
- [ ] Collect ground-truth damage annotations for supervised training

---
