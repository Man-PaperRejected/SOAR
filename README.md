<div align="center">

# SOAR: Semi-Supervised Open-Vocabulary Aerial Object Detection via Dual-Aware Enhanced Prior Denoising

<p>
  <a href="https://man-paperrejected.github.io/SOAR/"><img src="https://img.shields.io/badge/Project-Page-green.svg" alt="Project Page"></a>
  <a href="https://ojs.aaai.org/"><img src="https://img.shields.io/badge/AAAI-2026-blue.svg" alt="AAAI 2026"></a>
  <a href="https://huggingface.co/asdfsczxca/SOAR"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow.svg" alt="Hugging Face Models"></a>
  <a href="https://huggingface.co/datasets/asdfsczxca/SOAR"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-orange.svg" alt="Hugging Face Dataset"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg" alt="PyTorch"></a>
</p>

**Xu Liu<sup>1,2</sup>, Yihong Huang<sup>1,2</sup>, Dan Zhang<sup>1,2</sup>, Lingling Li<sup>1,2*</sup>, Long Sun<sup>1,2</sup>, Licheng Jiao<sup>1,2</sup>**

<sup>1</sup>School of Artificial Intelligence, Xidian University, Xi’an, Shaanxi, China  
<sup>2</sup>The Key Laboratory of Intelligent Perception and Image Understanding of the Ministry of Education, Xi’an, Shaanxi, China  
<sup>*</sup>Corresponding author

**The Fortieth AAAI Conference on Artificial Intelligence (AAAI-26), pp. 7332–7340**

</div>

---

## 📖 Abstract

Open-Vocabulary Object Detection (OVOD) shows promise in remote sensing, yet aerial imagery presents unique challenges: dominant and heterogeneous backgrounds, sparse annotations, limited category semantics, and complex semi-supervised training pipelines. **SOAR** addresses these challenges by explicitly modeling per-scene background tokens to indirectly construct foreground priors, enhancing proposal queries with both prior location and linguistic cues, and reusing the contrastive denoising (CDN) decoder as a **Refiner** to produce pseudo-labels directly—eliminating the need for a separate EMA teacher network. Coupled with offline **Multi-Granular Label (MGL)** expansion and aggregation, SOAR establishes strong open-vocabulary and generalized zero-shot detection performance on both **DIOR** and **DOTA**.

---

## ✨ Key Components

1. **Dynamic Background Representation (DBR)**  
   Splits image features into 3×3 spatial regions to initialize region-specific learnable background tokens via global average pooling with region-exclusive attention masks. Multi-scale foreground prior maps are obtained indirectly by inverting the cosine similarity between image features and background tokens, supervised with Gaussian center responses derived from bounding boxes.
2. **Dual-Aware Query Enhancement (DAQE)**  
   - **Prior-Aware Query Selector (PAQS)**: Identifies local peaks on the foreground prior map and selects proposal queries aligned with likely foreground regions.
   - **Language-Aware Query Enhancer (LAQE)**: Applies bidirectional Image-to-Text (`I2T-Attn`) and Text-to-Image (`T2I-Attn`) cross-attention to infuse selected content queries with semantic language context.
3. **Prior Refinement Based Denoising (Refiner)**  
   Extracts candidate prior boxes from the foreground prior map (Gaussian smoothing → gamma enhancement → Otsu thresholding → noise injection) and reuses the CDN decoder as a Refiner to denoise them into pseudo-labels for semi-supervised Stage-2 training.
4. **Multi-Granular Label Generation (MGL)**  
   Expands raw category names offline into structured hierarchical label groups (*superordinate*, *original*, and *alternative* labels), encodes them with **RemoteCLIP (ViT-L-14)**, and aggregates them into enriched class embeddings.

---

## 📦 Model Zoo & Data (Hugging Face)

All pretrained weights, final checkpoints, prepared split annotations, and MGL embeddings are hosted on Hugging Face:

- **Models**: [`asdfsczxca/SOAR`](https://huggingface.co/asdfsczxca/SOAR)
- **Dataset & Embeddings**: [`asdfsczxca/SOAR` (dataset)](https://huggingface.co/datasets/asdfsczxca/SOAR)

| Asset | File | Description |
| :--- | :--- | :--- |
| DIOR Model | `dior_swint_hbb.pth` | Swin-T, 16 Base + 4 Novel (HBB) |
| DOTA Model | `dota_swint_hbb.pth` | Swin-T, 11 Base + 4 Novel (HBB) |
| DIOR Stage-1 Init | `pretrained/soar_init_from_gdino_swint.pth` | Stage-1 initialization weights for DIOR |
| DOTA Stage-1 Init | `pretrained/soar_s1_aerial_init.pth` | Stage-1 initialization weights for DOTA |
| Swin-T Backbone | `pretrained/swin_tiny_patch4_window7_224.pth` | ImageNet-1K pretrained Swin-T backbone |

### One-Line Download

```bash
# Install dependencies
pip install -r requirements.txt huggingface_hub

# Download checkpoints into work_dirs/soar/pretrained/
huggingface-cli download asdfsczxca/SOAR --local-dir work_dirs/soar/pretrained

# Download prepared annotations & MGL embeddings into work_dirs/soar/data/
huggingface-cli download asdfsczxca/SOAR --repo-type dataset --local-dir work_dirs/soar/data
```

> **Note**: Place the aerial image chips (`train2017/` and `val2017/`) at `/data/Dataset/DOTA_DIOR/DD/` or override the Stage-2 image directory via `SOAR_IMG_PREFIX=/path/to/train2017/`. Also download `RemoteCLIP-ViT-L-14.pt` into `work_dirs/soar/pretrained/` for Stage-2 pseudo-label generation and evaluation.

---

## 🚀 Quick Start (One-Click Training & Evaluation)

All scripts run from the repository root and accept `<dataset>` as `dior` or `dota`. Set `PYTHON=/path/to/python` to target a specific Python interpreter.

### 1. Stage-1 Training (Supervised Base + Full Architecture)

```bash
# DIOR (16 Base + 4 Novel)
bash scripts/train_stage1.sh dior 0,1

# DOTA (11 Base + 4 Novel)
bash scripts/train_stage1.sh dota 0,1
```

Outputs:
- DIOR: `work_dirs/soar/dior_stage1/epoch_18.pth`
- DOTA: `work_dirs/soar/dota_stage1/epoch_12.pth`

### 2. Stage-2 Training (Multi-Round Semi-Supervised)

Automatically chains pseudo-label generation and all Stage-2 training rounds from the Stage-1 checkpoint:

```bash
# DIOR (uses work_dirs/soar/dior_stage1/epoch_18.pth by default)
bash scripts/train_stage2.sh dior

# DOTA (uses work_dirs/soar/dota_stage1/epoch_12.pth by default)
bash scripts/train_stage2.sh dota
```

Or specify a custom Stage-1 checkpoint and GPU list:

```bash
bash scripts/train_stage2.sh <dior|dota> <stage1_ckpt> 0,1
```

### 3. Evaluation (GZSD + ZSD, HBB IoU = 0.5)

```bash
# Evaluate DIOR checkpoint
bash scripts/eval.sh dior work_dirs/soar/pretrained/dior_swint_hbb.pth 0 work_dirs/soar/eval_dior.json

# Evaluate DOTA checkpoint
bash scripts/eval.sh dota work_dirs/soar/pretrained/dota_swint_hbb.pth 0 work_dirs/soar/eval_dota.json
```

---

## 📊 Main Results (HBB, IoU = 0.5)

### DIOR (16 Base + 4 Novel)

| Method | Source | Detector | GZSD mAP | mAP-base | mAP-novel | HM | APO | BC | GTF | WM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ViLD | ICLR21 | Faster R-CNN | 45.7 | 53.8 | 14.2 | 22.4 | 9.1 | 11.8 | 26.7 | 9.1 |
| OV-DETR | ECCV22 | Deformable DETR | 54.0 | 62.6 | 19.9 | 30.2 | 29.1 | 19.7 | 25.6 | 5.2 |
| Detic | ECCV22 | CenterNet2 | 36.9 | 45.3 | 3.5 | 6.5 | 0.7 | 2.2 | 11.2 | 0.0 |
| GroundingDINO | ECCV24 | DINO | 57.3 | 70.8 | 3.2 | 6.2 | 0.3 | 3.3 | 9.1 | 0.2 |
| GLIP | CVPR22 | GLIP | 56.0 | 69.1 | 3.6 | 6.9 | 0.0 | 2.4 | 9.1 | 3.0 |
| BARON | CVPR23 | Faster R-CNN | 50.6 | 59.8 | 15.3 | 24.4 | 14.1 | 16.6 | 30.4 | 0.1 |
| YOLO-World | CVPR24 | YOLOv8-M | 57.7 | 70.2 | 8.0 | 14.4 | 0.0 | 19.8 | 12.2 | 0.0 |
| CastDet | ECCV24 | Faster R-CNN | 61.6 | 65.7 | **45.2** | 53.6 | 45.4 | **78.2** | 41.3 | 15.9 |
| **SOAR** | **AAAI26** | **DINO** | **68.5** | **74.3** | 44.9 | **55.9** | **49.8** | 70.2 | **42.1** | **17.5** |

*Short names in ZSD columns: `APO` = Airport, `BC` = Basketball-Court, `GTF` = Ground-Track-Field, `WM` = Wind Mill.*

### DOTA (11 Base + 4 Novel)

| Method | Source | GZSD Base | GZSD Novel | GZSD HM | ZSD mAP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| RRFS | CVPR22 | 47.1 | 2.2 | 4.2 | 2.9 |
| ContrastZSD | TPAMI22 | 41.6 | 2.8 | 5.2 | 6.0 |
| DescReg | AAAI24 | 68.7 | 4.7 | 8.8 | 8.5 |
| GroundingDINO | ECCV24 | 66.0 | 5.8 | 10.6 | 7.9 |
| CastDet | ECCV24 | 60.3 | 29.2 | 39.3 | 29.2 |
| **SOAR** | **AAAI26** | **74.5** | **29.5** | **42.3** | **30.1** |

---

## 📁 Repository Structure

```text
SOAR/
├── configs/
│   ├── _base_/
│   │   ├── swin_t_soar_model.py
│   │   ├── dior_data.py
│   │   ├── dota_data.py
│   │   └── runtime.py
│   ├── soar_swint_dior_stage1.py
│   ├── soar_swint_dior_stage2.py
│   ├── soar_swint_dota_stage1.py
│   └── soar_swint_dota_stage2.py
├── scripts/
│   ├── train_stage1.sh        # One-click Stage-1 training
│   ├── train_stage2.sh        # One-click Stage-2 multi-round training
│   ├── eval.sh                # One-click GZSD + ZSD evaluation
│   ├── run_exp.sh
│   └── run_stage2_iter.sh
├── resources/
│   ├── dior_pseudo_schedule.json
│   ├── dota_pseudo_schedule.json
│   ├── mgl_dior_llm_v2.json
│   ├── mgl_dota_15.json
│   ├── mgl_dota_llm_v2.json
│   ├── multigranular_labels.json
│   └── aerial_bg_prompts.json
├── soar/                      # Detector, head, DBR prior, DAQE, refiner, metrics
└── tools/                     # Training, data prep, MGL embedding, pseudo-label, eval
```

---

## 📝 Citation

If you find this work useful for your research, please consider citing:

```bibtex
@inproceedings{liu2026soar,
  title     = {SOAR: Semi-Supervised Open-Vocabulary Aerial Object Detection via Dual-Aware Enhanced Prior Denoising},
  author    = {Liu, Xu and Huang, Yihong and Zhang, Dan and Li, Lingling and Sun, Long and Jiao, Licheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  pages     = {7332--7340},
  year      = {2026}
}
```

