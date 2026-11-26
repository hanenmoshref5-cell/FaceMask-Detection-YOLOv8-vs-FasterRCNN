# Face Mask Detection: A Comparative Study of YOLOv8 and Faster R-CNN

**Course:** Neural Networks Laboratory — Final Project
**Instructor:** ENG. Basel Kheshfeh
**Academic Year:** 2025-2026
**Section:** 1
**Student:** Hanin Mushref (202211080)

---

## 1. Objective

This project builds and compares two object detection models — **YOLOv8n** (single-stage, real-time)
and **Faster R-CNN with a ResNet50-FPN backbone** (two-stage, accuracy-oriented) — on the same task:
detecting faces in images and classifying their mask status into three classes:

- `with_mask`
- `without_mask`
- `mask_weared_incorrect`

Both models are trained and evaluated on the identical dataset split, so their quality (mAP, precision,
recall) and efficiency (inference time, FPS, training time) can be compared fairly. The goal is to
determine which model is more suitable for an automated mask-compliance screening system.

---

## 2. Dataset

- **Name:** Face Mask Detection
- **Source:** Kaggle — https://www.kaggle.com/datasets/andrewmvd/face-mask-detection
- **License:** Public / CC0-style Kaggle dataset
- **Content:** 853 images with Pascal VOC XML annotations (one `.xml` file per image), 3 classes as
  listed above.
- **Note:** the raw dataset is **not** pre-split and **not** in YOLO/COCO format. The notebook downloads
  it automatically (via `kagglehub`) and converts it into both formats on first run — no manual download
  or folder setup is required.

---

## 3. Environment

- **Platform used:** Google Colab (GPU runtime — NVIDIA T4)
- **Python:** 3.12 (Colab default)
- **Key libraries:** see `requirements.txt` for the full list with versions.
- **Hardware notes:** training was run with a GPU (`device=0`). If no GPU is available, the notebook
  falls back to CPU automatically but training will take significantly longer (hours instead of
  minutes).

---

## 4. Project Files

| File | Description |
|---|---|
| `FaceMask_YOLO_vs_FasterRCNN (4).ipynb` | Main self-contained notebook: dataset download/conversion, exploration, training, evaluation, comparison, and real-world testing for both models. |
| `README.md` | This file. |
| `requirements.txt` | Python dependencies with versions. |
| `yolov8n.pt` | Base YOLOv8n checkpoint (downloaded by `ultralytics` before fine-tuning). |
| `yolo26n.pt` | Base YOLO checkpoint used for comparison/experimentation. |
| `frcnn_predictions.json` | Faster R-CNN predictions (COCO format) produced during evaluation. |

> **Note:** the fine-tuned weight files (`yolov8n_facemask_best.pt`, `fasterrcnn_facemask.pth`) and the `data/real_world_samples/` folder are generated locally when the notebook's training/testing cells are run — they are not included in this repository.

---

## 5. How to Run

### 5.1 Setup

1. Open `FaceMask_YOLO_vs_FasterRCNN (4).ipynb` in Google Colab.
2. Enable GPU: `Runtime → Change runtime type → Hardware accelerator → GPU`.
3. Run the first cell to install dependencies:
   ```
   !pip install -r requirements.txt -q
   ```
   (or install the packages listed in `requirements.txt` individually if not using the file directly).

### 5.2 Dataset preparation (automatic)

Run the data-download cell near the top of the notebook. It will:
- Download the dataset from Kaggle via `kagglehub` (no manual Kaggle login/API key needed in Colab).
- Convert the Pascal VOC XML annotations into YOLO-format labels + a `data.yaml`, and into COCO-format
  JSON annotations.
- Create a reproducible 70/15/15 train/valid/test split.

Output folders created automatically:
- `./data/facemask_yolo/{train,valid,test}/{images,labels}` + `data.yaml`
- `./data/facemask_coco/{train,test}/_annotations.coco.json`

### 5.3 Training (optional — can be skipped using saved weights)

- **YOLOv8:** run the training cell in Section 6. Weights are saved to
  `runs_facemask/yolov8n_facemask/weights/best.pt`.
- **Faster R-CNN:** run the training loop cell in Section 7. Weights are saved to
  `fasterrcnn_facemask.pth` in the working directory.

### 5.4 Inference from saved weights (no retraining required)

Both sections include an **optional reload cell** that loads the trained weights directly instead of
retraining:
- YOLOv8: loads from `./runs_facemask/yolov8n_facemask/weights/best.pt` (edit the path if your run
  folder name differs).
- Faster R-CNN: loads from `./fasterrcnn_facemask.pth` via `load_state_dict`.

Run the model-definition cell first (so `frcnn_model`/`device` exist), then the reload cell, then skip
straight to the evaluation cells — full retraining is not required to reproduce the reported results.

### 5.5 Evaluation and comparison

Run the evaluation cells for each model (YOLO `.val()`, Faster R-CNN `COCOeval`), then the comparison
cell that builds the side-by-side metrics table (mAP50-95, mAP50, precision, recall, inference
time/FPS, training time).

### 5.6 Real-world testing

Upload a few new, previously unused images into `./data/real_world_samples/` (a helper cell using
`google.colab.files.upload()` is provided), then run the real-world testing cell to see both models'
predictions side by side on the same unseen images.

---

## 6. Where the Saved Weights Are

| Model | Path |
|---|---|
| YOLOv8 | `runs_facemask/yolov8n_facemask/weights/best.pt` (also copied to `yolov8n_facemask_best.pt` in the archive root) |
| Faster R-CNN | `fasterrcnn_facemask.pth` |

---

## 7. References

- Redmon, J. et al. — YOLO original paper; Ultralytics YOLOv8 documentation.
- Ren, S. et al. — "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks."
- Face Mask Detection dataset (Kaggle): https://www.kaggle.com/datasets/andrewmvd/face-mask-detection
- Ultralytics YOLOv8: https://docs.ultralytics.com
- torchvision detection models: https://pytorch.org/vision/stable/models.html#object-detection
- AI assistance: Claude (Anthropic) was used to help adapt the notebook structure, debug environment
  issues, and draft documentation. All code, experiments, and results were run and verified by the
  authors.
