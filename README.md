# Leukemia Detection: End-to-End Deep Learning Pipeline

## Overview
A CNN-based leukemia subtype classification system using ResNet50 for image feature
extraction, SVM for hybrid classification, Grad-CAM for explainability, and support
for multi-modal fusion with flow cytometry data.

## Project Structure
```
leukemia_dl/
├── configs/           # YAML configuration files
├── data/
│   ├── raw/           # Original blood smear images
│   ├── processed/     # Resized, normalized images
│   └── augmented/     # Augmented training images
├── src/
│   ├── data/          # Dataset loaders and preprocessing
│   ├── models/        # CNN, SVM, and fusion model definitions
│   ├── training/      # Training loops and callbacks
│   ├── explainability/# Grad-CAM implementation
│   ├── evaluation/    # Metrics, reports, confusion matrices
│   └── deployment/    # Flask API for inference
├── results/
│   ├── checkpoints/   # Saved model weights
│   ├── plots/         # Training curves, Grad-CAM heatmaps
│   └── reports/       # Classification reports
├── tests/             # Unit tests
└── notebooks/         # Jupyter exploration notebooks
```

## Leukemia Subtypes Classified
- ALL  – Acute Lymphoblastic Leukemia
- AML  – Acute Myeloid Leukemia
- CLL  – Chronic Lymphocytic Leukemia
- CML  – Chronic Myeloid Leukemia
- Normal – Healthy blood cells

## Pipeline Stages
1. Data collection, EDA, and stratified splitting
2. Preprocessing and augmentation (albumentations)
3. CNN feature extractor (ResNet50 pretrained on ImageNet)
4. SVM classifier on CNN features (hybrid approach)
5. Multi-modal fusion with flow cytometry data
6. Grad-CAM visual explainability
7. Evaluation: accuracy, AUC-ROC, F1-macro, confusion matrix
8. Deployment: REST API + CLI inference

## Setup
```bash
pip install -r requirements.txt
python src/training/train.py --config configs/train_config.yaml
python src/deployment/app.py
```
