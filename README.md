# Vehicle Image Quality Classification

## Repository Structure

- `configs/` - configuration utilities
- `data/` - dataset folders (`Blur`, `Low_Light`, `Train`, `Val`)
- `src/` - source code
  - `datasets/vehicle_dataset.py` - data loading
  - `models/resnet_model.py` - model architecture
  - `training/train.py` - training loop
  - `inference/inference.py` - inference pipeline
  - `evaluation/evaluate_model.py` - eval metrics
  - `utils/` - supporting tools (latency, thresholding, transforms)
- `weights/` - trained model weights (`model.pth`)
- `outputs/` - evaluation outputs

## Environment Setup

### 1. Clone repository

```bash
git clone https://github.com/vishnusaia2610/Vehicle-Image-Quality-Classification.git vehicle-image-quality-classification
cd vehicle-image-quality-classification
```

### 2. Create and activate Python virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```


## Training (optional)

Use this only if you want to train from scratch.

```bash
python src.training.train
```

## Inference

1. Ensure model weights are available at `weights/model.pth`.
2. Prepare images in a folder structure matching the dataset loader or call the inference script directly.

Example:

```bash
python src.inference.inference
```

## Evaluation

```bash
python src.evaluation.evaluation
```

## Notes

- Update paths in config.py and inference.py if project root differs.

