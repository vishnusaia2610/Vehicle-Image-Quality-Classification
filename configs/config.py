import torch

DATA_DIR = "/media/vishnu/Backup/Personal/vehicle-image-quality-classification/data"

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4

THRESHOLD = 0.7

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "/media/vishnu/Backup/Personal/vehicle-image-quality-classification/weights/model.pth"