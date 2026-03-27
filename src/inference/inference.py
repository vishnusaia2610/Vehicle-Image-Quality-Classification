import os
import json
import torch
from PIL import Image

from src.models.resnet_model import build_model
from src.utils.transforms import get_val_transforms
from src.utils.thresholding import get_status
from configs import config


def is_image_file(filename):
    return filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))


def load_model():
    model = build_model()
    model.load_state_dict(torch.load(config.MODEL_PATH, map_location=config.DEVICE))
    model.to(config.DEVICE)
    model.eval()
    return model


def predict(model, image_path, transform, threshold=None):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(config.DEVICE)

    with torch.no_grad():
        logits = model(image)
        probs = torch.sigmoid(logits)[0].cpu().numpy()

    blur, low = probs
    status = get_status(blur, low, threshold=threshold)
    return float(blur), float(low), status


def run_inference(input_dirs, output_file="outputs/results.json", threshold=None):
    model = load_model()
    transform = get_val_transforms()
    results = []

    if isinstance(input_dirs, str):
        input_dirs = [input_dirs]

    for input_dir in input_dirs:
        for img_name in os.listdir(input_dir):
            if not is_image_file(img_name):
                continue  # skip .DS_Store or other junk
            path = os.path.join(input_dir, img_name)
            blur, low, status = predict(model, path, transform, threshold=threshold)

            results.append({
                "image": img_name,
                "folder": os.path.basename(input_dir),
                "blur_conf": blur,
                "low_light_conf": low,
                "status": status
            })

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Inference complete! Results saved to {output_file}")


if __name__ == "__main__":
    val_dirs = [
        "/media/vishnu/Backup/Personal/vehicle-image-quality-classification/data/Blur/Val/blur_images",
        "/media/vishnu/Backup/Personal/vehicle-image-quality-classification/data/Blur/Val/good_images",
        "/media/vishnu/Backup/Personal/vehicle-image-quality-classification/data/Low_Light/Val/low_light_images",
        "/media/vishnu/Backup/Personal/vehicle-image-quality-classification/data/Low_Light/Val/good_images",
    ]
    run_inference(val_dirs, output_file="outputs/results.json", threshold=config.THRESHOLD)