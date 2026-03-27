import os
import torch
from PIL import Image

def is_image_file(filename):
    return filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))


class VehicleDataset(torch.utils.data.Dataset):
    def __init__(self, root, split="Train", transform=None):
        self.samples = []
        self.transform = transform

        # Blur
        blur_path = os.path.join(root, "Blur", split)

        for img in os.listdir(os.path.join(blur_path, "blur_images")):
            if is_image_file(img):
                self.samples.append((os.path.join(blur_path, "blur_images", img), [1, 0]))

        for img in os.listdir(os.path.join(blur_path, "good_images")):
            if is_image_file(img):
                self.samples.append((os.path.join(blur_path, "good_images", img), [0, 0]))

        # Low Light
        low_path = os.path.join(root, "Low_Light", split)

        for img in os.listdir(os.path.join(low_path, "low_light_images")):
            if is_image_file(img):
                self.samples.append((os.path.join(low_path, "low_light_images", img), [0, 1]))

        for img in os.listdir(os.path.join(low_path, "good_images")):
            if is_image_file(img):
                self.samples.append((os.path.join(low_path, "good_images", img), [0, 0]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        image = Image.open(path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(label, dtype=torch.float32)

        return image, label