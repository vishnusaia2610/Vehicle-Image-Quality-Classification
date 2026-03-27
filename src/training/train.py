import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.vehicle_dataset import VehicleDataset
from src.models.resnet_model import build_model
from src.utils.transforms import get_train_transforms, get_val_transforms
from configs import config


def train():
    train_ds = VehicleDataset(config.DATA_DIR, "Train", get_train_transforms())
    val_ds = VehicleDataset(config.DATA_DIR, "Val", get_val_transforms())

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE)

    model = build_model().to(config.DEVICE)

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)

    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0

        for imgs, labels in tqdm(train_loader):
            imgs, labels = imgs.to(config.DEVICE), labels.to(config.DEVICE)

            outputs = model(imgs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}: Loss {total_loss:.4f}")

    torch.save(model.state_dict(), config.MODEL_PATH)
    print("Model saved!")


if __name__ == "__main__":
    train()