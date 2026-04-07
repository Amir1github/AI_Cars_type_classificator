import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models

from pipeline_common import (
    DEFAULT_MAX_PER_CLASS,
    build_transform,
    select_capped_files_by_class,
)


DATA_DIR = "types"
BATCH_SIZE = 4
EPOCHS = 10
IMG_SIZE = 224
NUM_CLASSES = 4
MODEL_PATH = "car_type_model.pth"


def choose_device(use_gpu: bool) -> torch.device:
    if use_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if use_gpu and not torch.cuda.is_available():
        print("GPU requested, but CUDA is unavailable. Falling back to CPU.")
    return torch.device("cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true", help="Train on CUDA GPU if available")
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=DEFAULT_MAX_PER_CLASS,
        help="Max images per class for training",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    args = parser.parse_args()

    transform = build_transform(IMG_SIZE, train_mode=True)
    dataset = datasets.ImageFolder(DATA_DIR, transform=transform)

    selection = select_capped_files_by_class(DATA_DIR, max_per_class=args.max_per_class, seed=args.seed)
    print(f"Max per class: {selection.max_per_class}")
    for cls in sorted(selection.total_images_per_class):
        print(
            f"Class {cls}: images {selection.selected_images_per_class[cls]} of {selection.total_images_per_class[cls]}, "
            f"unique objects {selection.selected_unique_per_class[cls]} of {selection.total_unique_per_class[cls]}"
        )

    selected_file_set = {
        os.path.normcase(os.path.normpath(path))
        for path in selection.selected_files
    }
    selected_indices = [
        idx for idx, (path, _) in enumerate(dataset.samples)
        if os.path.normcase(os.path.normpath(os.path.abspath(path))) in selected_file_set
    ]

    train_dataset = Subset(dataset, selected_indices)
    loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)

    device = choose_device(args.gpu)
    print(f"Device: {device}")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(EPOCHS):
        total_loss = 0.0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch + 1}/{EPOCHS}, avg loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
