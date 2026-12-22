# Starter code for Part 1 of the Small Data Solutions Project
#

# Set up image data for train and test

from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from TestModel import evaluate_model, test_model
from TrainModel import get_device, train_model

# use this mean and sd from torchvision transform documentation
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DATA_DIR = SCRIPT_DIR / "imagedata-50"
MODEL_PATH = SCRIPT_DIR / "vgg16_travel_model.pth"

SEED = 42
batch_size = 10
num_workers = 0
num_epochs = 5
learning_rate = 0.001


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def inspect_image_datasets(data_dir=DATA_DIR):
    """Count images, detect corrupt files, and record image dimensions."""
    rows = []
    corrupt_files = []
    widths = []
    heights = []

    for split in ("train", "val", "test"):
        split_dir = data_dir / split
        if not split_dir.exists():
            raise FileNotFoundError("Missing dataset split: {}".format(split_dir))
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            image_paths = [
                p for p in class_dir.iterdir() if p.is_file() and not p.name.startswith(".")
            ]
            valid_count = 0
            for image_path in image_paths:
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                    with Image.open(image_path) as image:
                        width, height = image.size
                    widths.append(width)
                    heights.append(height)
                    valid_count += 1
                except Exception as exc:
                    corrupt_files.append({"file": str(image_path), "error": str(exc)})
            rows.append(
                {
                    "split": split,
                    "class_name": class_dir.name,
                    "image_count": valid_count,
                    "corrupt_count": len(image_paths) - valid_count,
                }
            )

    summary = pd.DataFrame(rows)
    totals = (
        summary.groupby("split", as_index=False)["image_count"]
        .sum()
        .rename(columns={"image_count": "split_total"})
    )
    summary = summary.merge(totals, on="split")
    summary["dataset_total"] = int(summary["image_count"].sum())
    summary["min_width"] = min(widths) if widths else None
    summary["max_width"] = max(widths) if widths else None
    summary["min_height"] = min(heights) if heights else None
    summary["max_height"] = max(heights) if heights else None
    summary["corrupt_files_total"] = len(corrupt_files)
    return summary, corrupt_files


# Set up Transforms (train, val, and test)
train_transform = transforms.Compose(
    [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
)

val_transform = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
)

test_transform = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
)


def build_datasets_and_loaders(data_dir=DATA_DIR):
    train_dataset = datasets.ImageFolder(data_dir / "train", transform=train_transform)
    valid_dataset = datasets.ImageFolder(data_dir / "val", transform=val_transform)
    test_dataset = datasets.ImageFolder(data_dir / "test", transform=test_transform)

    if not (
        train_dataset.class_to_idx
        == valid_dataset.class_to_idx
        == test_dataset.class_to_idx
    ):
        raise ValueError("Train, validation, and test class mappings do not match.")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    class_names = train_dataset.classes
    return (
        train_dataset,
        valid_dataset,
        test_dataset,
        train_loader,
        valid_loader,
        test_loader,
        class_names,
    )


def build_vgg16_model(num_classes):
    """Load ImageNet VGG16, freeze existing layers, and replace the final classifier."""
    weights = models.VGG16_Weights.DEFAULT
    model = models.vgg16(weights=weights)

    # Freeze every pretrained layer so only the new classifier head is trained.
    for param in model.parameters():
        param.requires_grad = False

    in_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(in_features, num_classes)
    return model


def save_model(model, class_to_idx, class_names):
    checkpoint = {
        "state_dict": model.state_dict(),
        "class_to_idx": class_to_idx,
        "class_names": class_names,
        "architecture": "vgg16",
        "num_classes": len(class_names),
        "mean": mean,
        "std": std,
        "input_size": 224,
    }
    torch.save(checkpoint, MODEL_PATH)


def find_new_image_dir():
    candidates = [
        SCRIPT_DIR / "new",
        SCRIPT_DIR / "imagedata-50" / "new",
        PROJECT_ROOT / "new",
        PROJECT_ROOT / "starter_code" / "new",
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None


def predict_image_directory(model, image_dir, class_names, transform=test_transform):
    """Run inference on every image in a directory and return prediction rows."""
    device = get_device()
    model = model.to(device)
    model.eval()

    image_dir = Path(image_dir)
    image_paths = sorted(
        [
            path
            for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]
    )
    rows = []
    with torch.no_grad():
        for image_path in image_paths:
            try:
                with Image.open(image_path) as image:
                    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            except Exception as exc:
                rows.append(
                    {
                        "filename": image_path.name,
                        "predicted_class": "",
                        "confidence": "",
                        "error": str(exc),
                    }
                )
                continue
            logits = model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
            confidence, pred_idx = torch.max(probabilities, dim=0)
            rows.append(
                {
                    "filename": image_path.name,
                    "predicted_class": class_names[int(pred_idx)],
                    "confidence": float(confidence),
                    "error": "",
                }
            )
    return rows


def main():
    set_seed()
    device = get_device()
    print("Using device:", device)

    summary, corrupt_files = inspect_image_datasets()
    print(summary.to_string(index=False))
    if corrupt_files:
        print("Skipped {} corrupted images during inspection.".format(len(corrupt_files)))

    (
        train_dataset,
        valid_dataset,
        test_dataset,
        train_loader,
        valid_loader,
        test_loader,
        class_names,
    ) = build_datasets_and_loaders()
    print("Class mapping:", train_dataset.class_to_idx)

    model = build_vgg16_model(num_classes=len(class_names))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
    train_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

    trained_model = train_model(
        model,
        criterion,
        optimizer,
        train_lr_scheduler,
        train_loader,
        valid_loader,
        num_epochs=num_epochs,
    )

    # Reuse the provided visual tester, then compute the required metrics.
    test_model(test_loader, trained_model, class_names)
    test_metrics = evaluate_model(test_loader, trained_model, class_names)
    train_metrics = evaluate_model(train_loader, trained_model, class_names)
    val_metrics = evaluate_model(valid_loader, trained_model, class_names)

    print(
        "Train accuracy: {:.4f}  Validation accuracy: {:.4f}  Test accuracy: {:.4f}".format(
            train_metrics["accuracy"],
            val_metrics["accuracy"],
            test_metrics["accuracy"],
        )
    )
    save_model(trained_model, train_dataset.class_to_idx, class_names)

    new_dir = find_new_image_dir()
    if new_dir is None:
        print("No 'new' image folder found. Inference helper is available as predict_image_directory().")
        print("Place .jpeg/.jpg/.png files in starter_code/part1-transfer/new/ and rerun.")
    else:
        rows = predict_image_directory(trained_model, new_dir, class_names)
        print("Predictions for {} new images:".format(len(rows)))
        for row in rows:
            print(
                "{filename}: {predicted_class} ({confidence})".format(
                    filename=row.get("filename", ""),
                    predicted_class=row.get("predicted_class", ""),
                    confidence=row.get("confidence", ""),
                )
            )

    print("Test accuracy: {:.4f}".format(test_metrics["accuracy"]))
    if test_metrics["accuracy"] <= 0.90:
        print("WARNING: test accuracy is not above 90%.")
    return trained_model, test_metrics


if __name__ == "__main__":
    main()
    print("done")
