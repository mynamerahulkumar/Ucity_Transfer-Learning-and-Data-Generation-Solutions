# Starter code for Part 1 of the Small Data Solutions Project
#

# Set up image data for train and test

from pathlib import Path
import csv
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay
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
SUBMISSION_DIR = PROJECT_ROOT / "submission" / "part2"
RESULTS_DIR = SUBMISSION_DIR / "results"
PLOTS_DIR = SUBMISSION_DIR / "plots"
MODELS_DIR = SUBMISSION_DIR / "models"

SEED = 42
batch_size = 10
num_workers = 0
num_epochs = 5
learning_rate = 0.001


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_output_dirs():
    for path in (RESULTS_DIR, PLOTS_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)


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


def save_history(history):
    epochs = list(range(1, len(history["train_loss"]) + 1))
    train_df = pd.DataFrame(
        {
            "epoch": epochs,
            "train_loss": history["train_loss"],
            "train_accuracy": history["train_accuracy"],
        }
    )
    val_df = pd.DataFrame(
        {
            "epoch": epochs,
            "val_loss": history["val_loss"],
            "val_accuracy": history["val_accuracy"],
        }
    )
    train_df.to_csv(RESULTS_DIR / "training_history.csv", index=False)
    val_df.to_csv(RESULTS_DIR / "validation_history.csv", index=False)
    return train_df, val_df


def save_training_plots(history):
    epochs = list(range(1, len(history["train_loss"]) + 1))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], marker="o", label="Train")
    plt.plot(epochs, history["val_loss"], marker="o", label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "training_validation_loss.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_accuracy"], marker="o", label="Train")
    plt.plot(epochs, history["val_accuracy"], marker="o", label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "accuracy.png", dpi=150)
    plt.close()


def save_confusion_matrix(matrix, class_names):
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()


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
    torch.save(checkpoint, MODELS_DIR / "vgg16_travel_model.pth")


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


def write_prediction_csv(rows, output_path):
    fieldnames = ["filename", "predicted_class", "confidence"]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def main():
    set_seed()
    ensure_output_dirs()
    device = get_device()
    print("Using device:", device)

    summary, corrupt_files = inspect_image_datasets()
    summary.to_csv(RESULTS_DIR / "dataset_summary.csv", index=False)
    if corrupt_files:
        pd.DataFrame(corrupt_files).to_csv(RESULTS_DIR / "corrupt_images.csv", index=False)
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

    history = trained_model.training_history
    save_history(history)
    save_training_plots(history)

    # Reuse the provided visual tester, then compute the required metrics.
    test_model(test_loader, trained_model, class_names)
    test_metrics = evaluate_model(test_loader, trained_model, class_names)
    train_metrics = evaluate_model(train_loader, trained_model, class_names)
    val_metrics = evaluate_model(valid_loader, trained_model, class_names)

    metrics_df = pd.DataFrame(
        [
            {
                "split": "train",
                "accuracy": train_metrics["accuracy"],
                "precision": train_metrics["precision"],
                "recall": train_metrics["recall"],
                "f1": train_metrics["f1"],
            },
            {
                "split": "validation",
                "accuracy": val_metrics["accuracy"],
                "precision": val_metrics["precision"],
                "recall": val_metrics["recall"],
                "f1": val_metrics["f1"],
            },
            {
                "split": "test",
                "accuracy": test_metrics["accuracy"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1": test_metrics["f1"],
            },
        ]
    )
    metrics_df.to_csv(RESULTS_DIR / "test_metrics.csv", index=False)

    report_df = pd.DataFrame(test_metrics["report"]).transpose()
    report_df.to_csv(RESULTS_DIR / "classification_report.csv")
    save_confusion_matrix(test_metrics["confusion_matrix"], class_names)
    save_model(trained_model, train_dataset.class_to_idx, class_names)

    new_dir = find_new_image_dir()
    prediction_path = RESULTS_DIR / "new_image_predictions.csv"
    if new_dir is None:
        write_prediction_csv([], prediction_path)
        note_path = RESULTS_DIR / "new_image_predictions_README.txt"
        note_path.write_text(
            "No folder named 'new' was found in the repository.\n"
            "Place labelled or unlabelled travel images in starter_code/part1-transfer/new/\n"
            "and rerun transfer_learning.py, or call predict_image_directory() with that path.\n",
            encoding="utf-8",
        )
        print("No 'new' image folder found. Inference helper is available as predict_image_directory().")
    else:
        rows = predict_image_directory(trained_model, new_dir, class_names)
        write_prediction_csv(rows, prediction_path)
        print("Wrote predictions for {} new images.".format(len(rows)))

    print("Test accuracy: {:.4f}".format(test_metrics["accuracy"]))
    if test_metrics["accuracy"] <= 0.90:
        print("WARNING: test accuracy is not above 90%.")
    return trained_model, test_metrics


if __name__ == "__main__":
    main()
    print("done")
