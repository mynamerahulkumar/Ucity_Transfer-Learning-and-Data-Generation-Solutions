import os

import matplotlib

if os.environ.get("MPLBACKEND") is None and not os.environ.get("DISPLAY") and os.name != "nt":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from TrainModel import get_device


def imshow(inp, title=None):
    """Imshow for Tensor."""
    inp = inp.detach().cpu().numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)
    plt.imshow(inp)
    if title is not None:
        plt.title(title)
    # Keep the original viewer behaviour when a display is available.
    if matplotlib.get_backend().lower() != "agg":
        plt.pause(2.0)
    else:
        plt.close()


def test_model(test_loader, trained_model, class_names):
    print("showing test results")
    with torch.no_grad():
        device = get_device()
        trained_model = trained_model.to(device)
        trained_model.eval()
        for i, (inputs, labels) in enumerate(test_loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            inp = torchvision.utils.make_grid(inputs)
            outputs = trained_model(inputs)
            _, preds = torch.max(outputs, 1)

            for i in range(len(inputs)):
                inp = inputs.data[i]
                imshow(inp, class_names[preds[i]])


def evaluate_model(test_loader, trained_model, class_names):
    """Compute test metrics without requiring an interactive image viewer."""
    device = get_device()
    trained_model = trained_model.to(device)
    trained_model.eval()

    y_true = []
    y_pred = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = trained_model(inputs)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred)

    print("Test accuracy: {:.4f}".format(accuracy))
    print(
        classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0
        )
    )
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "report": report,
        "confusion_matrix": matrix,
        "y_true": y_true,
        "y_pred": y_pred,
    }
