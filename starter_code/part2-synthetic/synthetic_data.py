from TestModel import test_model
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import nn, optim
from torch.autograd import Variable
from torch.utils.data import Dataset, DataLoader
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from pathlib import Path
import json
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_and_standardize_data(path):
    df = pd.read_csv(path, sep=',')
    df = df.fillna(-99)
    df = df.values.reshape(-1, df.shape[1]).astype('float32')
    X_train, X_test = train_test_split(df, test_size=0.3, random_state=42)
    scaler = preprocessing.StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)   
    return X_train, X_test, scaler

class DataBuilder(Dataset):
    def __init__(self, path, train=True):
        self.X_train, self.X_test, self.standardizer = load_and_standardize_data(path)
        if train:
            self.x = torch.from_numpy(self.X_train)
            self.len=self.x.shape[0]
        else:
            self.x = torch.from_numpy(self.X_test)
            self.len=self.x.shape[0]
        del self.X_train
        del self.X_test 
    def __getitem__(self,index):      
        return self.x[index]
    def __len__(self):
        return self.len

class CustomLoss(nn.Module):
    def __init__(self):
        super(CustomLoss, self).__init__()
        self.mse_loss = nn.MSELoss(reduction="sum")
    
    def forward(self, x_recon, x, mu, logvar):
        loss_MSE = self.mse_loss(x_recon, x)
        loss_KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

        return loss_MSE + loss_KLD

class Autoencoder(nn.Module):
    def __init__(self,D_in,H=50,H2=12,latent_dim=3):
        #Encoder
        super(Autoencoder,self).__init__()
        self.linear1=nn.Linear(D_in,H)
        self.lin_bn1 = nn.BatchNorm1d(num_features=H)
        self.linear2=nn.Linear(H,H2)
        self.lin_bn2 = nn.BatchNorm1d(num_features=H2)
        self.linear3=nn.Linear(H2,H2)
        self.lin_bn3 = nn.BatchNorm1d(num_features=H2)
        
        # Latent vectors
        self.fc1 = nn.Linear(H2, latent_dim)
        self.bn1 = nn.BatchNorm1d(num_features=latent_dim)
        self.fc21 = nn.Linear(latent_dim, latent_dim)
        self.fc22 = nn.Linear(latent_dim, latent_dim)

        # Sampling vector
        self.fc3 = nn.Linear(latent_dim, latent_dim)
        self.fc_bn3 = nn.BatchNorm1d(latent_dim)
        self.fc4 = nn.Linear(latent_dim, H2)
        self.fc_bn4 = nn.BatchNorm1d(H2)
        
        # Decoder
        self.linear4=nn.Linear(H2,H2)
        self.lin_bn4 = nn.BatchNorm1d(num_features=H2)
        self.linear5=nn.Linear(H2,H)
        self.lin_bn5 = nn.BatchNorm1d(num_features=H)
        self.linear6=nn.Linear(H,D_in)
        self.lin_bn6 = nn.BatchNorm1d(num_features=D_in)
        
        self.relu = nn.ReLU()
        
    def encode(self, x):
        lin1 = self.relu(self.lin_bn1(self.linear1(x)))
        lin2 = self.relu(self.lin_bn2(self.linear2(lin1)))
        lin3 = self.relu(self.lin_bn3(self.linear3(lin2)))

        fc1 = F.relu(self.bn1(self.fc1(lin3)))

        r1 = self.fc21(fc1)
        r2 = self.fc22(fc1)
        
        return r1, r2
    
    def reparameterize(self, mu, logvar):
        if self.training:
            std = logvar.mul(0.5).exp_()
            eps = Variable(std.data.new(std.size()).normal_())
            return eps.mul(std).add_(mu)
        else:
            return mu
        
    def decode(self, z):
        fc3 = self.relu(self.fc_bn3(self.fc3(z)))
        fc4 = self.relu(self.fc_bn4(self.fc4(fc3)))

        lin4 = self.relu(self.lin_bn4(self.linear4(fc4)))
        lin5 = self.relu(self.lin_bn5(self.linear5(lin4)))
        return self.lin_bn6(self.linear6(lin5))
        
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

def generate_fake(mu, logvar, no_samples, scaler, model):
    #With trained model, generate some data
    sigma = torch.exp(logvar/2)
    q = torch.distributions.Normal(mu.mean(axis=0), sigma.mean(axis=0))
    z = q.rsample(sample_shape=torch.Size([no_samples]))
    with torch.no_grad():
        pred = model.decode(z).cpu().numpy()
    fake_data = scaler.inverse_transform(pred)
    return fake_data

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
ORIGINAL_DATA_PATH = SCRIPT_DIR / "data" / "loan_continuous.csv"
MINORITY_DATA_PATH = SCRIPT_DIR / "data" / "loan_status_1.csv"
EXPANDED_DATA_PATH = SCRIPT_DIR / "data" / "loan_continuous_expanded.csv"
SUBMISSION_DIR = PROJECT_ROOT / "submission" / "part3"
RESULTS_DIR = SUBMISSION_DIR / "results"
PLOTS_DIR = SUBMISSION_DIR / "plots"
MODELS_DIR = SUBMISSION_DIR / "models"
GENERATED_DIR = SUBMISSION_DIR / "generated"
LOGS_DIR = SUBMISSION_DIR / "logs"

SEED = 42
VAE_EPOCHS = 800
VAE_BATCH_SIZE = 128
VAE_LR = 1e-3
SYNTHETIC_COUNT = 50000
TARGET_COLUMN = "Loan Status"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_output_dirs():
    for path in (RESULTS_DIR, PLOTS_DIR, MODELS_DIR, GENERATED_DIR, LOGS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def inspect_original_dataset(path=ORIGINAL_DATA_PATH):
    df = pd.read_csv(path)
    summary_rows = []
    for column in df.columns:
        series = df[column]
        summary_rows.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "missing": int(series.isna().sum()),
                "n_unique": int(series.nunique()),
                "min": float(series.min()) if pd.api.types.is_numeric_dtype(series) else None,
                "max": float(series.max()) if pd.api.types.is_numeric_dtype(series) else None,
                "mean": float(series.mean()) if pd.api.types.is_numeric_dtype(series) else None,
                "std": float(series.std()) if pd.api.types.is_numeric_dtype(series) else None,
            }
        )
    summary = pd.DataFrame(summary_rows)
    overview = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "loan_status_0": int((df[TARGET_COLUMN] == 0).sum()),
        "loan_status_1": int((df[TARGET_COLUMN] == 1).sum()),
        "numeric_columns": int(df.select_dtypes(include=[np.number]).shape[1]),
        "categorical_columns": int(df.select_dtypes(exclude=[np.number]).shape[1]),
    }
    return df, summary, overview


def extract_minority_class(df, output_path=MINORITY_DATA_PATH):
    minority = df[df[TARGET_COLUMN] == 1].copy()
    if minority.empty:
        raise ValueError("No rows found with Loan Status == 1")
    if set(minority[TARGET_COLUMN].unique()) != {1}:
        raise ValueError("Minority extract contains unexpected Loan Status values")
    minority.to_csv(output_path, index=False)
    return minority


def report_to_metric_rows(report, dataset_name):
    rows = []
    for status in ("0", "1"):
        rows.append(
            {
                "dataset": dataset_name,
                "loan_status": int(status),
                "precision": float(report[status]["precision"]),
                "recall": float(report[status]["recall"]),
                "f1": float(report[status]["f1-score"]),
                "support": int(report[status]["support"]),
            }
        )
    rows.append(
        {
            "dataset": dataset_name,
            "loan_status": "overall",
            "precision": float(report["weighted avg"]["precision"]),
            "recall": float(report["weighted avg"]["recall"]),
            "f1": float(report["weighted avg"]["f1-score"]),
            "support": int(report["weighted avg"]["support"]),
            "accuracy": float(report.get("accuracy", np.nan)),
        }
    )
    return rows


def train_vae(model, loader, optimizer, criterion, device):
    """Train the VAE for one epoch and return average loss."""
    model.train()
    running_loss = 0.0
    sample_count = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        recon, mu, logvar = model(batch)
        loss = criterion(recon, batch, mu, logvar)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss encountered")
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        sample_count += batch.size(0)
    return running_loss / max(sample_count, 1)


def validate_vae(model, loader, criterion, device):
    """Validate the VAE for one epoch and return average loss."""
    model.eval()
    running_loss = 0.0
    sample_count = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            recon, mu, logvar = model(batch)
            loss = criterion(recon, batch, mu, logvar)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite validation loss encountered")
            running_loss += loss.item()
            sample_count += batch.size(0)
    return running_loss / max(sample_count, 1)


def fit_vae(model, train_loader, val_loader, optimizer, criterion, device, epochs=VAE_EPOCHS):
    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    checkpoint_path = MODELS_DIR / "vae_checkpoint.pth"

    for epoch in range(1, epochs + 1):
        train_loss = train_vae(model, train_loader, optimizer, criterion, device)
        val_loss = validate_vae(model, val_loader, criterion, device)
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(
                "Epoch {:4d}/{}  train_loss={:.4f}  val_loss={:.4f}".format(
                    epoch, epochs, train_loss, val_loss
                )
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "history": history,
                    "best_val": best_val,
                },
                checkpoint_path,
            )
            pd.DataFrame(history).to_csv(RESULTS_DIR / "vae_loss_history.csv", index=False)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def collect_latent_stats(model, dataset, device):
    model.eval()
    loader = DataLoader(dataset, batch_size=VAE_BATCH_SIZE, shuffle=False)
    mus = []
    logvars = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            mu, logvar = model.encode(batch)
            mus.append(mu.cpu())
            logvars.append(logvar.cpu())
    return torch.cat(mus, dim=0), torch.cat(logvars, dim=0)


def clip_synthetic_features(fake_df, original_df):
    """Keep generated values inside the original observed feature ranges."""
    clipped = fake_df.copy()
    for column in original_df.columns:
        if column == TARGET_COLUMN:
            continue
        clipped[column] = clipped[column].clip(original_df[column].min(), original_df[column].max())
    clipped[TARGET_COLUMN] = 1
    return clipped


def validate_synthetic_frame(fake_df, original_df, expected_rows=SYNTHETIC_COUNT):
    if len(fake_df) != expected_rows:
        raise ValueError("Expected {} synthetic rows, found {}".format(expected_rows, len(fake_df)))
    if list(fake_df.columns) != list(original_df.columns):
        raise ValueError("Synthetic columns do not match the original dataset")
    if fake_df.isna().any().any():
        raise ValueError("Synthetic data contains missing values")
    numeric = fake_df.select_dtypes(include=[np.number])
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Synthetic data contains non-finite values")
    return True


def plot_class_distribution(original_df, augmented_df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    original_counts = original_df[TARGET_COLUMN].value_counts().sort_index()
    augmented_counts = augmented_df[TARGET_COLUMN].value_counts().sort_index()
    axes[0].bar(original_counts.index.astype(str), original_counts.values, color=["#4C78A8", "#F58518"])
    axes[0].set_title("Original class distribution")
    axes[0].set_xlabel("Loan Status")
    axes[0].set_ylabel("Count")
    axes[1].bar(augmented_counts.index.astype(str), augmented_counts.values, color=["#4C78A8", "#F58518"])
    axes[1].set_title("Augmented class distribution")
    axes[1].set_xlabel("Loan Status")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Also save the individual graphs requested by the project brief.
    for counts, title, filename in (
        (original_counts, "Original class distribution", "original_class_distribution.png"),
        (augmented_counts, "Augmented class distribution", "augmented_class_distribution.png"),
    ):
        plt.figure(figsize=(5, 4))
        plt.bar(counts.index.astype(str), counts.values, color=["#4C78A8", "#F58518"])
        plt.title(title)
        plt.xlabel("Loan Status")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / filename, dpi=150)
        plt.close()


def plot_metric_comparison(comparison_df):
    metrics = ["precision", "recall", "f1"]
    for metric in metrics:
        plt.figure(figsize=(7, 4))
        subset = comparison_df[comparison_df["metric"] == metric]
        labels = ["Status {}".format(status) for status in subset["loan_status"]]
        x = np.arange(len(labels))
        width = 0.35
        plt.bar(x - width / 2, subset["original"], width, label="Original")
        plt.bar(x + width / 2, subset["augmented"], width, label="Augmented")
        plt.xticks(x, labels)
        plt.ylim(0, 1)
        plt.ylabel(metric.capitalize())
        plt.title("{} comparison".format(metric.capitalize()))
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "{}_comparison.png".format(metric), dpi=150)
        plt.close()

    plt.figure(figsize=(8, 5))
    x = np.arange(len(comparison_df))
    width = 0.35
    labels = [
        "{} {}".format(row.metric, row.loan_status) for row in comparison_df.itertuples()
    ]
    plt.bar(x - width / 2, comparison_df["original"], width, label="Original")
    plt.bar(x + width / 2, comparison_df["augmented"], width, label="Augmented")
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title("Baseline vs augmented metrics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "metrics_comparison.png", dpi=150)
    plt.close()


def plot_vae_history(history):
    epochs = list(range(1, len(history["train_loss"]) + 1))
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train")
    plt.plot(epochs, history["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("VAE loss")
    plt.title("VAE training and validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "vae_training_loss.png", dpi=150)
    plt.close()


def held_out_comparison(original_df, synthetic_df):
    train_df, test_df = train_test_split(
        original_df, test_size=0.2, random_state=SEED, stratify=original_df[TARGET_COLUMN]
    )
    if TARGET_COLUMN not in synthetic_df.columns:
        raise ValueError("Synthetic data must include Loan Status")
    if set(test_df.index).intersection(set(train_df.index)):
        raise RuntimeError("Train/test leakage detected")

    feature_cols = [c for c in original_df.columns if c != TARGET_COLUMN]

    def fit_and_score(train_frame):
        scaler = StandardScaler()
        x_train = scaler.fit_transform(train_frame[feature_cols].fillna(-99))
        y_train = train_frame[TARGET_COLUMN].astype(int)
        x_test = scaler.transform(test_df[feature_cols].fillna(-99))
        y_test = test_df[TARGET_COLUMN].astype(int)
        clf = MLPClassifier(
            hidden_layer_sizes=(12,),
            activation="relu",
            solver="adam",
            max_iter=200,
            random_state=SEED,
        )
        clf.fit(x_train, y_train)
        y_pred = clf.predict(x_test)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        report["accuracy"] = float(np.mean(y_pred == y_test.to_numpy()))
        return report

    baseline_report = fit_and_score(train_df)
    augmented_train = pd.concat([train_df, synthetic_df], ignore_index=True)
    augmented_report = fit_and_score(augmented_train)
    return baseline_report, augmented_report, len(train_df), len(test_df)


def comparison_table(baseline_report, augmented_report):
    rows = []
    for metric, key in (("Precision", "precision"), ("Recall", "recall"), ("F1", "f1-score")):
        for status in ("0", "1"):
            rows.append(
                {
                    "metric": metric,
                    "loan_status": int(status),
                    "original": float(baseline_report[status][key]),
                    "augmented": float(augmented_report[status][key]),
                }
            )
    # Lower-case metric names are used by the plotting helper.
    plot_df = pd.DataFrame(
        [
            {
                "metric": row["metric"].lower() if row["metric"] != "F1" else "f1",
                "loan_status": row["loan_status"],
                "original": row["original"],
                "augmented": row["augmented"],
            }
            for row in rows
        ]
    )
    pretty = pd.DataFrame(rows).rename(
        columns={
            "metric": "Metric",
            "loan_status": "Status",
            "original": "Original Dataset",
            "augmented": "Augmented Dataset",
        }
    )
    return pretty, plot_df


# When you have all the code in place to generate synthetic data, uncomment the code below to run the model and the tests. 
def main():
    # Get a device and set up data paths. You need paths for the original data, the data with just loan status = 1 and the new augmented dataset.
    set_seed()
    ensure_output_dirs()
    device = get_device()
    print("Using device:", device)

    original_df, summary, overview = inspect_original_dataset()
    summary.to_csv(RESULTS_DIR / "original_dataset_summary.csv", index=False)
    pd.DataFrame([overview]).to_csv(RESULTS_DIR / "original_dataset_overview.csv", index=False)
    print("Original dataset overview:", overview)

    # Baseline must be established before adding synthetic data.
    baseline_log = LOGS_DIR / "baseline_test_model_report.json"
    print("Running baseline test_model on the original dataset...")
    baseline_start = time.time()
    baseline_report = test_model(str(ORIGINAL_DATA_PATH))
    baseline_elapsed = time.time() - baseline_start
    baseline_rows = report_to_metric_rows(baseline_report, "original")
    pd.DataFrame(baseline_rows).to_csv(RESULTS_DIR / "baseline_metrics.csv", index=False)
    baseline_log.write_text(json.dumps({"elapsed_seconds": baseline_elapsed, "report": baseline_report}, default=str, indent=2), encoding="utf-8")
    print("Baseline evaluation finished in {:.1f}s".format(baseline_elapsed))

    # Split the data out with loan status = 1
    minority_df = extract_minority_class(original_df)
    print("Minority-class rows:", len(minority_df))

    # Create DataLoaders for training and validation
    train_dataset = DataBuilder(str(MINORITY_DATA_PATH), train=True)
    val_dataset = DataBuilder(str(MINORITY_DATA_PATH), train=False)
    train_loader = DataLoader(
        train_dataset, batch_size=VAE_BATCH_SIZE, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=VAE_BATCH_SIZE, shuffle=False, drop_last=False
    )

    input_dim = train_dataset.x.shape[1]
    model = Autoencoder(D_in=input_dim).to(device)
    criterion = CustomLoss()
    optimizer = optim.Adam(model.parameters(), lr=VAE_LR)

    # Train and validate the model
    print("Training VAE for {} epochs...".format(VAE_EPOCHS))
    model, history = fit_vae(
        model, train_loader, val_loader, optimizer, criterion, device, epochs=VAE_EPOCHS
    )
    plot_vae_history(history)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": input_dim,
            "epochs": VAE_EPOCHS,
            "history": history,
        },
        MODELS_DIR / "vae_model.pth",
    )

    scaler = train_loader.dataset.standardizer
    mu, logvar = collect_latent_stats(model, train_dataset, device)

    # generate_fake decodes CPU samples, so generation runs on CPU.
    model_cpu = model.to("cpu")
    fake_data = generate_fake(mu, logvar, SYNTHETIC_COUNT, scaler, model_cpu)
    synthetic_df = pd.DataFrame(fake_data, columns=original_df.columns)
    synthetic_df[TARGET_COLUMN] = 1
    synthetic_df = clip_synthetic_features(synthetic_df, original_df)
    validate_synthetic_frame(synthetic_df, original_df, expected_rows=SYNTHETIC_COUNT)
    synthetic_path = GENERATED_DIR / "synthetic_loan_data.csv"
    synthetic_df.to_csv(synthetic_path, index=False)

    # Combine the new data with original dataset
    augmented_df = pd.concat([original_df, synthetic_df], ignore_index=True)
    if list(augmented_df.columns) != list(original_df.columns):
        raise ValueError("Augmented columns do not match the original dataset")
    augmented_path = GENERATED_DIR / "augmented_loan_data.csv"
    augmented_df.to_csv(augmented_path, index=False)
    augmented_df.to_csv(EXPANDED_DATA_PATH, index=False)

    class_distribution = pd.DataFrame(
        [
            {
                "dataset": "original",
                "rows": int(len(original_df)),
                "loan_status_0": int((original_df[TARGET_COLUMN] == 0).sum()),
                "loan_status_1": int((original_df[TARGET_COLUMN] == 1).sum()),
            },
            {
                "dataset": "synthetic",
                "rows": int(len(synthetic_df)),
                "loan_status_0": int((synthetic_df[TARGET_COLUMN] == 0).sum()),
                "loan_status_1": int((synthetic_df[TARGET_COLUMN] == 1).sum()),
            },
            {
                "dataset": "augmented",
                "rows": int(len(augmented_df)),
                "loan_status_0": int((augmented_df[TARGET_COLUMN] == 0).sum()),
                "loan_status_1": int((augmented_df[TARGET_COLUMN] == 1).sum()),
            },
        ]
    )
    class_distribution.to_csv(RESULTS_DIR / "class_distribution.csv", index=False)
    plot_class_distribution(original_df, augmented_df)

    print("Running test_model on the augmented dataset...")
    augmented_start = time.time()
    augmented_report = test_model(str(augmented_path))
    augmented_elapsed = time.time() - augmented_start
    (LOGS_DIR / "augmented_test_model_report.json").write_text(
        json.dumps({"elapsed_seconds": augmented_elapsed, "report": augmented_report}, default=str, indent=2),
        encoding="utf-8",
    )

    pretty, plot_df = comparison_table(baseline_report, augmented_report)
    pretty.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    plot_metric_comparison(plot_df)

    holdout_baseline, holdout_augmented, n_train, n_test = held_out_comparison(original_df, synthetic_df)
    holdout_pretty, _ = comparison_table(holdout_baseline, holdout_augmented)
    holdout_pretty.to_csv(RESULTS_DIR / "holdout_model_comparison.csv", index=False)
    pd.DataFrame(
        [
            {"split": "train_real", "rows": n_train},
            {"split": "test_real", "rows": n_test},
            {"split": "synthetic_train_only", "rows": len(synthetic_df)},
        ]
    ).to_csv(RESULTS_DIR / "holdout_split_summary.csv", index=False)

    print("Synthetic rows generated:", len(synthetic_df))
    print("Augmented rows:", len(augmented_df))
    print("Official comparison:")
    print(pretty.to_string(index=False))
    print("Held-out comparison:")
    print(holdout_pretty.to_string(index=False))
    return {
        "baseline_report": baseline_report,
        "augmented_report": augmented_report,
        "history": history,
        "synthetic_rows": len(synthetic_df),
    }

if __name__ == '__main__':
    main()
    print("done")
