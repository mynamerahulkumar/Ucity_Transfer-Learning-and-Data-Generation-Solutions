# Startup Guide (macOS)

This project trains a VGG16 transfer-learning model for beach / desert / forest images, then trains a VAE to generate synthetic loan records.

Use Python 3.11 or 3.12. The default Homebrew `python3` on this Mac may be 3.14, which is a poor match for the current PyTorch wheels.

## 1. Prerequisites

Install Homebrew if needed:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

Install Python 3.12:

```bash
brew install python@3.12
```

Confirm the interpreter:

```bash
/opt/homebrew/bin/python3.12 --version
```

On Apple Silicon, PyTorch uses the MPS backend automatically. CUDA is not required.

## 2. Create the virtual environment

From the repository root:

```bash
cd /Users/rahulkumar/Documents/GitHub/Ucity_Transfer-Learning-and-Data-Generation-Solutions
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r starter_code/requirements.txt
```

Check that PyTorch can see the Mac GPU:

```bash
python - <<'PY'
import torch
print("torch", torch.__version__)
print("mps", torch.backends.mps.is_available())
PY
```

You should see `mps True` on Apple Silicon.

## 3. Run Part 2: Travel Planner transfer learning

```bash
source .venv/bin/activate
cd starter_code/part1-transfer
python transfer_learning.py
```

The first run downloads ImageNet VGG16 weights. Training uses the existing `imagedata-50` train / val / test folders and writes results to `submission/part2/`.

Expected runtime on an Apple M-series Mac is a few minutes after the weights are cached.

To score extra images, create `starter_code/part1-transfer/new/`, copy `.jpeg` / `.jpg` / `.png` files into it, and rerun the same command.

## 4. Run Part 3: Loan synthetic data

```bash
source .venv/bin/activate
cd starter_code/part2-synthetic
python synthetic_data.py
```

This script:

1. Baselines `data/loan_continuous.csv`
2. Trains the VAE on `Loan Status == 1` for 800 epochs
3. Generates 50,000 synthetic minority rows
4. Writes the augmented dataset and comparison metrics

Results are saved under `submission/part3/`. Expect several minutes for VAE training plus the two GridSearch evaluations.

## 5. Deactivate

```bash
deactivate
```

## Troubleshooting

- `python3` points at 3.14: create the venv with `/opt/homebrew/bin/python3.12` instead.
- `No module named torch`: activate `.venv` before running the scripts.
- Matplotlib / display warnings: the scripts already run headless and save plots to `submission/`.
- Slow first Part 2 run: VGG16 weights are downloading to `~/.cache/torch/hub/checkpoints/`.
