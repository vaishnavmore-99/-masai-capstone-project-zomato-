"""Part B, Stage 3: neural-network challenger (PyTorch).  Run from the repo root:
    python scripts/partB_neural_challenger.py
Built step by step.  Step 1 = tasks 17 and 18 (model, parameter count, loss, optimiser).
Uses the SAME fitted preprocessing as Stage 2 (loaded from models/cancel_pipeline.joblib).
RULE: the test set is only used to REPORT figures, never to choose anything.
"""
import copy
import os
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # always run from the repo root
import src.features  # noqa: E402,F401  (the saved pipeline refers to src.features.build_features)

TARGET = "cancelled"
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
report = []                               # lines of reports/partB_neural_challenger.md

# ---- Same fitted preprocessing as Stage 2: every step of the saved pipeline except the model.
stage2_pipe = joblib.load("models/cancel_pipeline.joblib")
prep_pipe = Pipeline(stage2_pipe.steps[:-1])


def to_dense(df):
    X = prep_pipe.transform(df.drop(columns=[TARGET]))
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)


X_all, y_all = to_dense(train), train[TARGET].to_numpy(dtype=np.float32)
X_test, y_test = to_dense(test), test[TARGET].to_numpy(dtype=np.float32)

# 20 % of the TRAINING set is held out as a validation set (stratified, seed 42).
X_fit, X_val, y_fit, y_val = train_test_split(X_all, y_all, test_size=0.2, stratify=y_all,
                                              random_state=SEED)
n_in = X_fit.shape[1]
print(f"Input features (preprocessed): {n_in}")
print(f"Fit rows: {len(X_fit):,}   validation rows: {len(X_val):,}   test rows: {len(X_test):,}")
print(f"Positive rate: fit {y_fit.mean():.4f}, validation {y_val.mean():.4f}")


# ------------------------------------------------------------- TASK 17
class CancelMLP(nn.Module):
    """n_in -> 64 -> 32 -> 1.  Each hidden layer is Linear -> BatchNorm -> ReLU.
    The output layer is a plain Linear (no batch norm, no ReLU) and returns LOGITS."""

    def __init__(self, n_in):
        super().__init__()
        self.fc1 = nn.Linear(n_in, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):          # He (Kaiming) initialisation
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))                   # batch norm BEFORE the ReLU
        x = self.relu(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)                          # one logit per order


model = CancelMLP(n_in)

# Parameter count, way 1: by formula. Linear layer = inputs x outputs + biases;
# batch norm = one scale and one shift per unit (running mean/variance are buffers, not parameters).
sizes = [n_in, 64, 32, 1]
linear_params = sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))
batchnorm_params = 2 * 64 + 2 * 32
formula_count = linear_params + batchnorm_params
# Way 2: ask PyTorch.
torch_count = sum(p.numel() for p in model.parameters())
assert formula_count == torch_count, f"parameter counts differ: {formula_count} vs {torch_count}"
print(f"Parameters by formula: linear {linear_params} + batch norm {batchnorm_params} = {formula_count}")
print(f"Parameters by sum(p.numel()): {torch_count}   (equal: assertion passed)")
print(model)

report += [
    "# Part B, Stage 3: neural-network challenger (PyTorch)\n",
    "## Task 17: architecture\n",
    f"Input: the {n_in} preprocessed features produced by the same fitted preprocessing as Stage 2. "
    "Two hidden layers of 64 and 32 units; each hidden layer is Linear, then batch normalisation, "
    "then ReLU. One output unit (a plain linear layer, no batch normalisation and no ReLU) that "
    "returns a logit. All linear layers use He (Kaiming) initialisation.\n",
    "| Layer | Parameters |",
    "|---|---|",
    f"| Linear {n_in} to 64 | {n_in * 64 + 64} |",
    f"| BatchNorm 64 (scale and shift) | {2 * 64} |",
    f"| Linear 64 to 32 | {64 * 32 + 32} |",
    f"| BatchNorm 32 (scale and shift) | {2 * 32} |",
    f"| Linear 32 to 1 | {32 * 1 + 1} |",
    f"| **Total by formula** | **{formula_count}** |\n",
    f"Counted with `sum(p.numel() for p in model.parameters())`: **{torch_count}**. The two counts are "
    "equal; an assertion confirms it.\n",
]

# ------------------------------------------------------------- TASK 18
# Combined sigmoid + binary cross-entropy on the logits, with the positive class up-weighted.
neg_pos = float((y_fit == 0).sum() / (y_fit == 1).sum())
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg_pos))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
print(f"Loss: BCEWithLogitsLoss with pos_weight = {neg_pos:.2f}; optimiser: Adam (lr = 1e-3)")

report += [
    "## Task 18: loss and optimiser\n",
    f"Binary cross-entropy on the logits (`BCEWithLogitsLoss`, the combined sigmoid + BCE version), "
    f"with the positive class weighted by negatives / positives = {neg_pos:.2f} to counter the class "
    "imbalance. Optimiser: Adam with an initial learning rate of 0.001.\n",
]

# ------------------------------------------------------------- TASKS 19 and 20
BATCH_SIZE, MAX_EPOCHS, PATIENCE = 256, 60, 8
train_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit)),
    batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(SEED))

# Learning rate is halved when validation PR-AUC has not improved for 3 epochs.
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)


def predict_logits(net, X):
    """Evaluation with gradient tracking disabled (and batch norm in evaluation mode)."""
    net.eval()
    with torch.no_grad():
        return net(torch.from_numpy(X)).numpy()


def val_pr_auc(net):
    logits = predict_logits(net, X_val)
    return float(average_precision_score(y_val, 1 / (1 + np.exp(-logits))))


history = []                                   # (epoch, train loss, validation PR-AUC, learning rate)
best_ap, best_epoch, best_state, epochs_without_gain = -1.0, 0, None, 0
stopped_early = False
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()                              # batch norm uses batch statistics while training
    running_loss, seen = 0.0, 0
    for xb, yb in train_loader:
        optimizer.zero_grad()                  # 1. zero the gradients
        logits = model(xb)                     # 2. forward pass
        loss = criterion(logits, yb)           # 3. loss
        loss.backward()                        # 4. backward pass
        optimizer.step()                       # 5. optimiser step
        running_loss += loss.item() * len(xb)
        seen += len(xb)
    train_loss = running_loss / seen
    val_ap = val_pr_auc(model)
    lr_now = optimizer.param_groups[0]["lr"]   # the learning rate used during this epoch
    history.append((epoch, train_loss, val_ap, lr_now))
    print(f"epoch {epoch:2d}  train loss {train_loss:.4f}  validation PR-AUC {val_ap:.4f}  lr {lr_now:.6f}")

    scheduler.step(val_ap)                     # may reduce the learning rate for the next epoch
    if val_ap > best_ap:
        best_ap, best_epoch, epochs_without_gain = val_ap, epoch, 0
        best_state = copy.deepcopy(model.state_dict())
    else:
        epochs_without_gain += 1
        if epochs_without_gain >= PATIENCE:
            stopped_early = True
            break

stop_note = (f"early stopping triggered at epoch {epoch} (no improvement for {PATIENCE} epochs)"
             if stopped_early else f"reached the cap of {MAX_EPOCHS} epochs without early stopping")
print(f"Best validation PR-AUC {best_ap:.4f} at epoch {best_epoch}; {stop_note}")

# Save the best weights, reload them into a FRESHLY constructed model, and compare logits.
model.load_state_dict(best_state)
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/cancel_mlp.pt")
fresh = CancelMLP(n_in)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt", map_location="cpu", weights_only=True))
logits_best = predict_logits(model, X_val)
logits_fresh = predict_logits(fresh, X_val)
max_diff = float(np.max(np.abs(logits_best - logits_fresh)))
assert max_diff < 1e-6, f"reloaded checkpoint differs from the best model (max diff {max_diff})"
print(f"Checkpoint reload: max |logit difference| on the validation set = {max_diff:.2e} (< 1e-6)")
lr_drops = sum(1 for a, b in zip(history[:-1], history[1:]) if b[3] < a[3])
report += [
    "## Task 19: training loop\n",
    f"Training uses a `DataLoader` with mini-batches of {BATCH_SIZE} and shuffling on. Each batch follows "
    "the five steps in order: zero the gradients, forward pass, loss, backward pass, optimiser step. "
    "Evaluation runs with `torch.no_grad()` and the model in evaluation mode. The validation set is a "
    "stratified 20 percent of the training set (seed 42).\n",
    "## Task 20: scheduler, early stopping and checkpoint\n",
    "`ReduceLROnPlateau` (mode max, factor 0.5, patience 3) halves the learning rate when validation "
    f"PR-AUC stops improving; training stops early after {PATIENCE} epochs without improvement, with a "
    f"cap of {MAX_EPOCHS} epochs. The learning rate was reduced {lr_drops} time(s). Result: "
    f"best validation PR-AUC **{best_ap:.4f}** at epoch {best_epoch}; {stop_note}.\n",
    "| Epoch | Train loss | Validation PR-AUC | Learning rate |",
    "|---|---|---|---|",
] + [f"| {e} | {l:.4f} | {a:.4f} | {lr:.6f} |" for e, l, a, lr in history] + [
    "",
    "The best weights were saved with `torch.save(model.state_dict(), \"models/cancel_mlp.pt\")`, "
    "reloaded into a freshly constructed model, and the validation logits matched "
    f"(maximum absolute difference {max_diff:.2e}, below 1e-6; asserted in the code).\n",
    "[Write in your own words: what the learning-rate column shows about the scheduler and why "
    "early stopping protects against overfitting.]\n",
]

with open("reports/partB_neural_challenger.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("written: reports/partB_neural_challenger.md")