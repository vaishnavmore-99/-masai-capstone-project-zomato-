"""Part B, Stage 3: neural-network challenger (PyTorch).  Run from the repo root:
    python scripts/partB_neural_challenger.py
Built step by step.  Step 1 = tasks 17 and 18 (model, parameter count, loss, optimiser).
Uses the SAME fitted preprocessing as Stage 2 (loaded from models/cancel_pipeline.joblib).
RULE: the test set is only used to REPORT figures, never to choose anything.
"""
import json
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

# ------------------------------------------------------------- TASK 21
# Test-set comparison: Stage 2 model versus the network. Each model uses a threshold chosen by
# COST on non-test predictions: Stage 2 on training out-of-fold predictions (task 14), the network
# on its validation predictions here. The test set is only used to report.
COST_FN, COST_FP = 120, 15


def cost_per_1000(y_true, flagged):
    y_true, flagged = np.asarray(y_true), np.asarray(flagged)
    fn = int(np.sum((y_true == 1) & (~flagged)))
    fp = int(np.sum((y_true == 0) & flagged))
    return (COST_FN * fn + COST_FP * fp) / len(y_true) * 1000, fn, fp


def best_threshold(y_true, proba):
    grid = np.round(np.arange(5, 96) / 100, 2)                 # 0.05, 0.06, ..., 0.95
    costs = [cost_per_1000(y_true, proba >= t)[0] for t in grid]
    return float(grid[int(np.argmin(costs))])


sigmoid = lambda z: 1 / (1 + np.exp(-z))                       # noqa: E731
nn_threshold = best_threshold(y_val, sigmoid(predict_logits(model, X_val)))   # validation only
nn_test_proba = sigmoid(predict_logits(model, X_test))

with open("models/cancel_threshold.json", encoding="utf-8") as fh:
    stage2_info = json.load(fh)
stage2_threshold = float(stage2_info["threshold"])
stage2_test_proba = stage2_pipe.predict_proba(test.drop(columns=[TARGET]))[:, 1]

comparison = []
for label, proba, thr in [("Stage 2: logistic regression", stage2_test_proba, stage2_threshold),
                          ("Neural network (MLP)", nn_test_proba, nn_threshold)]:
    flagged = proba >= thr
    cost, fn, fp = cost_per_1000(y_test, flagged)
    tp = int(np.sum((y_test == 1) & flagged))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    ap = float(average_precision_score(y_test, proba))
    comparison.append((label, thr, ap, recall, precision, cost))
    print(f"{label}: threshold {thr:.2f}  test PR-AUC {ap:.4f}  recall {recall:.4f}  "
          f"precision {precision:.4f}  cost {cost:.1f} INR per 1,000 orders")

(s2_label, s2_thr, s2_ap, s2_rec, s2_prec, s2_cost) = comparison[0]
(nn_label, nn_thr, nn_ap, nn_rec, nn_prec, nn_cost) = comparison[1]
nn_wins = nn_cost < s2_cost * 0.97 and nn_ap > s2_ap            # clearly better on both counts
if nn_wins:
    recommendation = (
        f"Serve the neural network. On the test set it has a higher precision-recall AUC "
        f"({nn_ap:.3f} against {s2_ap:.3f}) and a lower operating cost (INR {nn_cost:.0f} against "
        f"INR {s2_cost:.0f} per 1,000 orders) at cost-chosen thresholds. The gain comes with a price: "
        f"its {torch_count:,} weights cannot be read directly, so operations teams lose the simple "
        f"coefficient explanations of the logistic regression, and it needs a deep-learning runtime "
        f"and a more careful retraining routine. Because the cost saving is real, serve it, keep the "
        f"logistic regression as a fallback, and use SHAP to explain individual flags.")
else:
    recommendation = (
        f"Serve the Stage 2 logistic regression. On the test set its precision-recall AUC is "
        f"{s2_ap:.3f} against {nn_ap:.3f} for the network, and its operating cost is INR {s2_cost:.0f} "
        f"against INR {nn_cost:.0f} per 1,000 orders, so the network buys no accuracy that pays for its "
        f"complexity. The logistic regression is interpretable: each coefficient shows how a feature "
        f"moves cancellation risk, which operations and auditors can check, whereas the network's "
        f"{torch_count:,} weights cannot be read directly. It is also cheaper to run and retrain, "
        f"needing no deep-learning runtime. Keep the network as a challenger and revisit it if data "
        f"or features grow.")
word_count = len(recommendation.split())
assert word_count <= 150, f"recommendation has {word_count} words; the limit is 150"
print(f"Recommendation ({word_count} words): {recommendation}")

report += [
    "## Task 21: comparison on the test set\n",
    "Each model uses a decision threshold chosen by cost (INR 120 per missed cancellation, INR 15 per "
    "unnecessary call) on non-test predictions: the Stage 2 threshold comes from training out-of-fold "
    "predictions (task 14), the network's from its validation predictions. The test set is used only "
    "to report.\n",
    "| Model | Threshold | Test PR-AUC | Recall | Precision | Cost (INR per 1,000 orders) |",
    "|---|---|---|---|---|---|",
] + [f"| {l} | {t:.2f} | {a:.4f} | {r:.4f} | {p:.4f} | {c:.1f} |"
     for l, t, a, r, p, c in comparison] + [
    "",
    f"**Recommendation ({word_count} words; draft, rewrite in your own words, at most 150 words):**\n",
    recommendation + "\n",
]

with open("reports/partB_neural_challenger.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("written: reports/partB_neural_challenger.md")