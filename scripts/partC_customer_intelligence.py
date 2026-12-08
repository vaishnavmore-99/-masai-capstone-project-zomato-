"""Part C: customer segmentation, anomaly detection and restaurant recommendation.
Run from the repo root:   python scripts/partC_customer_intelligence.py
Built step by step.  Step 1 = tasks 1-2 (segmentation, profiles, PCA).
Every random seed is 42.  The report is written when the script ends (see write_report).
"""
import atexit
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # always run from the repo root

SEED = 42
REPORT_PATH = "reports/partC_customer_intelligence.md"
report = []                                  # lines of the report; every step appends to it


def write_report():
    """Runs automatically when the script ends, so new blocks can simply be added at the END."""
    os.makedirs("reports", exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(report))
    print(f"written: {REPORT_PATH}")


atexit.register(write_report)


def md_table(header, rows):
    """Small helper that turns a header list and a list of rows into Markdown table lines."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return lines


# ============================================================ TASK 1: segmentation
customers = pd.read_csv("data/customers.csv")
FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
X = StandardScaler().fit_transform(customers[FEATURES])
print(f"Customers: {len(customers):,}; features standardised: {', '.join(FEATURES)}")


def dunn_index(points, labels):
    """Dunn index from its definition: (smallest distance between points of DIFFERENT clusters)
    divided by (largest distance between two points of the SAME cluster)."""
    dist = squareform(pdist(points))
    same = labels[:, None] == labels[None, :]
    return float(dist[~same].min() / dist[same].max())


k_rows, models = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    models[k] = km
    k_rows.append((k, float(km.inertia_), dunn_index(X, km.labels_)))

print("K   within-cluster SS   Dunn index")
for k, wss, dunn in k_rows:
    print(f"{k}   {wss:>16.1f}   {dunn:.4f}")

wss = {k: w for k, w, _ in k_rows}
dunn = {k: d for k, _, d in k_rows}
drop = {k: (wss[k - 1] - wss[k]) / wss[k - 1] for k in range(3, 8)}       # relative WSS drop at K
# Elbow: the K after which the extra clusters buy much less. Dunn: separation of the clusters.
best_dunn_k = max(dunn, key=dunn.get)
elbow_k = max(range(3, 8), key=lambda k: drop[k] - (drop[k + 1] if k + 1 in drop else 0))
chosen_k = best_dunn_k
print(f"Elbow after K = {elbow_k}; highest Dunn index at K = {best_dunn_k}; chosen K = {chosen_k}")

report += [
    "# Part C: customer segmentation, anomaly detection and restaurant recommendation\n",
    "## Task 1: segmentation\n",
    f"The four behavioural columns of `customers.csv` ({', '.join(f'`{f}`' for f in FEATURES)}) were "
    "standardised and clustered with K-Means (10 initialisations, seed 42) for K from 2 to 7. The Dunn "
    "index is the smallest distance between points of different clusters divided by the largest "
    "distance between two points of the same cluster, computed from this definition for every K.\n",
] + md_table(["K", "Within-cluster sum of squares", "Dunn index", "WSS drop from K-1"],
             [(k, f"{w:.1f}", f"{d:.4f}", "n/a" if k == 2 else f"{drop[k]:.1%}") for k, w, d in k_rows]) + [
    "",
    f"**Choice of K = {chosen_k}.** Within-cluster sum of squares: adding a cluster from K={chosen_k - 1} "
    f"to K={chosen_k} cuts it by {drop[chosen_k]:.1%}, while the next step to K={chosen_k + 1} cuts it by "
    f"only {drop.get(chosen_k + 1, float('nan')):.1%}, so the curve bends (the elbow) at K={elbow_k}. "
    f"Dunn index: it is highest at K={best_dunn_k} ({dunn[best_dunn_k]:.4f}), which means the "
    "clusters are most compact and best separated there. [Rewrite this justification in your own words.]\n",
]

# ============================================================ TASK 2: profiles and PCA
km = models[chosen_k]
customers["segment"] = km.labels_
profile = customers.groupby("segment")[FEATURES].mean()
sizes = customers["segment"].value_counts().sort_index()

# Business names and one action per segment, derived from each segment's own profile.
names, actions = {}, {}
if chosen_k == 3:
    promo_seg = profile["promo_share"].idxmax()
    night_seg = profile["late_night_share"].idxmax()
    other_seg = next(s for s in profile.index if s not in (promo_seg, night_seg))
    names[promo_seg] = "Frequent promo-driven regulars"
    actions[promo_seg] = ("Replace blanket coupons with a loyalty or subscription tier that rewards "
                          "order frequency, so margin is not given away on orders they would place anyway.")
    names[night_seg] = "High-spend night owls"
    actions[night_seg] = ("Offer late-night premium bundles and make sure enough riders are rostered "
                          "after 10 pm, since this group orders big and late.")
    names[other_seg] = "Occasional budget orderers"
    actions[other_seg] = ("Send a win-back nudge such as free delivery on the next order after 14 days "
                          "of inactivity to raise their order frequency.")
else:
    for s in profile.index:
        names[s], actions[s] = f"Segment {s}", "[write one concrete marketing or operations action]"

print(f"Segment profiles for K = {chosen_k}:")
for s in profile.index:
    row = profile.loc[s]
    print(f"  segment {s} ({names[s]}): size {sizes[s]}, orders/month {row['monthly_orders']:.2f}, "
          f"order value {row['avg_order_value_inr']:.1f}, promo share {row['promo_share']:.3f}, "
          f"late-night share {row['late_night_share']:.3f}")

pca = PCA(n_components=4, random_state=SEED).fit(X)
ratios = pca.explained_variance_ratio_
assert abs(ratios.sum() - 1.0) < 1e-6, "explained-variance ratios must sum to 1"
n95 = int(np.searchsorted(np.cumsum(ratios), 0.95) + 1)
centroid_xy = pca.transform(km.cluster_centers_)[:, :2]                 # centroids in PCA space
print("PCA explained-variance ratios:", ", ".join(f"PC{i + 1} {r:.4f}" for i, r in enumerate(ratios)),
      f"(sum {ratios.sum():.6f}); components for 95%: {n95}")

report += [
    "## Task 2: segment profiles and dimensionality reduction\n",
    f"Profiles for K = {chosen_k} (means are of the original, unscaled columns):\n",
] + md_table(["Segment", "Business name", "Customers", "Orders per month", "Average order value (INR)",
              "Promo share", "Late-night share", "Recommended action"],
             [(s, names[s], int(sizes[s]), f"{profile.loc[s, 'monthly_orders']:.2f}",
               f"{profile.loc[s, 'avg_order_value_inr']:.1f}", f"{profile.loc[s, 'promo_share']:.3f}",
               f"{profile.loc[s, 'late_night_share']:.3f}", actions[s]) for s in profile.index]) + [
    "",
    "[Rewrite the business names and actions in your own words.]\n",
    "**PCA on the four standardised features, explained-variance ratio per component:**\n",
] + md_table(["Component", "Explained variance ratio", "Cumulative"],
             [(f"PC{i + 1}", f"{r:.4f}", f"{np.cumsum(ratios)[i]:.4f}") for i, r in enumerate(ratios)]) + [
    "",
    f"The ratios sum to {ratios.sum():.6f}. **{n95} components** are needed to keep 95 percent of the variance.\n",
    "**Two-dimensional PCA coordinates of each cluster centroid:**\n",
] + md_table(["Segment", "PC1", "PC2"],
             [(f"{s} ({names[s]})", f"{centroid_xy[s, 0]:+.3f}", f"{centroid_xy[s, 1]:+.3f}")
              for s in profile.index]) + [
    "",
    "**A limitation of PCA for these data (two sentences, rewrite in your own words):** [PCA keeps "
    "directions of largest variance, not directions that separate segments, and each component mixes "
    "all four columns, so the axes have no direct business meaning. With only four features the "
    "two-dimensional view also hides part of the variance, so clusters can overlap in the plot even "
    "when they are well separated in the full space.]\n",
]

# ============================================================ TASK 3: anomaly detection
# Cleaned orders = training and test together (Part A split files). Missing numeric values are
# imputed with the median. Truth = the 120 injected abnormal baskets in anomaly_truth.csv.
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
NUM_COLS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
orders[NUM_COLS] = orders[NUM_COLS].fillna(orders[NUM_COLS].median())
truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
is_true = orders["order_id"].isin(truth_ids).to_numpy()
n_true = int(is_true.sum())
print(f"Cleaned orders: {len(orders):,}; true abnormal baskets present: {n_true} (file lists {len(truth_ids)})")


def score_flags(flagged):
    """Flagged count, true positives, precision, recall and F1 against anomaly_truth.csv."""
    flagged = np.asarray(flagged, dtype=bool)
    n_flag = int(flagged.sum())
    tp = int((flagged & is_true).sum())
    precision = tp / n_flag if n_flag else 0.0
    recall = tp / n_true if n_true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return n_flag, tp, precision, recall, f1


value = orders["order_value_inr"]
z = (value - value.mean()) / value.std(ddof=0)                  # (a) z-score rule, |z| > 3
flag_z = (z.abs() > 3).to_numpy()
q1, q3 = value.quantile([0.25, 0.75])                           # (b) IQR rule on order_value_inr
iqr = q3 - q1
fence_lo, fence_hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
flag_iqr = ((value < fence_lo) | (value > fence_hi)).to_numpy()


def isolation_flags(contamination):
    forest = IsolationForest(contamination=contamination, random_state=SEED)   # (c) five features
    return forest.fit_predict(orders[NUM_COLS]) == -1


methods = [("(a) z-score on order_value_inr (abs z > 3)", flag_z),
           ("(b) IQR rule on order_value_inr (1.5 x IQR)", flag_iqr),
           ("(c) isolation forest (contamination 0.01)", isolation_flags(0.01))]
method_scores = [(name, *score_flags(flags)) for name, flags in methods]
print("Method                                        flagged   TP  precision  recall      F1")
for name, n_flag, tp, p, r, f in method_scores:
    print(f"{name:<45} {n_flag:>7} {tp:>4}  {p:>9.4f} {r:>7.4f} {f:>7.4f}")
print(f"z-score upper limit = {value.mean() + 3 * value.std(ddof=0):.0f} INR; "
      f"IQR fences = [{fence_lo:.0f}, {fence_hi:.0f}] INR")

report += [
    "## Task 3: anomaly detection with three methods\n",
    f"Cleaned orders: {len(orders):,} (training and test files together; missing numeric values filled "
    f"with the median). `anomaly_truth.csv` marks {n_true} abnormal baskets present in these orders. "
    "(a) flags an absolute z-score above 3 for `order_value_inr`; (b) flags values outside Q1 - 1.5 IQR and Q3 + 1.5 IQR "
    "(fences "
    f"{fence_lo:.0f} to {fence_hi:.0f} INR); (c) is an isolation forest (contamination 0.01, seed 42, "
    "100 trees) on `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`.\n",
] + md_table(["Method", "Flagged", "True positives", "Precision", "Recall", "F1"],
             [(n, nf, tp, f"{p:.4f}", f"{r:.4f}", f"{f:.4f}") for n, nf, tp, p, r, f in method_scores]) + [""]

# ============================================================ TASK 4: sensitivity and limits
cont_rows = [(c, *score_flags(isolation_flags(c))) for c in (0.005, 0.01, 0.02)]
print("Isolation forest sensitivity:  contamination  flagged   TP  precision  recall      F1")
for c, n_flag, tp, p, r, f in cont_rows:
    print(f"                               {c:<13} {n_flag:>7} {tp:>4}  {p:>9.4f} {r:>7.4f} {f:>7.4f}")

skew_all = float(skew(value))
skew_log = float(skew(np.log(value)))
std_with = float(value.std(ddof=0))
std_without = float(value[~is_true].std(ddof=0))
print(f"Skewness of order_value_inr: {skew_all:.2f} (log: {skew_log:.2f}); std with anomalies "
      f"{std_with:.0f}, without {std_without:.0f} (x{std_with / std_without:.1f})")

best = max(method_scores, key=lambda m: m[-1])                  # highest F1 in the task 3 table
z_row, iqr_row = method_scores[0], method_scores[1]
strong_skew = skew_all > 1
masking = std_with / std_without > 1.5
print(f"Best method by F1: {best[0]}; strong skew present: {strong_skew}; masking present: {masking}")

min_anomaly = float(value[is_true].min())
z_limit = float(value.mean() + 3 * value.std(ddof=0))
if best is z_row:
    deployment = (
        f"Deploy the z-score rule. In my table it has the highest F1 ({z_row[-1]:.3f}: {z_row[2]} of the "
        f"{n_true} abnormal baskets found with {z_row[1] - z_row[2]} false alarms), against "
        f"{iqr_row[-1]:.3f} for the IQR rule and {method_scores[2][-1]:.3f} for the isolation forest, and it "
        f"needs no contamination setting, whose wrong value cuts the forest's F1 to "
        f"{min(r[-1] for r in cont_rows):.3f}. The z-score failure conditions are present here: "
        f"`order_value_inr` is strongly skewed (skewness {skew_all:.2f}) and the extreme baskets inflate "
        f"the standard deviation {std_with / std_without:.1f} times ({std_with:.0f} against "
        f"{std_without:.0f}), lifting the limit to {z_limit:.0f} INR. It still works only because every "
        f"abnormal basket is above {min_anomaly:.0f} INR; milder anomalies would be masked.")
else:
    deployment = (
        f"Deploy the method with the highest F1 in my table: {best[0]} (F1 {best[-1]:.3f}). The z-score "
        f"rule reaches {z_row[-1]:.3f}. Its failure conditions are "
        f"{'present' if (strong_skew or masking) else 'absent'} here: skewness of `order_value_inr` is "
        f"{skew_all:.2f} and the extremes inflate the standard deviation {std_with / std_without:.1f} times.")
deploy_words = len(deployment.split())
assert deploy_words <= 120, f"deployment paragraph has {deploy_words} words; the limit is 120"
print(f"Deployment paragraph ({deploy_words} words): {deployment}")

report += [
    "## Task 4: sensitivity and limits\n",
    "The isolation forest was rerun with three contamination settings (seed 42, same five features):\n",
] + md_table(["Contamination", "Flagged", "True positives", "Precision", "Recall", "F1"],
             [(c, nf, tp, f"{p:.4f}", f"{r:.4f}", f"{f:.4f}") for c, nf, tp, p, r, f in cont_rows]) + [
    "",
    f"Evidence for the z-score question: skewness of `order_value_inr` is {skew_all:.2f} "
    f"({skew_log:.2f} after a log transform), and the standard deviation is {std_with:.0f} with the "
    f"abnormal baskets but {std_without:.0f} without them.\n",
    f"**Which method to deploy ({deploy_words} words; draft, rewrite in your own words, at most 120 "
    "words):**\n",
    deployment + "\n",
]