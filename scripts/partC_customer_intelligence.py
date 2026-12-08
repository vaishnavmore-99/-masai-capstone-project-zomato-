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