"""Run all of Part A from the repository root:  python scripts/partA_clean_and_audit.py

Writes: reports/partA_data_audit.md, reports/partA_analysis.md,
        data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import analysis_partA as A
import cleaning as C

REFERENCE_CLEAN_ROWS = 11960

# ---- tasks 2-3: load, clean, assert
raw = C.load_raw()
clean = C.clean_orders(raw)
C.assert_clean(clean)
print("cleaned rows:", len(clean))
assert len(clean) == REFERENCE_CLEAN_ROWS, f"expected {REFERENCE_CLEAN_ROWS}, got {len(clean)}"

# ---- task 4: split first, then outlier flag, save, then impute, save
train, test = C.split_train_test(clean)
train, test = C.flag_outliers(train, test)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
train_imp, test_imp, fills = C.impute_train_test(train, test)
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
print("train/test rows:", len(train), len(test))
print("Training-only: outlier fences, imputation values, skewness, correlations and all test statistics use the TRAIN set; the test set is never used to compute them.")

# ---- task 5: merge + pandas tables (reload the saved imputed file)
train_imp = pd.read_csv("data/train_imputed.csv")
merged = A.merge_tables(train_imp, pd.read_csv("data/restaurants.csv"),
                        pd.read_csv("data/customers.csv"))
tab_a, tab_b = A.pandas_tables(merged)

# ---- task 6: NumPy versions, asserted equal to pandas within 1e-6
cities, wthr, pct, mat, diff_pct, diff_mat = A.check_numpy_vs_pandas(merged, tol=1e-6)
print(f"NumPy vs pandas max absolute difference: per-city % = {diff_pct:.2e}, 5x3 matrix = {diff_mat:.2e} (limit 1e-6)")
np_pct = pd.DataFrame({"pct_orders_above_60_min": pct}, index=pd.Index(cities, name="city"))
np_mat = pd.DataFrame(mat, index=pd.Index(cities, name="city"), columns=wthr)

# ---- task 7: EDA
skew, top3 = A.eda(train_imp)
ts_bad = int((~clean["order_ts"].between(C.TS_MIN, C.TS_MAX)).sum()
             + (clean["order_ts"] > pd.Timestamp.now()).sum())
dq = A.data_quality_table(raw, {"ts_outside": ts_bad})

# ---- task 8: hypothesis tests
H = A.hypothesis_tests(train_imp)
i, ii, iii, iv = H["i"], H["ii"], H["iii"], H["iv"]

# ---- write the analysis report
L = []
w = L.append
w("# Part A analysis report (training set only)\n")
w(f"Cleaned rows: {len(clean):,}. Train: {len(train):,}. Test: {len(test):,}. "
  f"All statistics below use the imputed training set ({len(train_imp):,} rows).\n")

w("## Task 5: merged-table summaries (pandas)\n")
w("### (a) By city and weather\n")
w(A.md_table(tab_a.set_index(["city", "weather"]).reset_index().set_index("city"), "{:.4f}"))
w("\n### (b) Percentage of orders with delivery_time_min above 60\n")
w(A.md_table(tab_b))

w("\n## Task 6: NumPy recomputation (agrees with pandas within 1e-6)\n")
w("### (a) Percentage of orders per city above 60 minutes\n")
w(A.md_table(np_pct))
w("\n### (b) 5 x 3 matrix of mean delivery time (city x weather)\n")
w(A.md_table(np_mat))

w("\n## Task 7: exploratory analysis\n")
w("### Skewness of delivery_time_min and order_value_inr\n")
w(A.md_table(skew))
w("\n### Three features most correlated with delivery_time_min\n")
w(A.md_table(top3))
w("\n### Data-quality table\n")
w(A.md_table(dq, "{:.0f}"))

w("\n## Task 8: hypothesis tests (alpha = 0.05)\n")
w("### 8.1 Clear vs rain weather\n")
w(f"- Shapiro-Wilk, clear (n=500): W={i['sw_clear'].statistic:.4f}, p={i['sw_clear'].pvalue:.4g}")
w(f"- Shapiro-Wilk, rain (n=500): W={i['sw_rain'].statistic:.4f}, p={i['sw_rain'].pvalue:.4g}")
w(f"- Both samples look normal: **{i['both_normal']}**, so the test used is the **{i['test']}**.")
w("- H0: mean delivery time is the same in clear and rain weather.")
w("- H1: mean delivery time differs between clear and rain weather.")
w(f"- Sample means: clear = {i['mean_clear']:.2f} min, rain = {i['mean_rain']:.2f} min.")
w(f"- Test statistic = {i['stat']:.4f}, p-value = {i['p']:.4g}, alpha = 0.05.")
w(f"- Decision: {A.decision(i['p'])}. " + ("Business meaning: rainy weather really does change delivery time, so ETAs shown to customers should account for weather."
  if i['p'] < 0.05 else "Business meaning: no evidence that rain changes delivery time, so weather need not adjust ETAs."))
w("- Type I error here: concluding that rain changes delivery time when it really does not.")
w("- Type II error here: failing to notice a real rain effect on delivery time.\n")

w("### 8.2 Delivery time across the five cities\n")
w("- H0: mean delivery time is equal in all five cities.")
w("- H1: at least one city has a different mean delivery time.")
w(f"- Test: {ii['test']} (chosen from the normality check in 8.1). "
  f"Statistic = {ii['stat']:.4f}, p-value = {ii['p']:.4g}, alpha = 0.05.")
w(f"- Decision: {A.decision(ii['p'])}. " + ("Business meaning: at least one city is slower or faster, so ETAs may need city-specific handling."
  if ii['p'] < 0.05 else "Business meaning: delivery time does not differ meaningfully by city, so one ETA approach can serve all five cities."))
w("- City means (min): " + ", ".join(f"{c} {v}" for c, v in ii["means"].items()) + ".\n")

w("### 8.3 payment_mode vs cancelled (chi-square test of independence)\n")
w("- H0: payment_mode and cancelled are independent.")
w("- H1: payment_mode and cancelled are associated.")
w("\nObserved frequencies:\n")
w(A.md_table(iii["obs"], "{:.0f}"))
w("\nExpected frequencies:\n")
w(A.md_table(iii["exp"], "{:.2f}"))
w(f"\n- chi-square = {iii['chi2']:.4f}, dof = {iii['dof']}, p-value = {iii['p']:.4g}, alpha = 0.05.")
w(f"- Decision: {A.decision(iii['p'])}. " + ("Business meaning: cancellation rates differ by payment mode, so payment mode is worth using when judging cancellation risk."
  if iii['p'] < 0.05 else "Business meaning: no evidence that cancellation depends on payment mode."))
w("- A significant association does not prove that payment mode causes cancellation; "
  "other factors (for example distance or order value) may drive both.\n")

w("### 8.4 95 percent confidence interval for mean delivery_time_min\n")
w(f"- n = {iv['n']:,}, x-bar = {iv['xbar']:.4f}, s = {iv['s']:.4f}")
w(f"- CI = x-bar ± 1.96 · s/√n = [{iv['lo']:.4f}, {iv['hi']:.4f}] minutes.")
w("- Interpretation: if we repeated the sampling many times, about 95 percent of intervals "
  "built this way would contain the true mean.\n")

with open("reports/partA_analysis.md", "w", encoding="utf-8") as f:
    f.write("\n".join(L))
print("Part A finished: reports/partA_data_audit.md and reports/partA_analysis.md written")
