"""Part A analysis: merge (task 5), NumPy exercise (task 6), EDA (task 7),
hypothesis tests (task 8). Everything is computed on the TRAIN set only.
Results are written as Markdown to reports/partA_analysis.md.
"""
import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
WEATHERS = ["clear", "heavy_rain", "rain"]


def md_table(df, floatfmt="{:.4f}"):
    """Render a DataFrame as a Markdown table (no extra libraries needed)."""
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for v in row:
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------- task 5
def merge_tables(train_imp, restaurants, customers):
    m = train_imp.merge(restaurants, on="restaurant_id", how="left",
                        indicator="_merge_restaurant")
    cust = customers.drop(columns=["city"])  # avoid a duplicate city column
    m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
    assert not (m["_merge_restaurant"] == "left_only").any(), "orders without a restaurant"
    assert not (m["_merge_customer"] == "left_only").any(), "orders without a customer"
    return m


def pandas_tables(m):
    a = (m.groupby(["city", "weather"])
          .agg(mean_delivery_time=("delivery_time_min", "mean"),
               order_count=("order_id", "count"),
               cancellation_rate=("cancelled", "mean"))
          .reset_index())
    b = (m.groupby("city")["delivery_time_min"]
          .apply(lambda s: (s > 60).mean() * 100)
          .rename("pct_orders_above_60_min").to_frame())
    return a, b


# ------------------------------------------------------------------- task 6
def numpy_tables(m):
    """Boolean masks + matrix products; no Python loops over rows."""
    y = m["delivery_time_min"].to_numpy(dtype=float)
    city = m["city"].to_numpy(dtype=str)
    weather = m["weather"].to_numpy(dtype=str)
    cities = np.unique(city)                       # sorted, 5 cities
    wthr = np.array(WEATHERS)

    C = city[:, None] == cities[None, :]           # n x 5 boolean mask
    W = weather[:, None] == wthr[None, :]          # n x 3 boolean mask

    pct_above_60 = (C & (y > 60)[:, None]).sum(axis=0) / C.sum(axis=0) * 100
    sums = C.T.astype(float) @ (W * y[:, None])    # 5 x 3 sum of delivery time
    counts = C.T.astype(float) @ W.astype(float)   # 5 x 3 order counts
    mean_matrix = sums / counts
    return cities, wthr, pct_above_60, mean_matrix


def check_numpy_vs_pandas(m, tol=1e-6):
    a, b = pandas_tables(m)
    cities, wthr, pct, mat = numpy_tables(m)
    pd_pct = b.loc[cities, "pct_orders_above_60_min"].to_numpy()
    pd_mat = (a.pivot(index="city", columns="weather", values="mean_delivery_time")
               .loc[cities, wthr].to_numpy())
    diff_pct = float(np.max(np.abs(pct - pd_pct)))
    diff_mat = float(np.max(np.abs(mat - pd_mat)))
    assert diff_pct <= tol, f"NumPy % above 60 != pandas (max diff {diff_pct})"
    assert diff_mat <= tol, f"NumPy mean matrix != pandas (max diff {diff_mat})"
    return cities, wthr, pct, mat, diff_pct, diff_mat


# ------------------------------------------------------------------- task 7
def data_quality_table(raw, clean_audit_counts):
    """One row per dimension. Counts are on the RAW file (before cleaning)."""
    r = raw
    n_items0 = int((r["items"] == 0).sum())
    n_negdist = int((r["distance_km"] < 0).sum())
    n_na_text = int((r["weather"].astype(str).str.strip() == "NA").sum())
    n_missing_rows = int((r[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1)
                          | (r["weather"].astype(str).str.strip() == "NA")).sum())
    ts = r["order_ts"].astype(str).str.strip()
    n_dayfirst = int((~ts.str.match(r"^\d{4}-\d{2}-\d{2} ")).sum())
    n_city_bad = int((~r["city"].isin(["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"])).sum())
    n_val_text = int(r["order_value_inr"].astype(str).str.contains("INR").sum())
    n_consistency = int(((~ts.str.match(r"^\d{4}-\d{2}-\d{2} "))
                         | (~r["city"].isin(["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]))
                         | r["order_value_inr"].astype(str).str.contains("INR")).sum())
    rows = {
        "accuracy": (f"{n_items0} orders with 0 items and {n_negdist} orders with negative "
                     f"distance_km", n_items0 + n_negdist, "cleaning step 4"),
        "completeness": (f"missing distance_km / prep_time_min / rider_load and {n_na_text} "
                         f"weather values stored as the text 'NA'", n_missing_rows,
                         "step 2 (NA text -> missing); remaining gaps imputed in task 4"),
        "consistency": (f"{n_dayfirst} dates in dd/mm/YYYY, {n_city_bad} city spellings/case "
                        f"variants (incl. Bangalore), {n_val_text} order values stored as "
                        f"'INR x,xxx' text", n_consistency, "steps 2 and 3"),
        "timeliness": ("timestamps outside 2026-01-01..2026-06-30 or in the future: none found",
                       clean_audit_counts["ts_outside"], "none needed"),
    }
    return pd.DataFrame(rows, index=["defect found", "rows affected (raw file)",
                                     "fixed by"]).T.rename_axis("dimension")


def eda(train_imp):
    t = train_imp
    skew = pd.DataFrame({
        "before log": [t["delivery_time_min"].skew(), t["order_value_inr"].skew()],
        "after log": [np.log(t["delivery_time_min"]).skew(), np.log(t["order_value_inr"]).skew()],
    }, index=["delivery_time_min", "order_value_inr"]).rename_axis("variable")
    feats = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load",
             "promo_used", "is_value_outlier"]
    corr = t[feats].corrwith(t["delivery_time_min"])
    top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
    top3 = top3.to_frame("pearson r").rename_axis("feature")
    return skew, top3


# ------------------------------------------------------------------- task 8
def hypothesis_tests(t):
    out = {}
    y = "delivery_time_min"

    # 8.i normality, then t-test or Mann-Whitney
    clear = t.loc[t["weather"] == "clear", y].sample(500, random_state=42)
    rain = t.loc[t["weather"] == "rain", y].sample(500, random_state=42)
    sw_c, sw_r = stats.shapiro(clear), stats.shapiro(rain)
    both_normal = sw_c.pvalue > ALPHA and sw_r.pvalue > ALPHA
    if both_normal:
        res = stats.ttest_ind(clear, rain)
        name = "independent two-sample t-test"
    else:
        res = stats.mannwhitneyu(clear, rain, alternative="two-sided")
        name = "Mann-Whitney U test"
    out["i"] = dict(sw_clear=sw_c, sw_rain=sw_r, both_normal=both_normal, test=name,
                    stat=float(res.statistic), p=float(res.pvalue),
                    mean_clear=float(clear.mean()), mean_rain=float(rain.mean()))

    # 8.ii ANOVA or Kruskal-Wallis across the five cities
    groups = [g[y].to_numpy() for _, g in t.groupby("city")]
    if both_normal:
        r2 = stats.f_oneway(*groups); n2 = "one-way ANOVA"
    else:
        r2 = stats.kruskal(*groups); n2 = "Kruskal-Wallis test"
    city_means = t.groupby("city")[y].mean().round(2)
    out["ii"] = dict(test=n2, stat=float(r2.statistic), p=float(r2.pvalue),
                     means=city_means)

    # 8.iii chi-square independence payment_mode x cancelled
    obs = pd.crosstab(t["payment_mode"], t["cancelled"])
    chi2, p3, dof, exp = stats.chi2_contingency(obs)
    exp = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
    out["iii"] = dict(obs=obs, exp=exp, chi2=float(chi2), p=float(p3), dof=int(dof))

    # 8.iv 95% CI of the mean
    n = len(t); xbar = t[y].mean(); s = t[y].std(ddof=1)
    half = 1.96 * s / np.sqrt(n)
    out["iv"] = dict(n=n, xbar=float(xbar), s=float(s), lo=float(xbar - half),
                     hi=float(xbar + half))
    return out


def decision(p):
    return "reject H0" if p < ALPHA else "fail to reject H0"
