import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv("analysis_samples.csv")
plots_dir = Path("plots_week2")
plots_dir.mkdir(exist_ok=True)

channels = ["A","B","C","D","E","F","G","H","R","I","S","J","T","U","V","W","K","L"]
raw_cols = [f"raw_{c}" for c in channels]
aw_cols = [f"aw_{c}" for c in channels]


def get_scores(y_true, y_pred):
    rmse = root_mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return rmse, mae, r2


def run_cv_for_fruit(data, feature_cols, n_comp=5):
    # group by fruit_id so both sides of one fruit stay in the same fold
    gkf = GroupKFold(n_splits=5)
    y = data["brix_value"].values
    groups = data["fruit_id"].values
    X = data[feature_cols].values

    pred_fruit_mean = np.zeros(len(data))
    pred_var_mean = np.zeros(len(data))
    pred_pls = np.zeros(len(data))

    for train_idx, test_idx in gkf.split(X, y, groups):
        train_df = data.iloc[train_idx]
        test_df = data.iloc[test_idx]

        # baseline 1: overall training mean
        overall_mean = train_df["brix_value"].mean()
        pred_fruit_mean[test_idx] = overall_mean

        # baseline 2: variety-wise training mean (fallback to overall mean)
        var_means = train_df.groupby("variety")["brix_value"].mean().to_dict()
        pred_var_mean[test_idx] = test_df["variety"].map(var_means).fillna(overall_mean).values

        # scale features inside the training fold only
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_test = scaler.transform(X[test_idx])

        pls = PLSRegression(n_components=n_comp)
        pls.fit(X_train, y[train_idx])
        pred_pls[test_idx] = pls.predict(X_test).ravel()

    return {
        "Fruit Mean": get_scores(y, pred_fruit_mean),
        "Variety Mean": get_scores(y, pred_var_mean),
        "PLS": get_scores(y, pred_pls),
    }


results = []

for fruit in ["Guava", "Mango"]:
    # run on all samples with raw features
    sub_all = df[df["fruit_type"] == fruit].reset_index(drop=True)
    res_raw = run_cv_for_fruit(sub_all, raw_cols, n_comp=5)

    for name, (rmse, mae, r2) in res_raw.items():
        label = "PLS (Raw, 5 comp)" if name == "PLS" else name
        results.append({"Fruit": fruit, "Model": label, "n": len(sub_all), "RMSE": rmse, "MAE": mae, "R2": r2})

    # run on matched samples only with white-referenced features
    sub_matched = df[(df["fruit_type"] == fruit) & (df["ref_matched"])].reset_index(drop=True)
    res_aw = run_cv_for_fruit(sub_matched, aw_cols, n_comp=5)
    rmse, mae, r2 = res_aw["PLS"]
    results.append({"Fruit": fruit, "Model": "PLS (White-Ref A^W, 5 comp)", "n": len(sub_matched), "RMSE": rmse, "MAE": mae, "R2": r2})

res_df = pd.DataFrame(results)
print("=== 5-Fold Fruit-Grouped CV Results (Week 2 Sanity Check) ===")
print(res_df.round(3).to_string(index=False))

# plot RMSE comparison for Guava and Mango
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, fruit in zip(axes, ["Guava", "Mango"]):
    sub = res_df[res_df["Fruit"] == fruit]
    ax.bar(sub["Model"], sub["RMSE"], color=["gray", "silver", "steelblue", "darkorange"])
    ax.set_title(f"{fruit} (5-Fold Grouped CV)")
    ax.set_ylabel("RMSE (°Brix)")
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(plots_dir / "fig4_baseline_vs_pls.png", dpi=150)
plt.close()
print("\nSaved plots_week2/fig4_baseline_vs_pls.png")
