import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from src.preprocessing import CHANNELS

PROCESSED_DIR = Path("data/processed")
FIG_DIR = Path("outputs/figures/modeling")


def get_scores(y_true, y_pred):
    return (
        root_mean_squared_error(y_true, y_pred),
        mean_absolute_error(y_true, y_pred),
        r2_score(y_true, y_pred),
    )


def pick_best_model(model_name, X_tr, y_tr, g_tr):
    inner_gkf = GroupKFold(n_splits=4)

    if model_name == "PLS":
        max_comp = min(12, X_tr.shape[1])
        candidates = [(c, Pipeline([("s", StandardScaler()), ("m", PLSRegression(n_components=c))]))
                      for c in range(1, max_comp + 1)]
    elif model_name == "PCR":
        max_comp = min(12, X_tr.shape[1])
        candidates = [(c, Pipeline([("s", StandardScaler()), ("p", PCA(n_components=c)), ("m", LinearRegression())]))
                      for c in range(1, max_comp + 1)]
    elif model_name == "Ridge":
        candidates = [(a, Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=a))]))
                      for a in [0.01, 0.1, 1.0, 10.0, 100.0]]
    elif model_name == "SVR":
        candidates = [((c, e), Pipeline([("s", StandardScaler()), ("m", SVR(C=c, epsilon=e))]))
                      for c in [0.1, 1.0, 10.0] for e in [0.1, 0.5]]

    best_rmse = np.inf
    best_pipe = None
    for _, pipe in candidates:
        oof = np.zeros(len(y_tr))
        for tr_i, va_i in inner_gkf.split(X_tr, y_tr, g_tr):
            pipe.fit(X_tr[tr_i], y_tr[tr_i])
            oof[va_i] = pipe.predict(X_tr[va_i]).ravel()
        score = root_mean_squared_error(y_tr, oof)
        if score < best_rmse:
            best_rmse = score
            best_pipe = pipe

    best_pipe.fit(X_tr, y_tr)
    return best_pipe


def run_outer_cv(data, feature_cols, feat_label, include_variety=False):
    outer_gkf = GroupKFold(n_splits=5)
    y = data["brix_value"].values
    groups = data["fruit_id"].values
    X_spec = data[feature_cols].values
    var_vals = data[["variety"]].values
    rows = []

    for fold_idx, (tr_i, te_i) in enumerate(outer_gkf.split(X_spec, y, groups), start=1):
        tr_df, te_df = data.iloc[tr_i], data.iloc[te_i]

        if feat_label == "Raw" and not include_variety:
            f_mean = tr_df["brix_value"].mean()
            v_means = tr_df.groupby("variety")["brix_value"].mean().to_dict()
            p_fmean = np.full(len(te_i), f_mean)
            p_vmean = te_df["variety"].map(v_means).fillna(f_mean).values
            for b_name, preds in [("Fruit Mean", p_fmean), ("Variety Mean", p_vmean)]:
                for k, idx in enumerate(te_i):
                    rows.append({
                        "source_file": data.iloc[idx]["source_file"],
                        "fruit_type": data.iloc[idx]["fruit_type"],
                        "variety": data.iloc[idx]["variety"],
                        "fruit_id": int(data.iloc[idx]["fruit_id"]),
                        "device_id": int(data.iloc[idx]["device_id"]),
                        "white_ref_date": data.iloc[idx]["white_ref_date"],
                        "fold": fold_idx,
                        "model": b_name,
                        "features": "None",
                        "y_true": float(y[idx]),
                        "y_pred": float(preds[k]),
                        "residual": float(y[idx] - preds[k]),
                    })

        if include_variety:
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            X_tr = np.hstack([X_spec[tr_i], enc.fit_transform(var_vals[tr_i])])
            X_te = np.hstack([X_spec[te_i], enc.transform(var_vals[te_i])])
            run_models = ["PLS", "Ridge"]
            f_tag = f"{feat_label}+Variety"
        else:
            X_tr, X_te = X_spec[tr_i], X_spec[te_i]
            run_models = ["PLS", "PCR", "Ridge", "SVR"]
            f_tag = feat_label

        for m_name in run_models:
            best_pipe = pick_best_model(m_name, X_tr, y[tr_i], groups[tr_i])
            preds = best_pipe.predict(X_te).ravel()
            for k, idx in enumerate(te_i):
                rows.append({
                    "source_file": data.iloc[idx]["source_file"],
                    "fruit_type": data.iloc[idx]["fruit_type"],
                    "variety": data.iloc[idx]["variety"],
                    "fruit_id": int(data.iloc[idx]["fruit_id"]),
                    "device_id": int(data.iloc[idx]["device_id"]),
                    "white_ref_date": data.iloc[idx]["white_ref_date"],
                    "fold": fold_idx,
                    "model": m_name,
                    "features": f_tag,
                    "y_true": float(y[idx]),
                    "y_pred": float(preds[k]),
                    "residual": float(y[idx] - preds[k]),
                })
    return pd.DataFrame(rows)


def run_modeling():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED_DIR / "analysis_samples.csv")
    raw_cols = [f"raw_{c}" for c in CHANNELS]
    aw_cols = [f"aw_{c}" for c in CHANNELS]

    all_preds = []
    for fruit in ["Guava", "Mango"]:
        sub = df[(df["fruit_type"] == fruit) & (df["ref_matched"])].reset_index(drop=True)
        all_preds.append(run_outer_cv(sub, raw_cols, "Raw", include_variety=False))
        all_preds.append(run_outer_cv(sub, aw_cols, "A^(W)", include_variety=False))
        all_preds.append(run_outer_cv(sub, aw_cols, "A^(W)", include_variety=True))

    preds_df = pd.concat(all_preds, ignore_index=True)
    preds_df.to_csv(PROCESSED_DIR / "held_out_predictions.csv", index=False)

    summary_rows = []
    for (fruit, model, feats), grp in preds_df.groupby(["fruit_type", "model", "features"]):
        rmse, mae, r2 = get_scores(grp["y_true"], grp["y_pred"])
        summary_rows.append({"Fruit": fruit, "Model": model, "Features": feats, "n": len(grp), "RMSE": rmse, "MAE": mae, "R2": r2})
    summary_df = pd.DataFrame(summary_rows).sort_values(["Fruit", "RMSE"])

    print("\n=== Fruit-Level Nested 5-Fold Grouped CV Results ===")
    print(summary_df.round(3).to_string(index=False))

    var_rows = []
    for fruit in ["Guava", "Mango"]:
        sub_sum = summary_df[summary_df["Fruit"] == fruit]
        best_spec = sub_sum[sub_sum["Features"].isin(["Raw", "A^(W)"])].iloc[0]
        best_var = sub_sum[sub_sum["Features"].str.contains("Variety")].iloc[0]
        for m, f in [("Variety Mean", "None"), (best_spec["Model"], best_spec["Features"]), (best_var["Model"], best_var["Features"])]:
            p = preds_df[(preds_df["fruit_type"] == fruit) & (preds_df["model"] == m) & (preds_df["features"] == f)]
            for v, vg in p.groupby("variety"):
                rmse, mae, r2 = get_scores(vg["y_true"], vg["y_pred"])
                note = " (uncertain)" if len(vg) < 20 else ""
                var_rows.append({"Fruit": fruit, "Variety": v + note, "Model": f"{m} ({f})", "n": len(vg), "RMSE": rmse, "MAE": mae, "R2": r2})

    print("\n=== Variety-Level Breakdown ===")
    print(pd.DataFrame(var_rows).round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, fruit in zip(axes, ["Guava", "Mango"]):
        sub = summary_df[summary_df["Fruit"] == fruit].copy()
        sub["label"] = sub["Model"] + "\n(" + sub["Features"] + ")"
        colors = ["gray" if f == "None" else ("darkorange" if "Variety" in f else ("steelblue" if f == "A^(W)" else "lightsteelblue"))
                  for f in sub["Features"]]
        ax.barh(sub["label"], sub["RMSE"], color=colors)
        ax.invert_yaxis()
        ax.set_title(f"{fruit}: Outer-Fold RMSE (°Brix)")
        ax.set_xlabel("RMSE (°Brix)")
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison_rmse.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for row_i, fruit in enumerate(["Guava", "Mango"]):
        sub_sum = summary_df[summary_df["Fruit"] == fruit]
        best_spec = sub_sum[sub_sum["Features"].isin(["Raw", "A^(W)"])].iloc[0]
        best_var = sub_sum[sub_sum["Features"].str.contains("Variety")].iloc[0]
        for col_i, (m, f, tag) in enumerate([(best_spec["Model"], best_spec["Features"], "Best Spectra-Only"),
                                             (best_var["Model"], best_var["Features"], "Best + Variety")]):
            ax = axes[row_i, col_i]
            p = preds_df[(preds_df["fruit_type"] == fruit) & (preds_df["model"] == m) & (preds_df["features"] == f)]
            for v, vg in p.groupby("variety"):
                ax.scatter(vg["y_true"], vg["y_pred"], s=20, alpha=0.7, label=v)
            lims = [min(p["y_true"].min(), p["y_pred"].min()) - 0.5, max(p["y_true"].max(), p["y_pred"].max()) + 0.5]
            ax.plot(lims, lims, "k--", linewidth=1)
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_title(f"{fruit} — {tag}: {m} ({f})", fontsize=9)
            ax.set_xlabel("Actual °Brix")
            ax.set_ylabel("Predicted °Brix")
            ax.legend(fontsize=7)
            ax.grid(linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    best_all = []
    for ax, fruit in zip(axes, ["Guava", "Mango"]):
        best_var = summary_df[(summary_df["Fruit"] == fruit) & (summary_df["Features"].str.contains("Variety"))].iloc[0]
        p = preds_df[(preds_df["fruit_type"] == fruit) & (preds_df["model"] == best_var["Model"]) & (preds_df["features"] == best_var["Features"])]
        best_all.append(p)
        p.boxplot(column="residual", by="variety", ax=ax, medianprops=dict(color="red"))
        ax.axhline(0, color="black", linestyle=":", linewidth=1)
        ax.set_title(f"{fruit} Residuals ({best_var['Model']}, {best_var['Features']})", fontsize=9)
        ax.set_ylabel("Residual (Actual - Predicted °Brix)")
        ax.set_xlabel("Variety")
        ax.tick_params(axis="x", rotation=15, labelsize=8)
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "residuals_by_variety.png", dpi=150)
    plt.close()

    p_all = pd.concat(best_all, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    p_all.boxplot(column="residual", by="device_id", ax=axes[0], medianprops=dict(color="red"))
    axes[0].axhline(0, color="black", linestyle=":", linewidth=1)
    axes[0].set_title("Residuals by Device ID")
    axes[0].set_xlabel("device_id")
    axes[0].set_ylabel("Residual (°Brix)")

    p_all.boxplot(column="residual", by="white_ref_date", ax=axes[1], medianprops=dict(color="red"))
    axes[1].axhline(0, color="black", linestyle=":", linewidth=1)
    axes[1].set_title("Residuals by White Reference Date")
    axes[1].set_xlabel("white_ref_date")
    axes[1].set_ylabel("Residual (°Brix)")
    axes[1].tick_params(axis="x", rotation=30, labelsize=8)
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "residuals_by_device_date.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    run_modeling()
