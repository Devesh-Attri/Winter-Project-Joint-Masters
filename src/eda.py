import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from pathlib import Path
from src.preprocessing import CHANNELS, WAVELENGTHS, CHANNEL_WAVELENGTH

PROCESSED_CSV = Path("data/processed/analysis_samples.csv")
FIG_DIR = Path("outputs/figures/eda")


def run_eda():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED_CSV)
    raw_cols = [f"raw_{c}" for c in CHANNELS]
    aw_cols = [f"aw_{c}" for c in CHANNELS]

    print("\n=== EDA Summary ===")
    print(df.groupby(["fruit_type", "variety"]).agg(
        fruits=("fruit_id", "nunique"), subsamples=("source_file", "count")
    ).reset_index().to_string(index=False))

    print("\nBrix statistics:")
    print(df.groupby("variety")["brix_value"].describe().round(2))

    # brix histogram by variety
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Brix Value Distribution by Variety", fontsize=13, fontweight="bold")
    for ax, (fruit, grp) in zip(axes, df.groupby("fruit_type")):
        for var in grp["variety"].unique():
            ax.hist(grp[grp["variety"] == var]["brix_value"], bins=15, alpha=0.6, label=var, edgecolor="white")
        ax.set_title(fruit)
        ax.set_xlabel("Brix (°Brix)")
        ax.set_ylabel("Count (subsamples)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "brix_distribution.png", dpi=150)
    plt.close()

    # brix boxplot sorted by median
    order = df.groupby("variety")["brix_value"].median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(11, 5))
    df.boxplot(column="brix_value", by="variety", ax=ax, positions=range(len(order)),
               medianprops=dict(color="red", linewidth=2))
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=25, ha="right", fontsize=9)
    ax.set_title("Brix by Variety (sorted by median)")
    ax.set_xlabel("Variety")
    ax.set_ylabel("Brix (°Brix)")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "brix_boxplot.png", dpi=150)
    plt.close()

    # mean raw spectra per variety
    variety_spectra = df.groupby(["fruit_type", "variety"])[raw_cols].mean()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Mean Raw Intensity Spectra per Variety", fontsize=13, fontweight="bold")
    for ax, fruit in zip(axes, ["Guava", "Mango"]):
        for variety, row in variety_spectra.loc[fruit].iterrows():
            ax.plot(WAVELENGTHS, row.values, marker="o", markersize=3, label=variety)
        ax.set_title(fruit)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Mean Intensity (a.u.)")
        ax.legend(fontsize=8)
        ax.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "mean_spectra.png", dpi=150)
    plt.close()

    # channel correlation heatmap
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Raw Channel Correlation Heatmap", fontsize=13, fontweight="bold")
    wl_labels = [str(CHANNEL_WAVELENGTH[c]) for c in CHANNELS]
    for ax, (fruit, grp) in zip(axes, df.groupby("fruit_type")):
        corr = grp[raw_cols].corr()
        corr.columns = wl_labels
        corr.index = wl_labels
        sns.heatmap(corr, ax=ax, cmap="coolwarm", vmin=-1, vmax=1, linewidths=0.3, cbar_kws={"shrink": 0.8})
        ax.set_title(fruit)
        ax.tick_params(labelsize=7)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "channel_correlation.png", dpi=150)
    plt.close()

    # subsamples per fruit
    sub_counts = df.groupby(["fruit_type", "fruit_id"]).size().reset_index(name="n_subsamples")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Number of Subsamples per Fruit", fontsize=12)
    for ax, (fruit, grp) in zip(axes, sub_counts.groupby("fruit_type")):
        ax.hist(grp["n_subsamples"], bins=range(1, grp["n_subsamples"].max() + 2),
                edgecolor="white", color="steelblue", align="left")
        ax.set_title(fruit)
        ax.set_xlabel("Subsamples per fruit")
        ax.set_ylabel("Number of fruits")
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "subsamples_per_fruit.png", dpi=150)
    plt.close()

    # max |r| comparison raw vs A^(W) within major varieties
    matched = df[df["ref_matched"]]
    rows = []
    for var in ["Red guava", "White guava", "Neelam", "Totapuri"]:
        sub = matched[matched["variety"] == var]
        raw_max = sub[raw_cols].apply(lambda c: c.corr(sub["brix_value"])).abs().max()
        aw_max = sub[aw_cols].apply(lambda c: c.corr(sub["brix_value"])).abs().max()
        rows.append({"variety": var, "n": len(sub), "max_abs_r_raw": round(raw_max, 3), "max_abs_r_aw": round(aw_max, 3)})
    print("\nMax |r| with Brix (Raw vs White-Referenced, within variety):")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    run_eda()
