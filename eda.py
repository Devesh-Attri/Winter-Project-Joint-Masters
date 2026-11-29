import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from pathlib import Path

DATA_ROOT   = Path("organized_fruit_csvs")
GUAVA_DIR   = DATA_ROOT / "Guava"
MANGO_DIR   = DATA_ROOT / "Mango"
REF_DIR     = DATA_ROOT / "reference"
PLOTS_DIR   = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)

CHANNEL_WAVELENGTH = {
    "A": 410, "B": 435, "C": 460, "D": 485,
    "E": 510, "F": 535, "G": 560, "H": 585,
    "R": 610, "I": 645, "S": 680, "J": 705,
    "T": 730, "U": 760, "V": 810, "W": 860,
    "K": 900, "L": 940,
}
CHANNELS = list(CHANNEL_WAVELENGTH.keys())
WAVELENGTHS = [CHANNEL_WAVELENGTH[c] for c in CHANNELS]

def parse_filename(filepath):
    name = Path(filepath).stem
    fruit_type = "Guava" if "Guava" in str(filepath) else "Mango"

    id_match = re.search(r"fruit_(\d+)", name)
    fruit_id = int(id_match.group(1)) if id_match else -1

    ss_match = re.search(r"subsample_(\d+)", name)
    subsample_no = int(ss_match.group(1)) if ss_match else -1

    variety_raw = name.split("__fruit")[0].replace("_", " ").strip()

    variety_map = {
        "Indian": "Indian guava",
        "White":  "White guava",
        "White guava": "White guava",
    }
    variety = variety_map.get(variety_raw, variety_raw)

    return fruit_type, variety, fruit_id, subsample_no

records = []

for fruit_dir, fruit_type in [(GUAVA_DIR, "Guava"), (MANGO_DIR, "Mango")]:
    for csv_path in sorted(fruit_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()

        _, variety, fruit_id, subsample_no = parse_filename(csv_path)

        mean_intensity = df[CHANNELS].mean()
        brix = df["brix_value"].iloc[0]

        received_at   = pd.to_datetime(df["received_at"].iloc[0], utc=True)
        device_id     = df["device_id"].iloc[0]
        channel_id    = df["channel_id"].iloc[0]
        n_rows        = len(df)
        variant_orig  = df["variant"].iloc[0]

        row = {
            "fruit_type":    fruit_type,
            "variety":       variety,
            "variant_orig":  variant_orig,
            "fruit_id":      fruit_id,
            "subsample_no":  subsample_no,
            "source_file":   csv_path.name,
            "brix_value":    brix,
            "n_rows":        n_rows,
            "received_at":   received_at,
            "device_id":     device_id,
            "channel_id":    channel_id,
        }
        for ch in CHANNELS:
            row[ch] = mean_intensity[ch]

        records.append(row)

sample_df = pd.DataFrame(records)
print(f"Total subsamples loaded: {len(sample_df)}")
print(sample_df[["fruit_type", "variety", "fruit_id", "subsample_no", "brix_value"]].head(10))

print("\n── Variety counts ──")
variety_counts = (
    sample_df.groupby(["fruit_type", "variety"])
    .agg(fruits=("fruit_id", "nunique"), subsamples=("source_file", "count"))
    .reset_index()
)
print(variety_counts.to_string(index=False))

print("\n── Missing values ──")
print(sample_df.isnull().sum()[sample_df.isnull().sum() > 0])

print("\n── Duplicate source files ──")
dupes = sample_df[sample_df.duplicated(subset="source_file", keep=False)]
print(f"  {len(dupes)} duplicate rows" if len(dupes) else "  None found")

print("\n── Brix value consistency check per file ──")
inconsistent = []
for fruit_dir in [GUAVA_DIR, MANGO_DIR]:
    for csv_path in sorted(fruit_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        if df["brix_value"].nunique() > 1:
            inconsistent.append(csv_path.name)
print(f"  Files with varying brix: {len(inconsistent)}")

print("\n── Brix value statistics ──")
brix_stats = sample_df.groupby("variety")["brix_value"].describe().round(2)
print(brix_stats)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Brix Value Distribution by Variety", fontsize=13, fontweight="bold")

for ax, (fruit, grp) in zip(axes, sample_df.groupby("fruit_type")):
    varieties = grp["variety"].unique()
    for var in varieties:
        sub = grp[grp["variety"] == var]["brix_value"]
        ax.hist(sub, bins=15, alpha=0.6, label=var, edgecolor="white")
    ax.set_title(fruit)
    ax.set_xlabel("Brix (°Brix)")
    ax.set_ylabel("Count (subsamples)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig1_brix_distribution.png", dpi=150)
plt.close()
print("Saved fig1_brix_distribution.png")

order = (
    sample_df.groupby("variety")["brix_value"]
    .median()
    .sort_values()
    .index.tolist()
)
fig, ax = plt.subplots(figsize=(11, 5))
sample_df.boxplot(column="brix_value", by="variety", ax=ax,
                  positions=range(len(order)),
                  medianprops=dict(color="red", linewidth=2))
ax.set_xticks(range(len(order)))
ax.set_xticklabels(order, rotation=25, ha="right", fontsize=9)
ax.set_title("Brix by Variety (sorted by median)", fontsize=12)
ax.set_xlabel("Variety")
ax.set_ylabel("Brix (°Brix)")
plt.suptitle("")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig2_brix_boxplot.png", dpi=150)
plt.close()
print("Saved fig2_brix_boxplot.png")

variety_spectra = sample_df.groupby(["fruit_type", "variety"])[CHANNELS].mean()

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
fig.suptitle("Mean Raw Intensity Spectra per Variety", fontsize=13, fontweight="bold")

colors = plt.cm.tab10.colors
for ax, fruit in zip(axes, ["Guava", "Mango"]):
    rows = variety_spectra.loc[fruit]
    for idx, (variety, row) in enumerate(rows.iterrows()):
        ax.plot(WAVELENGTHS, row.values, marker="o", markersize=3,
                label=variety, color=colors[idx % 10])
    ax.set_title(fruit)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Mean Intensity (a.u.)")
    ax.legend(fontsize=8)
    ax.grid(linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig3_mean_spectra.png", dpi=150)
plt.close()
print("Saved fig3_mean_spectra.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Sample Raw Spectra (10 subsamples per fruit type)", fontsize=12)

for ax, (fruit, grp) in zip(axes, sample_df.groupby("fruit_type")):
    sample = grp.sample(min(10, len(grp)), random_state=42)
    for _, row in sample.iterrows():
        ax.plot(WAVELENGTHS, row[CHANNELS].values, alpha=0.6, linewidth=0.9)
    ax.set_title(fruit)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Mean Intensity (a.u.)")
    ax.grid(linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig4_individual_spectra.png", dpi=150)
plt.close()
print("Saved fig4_individual_spectra.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Channel Correlation Heatmap", fontsize=13, fontweight="bold")

for ax, (fruit, grp) in zip(axes, sample_df.groupby("fruit_type")):
    corr = grp[CHANNELS].corr()
    wl_labels = [str(CHANNEL_WAVELENGTH[c]) for c in CHANNELS]
    corr.columns = wl_labels
    corr.index   = wl_labels
    sns.heatmap(corr, ax=ax, cmap="coolwarm", vmin=-1, vmax=1,
                annot=False, linewidths=0.3, cbar_kws={"shrink": 0.8})
    ax.set_title(fruit)
    ax.tick_params(labelsize=7)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig5_channel_correlation.png", dpi=150)
plt.close()
print("Saved fig5_channel_correlation.png")

fig, axes = plt.subplots(3, 6, figsize=(16, 8))
fig.suptitle("Brix vs Channel Intensity (Guava)", fontsize=12)
axes = axes.flatten()

guava_df = sample_df[sample_df["fruit_type"] == "Guava"]
for idx, ch in enumerate(CHANNELS):
    ax = axes[idx]
    ax.scatter(guava_df[ch], guava_df["brix_value"],
               alpha=0.4, s=15, color="steelblue")
    ax.set_xlabel(f"{ch} ({CHANNEL_WAVELENGTH[ch]}nm)", fontsize=7)
    ax.set_ylabel("Brix" if idx % 6 == 0 else "", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.grid(linestyle="--", alpha=0.3)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig6_brix_vs_channels_guava.png", dpi=150)
plt.close()
print("Saved fig6_brix_vs_channels_guava.png")

sub_counts = sample_df.groupby(["fruit_type", "fruit_id"]).size().reset_index(name="n_subsamples")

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
plt.savefig(PLOTS_DIR / "fig7_subsamples_per_fruit.png", dpi=150)
plt.close()
print("Saved fig7_subsamples_per_fruit.png")

print("\n── Pearson correlation of each channel with Brix (all data) ──")
corr_brix = sample_df[CHANNELS + ["brix_value"]].corr()["brix_value"].drop("brix_value")
corr_brix.index = [f"{c}({CHANNEL_WAVELENGTH[c]}nm)" for c in corr_brix.index]
print(corr_brix.sort_values().round(3).to_string())

print("\n── Dataset Summary ──")
print(f"  Total subsamples : {len(sample_df)}")
print(f"  Fruit types      : {sample_df['fruit_type'].nunique()}")
print(f"  Varieties        : {sample_df['variety'].nunique()}")
print(f"  Unique fruits    : {sample_df['fruit_id'].nunique()}   (not unique across types)")
print(f"  Brix range (all) : {sample_df['brix_value'].min():.2f} – {sample_df['brix_value'].max():.2f} °Brix")
print(f"  Devices          : {sorted(sample_df['device_id'].unique())}")
print(f"  Date range       : {sample_df['received_at'].min().date()} to {sample_df['received_at'].max().date()}")
print(f"\nAll plots saved to: {PLOTS_DIR.resolve()}")
