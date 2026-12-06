import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_ROOT = Path("organized_fruit_csvs")
GUAVA_DIR = DATA_ROOT / "Guava"
MANGO_DIR = DATA_ROOT / "Mango"
REF_DIR = DATA_ROOT / "reference"
PLOTS_DIR = Path("plots_week2")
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
        "White": "White guava",
        "White guava": "White guava",
    }
    variety = variety_map.get(variety_raw, variety_raw)
    return fruit_type, variety, fruit_id, subsample_no


def load_reference_scans(ref_dir):
    ref_rows = []
    for csv_path in sorted(ref_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        kind = "white" if csv_path.name.startswith("white_") else "dark"
        mean_vals = df[CHANNELS].mean()
        row = {
            "ref_file": csv_path.name,
            "kind": kind,
            "received_at": pd.to_datetime(df["received_at"].iloc[0], utc=True),
            "device_id": int(df["device_id"].iloc[0]),
            "channel_id": int(df["channel_id"].iloc[0]),
            "n_rows": len(df),
        }
        for ch in CHANNELS:
            row[ch] = float(mean_vals[ch])
        ref_rows.append(row)
    return pd.DataFrame(ref_rows)


ref_df = load_reference_scans(REF_DIR)
white_df = ref_df[ref_df["kind"] == "white"].copy()
dark_df = ref_df[ref_df["kind"] == "dark"].copy()

records = []
dw_fail_cells = 0
dw_fail_files = 0
aw_neg_cells = 0
aw_neg_files = 0

for fruit_dir, fruit_type in [(GUAVA_DIR, "Guava"), (MANGO_DIR, "Mango")]:
    for csv_path in sorted(fruit_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()

        _, variety, fruit_id, subsample_no = parse_filename(csv_path)
        mean_intensity = df[CHANNELS].mean()

        ts = pd.to_datetime(df["received_at"].iloc[0], utc=True)
        device_id = int(df["device_id"].iloc[0])
        channel_id = int(df["channel_id"].iloc[0])

        w_cand = white_df[
            (white_df["device_id"] == device_id)
            & (white_df["channel_id"] == channel_id)
            & (white_df["received_at"] <= ts)
        ].sort_values("received_at")

        d_cand = dark_df[
            (dark_df["device_id"] == device_id)
            & (dark_df["channel_id"] == channel_id)
            & (dark_df["received_at"] <= ts)
        ].sort_values("received_at")

        row = {
            "fruit_type": fruit_type,
            "variety": variety,
            "variant_orig": df["variant"].iloc[0],
            "fruit_id": fruit_id,
            "subsample_no": subsample_no,
            "source_file": csv_path.name,
            "brix_value": float(df["brix_value"].iloc[0]),
            "n_rows": len(df),
            "received_at": ts.isoformat(),
            "device_id": device_id,
            "channel_id": channel_id,
        }

        for ch in CHANNELS:
            row[f"raw_{ch}"] = float(mean_intensity[ch])

        if len(w_cand) > 0:
            w_best = w_cand.iloc[-1]
            gap_hours = (ts - w_best["received_at"]).total_seconds() / 3600.0
            row["ref_matched"] = True
            row["white_ref_file"] = w_best["ref_file"]
            row["white_ref_date"] = w_best["received_at"].strftime("%Y-%m-%d")
            row["ref_gap_hours"] = round(gap_hours, 2)

            file_has_neg = False
            for ch in CHANNELS:
                i_val = float(mean_intensity[ch])
                w_val = float(w_best[ch])
                if i_val > 0 and w_val > 0:
                    aw = -np.log10(i_val / w_val)
                    row[f"aw_{ch}"] = aw
                    if aw < 0:
                        aw_neg_cells += 1
                        file_has_neg = True
                else:
                    row[f"aw_{ch}"] = np.nan
            if file_has_neg:
                aw_neg_files += 1
        else:
            row["ref_matched"] = False
            row["white_ref_file"] = "UNMATCHED"
            row["white_ref_date"] = "NA"
            row["ref_gap_hours"] = np.nan
            for ch in CHANNELS:
                row[f"aw_{ch}"] = np.nan

        if len(w_cand) > 0 and len(d_cand) > 0:
            w_best = w_cand.iloc[-1]
            d_best = d_cand.iloc[-1]
            row["dark_ref_file"] = d_best["ref_file"]
            file_dw_fail = False
            for ch in CHANNELS:
                i_val = float(mean_intensity[ch])
                w_val = float(w_best[ch])
                d_val = float(d_best[ch])
                if (i_val - d_val) > 0 and (w_val - d_val) > 0:
                    row[f"adw_{ch}"] = -np.log10((i_val - d_val) / (w_val - d_val))
                else:
                    row[f"adw_{ch}"] = np.nan
                    dw_fail_cells += 1
                    file_dw_fail = True
            if file_dw_fail:
                dw_fail_files += 1
        else:
            row["dark_ref_file"] = "UNMATCHED"
            for ch in CHANNELS:
                row[f"adw_{ch}"] = np.nan

        records.append(row)

sample_df = pd.DataFrame(records)
sample_df.to_csv("analysis_samples.csv", index=False)

matched_df = sample_df[sample_df["ref_matched"]].copy()
unmatched_df = sample_df[~sample_df["ref_matched"]].copy()

print("=== Week 2 Preprocessing Summary ===")
print(f"Total subsamples          : {len(sample_df)}")
print(f"Matched to white ref      : {len(matched_df)}")
print(f"Unmatched (no prior white): {len(unmatched_df)} -> {unmatched_df['source_file'].tolist()}")
print(f"Files with != 30 rows     : {sample_df[sample_df['n_rows'] != 30][['source_file', 'n_rows']].to_dict('records')}")
print(f"Ref gap hours (matched)   : min={matched_df['ref_gap_hours'].min():.2f}, median={matched_df['ref_gap_hours'].median():.2f}, max={matched_df['ref_gap_hours'].max():.2f}")
print(f"Negative A^(W) values     : {aw_neg_cells} cells across {aw_neg_files}/{len(matched_df)} matched files")
print(f"Dark-corr positivity fails: {dw_fail_cells} cells across {dw_fail_files}/{len(matched_df)} matched files")

aw_cols = [f"aw_{ch}" for ch in CHANNELS]
raw_cols = [f"raw_{ch}" for ch in CHANNELS]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for fruit, grp in matched_df.groupby("fruit_type"):
    axes[0].plot(WAVELENGTHS, grp[raw_cols].mean().values, marker="o", markersize=3, label=fruit)
    axes[1].plot(WAVELENGTHS, grp[aw_cols].mean().values, marker="o", markersize=3, label=fruit)

axes[0].set_title("Mean Raw Intensity Spectra")
axes[0].set_xlabel("Wavelength (nm)")
axes[0].set_ylabel("Mean Intensity (a.u.)")
axes[0].legend()
axes[0].grid(linestyle="--", alpha=0.4)

axes[1].axhline(0, color="black", linestyle=":", linewidth=1)
axes[1].set_title("Mean White-Referenced Spectra $A^{(W)}$")
axes[1].set_xlabel("Wavelength (nm)")
axes[1].set_ylabel("Optical Density $A^{(W)}$")
axes[1].legend()
axes[1].grid(linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig1_raw_vs_aw_spectra.png", dpi=150)
plt.close()

neg_counts = [(matched_df[f"aw_{ch}"] < 0).sum() for ch in CHANNELS]
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar([f"{ch}\n({CHANNEL_WAVELENGTH[ch]})" for ch in CHANNELS], neg_counts, color="indianred", edgecolor="white")
ax.set_title("Negative Optical Density Counts ($A^{(W)} < 0$) per Channel")
ax.set_xlabel("Channel (Wavelength in nm)")
ax.set_ylabel("Number of Subsamples (out of 440)")
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig2_negative_aw_by_channel.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(matched_df["ref_gap_hours"] / 24.0, bins=20, color="steelblue", edgecolor="white")
ax.set_title("Time Gap Between Fruit Scan and Matched Preceding White Reference")
ax.set_xlabel("Time Gap (days)")
ax.set_ylabel("Number of Subsamples")
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig3_ref_time_gap.png", dpi=150)
plt.close()

within_corrs = []
for var in ["Red guava", "White guava", "Neelam", "Totapuri"]:
    sub = matched_df[matched_df["variety"] == var]
    raw_max = sub[raw_cols].apply(lambda c: c.corr(sub["brix_value"])).abs().max()
    aw_max = sub[aw_cols].apply(lambda c: c.corr(sub["brix_value"])).abs().max()
    within_corrs.append({"variety": var, "n": len(sub), "max_abs_r_raw": round(raw_max, 3), "max_abs_r_aw": round(aw_max, 3)})

corr_comp_df = pd.DataFrame(within_corrs)
print("\n=== Max |r| with Brix (Raw vs White-Referenced, within variety) ===")
print(corr_comp_df.to_string(index=False))
