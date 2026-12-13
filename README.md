# Winter-Project-Joint-Masters

Predicting fruit sugar content (°Brix) in guavas and mangoes from 18-channel near-infrared (NIR) multispectral readings.

## Project Structure

- `data/raw/organized_fruit_csvs/` — Raw fruit (`Guava/`, `Mango/`) and calibration (`reference/`) CSV scans
- `data/processed/` — Generated `analysis_samples.csv` and `held_out_predictions.csv`
- `src/preprocessing.py` — Filename parsing, reference matching, optical-density conversion, and calibration diagnostics
- `src/eda.py` — Summary checks, Brix/spectral visualisations, and raw vs. white-referenced correlations
- `src/modeling.py` — Nested 5-fold fruit-grouped CV (baselines, PLS, PCR, Ridge, SVR, and separate +Variety models)
- `outputs/figures/` — Generated EDA and modelling figures
- `reports/` — Weekly NeurIPS-format progress reports (`.tex` and `.pdf`)
- `main.py` — Single entry point that runs the full pipeline end-to-end

## Setup & Run

```bash
pip install -r requirements.txt
python3 main.py
```

Individual stages can also be run separately:

```bash
python3 -m src.preprocessing
python3 -m src.eda
python3 -m src.modeling
```
