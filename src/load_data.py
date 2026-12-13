import os
import pandas as pd
import numpy as np

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

SITES = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}


def _read_site_file(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        first_line = next((line.strip() for line in f if line.strip()), "")
    sep = "," if "," in first_line else r"\s+"
    df = pd.read_csv(path, sep=sep, header=None, names=COLUMNS, na_values="?")
    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_all(raw_dir="data/raw"):
    if not os.path.exists(raw_dir):
        alt = os.path.join(os.path.dirname(__file__), "..", raw_dir)
        if os.path.exists(alt):
            raw_dir = alt
    frames = []
    for site, fname in SITES.items():
        df = _read_site_file(os.path.join(raw_dir, fname))
        df["site"] = site
        # Standard UCI uses 0 = no disease, 1-4 = disease; Statlog uses 1 = no disease, 2 = disease
        if df["num"].min() == 0:
            df["target"] = (df["num"] > 0).astype(int)
        else:
            df["target"] = (df["num"] > 1).astype(int)
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)

    # Zeros here are impossible values, i.e. missing measurements
    for col in ["chol", "trestbps"]:
        data.loc[data[col] == 0, col] = np.nan

    return data


if __name__ == "__main__":
    data = load_all()
    print("Shape:", data.shape)
    print("\nRows per site:\n", data["site"].value_counts())
    print("\nDisease rate per site:\n", data.groupby("site")["target"].mean().round(2))
    print("\nMissing values (%):\n",
          (data.isna().mean() * 100).round(1).sort_values(ascending=False))
