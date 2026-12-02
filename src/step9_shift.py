import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, brier_score_loss
from load_data import load_all
from pipeline import FEATURES, NUMERIC, make_logreg, make_rf, make_svm
from metrics import expected_calibration_error

os.makedirs("results", exist_ok=True)
N_REPEATS = 5                      # random corruptions averaged per scenario
MODELS = {"LogReg": make_logreg, "RandomForest": make_rf, "SVM": make_svm}

data = load_all()
sites = list(data["site"].unique())
num_std = data[NUMERIC].std()


def corrupt(df, scenario, rng):
    df = df.copy()
    if scenario == "clean":
        return df
    if scenario.startswith("noise_"):
        s = float(scenario.split("_")[1])
        for c in NUMERIC:
            df[c] = df[c] + rng.normal(0, s * num_std[c], len(df))
    elif scenario.startswith("missing_"):
        frac = int(scenario.split("_")[1]) / 100
        for c in FEATURES:
            df.loc[rng.random(len(df)) < frac, c] = np.nan
    elif scenario == "drop_ca_thal":
        df["ca"] = np.nan
        df["thal"] = np.nan
    elif scenario == "male_only":
        df = df[df["sex"] == 1]
    elif scenario == "female_only":
        df = df[df["sex"] == 0]
    return df


SCENARIOS = ["clean", "noise_0.5", "noise_1.0", "missing_20", "missing_40",
             "drop_ca_thal", "male_only", "female_only"]
# Scenarios without randomness need only one repeat
DETERMINISTIC = {"clean", "drop_ca_thal", "male_only", "female_only"}

rows = []
for site in sites:
    train = data[data["site"] != site]
    test_full = data[data["site"] == site]
    fitted = {n: mk().fit(train[FEATURES], train["target"])
              for n, mk in MODELS.items()}

    for sc in SCENARIOS:
        reps = 1 if sc in DETERMINISTIC else N_REPEATS
        for rep in range(reps):
            rng = np.random.default_rng(1000 + rep)
            test_df = corrupt(test_full, sc, rng)
            y = test_df["target"].values
            if len(y) < 30 or len(np.unique(y)) < 2:
                continue
            probs = {n: m.predict_proba(test_df[FEATURES])[:, 1]
                     for n, m in fitted.items()}
            # abstention on LogReg confidence
            p = probs["LogReg"]
            conf = np.maximum(p, 1 - p)
            correct = ((p >= 0.5).astype(int) == y).astype(int)
            keep = np.argsort(-conf, kind="stable")[:int(np.ceil(0.6 * len(y)))]
            for n, pr in probs.items():
                rows.append(dict(
                    site=site, scenario=sc, rep=rep, model=n, n=len(y),
                    auc=roc_auc_score(y, pr),
                    brier=brier_score_loss(y, pr),
                    ece=expected_calibration_error(y, pr),
                    acc_full=correct.mean() if n == "LogReg" else np.nan,
                    acc_60=correct[keep].mean() if n == "LogReg" else np.nan))
    print("Done", site)

res = pd.DataFrame(rows)
res.to_csv("results/step9_shift_raw.csv", index=False)

pd.set_option("display.width", 220)
use = res[res["site"] != "switzerland"]      # Switzerland is too noisy for headline numbers

print("\n=== AUC BY SCENARIO (mean over cleveland, hungarian, va) ===")
auc = use.groupby(["scenario", "model"])["auc"].mean().unstack().round(3)
auc = auc.loc[[s for s in SCENARIOS if s in auc.index]]
print(auc)

print("\n=== AUC DROP VS CLEAN ===")
print((auc - auc.loc["clean"]).round(3))

print("\n=== ECE BY SCENARIO ===")
ece = use.groupby(["scenario", "model"])["ece"].mean().unstack().round(3)
print(ece.loc[[s for s in SCENARIOS if s in ece.index]])

print("\n=== LOGREG ACCURACY: FULL COVERAGE vs 60% COVERAGE (abstention) ===")
ab = (use[use["model"] == "LogReg"]
      .groupby("scenario")[["acc_full", "acc_60"]].mean().round(3))
ab["gain"] = (ab["acc_60"] - ab["acc_full"]).round(3)
ab = ab.loc[[s for s in SCENARIOS if s in ab.index]]
print(ab)

print("\n=== AUC PER HOSPITAL, LOGREG ===")
print(use[use["model"] == "LogReg"].groupby(["scenario", "site"])["auc"]
      .mean().unstack().round(3).loc[[s for s in SCENARIOS if s in ab.index]])

# ---- Plot ----
fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(auc))
w = 0.27
for i, m in enumerate(auc.columns):
    ax.bar(x + (i - 1) * w, auc[m].values, w, label=m)
ax.set_xticks(x)
ax.set_xticklabels(auc.index, rotation=30, ha="right")
ax.set_ylabel("AUC (mean over 3 hospitals)")
ax.set_ylim(0.5, 0.9)
ax.set_title("Robustness to simulated shift (leave-one-site-out)")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("results/step9_shift.png", dpi=150)
print("\nSaved results/step9_shift_raw.csv and results/step9_shift.png")