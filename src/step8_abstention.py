import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from load_data import load_all
from pipeline import FEATURES, make_logreg, make_rf, make_svm

os.makedirs("results", exist_ok=True)
rng = np.random.default_rng(0)
B = 300
COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
SIGNALS = ["confidence", "disagreement", "distance", "random"]

data = load_all()
sites = list(data["site"].unique())


def kept_metrics(unc, correct, y, p, idx, cov):
    """Keep the `cov` share of patients with the LOWEST uncertainty."""
    order = idx[np.argsort(unc[idx], kind="stable")]
    k = max(int(np.ceil(cov * len(idx))), 1)
    keep = order[:k]
    acc = correct[keep].mean()
    auc = roc_auc_score(y[keep], p[keep]) if len(np.unique(y[keep])) > 1 else np.nan
    return acc, auc


rows = []
for site in sites:
    train = data[data["site"] != site]
    test_df = data[data["site"] == site]
    y = test_df["target"].values
    n = len(y)

    lr = make_logreg().fit(train[FEATURES], train["target"])
    rf = make_rf().fit(train[FEATURES], train["target"])
    sv = make_svm().fit(train[FEATURES], train["target"])
    p_lr = lr.predict_proba(test_df[FEATURES])[:, 1]
    p_rf = rf.predict_proba(test_df[FEATURES])[:, 1]
    p_sv = sv.predict_proba(test_df[FEATURES])[:, 1]

    correct = ((p_lr >= 0.5).astype(int) == y).astype(int)

    prep = lr.named_steps["prep"]
    Xtr = prep.transform(train[FEATURES])
    Xte = prep.transform(test_df[FEATURES])
    dist = NearestNeighbors(n_neighbors=5).fit(Xtr).kneighbors(Xte)[0].mean(axis=1)

    unc = {
        "confidence": 1 - np.maximum(p_lr, 1 - p_lr),
        "disagreement": np.std([p_lr, p_rf, p_sv], axis=0),
        "distance": dist,
        "random": rng.random(n),
    }

    # bootstrap resamples of test patients (same resamples for all signals)
    boots = [rng.integers(0, n, n) for _ in range(B)]
    full_acc = correct.mean()

    for sig in SIGNALS:
        for cov in COVERAGES:
            acc, auc = kept_metrics(unc[sig], correct, y, p_lr, np.arange(n), cov)
            gains = []
            for bi in boots:
                a_cov, _ = kept_metrics(unc[sig], correct, y, p_lr, bi, cov)
                gains.append(a_cov - correct[bi].mean())
            lo, hi = np.percentile(gains, [2.5, 97.5])
            rows.append(dict(site=site, signal=sig, coverage=cov,
                             accuracy=round(acc, 3), auc=round(auc, 3),
                             gain=round(acc - full_acc, 3),
                             gain_lo=round(lo, 3), gain_hi=round(hi, 3)))
    print("Done", site, "| full-coverage accuracy:", round(full_acc, 3))

res = pd.DataFrame(rows)
res.to_csv("results/step8_abstention.csv", index=False)

pd.set_option("display.width", 220)

print("\n=== ACCURACY BY COVERAGE (per hospital) ===")
for site in sites:
    t = res[res["site"] == site].pivot(index="signal", columns="coverage",
                                       values="accuracy")
    print("\n", site)
    print(t[sorted(t.columns, reverse=True)])

print("\n=== ACCURACY GAIN AT 60% COVERAGE (95% CI) ===")
g = res[res["coverage"] == 0.6][["site", "signal", "gain", "gain_lo", "gain_hi"]]
print(g.to_string(index=False))

print("\n=== AVERAGE ACCURACY GAIN OVER HOSPITALS (without switzerland) ===")
avg = (res[res["site"] != "switzerland"]
       .groupby(["signal", "coverage"])["gain"].mean().unstack().round(3))
print(avg[sorted(avg.columns, reverse=True)])

# ---- Plot ----
fig, axes = plt.subplots(1, len(sites), figsize=(4 * len(sites), 3.8), sharey=False)
for ax, site in zip(axes, sites):
    for sig in SIGNALS:
        d = res[(res["site"] == site) & (res["signal"] == sig)]
        ax.plot(d["coverage"], d["accuracy"], marker="o", label=sig)
    ax.set_title(site)
    ax.set_xlabel("Coverage")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Accuracy on answered patients")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig("results/step8_abstention.png", dpi=150)
print("\nSaved results/step8_abstention.csv and results/step8_abstention.png")