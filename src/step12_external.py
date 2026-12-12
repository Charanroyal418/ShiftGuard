import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
from load_data import load_all
from metrics import all_metrics

os.makedirs("results", exist_ok=True)
rng = np.random.default_rng(0)
B = 1000
EXT_PATH = "data/external/z_alizadeh_sani.xlsx"

# Feature sets shared by both sources.
# "chol" is only an ESTIMATE for the external data (LDL + HDL + TG/5).
FEATURE_SETS = {
    "5 shared features": (["age", "trestbps"], ["sex", "cp", "fbs"]),
    "4 features (no chest pain)": (["age", "trestbps"], ["sex", "fbs"]),
    "6 features (+ estimated chol)": (["age", "trestbps", "chol"], ["sex", "cp", "fbs"]),
}

def load_external():
    e = pd.read_excel(EXT_PATH, sheet_name=0)
    out = pd.DataFrame()
    out["age"] = e["Age"].astype(float)
    out["sex"] = (e["Sex"].astype(str).str.strip().str.lower() == "male").astype(float)
    out["trestbps"] = e["BP"].astype(float)
    out["fbs"] = (e["FBS"] > 120).astype(float)
    # UCI chest pain types: 1 typical, 2 atypical, 3 non-anginal, 4 asymptomatic
    cp = np.full(len(e), 4.0)
    cp[(e["Nonanginal"] == "Y").values] = 3.0
    cp[(e["Atypical"] == "Y").values] = 2.0
    cp[(e["Typical Chest Pain"] == 1).values] = 1.0
    out["cp"] = cp
    out["chol"] = e["LDL"] + e["HDL"] + e["TG"] / 5.0
    out["target"] = (e["Cath"].astype(str).str.strip().str.lower() == "cad").astype(int)
    return out


def make_model(kind, numeric, categorical, seed=42):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                          ("sc", StandardScaler())]), numeric),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         categorical)])
    if kind == "LogReg":
        est = LogisticRegression(max_iter=1000, random_state=seed)
    elif kind == "RandomForest":
        est = RandomForestClassifier(n_estimators=300, random_state=seed)
    else:
        est = SVC(kernel="rbf", probability=True, random_state=seed)
    return Pipeline([("prep", prep), ("model", est)])


def boot_auc_ci(y, p):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(vals, [2.5, 97.5])


uci = load_all()
ext = load_external()
y_ext = ext["target"].values

print("UCI training patients:", len(uci), "| disease rate:", round(uci["target"].mean(), 2))
print("External test patients:", len(ext), "| disease rate:", round(y_ext.mean(), 2))
print("Chest-pain types in external data (1=typical ... 4=none):",
      ext["cp"].value_counts().sort_index().to_dict())

rows, store = [], {}
for fs_name, (num, cat) in FEATURE_SETS.items():
    feats = num + cat
    for kind in ["LogReg", "RandomForest", "SVM"]:
        # (a) external test: train on ALL four UCI hospitals
        m = make_model(kind, num, cat).fit(uci[feats], uci["target"])
        p = m.predict_proba(ext[feats])[:, 1]
        met = all_metrics(y_ext, p)
        lo, hi = boot_auc_ci(y_ext, p)
        rows.append(dict(feature_set=fs_name, model=kind, test="external (Z-Alizadeh)",
                         auc=met["auc"], auc_lo=lo, auc_hi=hi, bal_acc=met["bal_acc"],
                         recall=met["recall"], specificity=met["specificity"],
                         brier=met["brier"], ece=met["ece"]))
        store[(fs_name, kind)] = p

        # (b) reference: same features, leave-one-site-out inside UCI
        aucs, eces, briers = [], [], []
        for site in ["cleveland", "hungarian", "va"]:
            tr, te = uci[uci["site"] != site], uci[uci["site"] == site]
            mm = make_model(kind, num, cat).fit(tr[feats], tr["target"])
            pp = mm.predict_proba(te[feats])[:, 1]
            r = all_metrics(te["target"].values, pp)
            aucs.append(r["auc"]); eces.append(r["ece"]); briers.append(r["brier"])
        rows.append(dict(feature_set=fs_name, model=kind, test="UCI leave-one-site-out (3 sites)",
                         auc=np.mean(aucs), brier=np.mean(briers), ece=np.mean(eces)))
    print("Done", fs_name)

res = pd.DataFrame(rows)
res.to_csv("results/step12_external.csv", index=False)
pd.set_option("display.width", 220)
cols = ["feature_set", "model", "test", "auc", "auc_lo", "auc_hi", "bal_acc",
        "recall", "specificity", "brier", "ece"]
print("\n=== EXTERNAL TEST vs UCI LEAVE-ONE-SITE-OUT (same features) ===")
print(res[cols].round(3).to_string(index=False))

# ---- Abstention on the external data (LogReg, 5 shared features) ----
print("\n=== ABSTENTION ON EXTERNAL DATA (LogReg, 5 shared features) ===")
p = store[("5 shared features", "LogReg")]
conf = np.maximum(p, 1 - p)
correct = ((p >= 0.5).astype(int) == y_ext).astype(int)
rand = rng.random(len(p))
n = len(p)
boots = [rng.integers(0, n, n) for _ in range(500)]


def acc_at(score, idx, cov):
    order = idx[np.argsort(-score[idx], kind="stable")]
    return correct[order[:max(int(np.ceil(cov * len(idx))), 1)]].mean()


ab = []
for cov in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]:
    for name, score in [("confidence", conf), ("random", rand)]:
        a = acc_at(score, np.arange(n), cov)
        g = [acc_at(score, b, cov) - correct[b].mean() for b in boots]
        lo, hi = np.percentile(g, [2.5, 97.5])
        ab.append(dict(coverage=cov, signal=name, accuracy=round(a, 3),
                       gain=round(a - correct.mean(), 3),
                       gain_lo=round(lo, 3), gain_hi=round(hi, 3)))
ab = pd.DataFrame(ab)
ab.to_csv("results/step12_external_abstention.csv", index=False)
print(ab.to_string(index=False))
print("\nResearch and educational use only. Not a medical diagnosis.")