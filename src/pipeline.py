from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
FEATURES = NUMERIC + CATEGORICAL


def make_preprocessor():
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", categorical_pipe, CATEGORICAL),
    ])


def make_logreg(seed=42):
    return Pipeline([
        ("prep", make_preprocessor()),
        ("model", LogisticRegression(max_iter=1000, random_state=seed)),
    ])


def make_rf(seed=42):
    return Pipeline([
        ("prep", make_preprocessor()),
        ("model", RandomForestClassifier(n_estimators=300, random_state=seed)),
    ])


def make_rf_calibrated(seed=42):
    base = RandomForestClassifier(n_estimators=300, random_state=seed)
    return Pipeline([
        ("prep", make_preprocessor()),
        ("model", CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)),
    ])


def make_svm(seed=42):
    return Pipeline([
        ("prep", make_preprocessor()),
        ("model", SVC(kernel="rbf", probability=True, random_state=seed)),
    ])


def make_gb(seed=42):
    return Pipeline([
        ("prep", make_preprocessor()),
        ("model", HistGradientBoostingClassifier(max_iter=120, max_depth=4, learning_rate=0.06, random_state=seed)),
    ])


def make_mlp(seed=42):
    return Pipeline([
        ("prep", make_preprocessor()),
        ("model", MLPClassifier(hidden_layer_sizes=(16, 8), early_stopping=True,
                                max_iter=2000, random_state=seed)),
    ])


MODELS = {
    "LogReg": make_logreg,
    "RandomForest": make_rf,
    "SVM": make_svm,
    "GradBoost": make_gb,
    "NeuralNet": make_mlp,
}
