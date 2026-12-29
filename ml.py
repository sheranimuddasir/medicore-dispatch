"""Learning from past incidents: triage trees, response-time estimate, station planning."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from triage import CALL_FEATURES, URGENCY_NAMES, VITALS_FEATURES

REG_FEATURES = ["dist_station_km", "traffic", "urgency", "hour"]


# ---------------- triage trees ----------------
def _train_tree(df, features, target, max_depth, seed=1):
    X, y = df[features], df[target]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    model = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=3, random_state=seed).fit(Xtr, ytr)
    pred = model.predict(Xte)
    return {
        "model": model,
        "accuracy": accuracy_score(yte, pred),
        "macro_f1": f1_score(yte, pred, average="macro"),
        "high_recall": recall_score(yte, pred, labels=[2], average=None)[0],
        "confusion": confusion_matrix(yte, pred, labels=[0, 1, 2]),
        "importances": dict(zip(features, model.feature_importances_)),
    }


def train_call_tree(df, max_depth=6):
    """Stage 1: urgency from what the caller reports."""
    return _train_tree(df, CALL_FEATURES, "call_urgency", max_depth)


def train_vitals_tree(df, max_depth=14):
    """Stage 2: urgency from the paramedics' vitals."""
    return _train_tree(df, VITALS_FEATURES, "urgency", max_depth)


def train_all(df, seed=1):
    """Five kinds of classifier on the same vitals and the same split, so they can be compared."""
    X, y = df[VITALS_FEATURES], df["urgency"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    kinds = {
        "Decision tree": DecisionTreeClassifier(max_depth=14, min_samples_leaf=3, random_state=seed),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(7)),
        "Naive Bayes": GaussianNB(),
        "SVM": make_pipeline(StandardScaler(), SVC(C=10, class_weight="balanced")),
        "Neural network": make_pipeline(StandardScaler(), MLPClassifier((24, 12), max_iter=1000, random_state=seed)),
    }
    out = {}
    for name, model in kinds.items():
        pred = model.fit(Xtr, ytr).predict(Xte)
        out[name] = {"model": model, "accuracy": accuracy_score(yte, pred),
                     "macro_f1": f1_score(yte, pred, average="macro"),
                     "high_recall": recall_score(yte, pred, labels=[2], average=None)[0]}
    return out


# ---------------- response time ----------------
def train_regression(df, seed=1):
    X, y = df[REG_FEATURES], df["response_min"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    out = {}
    for name, model in {"Linear Regression": LinearRegression(), "Ridge (alpha=1)": Ridge(alpha=1.0)}.items():
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        out[name] = {
            "model": model,
            "MAE": mean_absolute_error(yte, pred),
            "RMSE": float(np.sqrt(mean_squared_error(yte, pred))),
            "R2": r2_score(yte, pred),
            "coef": dict(zip(REG_FEATURES, model.coef_)),
        }
    return out


# ---------------- station planning ----------------
def elbow(df, k_range=range(2, 10), seed=1):
    X = df[["x_km", "y_km"]].values
    return pd.DataFrame([
        {"k": k, "inertia": KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X).inertia_}
        for k in k_range
    ])


def cluster_incidents(df, k=3, high_only=False, seed=1):
    """Cluster incident locations; the cluster centres are candidate ambulance stations."""
    sub = df[df["urgency"] == 2] if high_only else df
    X = sub[["x_km", "y_km"]].values
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    sub = sub.copy()
    sub["cluster"] = km.labels_
    return km, sub


def avg_distance_to_nearest(points, centers):
    d = np.sqrt(((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))
    return float(d.min(axis=1).mean())
