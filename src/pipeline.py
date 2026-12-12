"""Leak-proof training and evaluation pipeline for the EasyVisa case study.

Every transformation that learns from data (one-hot encoding, scaling, the
model itself and the decision threshold) is fitted on the training split only.

Usage
-----
    python src/pipeline.py --data data/EasyVisa.csv

Outputs a summary in the console and writes ``reports/metrics.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 1
TEST_SIZE = 0.30
TARGET = "case_status"
POSITIVE = "Certified"

CATEGORICAL = [
    "continent",
    "education_of_employee",
    "has_job_experience",
    "requires_job_training",
    "region_of_employment",
    "unit_of_wage",
    "full_time_position",
]
NUMERIC = ["no_of_employees", "yr_of_estab", "prevailing_wage"]
ORIGIN = "continent"


# --------------------------------------------------------------------------- data
def load_data(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read the CSV, apply the row-wise cleaning steps and split features / target.

    Cleaning is row-wise only (no statistics are learned), so applying it before
    the train/test split does not leak information.
    """
    df = pd.read_csv(path)
    df["no_of_employees"] = df["no_of_employees"].abs()  # 33 negative counts are sign typos
    y = df[TARGET].eq(POSITIVE).astype(int)
    X = df.drop(columns=["case_id", TARGET])
    return X, y


def split(X: pd.DataFrame, y: pd.Series):
    """Stratified 70/30 split so both sets keep the ~67/33 class balance."""
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


# --------------------------------------------------------------------------- model
def build_logistic(use_origin: bool = True) -> Pipeline:
    """One-hot encode categoricals, standardize every feature, fit Logistic Regression.

    Standardizing all columns (dummies included) makes the coefficients comparable.
    """
    categorical = [c for c in CATEGORICAL if use_origin or c != ORIGIN]
    encode = ColumnTransformer(
        [("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), categorical)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("encode", encode),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
    ])


def features_for(X: pd.DataFrame, use_origin: bool) -> pd.DataFrame:
    return X if use_origin else X.drop(columns=[ORIGIN])


# --------------------------------------------------------------------------- evaluation
def metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Report both recalls: a high recall on Certified can hide a low one on Denied."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "f1": f1_score(y_true, pred),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "recall_certified": recall_score(y_true, pred),
        "recall_denied": recall_score(y_true, pred, pos_label=0),
        "auc": roc_auc_score(y_true, proba),
    }


def threshold_table(model: Pipeline, X_train, y_train, thresholds=(0.5, 0.55, 0.6, 0.65, 0.7)) -> pd.DataFrame:
    """Choose the decision threshold on out-of-fold predictions of the TRAINING set (no test peeking)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    rows = [{"threshold": t, **{k: v for k, v in metrics(y_train, oof, t).items() if k != "auc"}} for t in thresholds]
    return pd.DataFrame(rows)


def fairness_table(groups: pd.Series, y_true, pred) -> pd.DataFrame:
    """Per-group actual vs. predicted certification rate and error rates."""
    df = pd.DataFrame({"group": np.asarray(groups), "y": np.asarray(y_true), "p": np.asarray(pred)})

    def _stats(g: pd.DataFrame) -> pd.Series:
        denied = g["y"] == 0
        certified = g["y"] == 1
        return pd.Series({
            "n": len(g),
            "actual_rate": g["y"].mean(),
            "predicted_rate": g["p"].mean(),
            "false_positive_rate": (g.loc[denied, "p"] == 1).mean(),
            "recall_denied": (g.loc[denied, "p"] == 0).mean(),
            "recall_certified": (g.loc[certified, "p"] == 1).mean(),
            "accuracy": (g["p"] == g["y"]).mean(),
        })

    return df.groupby("group")[["y", "p"]].apply(_stats)


def leakage_checks(X_train: pd.DataFrame, X_test: pd.DataFrame) -> dict:
    """Simple guards: no identical feature rows shared by train and test."""
    overlap = X_test.merge(X_train.drop_duplicates(), how="inner").shape[0]
    return {"test_rows_identical_to_train": int(overlap)}


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/EasyVisa.csv", help="path to the EasyVisa CSV")
    parser.add_argument("--out", default="reports/metrics.json", help="where to write the metrics summary")
    args = parser.parse_args()

    X, y = load_data(args.data)
    X_train, X_test, y_train, y_test = split(X, y)

    results = {"leakage_checks": leakage_checks(X_train, X_test), "models": {}, "fairness": {}}
    preds = {}
    for name, use_origin in [("logistic_with_origin", True), ("logistic_origin_blind", False)]:
        model = build_logistic(use_origin)
        model.fit(features_for(X_train, use_origin), y_train)
        proba = model.predict_proba(features_for(X_test, use_origin))[:, 1]
        preds[name] = (proba >= 0.5).astype(int)
        results["models"][name] = {k: round(v, 4) for k, v in metrics(y_test, proba).items()}
        fair = fairness_table(X_test[ORIGIN], y_test, preds[name]).round(3)
        results["fairness"][name] = fair.to_dict(orient="index")

    blind = build_logistic(use_origin=False)
    thr = threshold_table(blind, features_for(X_train, False), y_train).round(4)
    results["threshold_selection_on_train_oof"] = thr.to_dict(orient="records")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))

    print("Leakage checks:", results["leakage_checks"])
    print("\nTest-set metrics (threshold 0.50)")
    print(pd.DataFrame(results["models"]).T.round(3).to_string())
    print("\nThreshold selection (origin-blind model, out-of-fold on TRAIN only)")
    print(thr.round(3).to_string(index=False))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
