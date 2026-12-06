"""Train + compare tabular models.   Run from backend/:  python -m ml.tabular.train

Protocol (no leakage):
  1. Stratified split into train / validation / test.
  2. Preprocessing lives INSIDE each sklearn Pipeline, so it is fit on training folds only.
  3. 5-fold CV on the TRAIN split picks the best model family.
  4. Validation metrics are reported for all models; the test set is scored once, for the winner.
"""
from __future__ import annotations
import argparse, datetime as dt
import joblib, numpy as np, pandas as pd, yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from ml.common import ARTIFACTS_DIR, CONFIGS_DIR, TABULAR_CSV, set_seed, write_json
from ml.tabular.evaluate import classification_metrics
from ml.tabular.preprocessing import (CATEGORICAL, CODE_LABELS, EXCLUDED, FEATURES, BINARY,
                                      NUMERIC, TARGET, build_preprocessor)

OUT = ARTIFACTS_DIR / "tabular"

def candidates(seed: int) -> dict:
    models = {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                                n_jobs=-1, random_state=seed),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                          subsample=0.9, colsample_bytree=0.9,
                                          eval_metric="logloss", random_state=seed, n_jobs=-1)
    except ImportError:
        print("xgboost not installed - skipping")
    return models

def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS_DIR / "tabular.yaml"))
    ap.add_argument("--csv", default=str(TABULAR_CSV))
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    seed = cfg["seed"]; set_seed(seed)

    df = pd.read_csv(args.csv)
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"CSV is missing expected columns: {missing_cols}")
    X, y = df[FEATURES], df[TARGET].astype(int)
    print(f"Loaded {len(df)} rows | target balance: {y.value_counts().to_dict()}")

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=cfg["test_size"] + cfg["val_size"], stratify=y, random_state=seed)
    rel_test = cfg["test_size"] / (cfg["test_size"] + cfg["val_size"])
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=rel_test, stratify=y_tmp, random_state=seed)
    print(f"Split sizes -> train {len(X_tr)}, val {len(X_val)}, test {len(X_te)}")

    cv = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=seed)
    results, fitted = {}, {}
    for name, est in candidates(seed).items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", est)])
        cvres = cross_validate(pipe, X_tr, y_tr, cv=cv, n_jobs=1,
                               scoring=["roc_auc", "accuracy", "f1"])
        pipe.fit(X_tr, y_tr)
        val_proba = pipe.predict_proba(X_val)[:, 1]
        results[name] = {
            "cv": {k.replace("test_", ""): {"mean": float(np.mean(v)), "std": float(np.std(v))}
                   for k, v in cvres.items() if k.startswith("test_")},
            "validation": classification_metrics(y_val, pipe.predict(X_val), val_proba),
        }
        fitted[name] = pipe
        print(f"{name:20s} CV AUC {results[name]['cv']['roc_auc']['mean']:.4f} | "
              f"val AUC {results[name]['validation']['roc_auc']:.4f}")

    best = max(results, key=lambda n: results[n]["cv"][cfg["selection_metric"]]["mean"])
    pipe = fitted[best]
    test_metrics = classification_metrics(y_te, pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1])
    print(f"\nBest by CV: {best} | TEST accuracy {test_metrics['accuracy']:.4f}, "
          f"AUC {test_metrics['roc_auc']:.4f}")

    imp = permutation_importance(pipe, X_te, y_te, scoring="roc_auc", n_repeats=10,
                                 random_state=seed, n_jobs=1)
    importance = sorted(
        [{"feature": f, "importance": float(m), "std": float(s)}
         for f, m, s in zip(FEATURES, imp.importances_mean, imp.importances_std)],
        key=lambda d: -d["importance"])

    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, OUT / "pipeline.joblib")
    # Training-set reference stats let the API warn when an input is outside the training range.
    ref = {c: {"min": float(X_tr[c].min()), "max": float(X_tr[c].max()),
               "mean": float(X_tr[c].mean())} for c in NUMERIC}
    version = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    write_json(OUT / "schema.json", {
        "features": FEATURES, "numeric": NUMERIC, "binary": BINARY, "categorical": CATEGORICAL,
        "excluded": EXCLUDED, "target": TARGET, "code_labels": CODE_LABELS,
        "class_names": {"0": "No diagnosis label", "1": "Diagnosis label"},
        "reference_ranges": ref})
    write_json(OUT / "metrics.json", {
        "version": version, "best_model": best, "selection": "5-fold CV ROC-AUC on train split",
        "split_sizes": {"train": len(X_tr), "val": len(X_val), "test": len(X_te)},
        "comparison": results, "test": test_metrics, "permutation_importance": importance,
        "trained_at": version,
        "notes": ["Scores are specific to this dataset; the CSV looks synthetic (uniform feature "
                  "distributions), so they do not indicate real-world performance."]})
    print(f"Saved pipeline + metrics to {OUT}")

if __name__ == "__main__":
    main()
