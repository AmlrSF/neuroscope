"""Per-prediction feature contributions.

Tree models -> SHAP TreeExplainer. Logistic regression -> coefficient x scaled value.
These describe what the MODEL used. They are not causal or clinical explanations.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from ml.tabular.predict import _load

def explain(record: dict, top_k: int = 8) -> dict:
    pipe, schema, _ = _load()
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    row = pd.DataFrame([{f: record[f] for f in schema["features"]}])
    Xt = prep.transform(row)
    names = list(prep.get_feature_names_out())
    method, vals = None, None
    try:
        if hasattr(model, "coef_"):
            vals, method = (model.coef_[0] * np.asarray(Xt).ravel()), "logistic_coefficients"
        else:
            import shap
            sv = shap.TreeExplainer(model).shap_values(Xt)
            if isinstance(sv, list):
                sv = sv[-1]
            sv = np.asarray(sv)
            vals = (sv[0, :, -1] if sv.ndim == 3 else sv[0])
            method = "shap_tree"
    except Exception as exc:  # explanation must never break prediction
        return {"method": None, "contributions": [], "error": f"Explanation unavailable: {exc}"}
    order = np.argsort(-np.abs(vals))[:top_k]
    return {"method": method, "contributions": [
        {"feature": names[i], "contribution": float(vals[i]),
         "direction": "raises model score" if vals[i] > 0 else "lowers model score"} for i in order],
        "note": "Model-internal attributions; not causal and not medical reasoning."}
