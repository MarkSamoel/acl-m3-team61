"""
model.py - load the saved Milestone 1 podium model and explain ONE row live (brief Section 4.b).

  * loads models/logistic_regression.joblib (imputer -> scaler -> LogisticRegression) + metadata.json;
    nothing is fitted here;
  * probability + class with the M1 validation threshold (0.29);
  * SHAP: shap.LinearExplainer on the fitted classifier with M1's background (200 training rows,
    random_state=42, imputed + scaled) - the same explainer set-up as the M1 notebook (cell 140);
  * LIME: LimeTabularExplainer on the imputed training data, same options as M1 (cell 142);
  * global SHAP importance from models/shap_importance.csv (M1 cell 141).
"""
from __future__ import annotations

import io
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from f1rag.config import model_dir
from f1rag.contracts import FEATURE_COLUMNS, Contribution, FeatureRow, Prediction

MODEL_NAME = "Logistic Regression (Milestone 1)"
CATEGORICAL = ("grid_missing", "qualifying_available", "q1_missing")


class ModelMissing(RuntimeError):
    pass


@lru_cache(maxsize=1)
def artefacts() -> dict:
    import joblib
    d = model_dir()
    path = d / "logistic_regression.joblib"
    if not path.exists():
        raise ModelMissing(f"{path} not found. Put the saved M1 model there "
                           "(or run scripts/export_m1_model.py once).")
    pipe = joblib.load(path)
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    assert list(meta["feature_columns"]) == list(FEATURE_COLUMNS), "feature order differs from M1"
    xai = joblib.load(d / "xai_background.joblib")
    glob = pd.read_csv(d / "shap_importance.csv")
    return {"pipe": pipe, "meta": meta, "xai": xai,
            "threshold": float(meta["thresholds"]["Logistic Regression"]),
            "global": [(r.Feature, float(r._2)) for r in glob.itertuples()]}


def _parts():
    p = artefacts()["pipe"]
    return p.named_steps["imputer"], p.named_steps["scaler"], p.named_steps["model"]


@lru_cache(maxsize=1)
def shap_explainer():
    import shap
    imputer, scaler, clf = _parts()
    bg = artefacts()["xai"]["shap_background_raw"][list(FEATURE_COLUMNS)]
    return shap.LinearExplainer(clf, scaler.transform(imputer.transform(bg)))


@lru_cache(maxsize=1)
def lime_explainer():
    from lime.lime_tabular import LimeTabularExplainer
    cols = list(FEATURE_COLUMNS)
    return LimeTabularExplainer(
        artefacts()["xai"]["lime_training_imputed"], feature_names=cols,
        class_names=["Non-podium", "Podium"], mode="classification",
        categorical_features=[cols.index(c) for c in CATEGORICAL], discretize_continuous=False,
        random_state=42, sample_around_instance=True)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _plot(sv_row, raw_values: np.ndarray) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    exp = shap.Explanation(values=sv_row.values, base_values=sv_row.base_values,
                           data=np.round(raw_values, 3), feature_names=list(FEATURE_COLUMNS))
    plt.close("all")
    shap.plots.waterfall(exp, max_display=12, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 6)
    plt.title("SHAP for this prediction (log-odds of podium)", fontsize=11)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def predict(row: FeatureRow, top_k: int = 4, with_lime: bool = True, with_plot: bool = True) -> Prediction:
    a = artefacts()
    cols = list(FEATURE_COLUMNS)
    X = pd.DataFrame([[row.values[c] for c in cols]], columns=cols, dtype=float)
    prob = float(a["pipe"].predict_proba(X)[0, 1])
    thr = a["threshold"]

    imputer, scaler, clf = _parts()
    imputed = imputer.transform(X)
    sv = shap_explainer()(scaler.transform(imputed))[0]
    logit = float(sv.base_values + sv.values.sum())
    assert abs(_sigmoid(logit) - prob) < 1e-6                 # SHAP is exact for a linear model
    contribs = []
    for j, c in enumerate(cols):
        # approx. change in podium probability if this feature were at the background average
        without = _sigmoid(logit - sv.values[j])
        contribs.append(Contribution(c, float(X.iloc[0, j]), float(sv.values[j]),
                                     round(float(100 * (prob - without)), 2)))
    pos = sorted([x for x in contribs if x.shap > 0], key=lambda x: -x.shap)[:top_k]
    neg = sorted([x for x in contribs if x.shap < 0], key=lambda x: x.shap)[:top_k]

    lime_w, lime_fid = [], float("nan")
    if with_lime:
        ex = lime_explainer().explain_instance(
            imputed[0], lambda r: clf.predict_proba(scaler.transform(r)), labels=(1,),
            num_features=len(cols), num_samples=1500)
        lime_w = [(cols[j], float(w)) for j, w in sorted(ex.as_map()[1], key=lambda t: -abs(t[1]))]
        lime_fid = float(ex.score)

    return Prediction(
        probability=prob, predicted_class="podium" if prob >= thr else "not podium", threshold=thr,
        model_name=MODEL_NAME, top_positive=pos, top_negative=neg, lime_weights=lime_w,
        lime_fidelity=lime_fid, plot_png=_plot(sv, X.iloc[0].to_numpy()) if with_plot else b"",
        global_shap=a["global"])
