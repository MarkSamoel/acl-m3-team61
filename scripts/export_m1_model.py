"""
export_m1_model.py - ONE-OFF, OFFLINE: regenerate the saved Milestone 1 model files.

Why this exists: the Kaggle notebook's saved_models/ output (Version 13) was not available, so this
script re-executes M1's exact training code (notebook cells 107, 115-116, 121, 126, 140-141) on the
same CSV snapshot and writes the same artefacts. It is NOT part of the application: the Streamlit
app only loads models/*.joblib and never fits anything (brief: "Do not retrain the podium model
inside the application").

Checks against the numbers recorded in the M1 notebook (Version 13, 16 Oct 2026):
  split rows 5775 / 780 / 1359, validation-selected threshold 0.29, validation F1 0.7034,
  global mean |SHAP| (grid 0.8851, qualifying_position 0.8698, year 0.3758, ...).

    .venv\\Scripts\\python scripts\\export_m1_model.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from f1rag.config import model_dir  # noqa: E402
from f1rag.contracts import FEATURE_COLUMNS  # noqa: E402
from f1rag.prediction.features import modelling_table  # noqa: E402

# values printed in the M1 notebook outputs (cells 107, 121, 141)
M1_SPLIT_ROWS = (5775, 780, 1359)
M1_THRESHOLD, M1_VAL_F1 = 0.29, 0.7034
M1_GLOBAL_SHAP = {
    "grid": 0.8851, "qualifying_position": 0.8698, "year": 0.3758, "driver_points_before_race": 0.3096,
    "round": 0.2680, "constructor_career_podium_rate": 0.2488, "driver_last5_podium_rate": 0.1957,
    "q1_missing": 0.1305, "driver_career_podium_rate": 0.1299, "constructor_last5_podium_rate": 0.0810,
    "grid_missing": 0.0612, "constructor_prior_entries": 0.0488, "constructor_points_before_race": 0.0383,
    "driver_prior_starts": 0.0230, "q1_seconds": 0.0126, "qualifying_available": 0.0000,
}


def main():
    from sklearn import __version__ as skv
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    import shap

    cols = list(FEATURE_COLUMNS)
    mt = modelling_table()
    train = mt[mt["year"].between(2006, 2019)]
    val = mt[mt["year"].between(2020, 2021)]
    test = mt[mt["year"].between(2022, 2024)]
    rows = (len(train), len(val), len(test))
    assert rows == M1_SPLIT_ROWS, rows
    X_train, y_train, X_val, y_val = train[cols], train["podium"], val[cols], val["podium"]

    # cell 115-116: the deployed Logistic Regression pipeline
    model = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                      ("model", LogisticRegression(max_iter=2000, random_state=42))]).fit(X_train, y_train)

    # cell 121: threshold search on validation only
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    p_val = model.predict_proba(X_val)[:, 1]
    scores = [f1_score(y_val, (p_val >= t).astype(int), zero_division=0) for t in grid]
    thr, f1 = float(grid[int(np.argmax(scores))]), float(max(scores))
    assert thr == M1_THRESHOLD and round(f1, 4) == M1_VAL_F1, (thr, f1)

    # cell 140-141: SHAP LinearExplainer setup and global importance
    imputer, scaler, clf = model.named_steps["imputer"], model.named_steps["scaler"], model.named_steps["model"]
    background_raw = X_train.sample(n=min(200, len(X_train)), random_state=42)
    explain_raw = X_val.sample(n=min(100, len(X_val)), random_state=42)
    background = scaler.transform(imputer.transform(background_raw))
    sv = shap.LinearExplainer(clf, background)(scaler.transform(imputer.transform(explain_raw)))
    glob = (pd.DataFrame({"Feature": cols, "Mean Absolute SHAP": np.abs(sv.values).mean(axis=0)})
            .sort_values("Mean Absolute SHAP", ascending=False))
    diffs = {r.Feature: round(abs(r._2 - M1_GLOBAL_SHAP[r.Feature]), 4) for r in glob.itertuples()}
    worst = max(diffs.values())

    out = model_dir()
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "logistic_regression.joblib")
    joblib.dump({"shap_background_raw": background_raw.reset_index(drop=True),
                 "lime_training_imputed": imputer.transform(X_train)}, out / "xai_background.joblib")
    glob.to_csv(out / "shap_importance.csv", index=False)
    meta = {
        "feature_columns": cols,
        "thresholds": {"Logistic Regression": thr},
        "deployed_model": "Logistic Regression",
        "validation_f1": round(f1, 4),
        "split_rows": {"train_2006_2019": rows[0], "val_2020_2021": rows[1], "test_2022_2024": rows[2]},
        "source": "Regenerated offline by scripts/export_m1_model.py from the M1 notebook code "
                  "(Kaggle acl-team-61 v13) on the same CSV snapshot; the app never trains.",
        "sklearn_version": skv,
        "global_shap_max_abs_diff_vs_m1": worst,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"split rows {rows} OK | threshold {thr} | val F1 {f1:.4f} OK")
    print(f"global SHAP vs M1 notebook: max |difference| = {worst}")
    print(glob.round(4).to_string(index=False))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
