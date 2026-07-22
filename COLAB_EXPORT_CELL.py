# =============================================================================
# EXPORT YOUR MODEL FOR THE SYMPOSIUM APP
#
# Paste this as the LAST cell of your notebook and run it.
# Before running: Runtime -> Restart runtime, then Runtime -> Run all.
#
# It writes two files and downloads them:
#     model.pkl         your trained pipeline
#     model_info.json   your feature names, types, and ranges
#
# You do not need to understand this cell. You do need to fill in the
# three lines under "SET THESE". Note the quotation marks.
# =============================================================================

# ── SET THESE ────────────────────────────────────────────────────────────────
MODEL_VARIABLE = "lr_tuned"     # name of your best pipeline, in quotes
DATA_VARIABLE  = "X_train"      # name of the DataFrame you fit it on, in quotes
CLASS_LABELS   = {}             # optional, e.g. {0: "Healthy", 1: "At Risk"}
# ─────────────────────────────────────────────────────────────────────────────

import json
import numpy as np
import pandas as pd
import joblib
import sklearn

print("=" * 62)

# ── 0. Find your variables, and help you if the names are wrong ──────────────
_ns = globals()

def _candidates(test):
    return [k for k, v in _ns.items()
            if not k.startswith("_") and k not in {"FINAL_MODEL", "TRAINING_DATA"}
            and test(v)]

if MODEL_VARIABLE not in _ns:
    models = _candidates(lambda v: hasattr(v, "predict"))
    raise SystemExit(
        f"\nSTOP. There is no variable called '{MODEL_VARIABLE}' in this notebook.\n"
        f"Models I can see right now: {models or 'none — did you Run All?'}\n"
        "Put the right name (in quotes) in MODEL_VARIABLE above."
    )

if DATA_VARIABLE not in _ns:
    frames = _candidates(lambda v: isinstance(v, pd.DataFrame))
    raise SystemExit(
        f"\nSTOP. There is no variable called '{DATA_VARIABLE}' in this notebook.\n"
        f"DataFrames I can see right now: {frames or 'none — did you Run All?'}\n"
        "Put the right name (in quotes) in DATA_VARIABLE above."
    )

FINAL_MODEL = _ns[MODEL_VARIABLE]
TRAINING_DATA = _ns[DATA_VARIABLE]

if not isinstance(TRAINING_DATA, pd.DataFrame):
    raise SystemExit(
        f"\nSTOP. '{DATA_VARIABLE}' is a {type(TRAINING_DATA).__name__}, not a DataFrame.\n"
        "You transformed it outside your Pipeline. Point DATA_VARIABLE at the\n"
        "DataFrame of raw columns you started with — the app needs real column\n"
        "names to build its controls."
    )

# ── 1. Is the preprocessing actually inside the model? ───────────────────────
if hasattr(FINAL_MODEL, "best_estimator_"):
    FINAL_MODEL = FINAL_MODEL.best_estimator_
    print("Unwrapped GridSearchCV -> using best_estimator_")

if not hasattr(FINAL_MODEL, "named_steps"):
    raise SystemExit(
        "\nSTOP. FINAL_MODEL is a bare model, not a Pipeline.\n"
        "Any scaling, transforming, or imputing you did lives outside it and\n"
        "will be lost. Point FINAL_MODEL at your Pipeline instead."
    )

print("Pipeline steps:", list(FINAL_MODEL.named_steps))

# ── 2. Which columns does it expect, in what order? ──────────────────────────
expected = getattr(FINAL_MODEL, "feature_names_in_", None)
feature_names = list(expected) if expected is not None else list(TRAINING_DATA.columns)

missing = [c for c in feature_names if c not in TRAINING_DATA.columns]
if missing:
    raise SystemExit(
        f"\nSTOP. The model expects columns that aren't in TRAINING_DATA: {missing}\n"
        "You probably fit on a different DataFrame than the one you named above,\n"
        "or cells ran out of order. Restart runtime, Run all, then re-export."
    )

print(f"Expects {len(feature_names)} features")

# ── 3. Describe each feature so the app can build the right control ──────────
def describe(series):
    """Pick a widget and sensible defaults from what the column actually holds."""
    s = series.dropna()
    n_unique = s.nunique()

    # true/false
    if pd.api.types.is_bool_dtype(s):
        return {"widget": "checkbox", "dtype": "bool",
                "default": bool(s.mode()[0])}

    # words / labels
    if not pd.api.types.is_numeric_dtype(s):
        options = sorted(str(v) for v in s.unique())
        if len(options) > 50:
            print(f"   NOTE: '{series.name}' has {len(options)} categories — "
                  "the dropdown will be long.")
        return {"widget": "select", "dtype": "str",
                "options": options, "default": str(s.mode()[0])}

    # numbers that are only ever 0 or 1
    if n_unique <= 2 and set(np.unique(s)) <= {0, 1}:
        return {"widget": "checkbox", "dtype": "int",
                "default": bool(s.mode()[0])}

    is_int = pd.api.types.is_integer_dtype(s)
    lo, hi = float(s.min()), float(s.max())

    # a handful of distinct numbers — a dropdown beats a twitchy slider
    if n_unique <= 8:
        return {"widget": "select_number", "dtype": "int" if is_int else "float",
                "options": [int(v) if is_int else round(float(v), 4)
                            for v in sorted(s.unique())],
                "default": int(s.mode()[0]) if is_int else round(float(s.median()), 4)}

    # everything else: a slider over the observed range
    pad = (hi - lo) * 0.05 or 1.0
    smin, smax = lo - pad, hi + pad
    if lo >= 0:
        smin = max(0.0, smin)          # don't offer negatives that never occur
    if is_int:
        return {"widget": "slider", "dtype": "int",
                "min": int(np.floor(smin)), "max": int(np.ceil(smax)),
                "step": 1, "default": int(round(s.median()))}
    return {"widget": "slider", "dtype": "float",
            "min": round(smin, 4), "max": round(smax, 4),
            "step": round((smax - smin) / 100, 4) or 0.01,
            "default": round(float(s.median()), 4)}


features = []
for name in feature_names:
    spec = {"name": name, "label": name.replace("_", " ").strip().title()}
    spec.update(describe(TRAINING_DATA[name]))
    features.append(spec)

# ── 4. Classification or regression? ─────────────────────────────────────────
classes = getattr(FINAL_MODEL, "classes_", None)
if classes is not None:
    task = "classification"
    class_map = {str(c): str(CLASS_LABELS.get(c, c)) for c in classes}
else:
    task = "regression"
    class_map = {}

# ── 5. One known row, so the app can prove it matches this notebook ──────────
check = TRAINING_DATA[feature_names].iloc[[0]]
check_row = {}
for k, v in check.iloc[0].items():
    if isinstance(v, (np.bool_, bool)):
        check_row[k] = bool(v)
    elif isinstance(v, (np.integer,)):
        check_row[k] = int(v)
    elif isinstance(v, (np.floating, float)):
        check_row[k] = float(v)
    else:
        check_row[k] = str(v)

info = {
    "task": task,
    "sklearn_version": sklearn.__version__,
    "features": features,
    "classes": class_map,
    "check_row": check_row,
    "check_prediction": str(FINAL_MODEL.predict(check)[0]),
}

# ── 6. Save ──────────────────────────────────────────────────────────────────
joblib.dump(FINAL_MODEL, "model.pkl")
with open("model_info.json", "w") as f:
    json.dump(info, f, indent=2)

print("\nControls the app will build:")
for f_ in features:
    print(f"   {f_['name']:<28} -> {f_['widget']}")

print(f"\nTask: {task}")
print(f"scikit-learn version: {sklearn.__version__}   <- WRITE THIS DOWN")
print(f"Check row prediction: {info['check_prediction']}")
print("=" * 62)

import shutil, os
if os.path.exists("symposium_files.zip"):
    os.remove("symposium_files.zip")
os.makedirs("_export_tmp", exist_ok=True)
shutil.copy("model.pkl", "_export_tmp/model.pkl")
shutil.copy("model_info.json", "_export_tmp/model_info.json")
shutil.make_archive("symposium_files", "zip", "_export_tmp")
shutil.rmtree("_export_tmp")

try:
    from google.colab import files
    files.download("symposium_files.zip")
    print("Downloading symposium_files.zip — unzip it into your app folder.")
except ImportError:
    print("Saved model.pkl, model_info.json, and symposium_files.zip here.")
