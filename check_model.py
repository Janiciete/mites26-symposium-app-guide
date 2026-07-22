"""
CHECK YOUR MODEL — run this every time you replace model.pkl.

    python check_model.py

It reports what your model expects, then feeds it a row your notebook already
predicted and compares the answers. PASS means your app tells the truth.
"""

import json
import joblib
import pandas as pd

CASTS = {"int": int, "float": float, "bool": bool, "str": str}

print("\n" + "=" * 60)

try:
    model = joblib.load("model.pkl")
except FileNotFoundError:
    print("No model.pkl in this folder.")
    print("Run the export cell in Colab, then move the download here.")
    raise SystemExit
except ModuleNotFoundError as e:
    print(f"Can't open model.pkl — missing library: {e.name}")
    print(f"Install it:  pip install {e.name}")
    print("(Common when your pipeline uses SMOTE — that needs imbalanced-learn.)")
    raise SystemExit

print("Loaded model.pkl")

# --- Is the preprocessing inside the model? ---
steps = getattr(model, "named_steps", None)
if steps:
    print("\nPipeline steps, in order:")
    for name, step in steps.items():
        print(f"   {name:<16} {type(step).__name__}")
    if any(type(s).__name__ in {"SMOTE", "ADASYN", "RandomOverSampler",
                                "RandomUnderSampler", "SMOTENC", "SMOTETomek"}
           for s in steps.values()):
        print("\n   Resampling step detected. It runs only during training and is")
        print("   skipped when predicting. That is correct — nothing to fix.")
else:
    print("\nWARNING: this is a bare model, not a Pipeline.")
    print("Any scaling or transforming you did in Colab is missing here, and")
    print("your app will give confident wrong answers. Re-export the Pipeline.")

names = getattr(model, "feature_names_in_", None)
if names is not None:
    print(f"\nExpects {len(names)} features:")
    for n in names:
        print(f'   "{n}"')

# --- Metadata ---
print("\n" + "-" * 60)
try:
    with open("model_info.json") as f:
        info = json.load(f)
except FileNotFoundError:
    print("No model_info.json. Re-run the export cell in Colab — the app needs")
    print("it to build your controls.")
    raise SystemExit

import sklearn
exported_with = info.get("sklearn_version", "unknown")
if exported_with != sklearn.__version__:
    print(f"VERSION MISMATCH")
    print(f"   Colab used scikit-learn {exported_with}")
    print(f"   this laptop has        {sklearn.__version__}")
    print(f"   Fix: put scikit-learn=={exported_with} in requirements.txt,")
    print(f"        then re-run:  pip install -r requirements.txt")
    print("   The check below may still pass — but fix this anyway before")
    print("   symposium day, because it can silently change predictions.\n")

print(f"Task: {info['task']}")
if info["task"] == "classification":
    print("Predicts:", ", ".join(f"{k} = {v}" for k, v in info["classes"].items()))

print("\nControls your app will build:")
for f in info["features"]:
    print(f"   {f['name']:<28} {f['widget']:<15} shown as \"{f['label']}\"")

# --- The honesty test ---
print("\n" + "-" * 60)
order = [f["name"] for f in info["features"]]
X = pd.DataFrame([info["check_row"]])[order]
for f in info["features"]:
    X[f["name"]] = X[f["name"]].astype(CASTS[f["dtype"]])

actual = str(model.predict(X)[0])
expected = str(info["check_prediction"])

print("VERIFICATION — a row your notebook already predicted:")
print(f"   your notebook said: {expected}")
print(f"   this app would say: {actual}")

if actual == expected:
    print("\n   PASS. Your app agrees with your notebook.")
else:
    print("\n   FAIL. Your app disagrees with your notebook. Do not present this.")
    print("   Most likely causes, in order:")
    print("     1. You exported a bare model instead of the Pipeline")
    print("     2. scikit-learn version differs between Colab and this laptop")
    print("     3. Cells ran out of order — Restart runtime, Run all, re-export")

print("=" * 60 + "\n")
