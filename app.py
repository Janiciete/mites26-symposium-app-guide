"""
YOUR SYMPOSIUM APP

Run it:      streamlit run app.py
Stop it:     Ctrl+C in the terminal
See changes: save this file, then click "Rerun" in the browser

This app reads model_info.json and builds the right control for every one of
your features automatically. Drop in your two files and it works. Then edit
the three sections marked EDIT THIS to make it yours.
"""

import json
import joblib
import pandas as pd
import streamlit as st


# ===============================================================
# LOADING — you do not need to change this
# ===============================================================
@st.cache_resource
def load_everything():
    model = joblib.load("model.pkl")
    with open("model_info.json") as f:
        info = json.load(f)
    return model, info


try:
    model, info = load_everything()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}")
    st.info("Run the export cell in Colab, then put model.pkl and "
            "model_info.json in this folder.")
    st.stop()
except ModuleNotFoundError as e:
    st.error(f"Can't open your model — missing library: {e.name}")
    st.code(f"pip install {e.name}")
    st.stop()


# ===============================================================
# EDIT THIS #1 — what your app says
# Write it for someone who has never heard of your project.
# ===============================================================
st.title("TODO: your project name")
st.write("TODO: one sentence on what this predicts and why it matters.")


# ===============================================================
# INPUTS — built automatically from model_info.json
#
# To rename a control or change its range, edit model_info.json.
# You should not need to touch the code below.
# ===============================================================
def build_control(feature, container):
    kind = feature["widget"]
    label = feature["label"]

    if kind == "checkbox":
        value = container.checkbox(label, value=bool(feature["default"]))
        return bool(value) if feature["dtype"] == "bool" else int(value)

    if kind == "select":
        options = feature["options"]
        index = options.index(feature["default"]) if feature["default"] in options else 0
        return container.selectbox(label, options, index=index)

    if kind == "select_number":
        options = feature["options"]
        index = options.index(feature["default"]) if feature["default"] in options else 0
        return container.selectbox(label, options, index=index)

    lo, hi = float(feature["min"]), float(feature["max"])
    if lo >= hi:                      # constant feature — nothing to slide
        container.write(f"**{label}:** {feature['default']} (always this value)")
        return feature["default"]

    if feature["dtype"] == "int":
        return int(container.slider(
            label,
            min_value=int(feature["min"]),
            max_value=int(feature["max"]),
            value=int(feature["default"]),
            step=int(feature["step"]),
        ))

    return float(container.slider(
        label,
        min_value=float(feature["min"]),
        max_value=float(feature["max"]),
        value=float(feature["default"]),
        step=float(feature["step"]),
    ))


inputs = {}
left, right = st.columns(2)

for i, feature in enumerate(info["features"]):
    inputs[feature["name"]] = build_control(feature, left if i % 2 == 0 else right)


# ===============================================================
# PREDICTING — you do not need to change this
# ===============================================================
if st.button("Predict", type="primary"):
    order = [f["name"] for f in info["features"]]
    X = pd.DataFrame([inputs])[order]

    # Restore the exact types the model was trained on
    for feature in info["features"]:
        if feature["dtype"] == "int":
            X[feature["name"]] = X[feature["name"]].astype(int)
        elif feature["dtype"] == "float":
            X[feature["name"]] = X[feature["name"]].astype(float)
        elif feature["dtype"] == "bool":
            X[feature["name"]] = X[feature["name"]].astype(bool)
        else:
            X[feature["name"]] = X[feature["name"]].astype(str)

    result = model.predict(X)[0]

    if info["task"] == "regression":
        st.subheader(f"Prediction: {result:,.2f}")
    else:
        st.subheader(f"Prediction: {info['classes'].get(str(result), str(result))}")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X)[0]
            named = {info["classes"].get(str(c), str(c)): p
                     for c, p in zip(model.classes_, probabilities)}
            st.write("How confident the model is:")
            st.bar_chart(pd.Series(named))


# ===============================================================
# EDIT THIS #2 — what your model can't do. Judges ask about this.
# Delete the placeholder and write one honest sentence.
# ===============================================================
st.caption("TODO: what this model was trained on, and what it should not be used for.")
