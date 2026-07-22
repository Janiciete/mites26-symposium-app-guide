# Build Your Symposium Website

By the end of this you'll have a website running on your laptop where anyone can
enter values, press a button, and get a prediction from **your** model — the same
model, giving the same answers, as the one in your notebook.

## Two things you do NOT have to do

**You do not retrain your model here.** Training happens once, in Colab, where it
belongs. You export the finished model and load it.

**You do not redo your preprocessing here.** Your imputer, your Yeo-Johnson
transform, your scaler, your encoder, your SMOTE — all of them live *inside* your
Pipeline and travel with it. Copying that code into the app would actually make
things worse: those steps would refit themselves on a single row, which is
meaningless.

If you built a Pipeline in your notebook, you already did the hard part.

---

## The process, start to finish

```
   COLAB                          YOUR LAPTOP
   ─────                          ───────────
   1. Restart & Run all
   2. Paste the export cell   ──►  3. Drop 2 files in the folder
      (2 files download)           4. python check_model.py   ── FAIL ─┐
                                        │                              │
                                       PASS                    fix, re-export
                                        │                              │
                                        ▼                              │
                                   5. streamlit run app.py  ◄──────────┘
                                        │
                                        ▼
                                   6. Edit labels + wording
                                        │
                                        ▼
                                   7. Rehearse the demo
```

Steps 1–5 are mechanical: everyone does the same thing and it either works or
gives you a clear error. Steps 6–7 are your project. Budget your time that way —
the mechanical part should take an afternoon, not a week.

---

## What's in this folder

| File | What it is |
|---|---|
| `COLAB_EXPORT_CELL.py` | Paste into Colab. Creates your two files. |
| `app.py` | **Your website.** The file you edit. |
| `check_model.py` | Proves your app agrees with your notebook. |
| `requirements.txt` | Libraries to install. |
| `model.pkl` | A demo model, so the app runs before you've done anything. Replace it. |
| `model_info.json` | Your feature names, types, and ranges. Replace it. |

---

## Step 1 — Open the folder in VS Code

Put the folder somewhere you'll find it again. **File → Open Folder**, pick it.
The file names should appear in the sidebar.

> Open the **folder**, not the file. Double-clicking `app.py` on its own means
> Python won't find your model later, and the error won't explain why. This is the
> most common mistake in this guide.

---

## Step 2 — Open the terminal

**Terminal → New Terminal.** A panel opens at the bottom; this is where commands go.

Type `pwd` (Windows: `cd`) and press Enter. It should print a path ending in this
folder's name.

**Checkpoint:** the terminal is pointed at your folder.

---

## Step 3 — Install the libraries

```
pip install -r requirements.txt
```

A few minutes the first time. Scrolling text is normal. If `pip` isn't recognized,
try `pip3`, then `python -m pip`.

**Checkpoint:** `streamlit run app.py` opens a browser tab with a demo model. Play
with it so you know what "working" looks like, then `Ctrl+C` in the terminal.

---

## Step 4 — Export your model from Colab

### 4a. Restart and Run all

**Runtime → Restart runtime**, then **Runtime → Run all.**

Do not skip this. If you ran cells out of order — and everyone does — the variables
in memory aren't what your notebook says they are, and you'll export a model that
doesn't match the project you're presenting. A clean top-to-bottom run makes the
export honest.

### 4b. Paste the export cell

Open `COLAB_EXPORT_CELL.py`, copy all of it, paste it as the **last cell** of your
notebook. Change the three lines at the top:

```python
MODEL_VARIABLE = "lr_tuned"     # name of your best pipeline, IN QUOTES
DATA_VARIABLE  = "X_train"      # name of the DataFrame you fit it on, IN QUOTES
CLASS_LABELS   = {0: "...", 1: "..."}   # plain-word meanings, optional
```

The names go **in quotes**. If you get one wrong, the cell lists the variables it
can actually see in your notebook, so you can copy the right name.

Your model must be a **Pipeline**. GridSearchCV objects are fine — the cell
unwraps them. A bare classifier will be refused with an explanation.

`CLASS_LABELS` is what makes your app readable. "Predicted: 1" means nothing to a
visitor. "Predicted: Likely to Fail" means everything.

### 4c. Run it

One file downloads: `symposium_files.zip`. Unzip it and put `model.pkl` and
`model_info.json` into this folder, replacing the demo ones.

Write down the scikit-learn version it prints. If it isn't the version in
`requirements.txt`, change that line to your number and redo Step 3.

**Checkpoint:** both files are in your folder, next to `app.py`.

---

## Step 5 — Verify before you build anything

```
python check_model.py
```

It prints your pipeline steps, your feature names, and the control it will build
for each one. Then it does the part that matters: it feeds your app a row your
notebook already predicted and compares the answers.

**PASS** — your app tells the truth. Continue.

**FAIL** — stop here. An app built on a failing model is worse than no app, because
it looks convincing. The script names the likely causes in order.

If your pipeline includes SMOTE or another resampler, you'll see a note that it's
skipped at prediction time. That's correct: resampling balances your classes while
*training* and has no role in predicting one new case.

**Checkpoint:** it says PASS.

---

## Step 6 — Run your app

```
streamlit run app.py
```

A browser tab opens with one control per feature — sliders for measurements,
dropdowns for categories, checkboxes for yes/no — already labeled, already set to
ranges taken from your training data. You didn't write any of that; the app read it
from `model_info.json`.

The terminal is now stuck showing a URL. That's correct: **that terminal is your web
server.** It stays running while you use the site. `Ctrl+C` stops it.

**Checkpoint:** your model answered a question you asked it through a website.

---

## Step 7 — Make it yours

This is your project. Everything before this was plumbing.

**To rename a control or change a range:** edit `model_info.json`. The `"label"`
field is what appears on screen. Turn `bp_sys` into "Systolic Blood Pressure
(mmHg)". Add units to everything — nobody at the symposium knows what your numbers
are measured in.

**To change the words:** the two `EDIT THIS` sections in `app.py` hold your title,
your one-sentence description, and the caption about your model's limits. All three
say TODO right now.

Worth thinking about:

- Would someone's parent understand every label without you standing there?
- Are your ranges realistic? A slider spanning 0–10,000 when real values sit between
  40 and 90 makes your app look untested.
- Is the confidence chart helping, or is it clutter? Delete it if it's clutter.
- What can your model **not** do? Every model has limits and judges ask about them.
  A team that answers honestly looks stronger than one claiming perfection.

**Do not spend symposium eve on styling.** A plain page that works, that you can
explain, beats a beautiful page you can't.

---

## Step 8 — Rehearse

Close everything. Now, from a cold start, get your app running and make one
prediction while talking through what it means. Time it.

If that takes more than two minutes, or you have to look something up, do it again.
The thing that goes wrong at a symposium is almost never the code — it's not
remembering which folder to open.

---

## Using AI to help

You're allowed to use AI here. Used well it's a good tutor. Used badly it hands you
code you can't explain, which is worse than no code at all.

**Give it your real information.** It has never seen your dataset. Paste in the full
output of `check_model.py` before asking for anything. Without that it will invent
column names that don't exist and you'll spend an hour on a problem you didn't have.

**Paste errors whole** — the entire red block, not your description of it.

**Never paste in code you can't explain.** Ask it: *"explain this line by line like
I've never used pandas."* If you still can't explain it to a judge, delete it and
ask for something simpler.

**Watch for it giving you too much.** AI loves handing beginners a 200-line app with
tabs and custom styling. Ask for the smallest version that works. You want an app
you fully understand, not an impressive one you don't.

---

## When something breaks

Errors are normal — people who do this for a living see several a day. **Read the
last line of the red text.** That's the one that names the problem.

| The error says | What it means | Fix |
|---|---|---|
| `FileNotFoundError: model.pkl` | Python can't find your model | You opened the file instead of the folder (Step 1) |
| `ModuleNotFoundError: imblearn` | Your pipeline uses SMOTE | `pip install imbalanced-learn` |
| `ModuleNotFoundError: streamlit` | Library not installed | Redo Step 3 |
| `KeyError` / `columns are missing` | Feature names don't match | Restart runtime, Run all, re-export |
| `X has N features, but expects M` | Model was fit on different columns | Same as above |
| `could not convert string to float` | A category reached a numeric step | Your encoder is outside your Pipeline — see below |
| `InconsistentVersionWarning` | Colab and laptop disagree | End of Step 4 |
| `Port 8501 is already in use` | An old app is still running | `streamlit run app.py --server.port 8502` |
| Nothing changes when I save | Streamlit hasn't reloaded | Click **Rerun** in the browser |

**Stuck 15 minutes? Ask.** Bring the last line of the error with you. Fifteen minutes
of trying is where learning happens; forty-five is just a bad afternoon.

---

## If you encoded a categorical variable

Read this only if your dataset had text categories.

If you ran `OneHotEncoder` or `get_dummies` on your DataFrame **before** building
your Pipeline, that encoding is not inside your model. `check_model.py` will show
expanded names like `color_red` and `color_blue` instead of `color`, and your app
will ask visitors to set 0/1 columns by hand — which nobody can do sensibly.
