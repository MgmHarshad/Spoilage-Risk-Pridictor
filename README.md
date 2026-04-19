# Food Spoilage Risk Prediction

This repository trains a small neural classifier and exposes it as a **REST API** so a **Food Donation and Redistribution** platform can estimate **spoilage risk** for donated items (for example, prioritizing pickups, routing to cold storage, or flagging items that should move quickly).

The service answers: *given a food category and time since preparation, what is the risk band, and roughly how much “fresh” time might remain before the item is treated as high risk?*

---

## What this project does

1. **Curated thresholds** in `spoilage_data.csv` describe how risk (Low / Medium / High) changes with hours for each `Food_Type`.
2. **`expand_dataset.py`** turns those thresholds into a denser supervised dataset (`spoilage_data_expanded.csv`) by stepping through time (default half-hour steps), so the model sees smooth transitions instead of only a few rows per food.
3. **`train_model.py`** trains a **TensorFlow/Keras** feedforward network on one-hot food type + scaled hours, saves the model (`spoilage_model.h5`) and preprocessors (`*.pkl`).
4. **`app.py`** loads those artifacts and serves **`POST /predict`** for the donation platform (with **CORS** enabled for browser clients).

---

## Features

| Area | Detail |
|------|--------|
| **Risk classes** | Three ordered levels: **Low**, **Medium**, **High** (softmax over three outputs). |
| **Inputs** | `food_type` (string, as seen in training data) and `hours_since_prepared` (numeric). |
| **Outputs** | `spoilage_risk` plus `remaining_fresh_hours` — time until the **earliest High-risk hour** for that food (from the expanded dataset), clamped at zero if already past that threshold; `null` if thresholds are missing. |
| **Unknown foods** | `OneHotEncoder(handle_unknown="ignore")` yields a zero vector for unseen categories (prediction becomes hours-driven; treat with care in production). |
| **Training hygiene** | Stratified train/test split, **EarlyStopping** on validation loss, **Dropout**, reproducible seeds. |
| **Deployment** | `Procfile` + `runtime.txt` + `gunicorn` for typical **Heroku-style** hosting; port from `PORT` env var. |

---

## How it works (end-to-end)

```mermaid
flowchart LR
  A[spoilage_data.csv] --> B[expand_dataset.py]
  B --> C[spoilage_data_expanded.csv]
  C --> D[train_model.py]
  D --> E[spoilage_model.h5 + preprocessors]
  E --> F[app.py Flask API]
  F --> G[Donation / redistribution platform]
```

- **Features to the model:** one-hot `Food_Type` concatenated with **standardized** `Hours_Since_Prepared`.
- **Post-processing:** the API does not only return the softmax winner; it uses **per-food minimum hour** where risk is **High** in the expanded table to compute **remaining_fresh_hours**, which is a practical signal for logistics (“how long until we treat this as high risk?”).

---

## API

**`POST /predict`**

JSON body:

```json
{
  "food_type": "Dairy",
  "hours_since_prepared": 4.5
}
```

Example response:

```json
{
  "spoilage_risk": "Medium",
  "remaining_fresh_hours": 2.25
}
```

Errors return JSON with an `error` field and appropriate HTTP status (e.g. missing fields, non-numeric hours).

---

## Setup and local run

**Requirements:** Python 3.10+ (see `runtime.txt`), dependencies in `requirements.txt`.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**Regenerate data and model (if needed):**

```bash
python expand_dataset.py
python train_model.py
```

**Run the API:**

```bash
python app.py
```

By default the app listens on port **5000** (or `PORT` if set). The donation platform should call `http://<host>:<port>/predict` with `Content-Type: application/json`.

**Production-style run (matches `Procfile`):**

```bash
gunicorn app:app --bind 0.0.0.0:5000
```

---

## Repository layout

| File | Role |
|------|------|
| `spoilage_data.csv` | Source table of food types, hours, and risk labels. |
| `expand_dataset.py` | Builds `spoilage_data_expanded.csv` from thresholds. |
| `train_model.py` | Trains and saves model + encoders + risk index map. |
| `app.py` | Flask app: load artifacts, `/predict`, CORS. |
| `requirements.txt` | Python dependencies. |
| `Procfile` / `runtime.txt` | Process and Python version for cloud deploy. |

---