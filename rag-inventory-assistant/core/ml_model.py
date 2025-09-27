import json
import pandas as pd
from typing import Dict, Tuple
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

from .config import DEMAND_MODEL_PATH, FEATURES_JSON
from .data_prep import load_inventory_df

# Feature schema (must match UI)
CATEGORICAL = ["category", "brand"]
NUMERIC = ["initial_stock", "quantity_sold", "times_restocked", "quantity_restocked", "total_volume_moved"]
TARGET = "demand_score"


def _build_model_pipeline() -> Pipeline:
    """Create the preprocessing + model pipeline."""
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", "passthrough", NUMERIC),
        ]
    )
    model = Pipeline(
        steps=[
            ("prep", pre),
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=500,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    return model


def train_or_load() -> Tuple[Pipeline, Dict]:
    """Load trained model if available; otherwise train and persist."""
    try:
        model = joblib.load(DEMAND_MODEL_PATH)
        with open(FEATURES_JSON, "r") as f:
            feat_cols = json.load(f)
        return model, feat_cols
    except Exception:
        pass

    df = load_inventory_df()
    X = df[CATEGORICAL + NUMERIC]
    y = df[TARGET]

    model = _build_model_pipeline()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model.fit(X_train, y_train)

    # Quick eval
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"[ML] R2={r2:.3f}, MAE={mae:.2f}")

    # Persist
    joblib.dump(model, DEMAND_MODEL_PATH)
    feat_cols = {"categorical": CATEGORICAL, "numeric": NUMERIC, "target": TARGET}
    with open(FEATURES_JSON, "w") as f:
        json.dump(feat_cols, f, indent=2)

    return model, feat_cols


def predict(payload: Dict) -> float:
    """
    Predict demand_score from a single JSON-like payload.
    Requires keys for all CATEGORICAL + NUMERIC features, including total_volume_moved.
    """
    model, _ = train_or_load()

    # Build a one-row dataframe with exactly the expected columns
    row = {**{c: None for c in CATEGORICAL}, **{n: 0.0 for n in NUMERIC}}
    row.update(payload)

    df = pd.DataFrame([row])[CATEGORICAL + NUMERIC]
    return float(model.predict(df)[0])


def basic_stats() -> Dict:
    """Helper stats for the Analytics tab."""
    df = load_inventory_df()
    top_brands = (
        df.groupby("brand")[TARGET].mean().sort_values(ascending=False).head(5)
    )
    top_cats = (
        df.groupby("category")[TARGET].mean().sort_values(ascending=False)
    )
    most_restocked = df.sort_values("times_restocked", ascending=False).head(10)[
        ["product_name", "brand", "times_restocked", TARGET]
    ]
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "avg_demand_by_brand": top_brands.to_dict(),
        "avg_demand_by_category": top_cats.to_dict(),
        "most_restocked": most_restocked.to_dict(orient="records"),
    }
