import pandas as pd
from typing import List, Dict
from .config import DATA_CSV

# Required columns for the app to function (includes total_volume_moved)
REQUIRED_COLS = [
    "product_id", "product_name", "category", "brand", "stock_in_date",
    "initial_stock", "quantity_sold", "times_restocked", "quantity_restocked",
    "total_volume_moved", "demand_score"
]

def load_inventory_df(path: str = DATA_CSV) -> pd.DataFrame:
    """
    Load and validate the inventory CSV.
    Ensures REQUIRED_COLS exist, parses dates, and enforces numeric types.
    """
    df = pd.read_csv(path)

    # Validate required columns
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    # Parse date and drop rows missing core identifiers
    df["stock_in_date"] = pd.to_datetime(df["stock_in_date"], errors="coerce")
    df = df.dropna(subset=["product_id", "product_name", "category", "brand", "stock_in_date"])

    # Numeric columns
    numeric_cols = [
        "initial_stock", "quantity_sold", "times_restocked",
        "quantity_restocked", "total_volume_moved", "demand_score"
    ]
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    return df


def to_rag_sentences(df: pd.DataFrame) -> List[Dict]:
    """
    Convert rows to compact context strings for TF-IDF retrieval.
    """
    docs = []

    for _, r in df.iterrows():
        line = (
            f"Product {r['product_name']} (ID {r['product_id']}) | "
            f"Category: {r['category']} | Brand: {r['brand']} | "
            f"Date: {pd.to_datetime(r['stock_in_date']).date()} | "
            f"Initial stock: {int(r['initial_stock'])} | Sold: {int(r['quantity_sold'])} | "
            f"Restocks: {int(r['times_restocked'])} (qty {int(r['quantity_restocked'])}) | "
            f"Volume moved: {int(r['total_volume_moved'])} | "
            f"Demand score: {int(r['demand_score'])}."
        )

        docs.append({
            "text": line,
            "metadata": {
                "product_id": r["product_id"],
                "product_name": r["product_name"],
                "category": r["category"],
                "brand": r["brand"],
                "date": str(pd.to_datetime(r["stock_in_date"]).date()),
                "total_volume_moved": int(r["total_volume_moved"]),
                "demand_score": int(r["demand_score"])
            }
        })
    return docs
