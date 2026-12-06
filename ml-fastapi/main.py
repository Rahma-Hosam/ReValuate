import joblib
import pandas as pd
from typing import List, Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="ReValuate Clothing Price & Usage API")

# Load both model + preprocessor bundles once at startup
price_bundle = joblib.load("price_bundle.joblib")
usage_bundle = joblib.load("usage_bundle.joblib")

ORDINAL_COLS = ['stains', 'smell', 'size', 'holes']
MULTILABEL_COLS = ['cut', 'colors']
BINARY_COLS = ['season', 'pattern', 'material', 'trend', 'category', 'brand', 'type']
OTHER_COLS = ['condition', 'pilling', 'styleholes']
NUM_COLS = ['condition', 'pilling', 'stains', 'smell', 'size', 'holes']

# Schema matching the 16 features in your notebook
class GarmentInput(BaseModel):
    cut: Optional[List[str]] = Field(default=None, example=["Regular", "C-collar"])
    stains: Optional[str] = Field(default="No Stains", example="Minor")
    smell: Optional[str] = Field(default="No Smell", example="No Smell")
    season: Optional[str] = Field(default=None, example="All")
    condition: int = Field(..., ge=1, le=5, example=4)
    pattern: Optional[str] = Field(default="No Pattern", example="Floral Print")
    material: Optional[str] = Field(default="Other", example="100% Cotton")
    pilling: int = Field(..., ge=1, le=5, example=5)
    size: Optional[str] = Field(default=None, example="M")
    holes: Optional[str] = Field(default="No Holes", example="No Holes")
    colors: Optional[List[str]] = Field(default=["Other"], example=["Black", "White"])
    trend: Optional[str] = Field(default="No Trend", example="No Trend")
    category: str = Field(..., example="Ladies")
    brand: Optional[str] = Field(default="Other", example="H&M")
    type: str = Field(..., example="Top")
    styleholes: bool = Field(default=False, example=False)

def preprocess_input(data: GarmentInput, bundle: dict) -> pd.DataFrame:
    defaults = bundle["defaults"]

    # Normalize inputs to match notebook training categories
    cut_val = sorted([c.title() for c in data.cut]) if data.cut else defaults["cut"]
    colors_val = sorted([c.title() for c in data.colors]) if data.colors else ["Other"]

    stains_val = (data.stains or "no stains").strip().lower()
    stains_val = "No Stains" if stains_val in ("no", "none", "no stains") else stains_val.title()

    smell_val = (data.smell or "No Smell").strip().title()
    holes_val = (data.holes or "No Holes").strip().title()
    season_val = (data.season or defaults["season"]).strip().title()
    size_val = (data.size or defaults["size"]).strip().upper()
    pattern_val = (data.pattern or "No Pattern").strip().title()
    material_val = (data.material or "Other").strip().title()
    trend_val = (data.trend or "No Trend").strip().title()
    category_val = "Ladies" if data.category.strip().title() == "Ladys" else data.category.strip().title()
    brand_val = (data.brand or "Other").strip().title()
    type_val = data.type.strip().title()

    row = pd.DataFrame([{
        "condition": data.condition,
        "pilling": data.pilling,
        "styleholes": int(data.styleholes),
        "stains": stains_val,
        "smell": smell_val,
        "size": size_val,
        "holes": holes_val,
        "season": season_val,
        "pattern": pattern_val,
        "material": material_val,
        "trend": trend_val,
        "category": category_val,
        "brand": brand_val,
        "type": type_val,
    }])

    # 1. Ordinal Encoding
    df_ord = pd.DataFrame(
        bundle["ord_enc"].transform(row[ORDINAL_COLS]),
        columns=ORDINAL_COLS,
        index=row.index
    )

    # 2. MultiLabel Binarization
    mlb_dfs = []
    for col, val in [("cut", [cut_val]), ("colors", [colors_val])]:
        mlb = bundle["mlbs"][col]
        # Filter out unseen labels not present during training
        known_val = [[item for item in val[0] if item in mlb.classes_]]
        enc = mlb.transform(known_val)
        col_names = [f"{col}_{cls}" for cls in mlb.classes_]
        mlb_dfs.append(pd.DataFrame(enc, columns=col_names, index=row.index))

    # 3. Binary Encoding
    df_bin = bundle["bin_enc"].transform(row[BINARY_COLS])

    # 4. Concatenate & align exact column order
    df_final = pd.concat([row[OTHER_COLS], df_ord, *mlb_dfs, df_bin], axis=1)
    df_final = df_final.reindex(columns=bundle["feature_columns"], fill_value=0)

    # 5. MinMax Scaling on numerical/ordinal columns
    df_final[NUM_COLS] = bundle["scaler"].transform(df_final[NUM_COLS])

    return df_final

@app.get("/")
def health_check():
    return {"status": "API is running", "models": ["rf_model_price", "rf_model_usage"]}

@app.post("/predict/price")
def predict_price(garment: GarmentInput):
    features = preprocess_input(garment, price_bundle)
    model = price_bundle["model"]
    prediction = model.predict(features)[0]
    probabilities = dict(zip(model.classes_, model.predict_proba(features)[0].round(4).tolist()))
    return {
        "predicted_price_range": prediction,
        "probabilities": probabilities
    }

@app.post("/predict/usage")
def predict_usage(garment: GarmentInput):
    features = preprocess_input(garment, usage_bundle)
    model = usage_bundle["model"]
    prediction = model.predict(features)[0]
    probabilities = dict(zip(model.classes_, model.predict_proba(features)[0].round(4).tolist()))
    return {
        "predicted_usage": prediction,
        "probabilities": probabilities
    }
