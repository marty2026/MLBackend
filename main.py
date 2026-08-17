import os
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from contextlib import asynccontextmanager

#app = FastAPI(title="House Price Prediction API", version="1.0")

# 全局变量
model = None
r2 = None
mse = None
mae = None
feature_names = None

DATA_FILE = "data/House Price Dataset & Test Data For Prediction(1).xlsx"


# ------------------ Pydantic 模型 ------------------
class HouseFeatures(BaseModel):
    square_footage: float
    bedrooms: int
    bathrooms: float
    year_built: int
    lot_size: float
    distance_to_city_center: float
    school_rating: float


class PredictionResponse(BaseModel):
    price: float


class BatchPredictionResponse(BaseModel):
    predictions: List[float]


class ModelInfoResponse(BaseModel):
    model_type: str
    coefficients: List[float]
    intercept: float
    r2_score: float
    mse: float
    mae: float
    features: List[str]


# ------------------ 启动时训练模型 ------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading model...")
    load_model()
    yield
    print("Shutting down...")

app = FastAPI(lifespan=lifespan)

def load_model():
    global model, r2, mse, mae, feature_names
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Data file not found at {DATA_FILE}")

    df = pd.read_excel(DATA_FILE, sheet_name="Test Data For Prediction")
    feature_cols = [
        'square_footage', 'bedrooms', 'bathrooms',
        'year_built', 'lot_size',
        'distance_to_city_center', 'school_rating'
    ]
    X = df[feature_cols]
    y = df['price']
    feature_names = feature_cols

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)


# ------------------ 预测函数 ------------------
def predict_price(features: HouseFeatures) -> float:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    input_data = [[
        features.square_footage,
        features.bedrooms,
        features.bathrooms,
        features.year_built,
        features.lot_size,
        features.distance_to_city_center,
        features.school_rating
    ]]
    return model.predict(input_data)[0]


# ------------------ API 端点 ------------------
@app.post("/predict", response_model=PredictionResponse)
async def predict_single(features: HouseFeatures):
    price = predict_price(features)
    return {"price": price}


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(features: List[HouseFeatures]):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    prices = [predict_price(f) for f in features]
    return {"predictions": prices}


@app.get("/model-info", response_model=ModelInfoResponse)
async def model_info():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "model_type": "LinearRegression",
        "coefficients": model.coef_.tolist(),
        "intercept": model.intercept_,
        "r2_score": r2,
        "mse": mse,
        "mae": mae,
        "features": feature_names
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)