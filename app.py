import pickle
import logging
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("shop-api")

with open("model.bin", "rb") as f:
    model, cat_cols, num_cols = pickle.load(f)

app = FastAPI(title="Online Shoppers Prediction")


class Visitor(BaseModel):
    administrative: int = Field(ge=0)
    administrative_duration: float = Field(ge=0)
    informational: int = Field(ge=0)
    informational_duration: float = Field(ge=0)
    productrelated: int = Field(ge=0)
    productrelated_duration: float = Field(ge=0)
    bouncerates: float = Field(ge=0)
    exitrates: float = Field(ge=0)
    pagevalues: float = Field(ge=0)
    specialday: float = Field(ge=0)
    month: str
    operatingsystems: int
    browser: int
    region: int
    traffictype: int
    visitortype: str
    weekend: int = Field(ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(visitor: Visitor):
    df = pd.DataFrame([visitor.model_dump()])
    d = df[num_cols].copy()
    for c in cat_cols:
        d[c] = df[c].astype(str)
    proba = float(model.predict_proba(d.to_dict(orient="records"))[0, 1])
    logger.info("prediction=%.4f", proba)
    return {"purchase_probability": round(proba, 4), "will_purchase": proba >= 0.5}
