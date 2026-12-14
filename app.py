from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import joblib
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os
from xgboost import XGBRegressor
import sqlite3
from datetime import datetime, timezone


# Load the pre-trained model
model_path = os.path.join(os.path.dirname(__file__), "model", "model.json")
model = XGBRegressor()
model.load_model(model_path)

# extra credit: sqlite database to log every prediction
# ago_1 = sales 1 month ago ... ago_6 = sales 6 months ago
db_path = os.path.join(os.path.dirname(__file__), "predictions.db")

def init_db():
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            ago_1 REAL, ago_2 REAL, ago_3 REAL,
            ago_4 REAL, ago_5 REAL, ago_6 REAL,
            prediction REAL
        )
    """)
    conn.commit()
    conn.close()

init_db()

# Initialize FastAPI app
app = FastAPI()

# Allow frontend (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your frontend URL
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define request body schema
class SalesInput(BaseModel):
    sales: list[float]  # Expect exactly 6 values


# Mount the 'frontend' directory
app.mount("/static", StaticFiles(directory="frontend"), name="static")

# Serve index.html at root
@app.get("/")
def serve_index():
    return FileResponse(os.path.join("frontend", "index.html"))

# Define the prediction endpoint
@app.post("/predict")
async def predict(input: SalesInput):
    if len(input.sales) != 6:
        return {"error": "Exactly 6 months of sales data required."}

    data = np.array(input.sales).reshape(1, -1)
    prediction = model.predict(data)[0]

    # save the inputs and the prediction to the database
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO predictions (created_at, ago_1, ago_2, ago_3, ago_4, ago_5, ago_6, prediction) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [datetime.now(timezone.utc).isoformat(timespec="seconds"), *input.sales, float(prediction)],
    )
    conn.commit()
    conn.close()

    return {"prediction": float(prediction)}

# extra credit: see the 20 most recent logged predictions
@app.get("/history")
def history():
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 20").fetchall()
    conn.close()
    return [dict(r) for r in rows]
