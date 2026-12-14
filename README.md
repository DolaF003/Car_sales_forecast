# Car Sales Forecast

A small web app that predicts next month's car sales from the previous 6 months. It uses an XGBoost regression model, a FastAPI backend and a plain HTML form, and it's deployed on Render.

Live app: https://car-sales-forecast-c66w.onrender.com/

## Files

- `train.py` trains the model on `data/monthly-car-sales.csv` (monthly sales, Jan 1960 to Dec 1968) and saves it to `model/model.json`
- `app.py` is the FastAPI server. It serves the form at `/`, makes predictions at `/predict`, and shows the last 20 logged predictions at `/history`
- `frontend/index.html` is the form that sends the 6 values to `/predict`, starting with sales 1 month ago
- `requirements.txt` lists the packages Render installs

## Model

The features are the sales from the last 6 months (most recent first, the same order as the form), and the target is the next month's sales. I held out the last 12 months (1968) to test it before retraining on all the data:

| Model | Mean absolute error (1968) |
| --- | --- |
| XGBoost with 6 lags | 2,457 cars |
| Naive guess (next month = last month) | 3,236 cars |

## Extra credit

- Every prediction is logged to a SQLite database (`predictions.db`) and shown in a table under the form
- The form is styled with custom colors and the Inter font

Note: Render's free tier doesn't keep files between restarts, so the prediction log resets when the app restarts or redeploys.

## Run locally

```
pip install -r requirements.txt
python train.py
uvicorn app:app --reload
```

Then open http://127.0.0.1:8000.
