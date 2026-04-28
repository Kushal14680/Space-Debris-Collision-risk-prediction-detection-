# Collision Risk Prediction Backend

This is the FastAPI backend that serves the ONNX model trained from the Jupyter Notebook.

## Requirements
- Python 3.12+
- `uv` package manager

## Setup
1. Ensure you have run the Jupyter Notebook to export the ONNX model and the feature schema into `saved_model/`.
2. Copy `model.onnx`, `feature_schema.json`, and `scalers.pkl` from `../saved_model/` to this `backend/` directory. (If they are missing, the backend will run in mock mode).

## Run the server
From the `backend/` directory, run:
```bash
uv run uvicorn main:app --reload
```
The API will be available at `http://localhost:8000`.
