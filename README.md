# Space Debris Collision Risk Prediction & Detection

This repository contains a complete, end-to-end machine learning pipeline and interactive web application for predicting and autonomously avoiding satellite collisions with space debris. 

It features an advanced Siamese Bidirectional LSTM model trained on tabular time-series data, a FastAPI backend for real-time inference, and a React-based frontend that visualizes orbital dynamics and dynamic trajectory deflections.

## 🌟 Key Features

1. **Advanced Deep Learning Pipeline:**
   - **Improved Siamese BiLSTM:** A robust architecture designed to process sequences of tabular Collision Data Messages (CDMs).
   - **Multi-Metric Fusion:** Uses magnitude, cosine similarity, and difference vectors instead of simple Manhattan distance.
   - **Imbalanced Data Handling:** Implements Focal Loss (α=0.75, γ=2) and an F2-score optimized threshold sweep to prioritize high-risk event detection (avoiding false negatives).
   - **Ensemble & Tabular Models:** Also trains Random Forest, LightGBM, Hybrid Models, and a Stacking Meta-Model for comparison.

2. **Real-time Inference Backend (FastAPI):**
   - Serves ONNX-exported deep learning models and `.pkl` scikit-learn/LightGBM models.
   - Calculates dynamic heuristic collision distances and runs models simultaneously based on user choice.

3. **Interactive Simulation (React + Vite):**
   - **Orbit Map:** An interactive canvas where users can drag and drop space debris into a simulated orbit.
   - **Real-time Risk Evaluation:** Predicts risk continuously as the satellite orbits.
   - **Autonomous Autopilot:** If high risk is detected, the satellite actively performs an orbital deflection maneuver to avoid collision.
   - **Game Modes:** "Free Play" for simulation and "Beat the AI" where the user attempts to place debris to trigger a collision before the AI can react.

## 📁 Repository Structure

```text
.
├── backend/                                  # FastAPI Inference Server
│   ├── main.py                               # API endpoints and model loading logic
│   └── README.md                             # Backend-specific documentation
├── frontend/                                 # React + Vite Interactive UI
│   ├── src/                                  # Components, styling, API client
│   ├── package.json                          # Node dependencies
│   └── README.md                             # Frontend-specific documentation
├── saved_model/                              # Exported Model Artifacts
│   ├── model.onnx                            # Exported Siamese BiLSTM Model
│   ├── scalers.pkl                           # Pickled standard scalers and schema
│   └── *.pkl                                 # LightGBM, RF, and Hybrid models
├── improved_malstm_collision_risk.ipynb      # Main Deep Learning Jupyter Notebook
├── improved_malstm_collision_risk.py         # Python script equivalent of the notebook
└── patch_nb_2.py                             # Script to patch the notebook with ONNX export code
```

## 🚀 Setup & Installation

### Prerequisites
- **Python 3.12+**
- **Node.js 18+**
- **uv** (Fast Python package installer and resolver)

### Step 1: Train & Export Models
If the `saved_model/` directory is empty, you need to run the model training script to generate the ML artifacts:
1. Ensure your training dataset (`train.csv`, `test.csv`) is present in a `data/` directory.
2. Run the Jupyter Notebook `improved_malstm_collision_risk.ipynb` or the script. 
3. The training process will output `model.onnx`, `feature_schema.json`, `scalers.pkl`, and multiple `.pkl` files into the `saved_model/` directory.
4. Copy these exported files into the `backend/` folder so the FastAPI server can load them. *(Note: If models are missing, the backend will gracefully fallback to a heuristic "mock" mode).*

### Step 2: Start the Inference Backend
The backend utilizes FastAPI to provide real-time risk predictions.
```bash
cd backend
uv run uvicorn main:app --reload
```
The API will be accessible at `http://localhost:8000`.

### Step 3: Start the Frontend UI
The frontend is a Vite-powered React application.
```bash
cd frontend
npm install
npm run dev
```
Open the provided `localhost` link in your browser to access the interactive simulation.

## 🎮 How to Use the App
1. **Select a Model:** Use the dropdown in the UI to switch between the BiLSTM deep learning model, LightGBM, Random Forest, or Hybrid models.
2. **Place Debris:** Drag debris particles from the right-hand manager panel onto the orbital canvas.
3. **Monitor Risk:** The "Risk Panel" will immediately analyze the debris coordinates relative to the satellite's trajectory.
4. **Watch Autopilot:** If the model classifies the risk as "high", the satellite will automatically glow red and adjust its orbit to safely bypass the threat, returning to normal once the threat passes.

## 🧠 Machine Learning Details

The core model handles the inherently imbalanced nature of satellite collision events (where safe passes vastly outnumber actual collision threats). 

- **Data Processing:** Takes the last known CDM (Collision Data Message) issued ≥ 2 days before TCA (Time of Closest Approach) to predict the final risk at TCA.
- **Siamese Network:** Evaluates a target state against an internal memory space, comparing tabular vectors using self-attention pooling and multi-metric fusion.
- **Focal Loss:** Down-weights easy negatives so the model concentrates entirely on rare, high-risk anomalies.
- **F2 Optimization:** The decision boundary is tuned using the F2-score to heavily penalize false negatives over false positives, prioritizing safety above all else.
