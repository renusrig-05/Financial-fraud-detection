# Financial Fraud Detection and Risk Prediction System

A comprehensive machine learning system for detecting financial fraud and assessing transaction risk.

## Features

- **Fraud Detection**: Multi-model ensemble approach using XGBoost, LightGBM, and Random Forest
- **Risk Assessment**: Customer and transaction risk level classification
- **Data Preprocessing**: Synthetic data generation and feature engineering
- **Model Evaluation**: Comprehensive metrics (ROC-AUC, Precision, Recall, F1)
- **Threshold Optimization**: Precision-recall trade-off analysis
- **Visualization**: ROC curves, confusion matrices, and metric comparisons

## Project Structure

```
financial-fraud-detection/
├── data/              # Raw and processed data
├── models/            # Trained models and preprocessors
├── src/
│   ├── data_loader.py    # Data loading and preprocessing
│   ├── models.py         # ML model implementations
│   ├── evaluation.py      # Evaluation metrics and plots
│   └── __init__.py
├── notebooks/         # Jupyter notebooks for analysis
├── train.py           # Training pipeline
├── config.py          # Configuration parameters
├── requirements.txt   # Python dependencies
└── README.md         # This file
```

## Installation

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Running the API & dark UI

1. Make sure the virtual environment is activated and models exist (train if needed).
2. Start the Flask backend:

```bash
python api.py
```

   The server listens on `http://localhost:5001` (or 5002 if 5001 is busy).
3. Open your browser to `http://localhost:5001/tester` to launch the black‑themed interactive tester page.

The page will show API health and let you send single or batch prediction requests. Press the “Test API Connection” button when the server is running.

It also features a **Train Models** button; clicking it will kick off a fresh training job on the server and report back once complete. Behind the scenes the API offers the following endpoints for automation:

- `GET /tester` – serve this interactive page
- `GET /health` – check service health
- `POST /predict` – make a single‑transaction prediction
- `POST /predict-batch` – send multiple transactions at once
- `POST /train` – start retraining the models (returns 202)
- `GET /train-status` – poll whether training is still running

You can call `/train` and `/train-status` from scripts or other clients if you prefer.


### Training Models

```bash
python train.py
```

This will:
1. Generate synthetic financial transaction data
2. Preprocess and split data (train/validation/test)
3. Handle class imbalance with SMOTE
4. Train XGBoost and Ensemble models
5. Evaluate performance on test set
6. Save trained models

### Using the Pipeline

```python
from train import FraudDetectionPipeline
import pandas as pd

# Initialize pipeline
pipeline = FraudDetectionPipeline()

# Prepare data
X_train, X_val, X_test, y_train, y_val, y_test = pipeline.prepare_data()

# Train models
single_model, ensemble = pipeline.train_models(
    X_train, X_val, X_test, y_train, y_val, y_test
)

# Make predictions on new transactions
new_transactions = pd.DataFrame({
    'transaction_amount': [150.0],
    'merchant_risk_score': [25.0],
    # ... other features
})

predictions = pipeline.predict_fraud_risk(new_transactions)
print(predictions)
```

## Model Performance

The ensemble model typically achieves:
- **ROC-AUC**: 0.95+
- **Precision**: 0.85+
- **Recall**: 0.80+
- **F1-Score**: 0.82+

## Key Features

### Data Preprocessing
- Automatic feature engineering
- Categorical variable encoding
- Feature scaling with StandardScaler
- SMOTE for handling class imbalance

### Data Generation
- Synthetic financial transaction data
- Realistic fraud patterns
- Configurable fraud rate

### Model Ensemble
- Combines XGBoost, LightGBM, and Random Forest
- Voting mechanism for robust predictions
- Threshold optimization for precision-recall trade-off

### Comprehensive Evaluation
- Binary classification metrics
- ROC curve and PR curve analysis
- Confusion matrix visualization
- Feature importance ranking

## Configuration

Edit `config.py` to customize:
- Model hyperparameters
- Train/test split ratios
- Decision thresholds
- Feature lists

## Notebooks

Interactive Jupyter notebooks in `notebooks/` for:
- Data exploration and visualization
- Model training and comparison
- Feature importance analysis
- Threshold optimization

## Key Metrics for Fraud Detection

1. **Precision**: What % of predicted frauds are actual frauds
2. **Recall**: What % of actual frauds are caught
3. **F1-Score**: Harmonic mean of precision and recall
4. **ROC-AUC**: Area under the Receiver Operating Characteristic curve
5. **PR-AUC**: Area under the Precision-Recall curve

## Threshold Selection

The optimal threshold depends on business requirements:
- **High Precision**: Flag fewer but high-confidence fraud cases
- **High Recall**: Catch more frauds but may have false positives
- **Balanced**: Use F1-score optimized threshold

## Future Improvements

- [ ] Deep learning models (Neural Networks)
- [ ] Real-time streaming predictions
- [ ] Anomaly detection algorithms
- [ ] Customer behavior profiles
- [ ] Graph-based fraud detection
- [ ] Multi-class risk level prediction
- [ ] Model interpretability (SHAP, LIME)

## Requirements

See `requirements.txt` for all dependencies:
- pandas: Data manipulation
- scikit-learn: ML algorithms and preprocessing
- xgboost: Gradient boosting
- lightgbm: Light gradient boosting (optional; install separately if you want to train LGBM models)
- imbalanced-learn: SMOTE for class imbalance
- matplotlib/seaborn: Visualization

## License

This project is provided as-is for educational and commercial use.

## Contact

For questions or improvements, please open an issue or submit a pull request.
