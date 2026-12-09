# Quick Start Guide

## Setup and Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Models

Run the training script to generate models:

```bash
python train.py
```

This will:
- Generate 10,000 synthetic financial transactions
- Preprocess and split data
- Handle class imbalance with SMOTE
- Train XGBoost and ensemble models
- Evaluate on test set
- Save trained models to `models/` directory

### 3. Run Interactive Analysis Notebook

Launch the Jupyter notebook for exploratory analysis:

```bash
jupyter notebook notebooks/fraud_detection_analysis.ipynb
```

## Using the Models

### Prediction API

```python
from src.prediction_api import FraudPredictionAPI

# Initialize API
api = FraudPredictionAPI()

# Single transaction prediction
transaction = {
    'transaction_amount': 150.0,
    'merchant_risk_score': 25.0,
    'customer_age': 35,
    'days_customer': 1000,
    'num_transactions_24h': 5,
    'num_transactions_30d': 45,
    'avg_transaction_amount': 100.0,
    'transaction_velocity': 1.5,
    'merchant_category': 'retail',
    'country': 'US',
    'device_type': 'pos',
    'transaction_time': 10
}

result = api.predict_single(transaction)
print(f"Fraud Probability: {result['fraud_probability']:.4f}")
print(f"Risk Level: {result['risk_level']}")
```

### Using Trained Models

```python
from src.models import FraudDetectionModel
import pandas as pd

# Load model
model = FraudDetectionModel('xgboost')
model.load('models/fraud_detector_xgboost.pkl')

# Make predictions
predictions = model.predict_proba(X_test)  # Probability scores
fraud_labels = model.predict(X_test)       # Binary predictions
```

## Project Structure

```
├── data/                          # Data storage
├── models/                        # Trained models
├── notebooks/
│   └── fraud_detection_analysis.ipynb    # Interactive analysis
├── src/
│   ├── data_loader.py            # Data preprocessing
│   ├── models.py                 # Model implementations
│   ├── evaluation.py             # Evaluation metrics
│   ├── prediction_api.py         # Prediction API
│   └── __init__.py
├── train.py                      # Training script
├── config.py                     # Configuration
├── requirements.txt              # Dependencies
├── README.md                     # Full documentation
└── QUICKSTART.md                 # This file
```

## Key Features

### Data Preprocessing
- Automatic feature encoding
- Outlier handling
- Feature scaling (StandardScaler)
- Class imbalance handling (SMOTE)

### Models
- **XGBoost**: Fast gradient boosting
- **LightGBM**: Efficient tree-based model
- **Random Forest**: Ensemble method
- **Ensemble**: Combines multiple models

### Evaluation
- Confusion Matrix
- ROC-AUC Curve
- Precision-Recall Curve
- Feature Importance
- Threshold Optimization

## Configuration

Edit `config.py` to customize:

```python
# Model hyperparameters
XGBOOST_PARAMS = {
    'max_depth': 7,
    'learning_rate': 0.05,
    # ... more parameters
}

# Decision thresholds
FRAUD_THRESHOLD = 0.5
HIGH_RISK_THRESHOLD = 0.7
```

## Model Performance

Expected metrics on test set:
- **Accuracy**: > 95%
- **Precision**: > 85%
- **Recall**: > 80%
- **F1-Score**: > 82%
- **ROC-AUC**: > 0.95

## Troubleshooting

### Import Errors
```bash
# Install missing dependencies
pip install -r requirements.txt

# Update scikit-learn
pip install --upgrade scikit-learn
```

### Model Loading Issues
```python
# Check if model files exist
import os
print(os.listdir('models/'))

# Re-train if needed
python train.py
```

### Memory Issues with Large Datasets
- Reduce batch size in training
- Use subset of data for testing
- Increase system RAM or use cloud resources

## Next Steps

1. **Deploy**: Use the prediction API in production
2. **Monitor**: Track model performance over time
3. **Retrain**: Update models with new data monthly
4. **Optimize**: Fine-tune thresholds based on business needs
5. **Explain**: Generate SHAP explanations for predictions

## Support

For issues or questions:
1. Check the README.md
2. Review the notebook examples
3. Check configuration in config.py

## License

This project is provided as-is for educational and commercial use.
