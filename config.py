"""Configuration settings for fraud detection system."""

# Data settings
DATA_PATH = 'data/'
RANDOM_STATE = 42
FRAUD_RATE = 0.05  # 5% fraud rate in synthetic data
SYNTHETIC_SAMPLES = 10000

# Train/Test split
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1

# Model settings
MODEL_TYPES = ['xgboost', 'lightgbm', 'random_forest']
DEFAULT_MODEL = 'xgboost'

# Threshold settings
FRAUD_THRESHOLD = 0.5
HIGH_RISK_THRESHOLD = 0.7
ALERT_THRESHOLD = 0.8

# Feature settings
CATEGORICAL_FEATURES = ['merchant_category', 'country', 'device_type']
NUMERIC_FEATURES = [
    'transaction_amount', 'transaction_time', 'merchant_risk_score',
    'customer_age', 'days_customer', 'num_transactions_24h',
    'num_transactions_30d', 'avg_transaction_amount', 'transaction_velocity'
]

# XGBoost hyperparameters
XGBOOST_PARAMS = {
    'max_depth': 7,
    'learning_rate': 0.05,
    'n_estimators': 200,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
}

# LightGBM hyperparameters
LIGHTGBM_PARAMS = {
    'n_estimators': 200,
    'learning_rate': 0.05,
    'max_depth': 7,
    'num_leaves': 31,
}
