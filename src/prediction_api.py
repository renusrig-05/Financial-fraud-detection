"""Batch prediction and API utilities for fraud detection."""

import pandas as pd
import numpy as np
from src.data_loader import DataLoader
from src.models import FraudDetectionModel
import joblib
import logging
import logging_config
logger = logging.getLogger('predict')


class FraudPredictionAPI:
    """API for making fraud predictions on new transactions."""
    
    def __init__(self, model_path='models/fraud_detector_xgboost.pkl',
                 preprocessor_path='models/preprocessor.pkl'):
        """Initialize the prediction API."""
        self.model = FraudDetectionModel('xgboost')
        self.model.load(model_path)
        
        self.data_loader = DataLoader()
        self.data_loader.load_preprocessor(preprocessor_path)
    
    def predict_single(self, transaction_dict, threshold=0.5):
        """Predict fraud for a single transaction."""
        # Convert to DataFrame
        transaction_df = pd.DataFrame([transaction_dict])
        
        # Preprocess
        processed = self.data_loader.preprocess(transaction_df, fit=False)
        X = processed[self.data_loader.feature_names]
        X_scaled = self.data_loader.scaler.transform(X)
        
        # Predict
        proba = self.model.predict_proba(pd.DataFrame(X_scaled, columns=self.data_loader.feature_names))
        prediction = int(proba[0] >= threshold)
        
        return {
            'fraud_probability': float(proba[0]),
            'is_fraud': prediction,
            'risk_level': self._get_risk_level(proba[0]),
            'confidence': max(proba[0], 1 - proba[0])
        }
    
    def predict_batch(self, transactions_df, threshold=0.5):
        """Predict fraud for multiple transactions."""
        # Preprocess
        processed = self.data_loader.preprocess(transactions_df, fit=False)
        X = processed[self.data_loader.feature_names]
        X_scaled = self.data_loader.scaler.transform(X)
        
        # Predict
        probas = self.model.predict_proba(pd.DataFrame(X_scaled, columns=self.data_loader.feature_names))
         
        # Vectorized predictions (faster for large batches)
        results = pd.DataFrame({
            'fraud_probability': probas,
            'is_fraud': (probas >= threshold).astype(int),
            'risk_level': self._get_risk_level_vectorized(probas),
            'confidence': np.maximum(probas, 1 - probas)
        })
        logger.info(f'Batch prediction complete: {len(probas)} transactions')
        return results

    @staticmethod
    def _get_risk_level_vectorized(probas):
        """Vectorized risk level categorization."""
        return pd.cut(probas, bins=[0, 0.3, 0.7, 1.0], labels=['Low Risk', 'Medium Risk', 'High Risk'], right=False)
    
    @staticmethod
    def _get_risk_level(probability):
        """Scalar risk level categorization."""
        if probability < 0.3:
            return 'Low Risk'
        elif probability < 0.7:
            return 'Medium Risk'
        else:
            return 'High Risk'


class ExplanationEngine:
    """Generate explanations for fraud predictions."""
    
    def __init__(self, model, feature_importance):
        """Initialize explanation engine."""
        self.model = model
        self.feature_importance = feature_importance
    
    def explain_prediction(self, features, prediction_proba):
        """Generate human-readable explanation for prediction."""
        top_features = self.feature_importance.head(5)
        
        explanation = f"""
FRAUD DETECTION ANALYSIS
========================

Fraud Probability: {prediction_proba:.2%}
Risk Level: {'HIGH' if prediction_proba > 0.7 else 'MEDIUM' if prediction_proba > 0.3 else 'LOW'}

Top Contributing Factors:
"""
        
        for _, row in top_features.iterrows():
            feature = row['feature']
            importance = row['importance']
            explanation += f"\n- {feature}: {importance:.4f}"
        
        return explanation


if __name__ == '__main__':
    # Example usage
    api = FraudPredictionAPI()
    
    # Single prediction
    test_transaction = {
        'transaction_amount': 500.0,
        'transaction_time': 15,
        'merchant_risk_score': 45.0,
        'customer_age': 35,
        'days_customer': 1000,
        'num_transactions_24h': 5,
        'num_transactions_30d': 45,
        'avg_transaction_amount': 150.0,
        'transaction_velocity': 2.5,
        'merchant_category': 'online',
        'country': 'US',
        'device_type': 'mobile'
    }
    
    result = api.predict_single(test_transaction)
    logger.info("Single Prediction Result:")
    logger.info(str(result))
