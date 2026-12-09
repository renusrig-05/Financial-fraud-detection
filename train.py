"""Main prediction pipeline for fraud detection."""

import pandas as pd
import numpy as np
from src.data_loader import DataLoader
from src.models import FraudDetectionModel, RiskLevelClassifier, EnsembleDetector
from src.evaluation import ModelEvaluator
import joblib
import os


class FraudDetectionPipeline:
    """End-to-end fraud detection pipeline."""
    
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        self.data_loader = DataLoader()
        self.fraud_model = None
        self.risk_model = None
        self.ensemble_model = None
        
        os.makedirs(model_dir, exist_ok=True)
    
    def prepare_data(self, df=None, use_synthetic=True, n_samples=10000):
        """Prepare data for training."""
        if use_synthetic:
            df = self.data_loader.generate_synthetic_data(n_samples)
            print(f"Generated synthetic data: {df.shape}")
        else:
            if df is None:
                raise ValueError("Provide data or set use_synthetic=True")
        
        # Save raw data
        df.to_csv('data/raw_data.csv', index=False)
        
        # Preprocess
        df = self.data_loader.preprocess(df, fit=True)
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.data_loader.split_data(df)
        
        # Apply SMOTE to training data
        X_train, y_train = self.data_loader.apply_smote(X_train, y_train)
        
        # Save preprocessor
        self.data_loader.save_preprocessor('models/preprocessor.pkl')
        
        print(f"Train set: {X_train.shape}, Validation set: {X_val.shape}, Test set: {X_test.shape}")
        print(f"Fraud ratio in train: {y_train.mean():.4f}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train_models(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """Train all models."""
        print("\n" + "="*60)
        print("TRAINING FRAUD DETECTION MODELS")
        print("="*60)
        
        # Train individual models
        single_model = FraudDetectionModel('xgboost')
        single_model.train(X_train, y_train, X_val, y_val)
        single_model.save('models/fraud_detector_xgboost.pkl')
        
        # Train ensemble
        self.ensemble_model = EnsembleDetector()
        self.ensemble_model.train(X_train, y_train, X_val, y_val)
        
        # Evaluate
        print("\n--- XGBoost Model Performance ---")
        evaluator = ModelEvaluator(single_model, X_test, y_test)
        evaluator.print_report()
        
        print("\n--- Ensemble Model Performance ---")
        ensemble_eval = ModelEvaluator(self.ensemble_model, X_test, y_test)
        ensemble_eval.print_report()
        
        return single_model, self.ensemble_model
    
    def predict_fraud_risk(self, transaction_data):
        """Predict fraud probability and risk level for new transactions."""
        # Load preprocessor if not already loaded
        try:
            self.data_loader.load_preprocessor('models/preprocessor.pkl')
        except:
            pass
        
        # Load ensemble model
        ensemble = EnsembleDetector()
        
        # Preprocess transaction
        processed = self.data_loader.preprocess(transaction_data, fit=False)
        X = processed[self.data_loader.feature_names]
        X_scaled = self.data_loader.scaler.transform(X)
        
        # Predict
        fraud_probability = ensemble.predict_proba(pd.DataFrame(X_scaled))
        fraud_label = (fraud_probability >= 0.5).astype(int)
        
        # Risk assessment
        risk_scores = transaction_data['merchant_risk_score'].values
        risk_levels = pd.cut(risk_scores, bins=3, labels=['low', 'medium', 'high'])
        
        results = pd.DataFrame({
            'fraud_probability': fraud_probability,
            'fraud_predicted': fraud_label,
            'merchant_risk_level': risk_levels,
            'merchant_risk_score': risk_scores
        })
        
        return results


if __name__ == '__main__':
    # Initialize pipeline
    pipeline = FraudDetectionPipeline()
    
    # Prepare data
    X_train, X_val, X_test, y_train, y_val, y_test = pipeline.prepare_data(
        use_synthetic=True, n_samples=10000
    )
    
    # Train models
    single_model, ensemble_model = pipeline.train_models(
        X_train, X_val, X_test, y_train, y_val, y_test
    )
    
    print("\n" + "="*60)
    print("Models trained and saved to 'models/' directory")
    print("="*60)
