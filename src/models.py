"""Machine learning models for fraud detection and risk prediction."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:  # lightgbm may be optional
    HAS_LIGHTGBM = False

import joblib


class FraudDetectionModel:
    """Ensemble model for fraud detection."""
    
    def __init__(self, model_type='xgboost', random_state=42):
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the base model."""
        if self.model_type == 'xgboost':
            self.model = XGBClassifier(
                max_depth=7,
                learning_rate=0.05,
                n_estimators=200,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                scale_pos_weight=19,  # Adjust for class imbalance
                n_jobs=-1
            )
        elif self.model_type == 'lightgbm':
            if not HAS_LIGHTGBM:
                raise ImportError('lightgbm is not installed; cannot create lightgbm model')
            self.model = lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=7,
                num_leaves=31,
                random_state=self.random_state,
                is_unbalanced=True,
                n_jobs=-1
            )
        elif self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=10,
                random_state=self.random_state,
                n_jobs=-1
            )
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=7,
                subsample=0.8,
                random_state=self.random_state
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X_train, y_train, X_val=None, y_val=None, verbose=True):
        """Train the fraud detection model."""
        if self.model_type == 'lightgbm' and X_val is not None:
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_metric='auc',
                callbacks=[lgb.log_evaluation(period=50 if verbose else 0)] if verbose else []
            )
        else:
            self.model.fit(X_train, y_train)
        
        return self
    
    def predict(self, X):
        """Predict fraud labels."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict fraud probability."""
        return self.model.predict_proba(X)[:, 1]
    
    def get_feature_importance(self, feature_names):
        """Get feature importance scores."""
        importance = self.model.feature_importances_
        return pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
    
    def save(self, filepath):
        """Save model to file."""
        joblib.dump(self.model, filepath)
    
    def load(self, filepath):
        """Load model from file."""
        self.model = joblib.load(filepath)
        return self


class RiskLevelClassifier:
    """Model for customer risk level prediction."""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.model = XGBClassifier(
            max_depth=6,
            learning_rate=0.1,
            n_estimators=150,
            random_state=random_state,
            n_jobs=-1
        )
    
    def train(self, X_train, y_train):
        """Train risk level model."""
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        """Predict risk level."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict risk level probabilities."""
        return self.model.predict_proba(X)
    
    def save(self, filepath):
        """Save model to file."""
        joblib.dump(self.model, filepath)
    
    def load(self, filepath):
        """Load model from file."""
        self.model = joblib.load(filepath)
        return self


class EnsembleDetector:
    """Ensemble of multiple fraud detection models."""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        # build ensemble summary; include lightgbm only if available
        self.models = {
            'xgboost': FraudDetectionModel('xgboost', random_state),
            'random_forest': FraudDetectionModel('random_forest', random_state)
        }
        if HAS_LIGHTGBM:
            self.models['lightgbm'] = FraudDetectionModel('lightgbm', random_state)
    
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train all ensemble models."""
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.train(X_train, y_train, X_val, y_val, verbose=False)
        return self
    
    def predict_proba(self, X):
        """Average probabilities across all models."""
        probas = []
        for model in self.models.values():
            probas.append(model.predict_proba(X))
        return np.mean(probas, axis=0)
    
    def predict(self, X, threshold=0.5):
        """Predict with ensemble voting."""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
