"""Data loading and preprocessing module for fraud detection."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import os


class DataLoader:
    """Load and preprocess financial transaction data."""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def generate_synthetic_data(self, n_samples=10000, fraud_rate=0.05):
        """Generate synthetic financial transaction data."""
        np.random.seed(self.random_state)
        
        # Generate features
        data = {
            'transaction_amount': np.random.uniform(10, 5000, n_samples),
            'transaction_time': np.random.randint(0, 24, n_samples),
            'merchant_risk_score': np.random.uniform(0, 100, n_samples),
            'customer_age': np.random.randint(18, 80, n_samples),
            'days_customer': np.random.randint(0, 7000, n_samples),
            'num_transactions_24h': np.random.poisson(5, n_samples),
            'num_transactions_30d': np.random.poisson(30, n_samples),
            'avg_transaction_amount': np.random.uniform(50, 2000, n_samples),
            'transaction_velocity': np.random.exponential(2, n_samples),
            'merchant_category': np.random.choice(['retail', 'gas', 'online', 'restaurant', 'atm'], n_samples),
            'country': np.random.choice(['US', 'UK', 'CA', 'AU', 'DE'], n_samples),
            'device_type': np.random.choice(['mobile', 'desktop', 'atm', 'pos'], n_samples),
        }
        
        # Generate fraud labels (more likely for high-risk patterns)
        fraud_indices = np.random.choice(n_samples, int(n_samples * fraud_rate), replace=False)
        fraud = np.zeros(n_samples)
        fraud[fraud_indices] = 1
        
        # Add fraud patterns
        for idx in fraud_indices:
            data['transaction_amount'][idx] *= np.random.uniform(3, 10)
            data['merchant_risk_score'][idx] = np.random.uniform(70, 100)
            data['transaction_velocity'][idx] *= np.random.uniform(2, 5)
        
        df = pd.DataFrame(data)
        df['is_fraud'] = fraud.astype(int)
        df['risk_level'] = pd.cut(df['merchant_risk_score'], bins=3, labels=['low', 'medium', 'high'])
        
        return df
    
    def load_data(self, filepath):
        """Load data from CSV file."""
        return pd.read_csv(filepath)
    
    def preprocess(self, df, fit=True):
        """Preprocess data for model training."""
        df = df.copy()
        
        # Handle missing values
        df.fillna(df.median(numeric_only=True), inplace=True)
        df.fillna(df.mode().iloc[0], inplace=True)
        
        # Separate features and target
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        # Remove target columns from categorical encoding
        if 'is_fraud' in categorical_cols:
            categorical_cols.remove('is_fraud')
        if 'risk_level' in categorical_cols:
            categorical_cols.remove('risk_level')
        
        # Encode categorical variables
        for col in categorical_cols:
            if fit:
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
            else:
                df[col] = self.label_encoders[col].transform(df[col].astype(str))
        
        # Get feature names
        target_cols = ['is_fraud', 'risk_level']
        self.feature_names = [col for col in df.columns if col not in target_cols]
        
        return df
    
    def split_data(self, df, test_size=0.2, val_size=0.1):
        """Split data into train, validation, and test sets."""
        # Separate target
        X = df[self.feature_names]
        y = df['is_fraud']
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        # Train-validation split
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size_adjusted, 
            random_state=self.random_state, stratify=y_train
        )
        
        # Scale features
        if X_train.shape[0] > 0:
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
            X_test_scaled = self.scaler.transform(X_test)
        
        return (
            pd.DataFrame(X_train_scaled, columns=self.feature_names),
            pd.DataFrame(X_val_scaled, columns=self.feature_names),
            pd.DataFrame(X_test_scaled, columns=self.feature_names),
            y_train, y_val, y_test
        )
    
    def apply_smote(self, X_train, y_train):
        """Apply SMOTE to handle class imbalance."""
        smote = SMOTE(random_state=self.random_state)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        return pd.DataFrame(X_resampled, columns=X_train.columns), y_resampled
    
    def save_preprocessor(self, filepath):
        """Save scaler and encoders."""
        joblib.dump({
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names
        }, filepath)
    
    def load_preprocessor(self, filepath):
        """Load scaler and encoders."""
        artifacts = joblib.load(filepath)
        self.scaler = artifacts['scaler']
        self.label_encoders = artifacts['label_encoders']
        self.feature_names = artifacts['feature_names']
