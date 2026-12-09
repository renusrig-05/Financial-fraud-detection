#!/usr/bin/env python3
"""Test the fraud detection prediction API"""

from src.prediction_api import FraudPredictionAPI
import pandas as pd

def main():
    api = FraudPredictionAPI()
    
    print('\n' + '='*70)
    print('FRAUD DETECTION SYSTEM - PREDICTION TEST')
    print('='*70)
    
    # Test 1: Legitimate transaction
    print('\n✅ TEST 1: Legitimate Transaction')
    print('-'*70)
    legit = api.predict_single({
        'transaction_amount': 50, 
        'transaction_time': 10, 
        'merchant_risk_score': 15,
        'customer_age': 45, 
        'days_customer': 2000, 
        'num_transactions_24h': 3,
        'num_transactions_30d': 25, 
        'avg_transaction_amount': 60, 
        'transaction_velocity': 1.0,
        'merchant_category': 'retail', 
        'country': 'US', 
        'device_type': 'pos'
    })
    
    print(f'Amount: $50.00')
    print(f'Merchant Risk Score: 15/100')
    print(f'Fraud Probability: {legit["fraud_probability"]:.2%}')
    print(f'Risk Level: {legit["risk_level"]}')
    print(f'Prediction: {"🚨 FRAUD" if legit["is_fraud"] else "✓ LEGITIMATE"}')
    
    # Test 2: Suspicious transaction
    print('\n⚠️  TEST 2: Suspicious Transaction')
    print('-'*70)
    fraud = api.predict_single({
        'transaction_amount': 5000, 
        'transaction_time': 3, 
        'merchant_risk_score': 90,
        'customer_age': 25, 
        'days_customer': 5, 
        'num_transactions_24h': 15,
        'num_transactions_30d': 200, 
        'avg_transaction_amount': 1200, 
        'transaction_velocity': 8.0,
        'merchant_category': 'online', 
        'country': 'DE', 
        'device_type': 'mobile'
    })
    
    print(f'Amount: $5000.00')
    print(f'Merchant Risk Score: 90/100')
    print(f'Transactions in 24h: 15')
    print(f'Fraud Probability: {fraud["fraud_probability"]:.2%}')
    print(f'Risk Level: {fraud["risk_level"]}')
    print(f'Prediction: {"🚨 FRAUD" if fraud["is_fraud"] else "✓ LEGITIMATE"}')
    
    # Test 3: Batch predictions
    print('\n📊 TEST 3: Batch Predictions')
    print('-'*70)
    batch_df = pd.DataFrame([
        {'transaction_amount': 100, 'transaction_time': 14, 'merchant_risk_score': 20,
         'customer_age': 50, 'days_customer': 1500, 'num_transactions_24h': 2,
         'num_transactions_30d': 20, 'avg_transaction_amount': 80, 'transaction_velocity': 0.8,
         'merchant_category': 'gas', 'country': 'US', 'device_type': 'pos'},
        {'transaction_amount': 5000, 'transaction_time': 2, 'merchant_risk_score': 95,
         'customer_age': 25, 'days_customer': 5, 'num_transactions_24h': 15,
         'num_transactions_30d': 200, 'avg_transaction_amount': 1200, 'transaction_velocity': 8.0,
         'merchant_category': 'online', 'country': 'UK', 'device_type': 'mobile'},
        {'transaction_amount': 200, 'transaction_time': 11, 'merchant_risk_score': 30,
         'customer_age': 35, 'days_customer': 800, 'num_transactions_24h': 4,
         'num_transactions_30d': 35, 'avg_transaction_amount': 150, 'transaction_velocity': 1.2,
         'merchant_category': 'restaurant', 'country': 'CA', 'device_type': 'mobile'}
    ])
    
    batch_results = api.predict_batch(batch_df)
    print(batch_results.to_string())
    
    # Summary
    print('\n' + '='*70)
    print('SUMMARY')
    print('='*70)
    fraud_count = batch_results['is_fraud'].sum()
    print(f'Total transactions: {len(batch_results)}')
    print(f'Frauds detected: {fraud_count}')
    print(f'Legitimate: {len(batch_results) - fraud_count}')
    print(f'Average fraud probability: {batch_results["fraud_probability"].mean():.2%}')
    print('\n✓ Fraud Detection System is Running Successfully!\n')

if __name__ == '__main__':
    main()
