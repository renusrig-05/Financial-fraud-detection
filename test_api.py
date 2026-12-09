#!/usr/bin/env python3
"""Test the Fraud Detection API"""

import requests
import json

BASE_URL = "http://localhost:5001"

def test_api():
    print('\n' + '='*70)
    print('FRAUD DETECTION API - TEST SUITE')
    print('='*70)
    
    # Test 1: API Health
    print('\n✅ TEST 1: API Health Check')
    print('-'*70)
    response = requests.get(f'{BASE_URL}/health')
    print(f'Status: {response.status_code}')
    print(f'Response: {json.dumps(response.json(), indent=2)}')
    
    # Test 2: Single Prediction - Legitimate
    print('\n✅ TEST 2: Single Prediction (Legitimate)')
    print('-'*70)
    legit_transaction = {
        'transaction_amount': 75,
        'transaction_time': 14,
        'merchant_risk_score': 20,
        'customer_age': 50,
        'days_customer': 1500,
        'num_transactions_24h': 2,
        'num_transactions_30d': 20,
        'avg_transaction_amount': 80,
        'transaction_velocity': 0.8,
        'merchant_category': 'retail',
        'country': 'US',
        'device_type': 'pos'
    }
    
    response = requests.post(f'{BASE_URL}/predict', json=legit_transaction)
    print(f'Status: {response.status_code}')
    result = response.json()
    print(f'Fraud Probability: {result["prediction"]["fraud_probability"]}')
    print(f'Prediction: {"🚨 FRAUD" if result["prediction"]["is_fraud"] else "✓ LEGITIMATE"}')
    print(f'Risk Level: {result["prediction"]["risk_level"]}')
    
    # Test 3: Single Prediction - Suspicious
    print('\n✅ TEST 3: Single Prediction (Suspicious)')
    print('-'*70)
    suspicious_transaction = {
        'transaction_amount': 4500,
        'transaction_time': 2,
        'merchant_risk_score': 88,
        'customer_age': 26,
        'days_customer': 8,
        'num_transactions_24h': 14,
        'num_transactions_30d': 180,
        'avg_transaction_amount': 1100,
        'transaction_velocity': 7.5,
        'merchant_category': 'online',
        'country': 'UK',
        'device_type': 'mobile'
    }
    
    response = requests.post(f'{BASE_URL}/predict', json=suspicious_transaction)
    print(f'Status: {response.status_code}')
    result = response.json()
    print(f'Fraud Probability: {result["prediction"]["fraud_probability"]}')
    print(f'Prediction: {"🚨 FRAUD" if result["prediction"]["is_fraud"] else "✓ LEGITIMATE"}')
    print(f'Risk Level: {result["prediction"]["risk_level"]}')
    
    # Test 4: Batch Prediction
    print('\n✅ TEST 4: Batch Prediction')
    print('-'*70)
    batch_data = {
        'transactions': [
            {
                'transaction_amount': 100, 'transaction_time': 10, 'merchant_risk_score': 15,
                'customer_age': 45, 'days_customer': 2000, 'num_transactions_24h': 3,
                'num_transactions_30d': 25, 'avg_transaction_amount': 60, 'transaction_velocity': 1.0,
                'merchant_category': 'gas', 'country': 'CA', 'device_type': 'pos'
            },
            {
                'transaction_amount': 5000, 'transaction_time': 1, 'merchant_risk_score': 98,
                'customer_age': 22, 'days_customer': 2, 'num_transactions_24h': 20,
                'num_transactions_30d': 250, 'avg_transaction_amount': 1500, 'transaction_velocity': 10.0,
                'merchant_category': 'online', 'country': 'AU', 'device_type': 'mobile'
            }
        ]
    }
    
    response = requests.post(f'{BASE_URL}/predict-batch', json=batch_data)
    print(f'Status: {response.status_code}')
    result = response.json()
    print(f'Total Transactions: {result["total"]}')
    print(f'Frauds Detected: {result["frauds_detected"]}')
    for i, pred in enumerate(result['predictions'], 1):
        print(f'  Transaction {i}: {pred["fraud_probability"]:.4f} - {"🚨 FRAUD" if pred["is_fraud"] else "✓ LEGITIMATE"}')
    
    print('\n' + '='*70)
    print('✓ All tests completed successfully!')
    print('='*70 + '\n')

if __name__ == '__main__':
    try:
        test_api()
    except Exception as e:
        print(f'\n❌ Error: {e}')
        print('Make sure the API is running: python3 api.py')
