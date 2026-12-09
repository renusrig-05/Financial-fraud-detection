"""Flask API for Fraud Detection System"""

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
import logging
from src.prediction_api import FraudPredictionAPI
from train import FraudDetectionPipeline
import pandas as pd
from threading import Thread
import logging_config
import os
from logging_config import setup_logging

# Setup logging
logger = logging.getLogger('api')
setup_logging()

# track training status
training_status = {'running': False}

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes
api = FraudPredictionAPI()

@app.route('/', methods=['GET'])
def home():
    """API Home"""
    return jsonify({
        'status': 'running',
        'system': 'Financial Fraud Detection API',
        'version': '1.0.0',
        'endpoints': {
            'GET /tester': 'Interactive HTML tester page',
            'POST /predict': 'Make single fraud prediction',
            'POST /predict-batch': 'Batch predictions',
            'GET /health': 'Health check',
            'GET /': 'This page'
        }
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'message': 'API is running'})


# ===== training endpoints =====
@app.route('/train', methods=['POST'])
def train_models():
    """Trigger retraining of models asynchronously."""
    if training_status['running']:
        return jsonify({'success': False, 'message': 'Training already in progress'}), 409
    training_status['running'] = True
    def _run():
        try:
            logger.info('=== Training thread started ===')
            pipeline = FraudDetectionPipeline()
            X_train, X_val, X_test, y_train, y_val, y_test = pipeline.prepare_data(use_synthetic=True, n_samples=10000)
            pipeline.train_models(X_train, X_val, X_test, y_train, y_val, y_test)
            logger.info('=== Training completed ===')
        except Exception as ex:
            logger.error(f'Error during training: {ex}')
        finally:
            training_status['running'] = False
    Thread(target=_run, daemon=True).start()
    return jsonify({'success': True, 'message': 'Training started'}), 202

@app.route('/train-status', methods=['GET'])
def train_status():
    """Check whether training is running."""
    return jsonify({'running': training_status['running']})


@app.route('/predict', methods=['POST'])
def predict():
    """Single transaction fraud prediction

    The dashboard form uses short field names (e.g. `amount`, `risk`).
    Normalize incoming data so both the tester page and dashboard can hit
    the same endpoint.
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400

        # mapping of short fields -> full API names
        field_map = {
            'amount': 'transaction_amount',
            'risk': 'merchant_risk_score',
            'age': 'customer_age',
            'days': 'days_customer',
            'trans24h': 'num_transactions_24h',
            'trans30d': 'num_transactions_30d',
            'avgAmount': 'avg_transaction_amount',
            'velocity': 'transaction_velocity',
            'hour': 'transaction_time',
            'category': 'merchant_category',
            'country': 'country',
            'device': 'device_type'
        }
        # make a copy so we don't mutate the original request data
        normalized = {}
        for k, v in data.items():
            normalized[field_map.get(k, k)] = v
        
        try:
            result = api.predict_single(normalized)
        except Exception as pred_error:
            logger.error(f'Prediction error: {pred_error}')
            return jsonify({
                'success': False,
                'error': 'Prediction failed'
            }), 500
        
        return jsonify({
            'success': True,
            'transaction': normalized,
            'prediction': {
                'fraud_probability': f"{result['fraud_probability']:.4f}",
                'is_fraud': result['is_fraud'],
                'risk_level': result['risk_level'],
                'confidence': f"{result['confidence']:.4f}"
            }
        }), 200
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/predict-batch', methods=['POST'])
def predict_batch():
    """Batch fraud predictions"""
    try:
        data = request.get_json()
        
        if not data or 'transactions' not in data:
            return jsonify({'error': 'No transactions provided'}), 400
        
        transactions = data['transactions']
        df = pd.DataFrame(transactions)
        
        # Normalize batch fields (same as single predict)
        field_map = {
            'amount': 'transaction_amount',
            'risk': 'merchant_risk_score',
            'age': 'customer_age',
            'days': 'days_customer',
            'trans24h': 'num_transactions_24h',
            'trans30d': 'num_transactions_30d',
            'avgAmount': 'avg_transaction_amount',
            'velocity': 'transaction_velocity',
            'hour': 'transaction_time',
            'category': 'merchant_category',
            'country': 'country',
            'device': 'device_type'
        }
        normalized_df = df.rename(columns=field_map)
        
        try:
            results = api.predict_batch(normalized_df)
        except Exception as pred_error:
            logger.error(f'Batch prediction error: {pred_error}')
            return jsonify({
                'success': False,
                'error': 'Batch prediction failed'
            }), 500
        
        return jsonify({
            'success': True,
            'total': len(results),
            'frauds_detected': int(results['is_fraud'].sum()),
            'predictions': results.to_dict(orient='records')
        }), 200
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


# serve the static HTML tester page

@app.route('/tester', methods=['GET'])
def serve_tester():
    """Return the interactive HTML tester file."""
    return send_file('api_tester.html')


@app.route('/dashboard', methods=['GET'])
def serve_dashboard():
    """Serve the experimental dashboard page."""
    return send_file('dashboard.html')


@app.route('/stats', methods=['GET'])
def stats():
    """Simple summary statistics used by the dashboard UI."""
    if not os.path.exists('data/raw_data.csv'):
        logger.warning('raw_data.csv not found for stats')
        return jsonify({
            'total_transactions': 0,
            'fraud_rate': 0.0,
            'avg_risk_score': 0.0,
            'note': 'No data available'
        }), 200
    
    try:
        df = pd.read_csv('data/raw_data.csv')
        total = len(df)
        fraud_rate = float(df['is_fraud'].mean() * 100)
        avg_risk = float(df['merchant_risk_score'].mean())
        logger.info(f'Stats served: {total} txns, {fraud_rate:.1f}% fraud')
        return jsonify({
            'total_transactions': total,
            'fraud_rate': round(fraud_rate, 2),
            'avg_risk_score': round(avg_risk, 2)
        })
    except Exception as e:
        logger.error(f'Stats error: {e}')
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print('\n' + '='*70)
    print('FRAUD DETECTION API - STARTING SERVER')
    print('='*70)
    print('\n🚀 Server running at: http://localhost:5001')
    print('\nEndpoints:')
    print('  GET  http://localhost:5001/              - API Info')
    print('  GET  http://localhost:5001/health        - Health Check')
    print('  POST http://localhost:5001/predict       - Single Prediction')
    print('  POST http://localhost:5001/predict-batch - Batch Predictions')
    print('\n' + '='*70 + '\n')
    
    try:
        app.run(debug=False, port=5001, host='127.0.0.1', use_reloader=False)
    except OSError as e:
        logger.error(f'Port 5001 bind error: {e}')
        logger.info('Trying port 5002 instead...')
        app.run(debug=False, port=5002, host='127.0.0.1', use_reloader=False)
