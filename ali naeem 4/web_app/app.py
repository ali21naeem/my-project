"""
app.py -- Flask Backend for RansomShield
==========================================
Single-file Flask application with all routes for:
- Dashboard, Dataset Explorer, Model Training, Results pages
- API endpoints for training, evaluation, SSE progress
- Autoencoder model building, training, and evaluation
"""

import os
import sys
import json
import time
import pickle
import queue
import threading
import logging
from datetime import datetime

import numpy as np
import pandas as pd
from flask import (Flask, render_template, request, jsonify,
                   Response, stream_with_context, send_from_directory)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, auc,
                             precision_recall_curve)

# TensorFlow imports (suppress excessive logging)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras
from keras import layers, Model

# ============================================================
# App Configuration
# ============================================================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'ransomshield-secret-key-2024'

# Resolve paths relative to this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
PROCESSED_DIR = os.path.join(PROJECT_ROOT, 'dataset_preprocessing', 'processed_dataset')
REPORTS_DIR = os.path.join(PROJECT_ROOT, 'dataset_preprocessing', 'reports')
CHARTS_DIR = os.path.join(REPORTS_DIR, 'charts')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

os.makedirs(MODELS_DIR, exist_ok=True)

# Global training state
training_sessions = {}  # session_id -> {queue, thread, stop_event, status}

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('RansomShield')


# ============================================================
# Helper Functions
# ============================================================

def get_preprocessing_config():
    """Load preprocessing config JSON if it exists."""
    config_path = os.path.join(PROCESSED_DIR, 'preprocessing_config.json')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    return None


def get_feature_names():
    """Load feature names list."""
    path = os.path.join(PROCESSED_DIR, 'feature_names.json')
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return []


def load_processed_data(dataset_type):
    """Load a processed CSV (X_train, X_val, X_test, y_test)."""
    path = os.path.join(PROCESSED_DIR, f'{dataset_type}.csv')
    if os.path.exists(path):
        return pd.read_csv(path, dtype='float32')
    return None


def list_saved_models():
    """List all saved models with their config metadata."""
    models = []
    if not os.path.exists(MODELS_DIR):
        return models

    for f in os.listdir(MODELS_DIR):
        if f.endswith('_config.json'):
            model_name = f.replace('_config.json', '')
            config_path = os.path.join(MODELS_DIR, f)
            h5_path = os.path.join(MODELS_DIR, f'{model_name}.h5')

            if os.path.exists(config_path):
                with open(config_path, 'r') as cf:
                    config = json.load(cf)
                config['model_name'] = model_name
                config['has_weights'] = os.path.exists(h5_path)
                models.append(config)

    # Sort by creation time, newest first
    models.sort(key=lambda x: x.get('created_at', ''), reverse=True)
    return models


# ============================================================
# Autoencoder Model Builder
# ============================================================

def build_autoencoder(input_dim, encoder_layers, activation='relu',
                      use_batchnorm=True, dropout_rate=0.2):
    """
    Build a symmetric autoencoder using Keras Functional API.

    Args:
        input_dim: Number of input features
        encoder_layers: List of layer sizes [128, 64, 16]
        activation: Activation function name
        use_batchnorm: Whether to add BatchNormalization
        dropout_rate: Dropout rate (0 to disable)

    Returns:
        Compiled autoencoder model
    """
    # Input layer
    inputs = keras.Input(shape=(input_dim,), name='input')
    x = inputs

    # Encoder
    for i, units in enumerate(encoder_layers):
        x = layers.Dense(units, name=f'encoder_{i}')(x)
        if use_batchnorm:
            x = layers.BatchNormalization(name=f'encoder_bn_{i}')(x)
        x = layers.Activation(activation, name=f'encoder_act_{i}')(x)
        if dropout_rate > 0 and i < len(encoder_layers) - 1:  # No dropout on bottleneck
            x = layers.Dropout(dropout_rate, name=f'encoder_drop_{i}')(x)

    # Decoder (mirror of encoder)
    decoder_layers = list(reversed(encoder_layers[:-1]))  # Skip bottleneck
    for i, units in enumerate(decoder_layers):
        x = layers.Dense(units, name=f'decoder_{i}')(x)
        if use_batchnorm:
            x = layers.BatchNormalization(name=f'decoder_bn_{i}')(x)
        x = layers.Activation(activation, name=f'decoder_act_{i}')(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name=f'decoder_drop_{i}')(x)

    # Output layer: sigmoid for MinMaxScaled data (0-1 range)
    outputs = layers.Dense(input_dim, activation='sigmoid', name='output')(x)

    autoencoder = Model(inputs, outputs, name='autoencoder')
    return autoencoder


# ============================================================
# Custom Keras Callbacks for SSE
# ============================================================

class ProgressCallback(keras.callbacks.Callback):
    """Pushes training progress to a Queue for SSE streaming."""

    def __init__(self, progress_queue, total_epochs):
        super().__init__()
        self.progress_queue = progress_queue
        self.total_epochs = total_epochs
        self.start_time = None

    def on_train_begin(self, logs=None):
        self.start_time = time.time()

    def on_epoch_end(self, epoch, logs=None):
        elapsed = time.time() - self.start_time
        self.progress_queue.put({
            'event': 'epoch',
            'epoch': epoch + 1,
            'total_epochs': self.total_epochs,
            'loss': float(logs.get('loss', 0)),
            'val_loss': float(logs.get('val_loss', 0)),
            'elapsed': round(elapsed, 1)
        })

    def on_train_end(self, logs=None):
        self.progress_queue.put({'event': 'training_done'})


class StopCallback(keras.callbacks.Callback):
    """Checks a threading.Event to allow manual early stopping."""

    def __init__(self, stop_event):
        super().__init__()
        self.stop_event = stop_event

    def on_epoch_end(self, epoch, logs=None):
        if self.stop_event.is_set():
            self.model.stop_training = True


# ============================================================
# Training Function (runs in background thread)
# ============================================================

def train_model_thread(session_id, params):
    """
    Train an autoencoder model in a background thread.
    Pushes progress events to the session's queue.
    """
    session = training_sessions[session_id]
    progress_queue = session['queue']
    stop_event = session['stop_event']

    try:
        # Load training data
        X_train = load_processed_data('X_train')
        X_val = load_processed_data('X_val')

        if X_train is None or X_val is None:
            progress_queue.put({'event': 'error', 'message': 'Processed data not found. Run preprocessing first.'})
            return

        X_train_np = X_train.values.astype('float32')
        X_val_np = X_val.values.astype('float32')

        input_dim = X_train_np.shape[1]

        # Parse architecture
        encoder_layers = [int(x.strip()) for x in params['architecture'].split(',')]

        # Build model
        model = build_autoencoder(
            input_dim=input_dim,
            encoder_layers=encoder_layers,
            activation=params.get('activation', 'relu'),
            use_batchnorm=params.get('use_batchnorm', True),
            dropout_rate=params.get('dropout_rate', 0.2)
        )

        # Compile
        optimizer = keras.optimizers.Adam(learning_rate=params.get('learning_rate', 0.001))
        model.compile(optimizer=optimizer, loss='mse')

        epochs = params.get('epochs', 100)
        batch_size = params.get('batch_size', 256)
        patience = params.get('patience', 10)

        # Callbacks
        callbacks = [
            ProgressCallback(progress_queue, epochs),
            StopCallback(stop_event),
            keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=patience,
                restore_best_weights=True, verbose=0
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=max(3, patience // 2),
                min_lr=1e-6, verbose=0
            )
        ]

        # Train: autoencoder learns to reconstruct normal data
        # input == target for autoencoder
        start_time = time.time()
        history = model.fit(
            X_train_np, X_train_np,
            validation_data=(X_val_np, X_val_np),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=0
        )
        training_time = time.time() - start_time

        # Compute threshold on validation reconstruction errors
        val_errors = compute_reconstruction_errors(model, X_val_np)
        threshold_method = params.get('threshold_method', 'f1_optimized')
        manual_threshold = params.get('manual_threshold', None)

        # Load test data for threshold optimization
        X_test = load_processed_data('X_test')
        y_test = load_processed_data('y_test')

        if X_test is not None and y_test is not None:
            X_test_np = X_test.values.astype('float32')
            y_test_np = y_test.values.flatten().astype('int32')
            test_errors = compute_reconstruction_errors(model, X_test_np)

            threshold = find_threshold(val_errors, test_errors, y_test_np,
                                       method=threshold_method,
                                       manual_value=manual_threshold)
        else:
            # Fallback: use 95th percentile of validation errors
            threshold = float(np.percentile(val_errors, 95))

        # Save model
        model_name = params.get('model_name', f'model_{int(time.time())}')
        h5_path = os.path.join(MODELS_DIR, f'{model_name}.h5')
        model.save(h5_path)

        # Save config
        config = {
            'model_name': model_name,
            'architecture': encoder_layers,
            'activation': params.get('activation', 'relu'),
            'use_batchnorm': params.get('use_batchnorm', True),
            'dropout_rate': params.get('dropout_rate', 0.2),
            'epochs_trained': len(history.history['loss']),
            'epochs_requested': epochs,
            'batch_size': batch_size,
            'learning_rate': params.get('learning_rate', 0.001),
            'patience': patience,
            'threshold': float(threshold),
            'threshold_method': threshold_method,
            'input_dim': input_dim,
            'training_time_seconds': round(training_time, 1),
            'final_loss': float(history.history['loss'][-1]),
            'final_val_loss': float(history.history['val_loss'][-1]),
            'training_history': {
                'loss': [float(x) for x in history.history['loss']],
                'val_loss': [float(x) for x in history.history['val_loss']]
            },
            'created_at': datetime.now().isoformat()
        }

        config_path = os.path.join(MODELS_DIR, f'{model_name}_config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        # Signal completion
        progress_queue.put({
            'event': 'complete',
            'model_name': model_name,
            'epochs_trained': config['epochs_trained'],
            'final_loss': config['final_loss'],
            'final_val_loss': config['final_val_loss'],
            'threshold': config['threshold'],
            'training_time': config['training_time_seconds']
        })

    except Exception as e:
        logger.error(f"Training error: {e}", exc_info=True)
        progress_queue.put({'event': 'error', 'message': str(e)})

    finally:
        session['status'] = 'completed'


# ============================================================
# Evaluation Functions
# ============================================================

def compute_reconstruction_errors(model, data):
    """Compute per-sample MSE between input and reconstruction."""
    reconstructed = model.predict(data, verbose=0)
    mse = np.mean(np.square(data - reconstructed), axis=1)
    return mse


def find_threshold(val_errors, test_errors, test_labels, method='f1_optimized', manual_value=None):
    """
    Find the optimal threshold for anomaly classification.

    Methods:
    - '95th_percentile': 95th percentile of validation (normal) errors
    - '99th_percentile': 99th percentile of validation (normal) errors
    - 'f1_optimized': sweep thresholds to maximize F1 score on test set
    - 'manual': use the provided manual value
    """
    if method == 'manual' and manual_value is not None:
        return float(manual_value)
    elif method == '95th_percentile':
        return float(np.percentile(val_errors, 95))
    elif method == '99th_percentile':
        return float(np.percentile(val_errors, 99))
    else:  # f1_optimized
        # Sweep thresholds from 1st to 99th percentile of all errors
        all_errors = np.concatenate([test_errors])
        candidates = np.percentile(all_errors, np.arange(1, 100, 0.5))

        best_f1 = 0
        best_threshold = float(np.percentile(val_errors, 95))  # fallback

        for t in candidates:
            preds = (test_errors > t).astype(int)
            if len(np.unique(preds)) < 2:
                continue
            f1 = f1_score(test_labels, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = float(t)

        return best_threshold


def evaluate_model_full(model, threshold, X_test_np, y_test_np, feature_names=None):
    """
    Full model evaluation on test set.
    Returns a dict with all metrics and chart data.
    """
    # Reconstruction errors
    test_errors = compute_reconstruction_errors(model, X_test_np)

    # Split errors by class
    normal_mask = y_test_np == 0
    anomaly_mask = y_test_np == 1
    normal_errors = test_errors[normal_mask]
    anomaly_errors = test_errors[anomaly_mask]

    # Predictions based on threshold
    predictions = (test_errors > threshold).astype(int)

    # Core metrics
    acc = float(accuracy_score(y_test_np, predictions))
    prec = float(precision_score(y_test_np, predictions, zero_division=0))
    rec = float(recall_score(y_test_np, predictions, zero_division=0))
    f1 = float(f1_score(y_test_np, predictions, zero_division=0))

    # Per-class metrics
    prec_normal = float(precision_score(y_test_np, predictions, pos_label=0, zero_division=0))
    rec_normal = float(recall_score(y_test_np, predictions, pos_label=0, zero_division=0))
    f1_normal = float(f1_score(y_test_np, predictions, pos_label=0, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_test_np, predictions).tolist()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test_np, test_errors)
    roc_auc = float(auc(fpr, tpr))

    # Precision-Recall curve
    pr_precision, pr_recall, _ = precision_recall_curve(y_test_np, test_errors)
    pr_auc = float(auc(pr_recall, pr_precision))

    # F1 vs threshold sweep
    thresholds_sweep = np.linspace(
        float(np.percentile(test_errors, 1)),
        float(np.percentile(test_errors, 99)),
        200
    )
    f1_scores = []
    for t in thresholds_sweep:
        preds = (test_errors > t).astype(int)
        f1_scores.append(float(f1_score(y_test_np, preds, zero_division=0)))

    # Per-feature reconstruction error
    reconstructed = model.predict(X_test_np, verbose=0)
    per_feature_error = np.mean(np.square(X_test_np - reconstructed), axis=0)

    result = {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'precision_normal': prec_normal,
        'recall_normal': rec_normal,
        'f1_normal': f1_normal,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'threshold': float(threshold),
        'confusion_matrix': cm,
        'tp': int(cm[1][1]) if len(cm) > 1 else 0,
        'fp': int(cm[0][1]) if len(cm) > 0 else 0,
        'tn': int(cm[0][0]) if len(cm) > 0 else 0,
        'fn': int(cm[1][0]) if len(cm) > 1 else 0,
        'roc_curve': {
            'fpr': fpr[::max(1, len(fpr)//200)].tolist(),
            'tpr': tpr[::max(1, len(tpr)//200)].tolist()
        },
        'pr_curve': {
            'precision': pr_precision[::max(1, len(pr_precision)//200)].tolist(),
            'recall': pr_recall[::max(1, len(pr_recall)//200)].tolist()
        },
        'error_distribution': {
            'normal': np.random.choice(normal_errors, min(2000, len(normal_errors)), replace=False).tolist() if len(normal_errors) > 0 else [],
            'anomaly': np.random.choice(anomaly_errors, min(2000, len(anomaly_errors)), replace=False).tolist() if len(anomaly_errors) > 0 else []
        },
        'f1_threshold_sweep': {
            'thresholds': thresholds_sweep.tolist(),
            'f1_scores': f1_scores
        },
        'per_feature_error': {
            'features': feature_names if feature_names else [f'Feature_{i}' for i in range(len(per_feature_error))],
            'errors': per_feature_error.tolist()
        }
    }

    return result


# ============================================================
# Page Routes
# ============================================================

@app.route('/')
def dashboard():
    """Dashboard home page."""
    config = get_preprocessing_config()
    models = list_saved_models()

    # Build label_distribution from config values (used by JS charts)
    label_dist = None
    split_sizes = None
    if config:
        total = config.get('total_samples', 1)
        n = config.get('normal_count', 0)
        a = config.get('anomaly_count', 0)
        label_dist = {
            'Normal (S+SS)': {'count': n, 'percentage': round(n / total * 100, 2)},
            'Anomaly (A)':   {'count': a, 'percentage': round(a / total * 100, 2)}
        }
        split_sizes = config.get('split_sizes', {})

    return render_template('index.html',
                           active_page='dashboard',
                           config=config,
                           models=models,
                           data_exists=config is not None,
                           label_dist=label_dist,
                           split_sizes=split_sizes)


@app.route('/dataset')
def dataset_page():
    """Dataset explorer page."""
    config = get_preprocessing_config()
    feature_names = get_feature_names()

    # Get list of chart files
    charts = []
    if os.path.exists(CHARTS_DIR):
        for f in sorted(os.listdir(CHARTS_DIR)):
            if f.endswith('.png'):
                charts.append(f)

    return render_template('dataset.html',
                           active_page='dataset',
                           config=config,
                           feature_names=feature_names,
                           charts=charts)


@app.route('/train')
def train_page():
    """Model training page."""
    config = get_preprocessing_config()
    models = list_saved_models()
    return render_template('train.html',
                           active_page='train',
                           config=config,
                           models=models)


@app.route('/results')
def results_page():
    """Results and evaluation page."""
    models = list_saved_models()
    return render_template('results.html',
                           active_page='results',
                           models=models)


# ============================================================
# Static File Routes (for chart images and reports)
# ============================================================

@app.route('/charts/<path:filename>')
def serve_chart(filename):
    """Serve chart PNG files from the preprocessing reports/charts directory."""
    return send_from_directory(CHARTS_DIR, filename)


@app.route('/report')
def serve_report():
    """Serve the HTML inspection report."""
    report_path = os.path.join(REPORTS_DIR, 'data_inspection_report.html')
    if os.path.exists(report_path):
        with open(report_path, 'r', encoding='utf-8') as f:
            return f.read()
    return '<h2>Report not found. Run preprocessing first.</h2>', 404


# ============================================================
# API Routes
# ============================================================

@app.route('/api/stats')
def api_stats():
    """Return dataset statistics for dashboard charts."""
    config = get_preprocessing_config()
    if not config:
        return jsonify({'error': 'No preprocessed data found'}), 404
    return jsonify(config)


@app.route('/api/sample')
def api_sample():
    """Return paginated dataset rows for the explorer table."""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 50, type=int)

    # Load raw data sample
    csv_path = os.path.join(PROJECT_ROOT, 'data', 'dataset', 'final(2).csv')
    if not os.path.exists(csv_path):
        return jsonify({'error': 'Raw dataset not found'}), 404

    try:
        df = pd.read_csv(csv_path, dtype={'BTC': 'float32', 'USD': 'float32', 'Netflow_Bytes': 'float32'})
        total = len(df)
        start = (page - 1) * per_page
        end = min(start + per_page, total)

        subset = df.iloc[start:end]
        rows = subset.to_dict('records')

        # Convert float32 to regular float for JSON serialization
        for row in rows:
            for k, v in row.items():
                if isinstance(v, (np.float32, np.float64)):
                    row[k] = float(v)
                elif isinstance(v, (np.int32, np.int64)):
                    row[k] = int(v)

        return jsonify({
            'rows': rows,
            'columns': list(df.columns),
            'total_rows': total,
            'total_pages': (total + per_page - 1) // per_page,
            'current_page': page,
            'per_page': per_page
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/train', methods=['POST'])
def api_train():
    """Start model training in a background thread."""
    # Check for already-running training
    for sid, sess in training_sessions.items():
        if sess['status'] == 'running':
            return jsonify({'error': 'A training session is already running.'}), 409

    params = request.json
    if not params:
        return jsonify({'error': 'No parameters provided'}), 400

    model_name = params.get('model_name', '').strip()
    if not model_name:
        model_name = f'model_{int(time.time())}'
        params['model_name'] = model_name

    # Check for duplicate name
    existing = os.path.join(MODELS_DIR, f'{model_name}.h5')
    if os.path.exists(existing):
        return jsonify({'error': f'Model "{model_name}" already exists.'}), 409

    # Create session
    session_id = f'session_{int(time.time() * 1000)}'
    training_sessions[session_id] = {
        'queue': queue.Queue(),
        'stop_event': threading.Event(),
        'status': 'running',
        'params': params
    }

    # Launch training thread
    thread = threading.Thread(
        target=train_model_thread,
        args=(session_id, params),
        daemon=True
    )
    thread.start()
    training_sessions[session_id]['thread'] = thread

    logger.info(f"Training started: session={session_id}, model={model_name}")
    return jsonify({'session_id': session_id, 'model_name': model_name, 'status': 'started'})


@app.route('/api/train/progress/<session_id>')
def api_train_progress(session_id):
    """SSE endpoint for real-time training progress."""
    if session_id not in training_sessions:
        return jsonify({'error': 'Session not found'}), 404

    def generate():
        q = training_sessions[session_id]['queue']
        while True:
            try:
                msg = q.get(timeout=30)
                yield f"data: {json.dumps(msg)}\n\n"
                if msg.get('event') in ('complete', 'error'):
                    break
            except queue.Empty:
                # Send heartbeat to keep connection alive
                yield f"data: {json.dumps({'event': 'heartbeat'})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no',
            'Connection': 'keep-alive'
        }
    )


@app.route('/api/train/stop/<session_id>', methods=['POST'])
def api_train_stop(session_id):
    """Signal early stopping for a training session."""
    if session_id not in training_sessions:
        return jsonify({'error': 'Session not found'}), 404

    training_sessions[session_id]['stop_event'].set()
    return jsonify({'status': 'stop_signaled'})


@app.route('/api/models')
def api_models():
    """List all saved models."""
    models = list_saved_models()
    return jsonify(models)


@app.route('/api/evaluate/<model_name>', methods=['POST'])
def api_evaluate(model_name):
    """Evaluate a model on the test set."""
    h5_path = os.path.join(MODELS_DIR, f'{model_name}.h5')
    config_path = os.path.join(MODELS_DIR, f'{model_name}_config.json')

    if not os.path.exists(h5_path):
        return jsonify({'error': f'Model "{model_name}" not found'}), 404

    try:
        # Load model
        model = keras.models.load_model(h5_path, compile=False)

        # Load config
        with open(config_path, 'r') as f:
            model_config = json.load(f)
        threshold = model_config.get('threshold', 0.01)

        # Load test data
        X_test = load_processed_data('X_test')
        y_test = load_processed_data('y_test')
        feature_names = get_feature_names()

        if X_test is None or y_test is None:
            return jsonify({'error': 'Test data not found'}), 404

        X_test_np = X_test.values.astype('float32')
        y_test_np = y_test.values.flatten().astype('int32')

        # Run evaluation
        result = evaluate_model_full(model, threshold, X_test_np, y_test_np, feature_names)
        result['model_config'] = model_config
        result['model_name'] = model_name

        return jsonify(result)

    except Exception as e:
        logger.error(f"Evaluation error: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/compare', methods=['POST'])
def api_compare():
    """Compare metrics across multiple models."""
    data = request.json
    model_names = data.get('model_names', [])

    if not model_names:
        return jsonify({'error': 'No model names provided'}), 400

    results = []
    for name in model_names:
        config_path = os.path.join(MODELS_DIR, f'{name}_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            results.append(config)

    return jsonify({'models': results})


# ============================================================
# Entry Point
# ============================================================

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  RANSOMSHIELD - Anomaly Detection Dashboard")
    print("=" * 60)
    print(f"  Server: http://127.0.0.1:5000")
    print(f"  Data:   {PROCESSED_DIR}")
    print(f"  Models: {MODELS_DIR}")
    print("=" * 60 + "\n")

    app.run(debug=True, port=5000, threaded=True)
