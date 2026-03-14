"""
preprocess.py — Data Cleaning & Feature Engineering Pipeline
==============================================================
Handles the full preprocessing pipeline for the UGRansome dataset:
1. Load raw CSV with efficient dtypes
2. Drop irrelevant columns
3. Log-transform Netflow_Bytes (fix skewness)
4. One-hot encode Protcol and Flag
5. MinMaxScaler on continuous columns
6. Create binary target (Normal=0, Anomaly=1)
7. Anomaly-detection-style train/val/test split
8. Save all outputs

The key insight: the autoencoder trains ONLY on normal traffic,
and anomalies are detected by high reconstruction error.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split


# ============================================================
# Configuration constants
# ============================================================

# Columns to drop — irrelevant for anomaly detection
COLS_TO_DROP = ['Time', 'SeddAddress', 'ExpAddress', 'IPaddress', 'Family', 'Threats']

# Columns to one-hot encode
CATEGORICAL_COLS = ['Protcol', 'Flag']

# Continuous columns to scale (after log transform of Netflow_Bytes)
CONTINUOUS_COLS = ['BTC', 'USD', 'Netflow_Bytes', 'Clusters', 'Port']

# Label column and mappings
LABEL_COL = 'Prediction'
NORMAL_LABELS = ['S', 'SS']   # Signature + Super Signature = Normal
ANOMALY_LABEL = 'A'           # Anomaly = Ransomware

# Split ratios
NORMAL_TRAIN_RATIO = 0.8      # 80% of normal data for training
TRAIN_VAL_RATIO = 0.9         # 90% of train for final train, 10% for validation
RANDOM_STATE = 42


def load_raw_data(csv_path):
    """
    Load the raw CSV with memory-efficient dtypes.
    Does NOT modify the data — just loads it.
    """
    print(f"[PREPROCESS] Loading raw data from: {csv_path}")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype={
        'BTC': 'float32',
        'USD': 'float32',
        'Netflow_Bytes': 'float32'
    })

    print(f"[PREPROCESS] Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def drop_irrelevant_columns(df):
    """
    Drop columns that are not useful for anomaly detection:
    - Time: temporal ordering, not a feature
    - SeddAddress, ExpAddress: blockchain addresses (identifiers)
    - IPaddress: network address category (too sparse for value)
    - Family: ransomware family name (would leak label info)
    - Threats: threat category (would leak label info)
    """
    cols_present = [c for c in COLS_TO_DROP if c in df.columns]
    df = df.drop(columns=cols_present)
    print(f"[PREPROCESS] Dropped {len(cols_present)} columns: {cols_present}")
    return df


def log_transform_netflow(df):
    """
    Apply np.log1p() to Netflow_Bytes to reduce right-skewness.
    log1p(x) = log(1 + x), safe for zero values.
    """
    if 'Netflow_Bytes' in df.columns:
        skew_before = float(df['Netflow_Bytes'].skew())
        df['Netflow_Bytes'] = np.log1p(df['Netflow_Bytes'])
        skew_after = float(df['Netflow_Bytes'].skew())
        print(f"[PREPROCESS] Netflow_Bytes log1p: skew {skew_before:.4f} -> {skew_after:.4f}")
        return df, skew_before, skew_after
    return df, None, None


def one_hot_encode(df):
    """
    One-hot encode Protcol and Flag using pd.get_dummies.
    drop_first=True to avoid multicollinearity (dummy variable trap).
    """
    before_cols = len(df.columns)
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True, dtype='float32')
    after_cols = len(df.columns)
    print(f"[PREPROCESS] One-hot encoding: {before_cols} cols -> {after_cols} cols")
    return df


def create_binary_target(df):
    """
    Create binary target column:
    - 0 for Normal (S, SS)
    - 1 for Anomaly (A)

    Returns the DataFrame with a new 'target' column, and removes 'Prediction'.
    """
    df['target'] = df[LABEL_COL].apply(lambda x: 0 if x in NORMAL_LABELS else 1).astype('int32')

    normal_count = int((df['target'] == 0).sum())
    anomaly_count = int((df['target'] == 1).sum())
    print(f"[PREPROCESS] Binary target: Normal={normal_count:,}, Anomaly={anomaly_count:,}")

    # Remove original label column
    df = df.drop(columns=[LABEL_COL])
    return df, normal_count, anomaly_count


def scale_features(X_train, X_val, X_test, continuous_cols):
    """
    Apply MinMaxScaler on continuous columns.
    IMPORTANT: Fit ONLY on training data to prevent data leakage.

    Args:
        X_train, X_val, X_test: DataFrames with feature columns
        continuous_cols: list of columns to scale

    Returns:
        Scaled DataFrames and the fitted scaler
    """
    # Find which continuous columns actually exist after one-hot encoding
    cols_to_scale = [c for c in continuous_cols if c in X_train.columns]

    scaler = MinMaxScaler()

    # Fit on training data only
    X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale]).astype('float32')
    X_val[cols_to_scale] = scaler.transform(X_val[cols_to_scale]).astype('float32')
    X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale]).astype('float32')

    print(f"[PREPROCESS] MinMaxScaler applied to {len(cols_to_scale)} columns: {cols_to_scale}")
    return X_train, X_val, X_test, scaler


def split_data(df):
    """
    Anomaly-detection-style data splitting:

    1. Separate Normal (target=0) and Anomaly (target=1) rows
    2. Normal -> 80% train_normal / 20% test_normal
    3. train_normal -> 90% final_train / 10% validation
    4. Test set = test_normal + ALL anomaly samples

    This ensures the autoencoder trains ONLY on normal traffic,
    validation has normal-only data for loss monitoring,
    and the test set has both classes for evaluation.
    """
    # Separate normal and anomaly
    normal_df = df[df['target'] == 0].copy()
    anomaly_df = df[df['target'] == 1].copy()

    print(f"[PREPROCESS] Normal samples: {len(normal_df):,}")
    print(f"[PREPROCESS] Anomaly samples: {len(anomaly_df):,}")

    # Step 1: Split normal into 80% train / 20% test
    normal_train, normal_test = train_test_split(
        normal_df, test_size=(1 - NORMAL_TRAIN_RATIO),
        random_state=RANDOM_STATE
    )

    # Step 2: Split normal_train into 90% final_train / 10% validation
    final_train, validation = train_test_split(
        normal_train, test_size=(1 - TRAIN_VAL_RATIO),
        random_state=RANDOM_STATE
    )

    # Step 3: Test set = normal_test + ALL anomaly
    test_set = pd.concat([normal_test, anomaly_df], axis=0).reset_index(drop=True)

    # Reset indices
    final_train = final_train.reset_index(drop=True)
    validation = validation.reset_index(drop=True)

    print(f"[PREPROCESS] Split sizes:")
    print(f"  Train (normal only): {len(final_train):,}")
    print(f"  Validation (normal only): {len(validation):,}")
    print(f"  Test (mixed): {len(test_set):,} "
          f"(normal={len(normal_test):,}, anomaly={len(anomaly_df):,})")

    return final_train, validation, test_set


def run(csv_path, output_dir):
    """
    Execute the full preprocessing pipeline.

    Args:
        csv_path: Path to raw CSV file
        output_dir: Directory to save processed outputs

    Returns:
        Configuration dict with all preprocessing parameters
    """
    os.makedirs(output_dir, exist_ok=True)
    config = {}  # Track all decisions for reproducibility

    # Step 1: Load raw data
    df = load_raw_data(csv_path)
    config['original_shape'] = list(df.shape)
    config['original_columns'] = list(df.columns)

    # Step 2: Drop irrelevant columns
    df = drop_irrelevant_columns(df)
    config['columns_dropped'] = COLS_TO_DROP

    # Step 3: Log-transform Netflow_Bytes
    df, skew_before, skew_after = log_transform_netflow(df)
    config['netflow_skew_before'] = skew_before
    config['netflow_skew_after'] = skew_after

    # Step 4: One-hot encode categoricals
    df = one_hot_encode(df)

    # Step 5: Create binary target
    df, normal_count, anomaly_count = create_binary_target(df)
    config['normal_count'] = normal_count
    config['anomaly_count'] = anomaly_count
    config['total_samples'] = normal_count + anomaly_count

    # Step 6: Split the data (anomaly-detection style)
    train_df, val_df, test_df = split_data(df)

    # Separate features (X) and target (y)
    feature_cols = [c for c in train_df.columns if c != 'target']
    config['feature_count'] = len(feature_cols)

    X_train = train_df[feature_cols].copy()
    X_val = val_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()
    y_test = test_df['target'].copy()

    # Step 7: Scale continuous features (fit on train only)
    X_train, X_val, X_test, scaler = scale_features(
        X_train, X_val, X_test, CONTINUOUS_COLS
    )

    # Record split sizes
    config['split_sizes'] = {
        'train': len(X_train),
        'validation': len(X_val),
        'test': len(X_test),
        'test_normal': int((y_test == 0).sum()),
        'test_anomaly': int((y_test == 1).sum())
    }

    # Step 8: Save all outputs
    print(f"\n[PREPROCESS] Saving outputs to: {output_dir}")

    # Save CSVs
    X_train.to_csv(os.path.join(output_dir, 'X_train.csv'), index=False)
    print(f"  Saved X_train.csv ({X_train.shape})")

    X_val.to_csv(os.path.join(output_dir, 'X_val.csv'), index=False)
    print(f"  Saved X_val.csv ({X_val.shape})")

    X_test.to_csv(os.path.join(output_dir, 'X_test.csv'), index=False)
    print(f"  Saved X_test.csv ({X_test.shape})")

    y_test.to_csv(os.path.join(output_dir, 'y_test.csv'), index=False)
    print(f"  Saved y_test.csv ({y_test.shape})")

    # Save the fitted scaler
    scaler_path = os.path.join(output_dir, 'scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"  Saved scaler.pkl")

    # Save feature names
    feature_names = list(X_train.columns)
    feature_names_path = os.path.join(output_dir, 'feature_names.json')
    with open(feature_names_path, 'w') as f:
        json.dump(feature_names, f, indent=2)
    print(f"  Saved feature_names.json ({len(feature_names)} features)")

    # Save preprocessing config
    config['feature_names'] = feature_names
    config['columns_after_encoding'] = list(X_train.columns)
    config['scaling_method'] = 'MinMaxScaler'
    config['log_transform'] = 'Netflow_Bytes (np.log1p)'
    config['encoding_method'] = 'pd.get_dummies(drop_first=True)'
    config['random_state'] = RANDOM_STATE

    config_path = os.path.join(output_dir, 'preprocessing_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"  Saved preprocessing_config.json")

    print(f"\n[PREPROCESS] Pipeline complete! {len(feature_names)} features ready for training.\n")
    return config


if __name__ == '__main__':
    # Run standalone for testing
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, '..', 'data', 'dataset', 'final(2).csv')
    output_dir = os.path.join(script_dir, 'processed_dataset')
    run(csv_path, output_dir)
