"""
run_pipeline.py — Preprocessing Orchestrator
===============================================
Runs the full preprocessing pipeline in sequence:
1. Data inspection → HTML report
2. EDA visualizations → 8 PNG charts
3. Data preprocessing → train/val/test splits + artifacts

Usage:
    python -m dataset_preprocessing.run_pipeline
"""

import os
import sys
import time
import glob


def run_full_pipeline():
    """Execute the complete preprocessing pipeline."""

    start_time = time.time()

    # Resolve paths relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    # Find the CSV file
    csv_path = os.path.join(project_root, 'data', 'dataset', 'final(2).csv')
    if not os.path.exists(csv_path):
        # Scan for any CSV in the dataset directory
        dataset_dir = os.path.join(project_root, 'data', 'dataset')
        csvs = glob.glob(os.path.join(dataset_dir, '*.csv'))
        if csvs:
            csv_path = csvs[0]
            print(f"[PIPELINE] Using found CSV: {csv_path}")
        else:
            print(f"[PIPELINE] ERROR: No CSV found in {dataset_dir}")
            sys.exit(1)

    # Output directories
    report_dir = os.path.join(script_dir, 'reports')
    charts_dir = os.path.join(script_dir, 'reports', 'charts')
    processed_dir = os.path.join(script_dir, 'processed_dataset')

    # Create directories
    os.makedirs(report_dir, exist_ok=True)
    os.makedirs(charts_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    print("=" * 70)
    print("  RANSOMSHIELD — PREPROCESSING PIPELINE")
    print("=" * 70)
    print(f"  CSV Source: {csv_path}")
    print(f"  Reports:    {report_dir}")
    print(f"  Charts:     {charts_dir}")
    print(f"  Processed:  {processed_dir}")
    print("=" * 70)

    # -------------------------------------------------------
    # Step 1: Data Inspection
    # -------------------------------------------------------
    print("\n" + "-" * 50)
    print("  STEP 1/3: Data Inspection")
    print("-" * 50)

    from dataset_preprocessing.inspect_data import run as run_inspect
    df, stats = run_inspect(csv_path, report_dir)

    # -------------------------------------------------------
    # Step 2: EDA Visualizations
    # -------------------------------------------------------
    print("\n" + "-" * 50)
    print("  STEP 2/3: EDA Visualizations")
    print("-" * 50)

    from dataset_preprocessing.visualize_data import run as run_visualize
    chart_paths = run_visualize(df, charts_dir)

    # -------------------------------------------------------
    # Step 3: Data Preprocessing
    # -------------------------------------------------------
    print("\n" + "-" * 50)
    print("  STEP 3/3: Data Preprocessing")
    print("-" * 50)

    from dataset_preprocessing.preprocess import run as run_preprocess
    config = run_preprocess(csv_path, processed_dir)

    # -------------------------------------------------------
    # Summary
    # -------------------------------------------------------
    elapsed = time.time() - start_time

    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Time elapsed: {elapsed:.1f} seconds")
    print()
    print("  Generated outputs:")
    print(f"    HTML Report:  {os.path.join(report_dir, 'data_inspection_report.html')}")
    print(f"    Charts ({len(chart_paths)}):")
    for p in chart_paths:
        print(f"      - {os.path.basename(p)}")
    print(f"    Processed Data:")
    print(f"      - X_train.csv  ({config['split_sizes']['train']:,} rows)")
    print(f"      - X_val.csv    ({config['split_sizes']['validation']:,} rows)")
    print(f"      - X_test.csv   ({config['split_sizes']['test']:,} rows)")
    print(f"      - y_test.csv   ({config['split_sizes']['test']:,} labels)")
    print(f"      - scaler.pkl")
    print(f"      - feature_names.json  ({config['feature_count']} features)")
    print(f"      - preprocessing_config.json")
    print("=" * 70)


if __name__ == '__main__':
    run_full_pipeline()
