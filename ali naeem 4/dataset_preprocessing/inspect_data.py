"""
inspect_data.py — Data Profiling & Inspection
===============================================
Loads the UGRansome dataset, computes comprehensive statistics,
and generates an HTML report with all findings.

Output:
  - Console: prints key stats
  - HTML: reports/data_inspection_report.html
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime


def load_dataset(csv_path):
    """
    Load the raw UGRansome CSV with explicit dtypes for memory efficiency.
    Keeps the 'Protcol' typo as-is from the original dataset.
    """
    print(f"[INSPECT] Loading dataset from: {csv_path}")

    df = pd.read_csv(csv_path, dtype={
        'BTC': 'float32',
        'USD': 'float32',
        'Netflow_Bytes': 'float32'
    })

    print(f"[INSPECT] Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


def compute_stats(df):
    """
    Compute comprehensive dataset statistics including:
    - Shape, memory usage, dtypes
    - Statistical summary for numeric columns
    - Unique value counts for ALL columns
    - Missing value analysis
    - Duplicate row count
    - Label distribution (Prediction column)
    - Skewness and kurtosis for numeric columns
    - Zero-value analysis per column
    - Cardinality analysis for categorical columns
    """
    stats = {}

    # --- Basic info ---
    stats['shape'] = {'rows': df.shape[0], 'columns': df.shape[1]}
    stats['memory_mb'] = round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)
    stats['dtypes'] = {col: str(df[col].dtype) for col in df.columns}
    stats['columns'] = list(df.columns)

    # --- First/Last 5 rows ---
    stats['head'] = df.head(5).to_dict('records')
    stats['tail'] = df.tail(5).to_dict('records')

    # --- Numeric summary ---
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    stats['numeric_columns'] = numeric_cols
    stats['describe'] = df[numeric_cols].describe().to_dict()

    # --- Unique value counts ---
    stats['unique_counts'] = {col: int(df[col].nunique()) for col in df.columns}
    stats['unique_values'] = {}
    for col in df.columns:
        nunique = df[col].nunique()
        if nunique <= 20:
            # Show all values if cardinality is low
            vc = df[col].value_counts()
            stats['unique_values'][col] = {str(k): int(v) for k, v in vc.items()}
        else:
            # Show top 10 for high-cardinality columns
            vc = df[col].value_counts().head(10)
            stats['unique_values'][col] = {str(k): int(v) for k, v in vc.items()}

    # --- Missing values ---
    missing = df.isnull().sum()
    total = len(df)
    stats['missing_values'] = {
        col: {
            'count': int(missing[col]),
            'percentage': round(missing[col] / total * 100, 2)
        }
        for col in df.columns
    }

    # --- Duplicates ---
    stats['duplicate_rows'] = int(df.duplicated().sum())

    # --- Label distribution ---
    pred_vc = df['Prediction'].value_counts()
    stats['label_distribution'] = {
        str(label): {
            'count': int(count),
            'percentage': round(count / total * 100, 2)
        }
        for label, count in pred_vc.items()
    }

    # --- Skewness and Kurtosis ---
    stats['skewness'] = {col: round(float(df[col].skew()), 4) for col in numeric_cols}
    stats['kurtosis'] = {col: round(float(df[col].kurtosis()), 4) for col in numeric_cols}

    # --- Zero-value analysis ---
    stats['zero_counts'] = {
        col: {
            'count': int((df[col] == 0).sum()),
            'percentage': round((df[col] == 0).sum() / total * 100, 2)
        }
        for col in numeric_cols
    }

    # --- Cardinality analysis for categorical columns ---
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    stats['categorical_columns'] = cat_cols
    stats['cardinality'] = {
        col: {
            'unique': int(df[col].nunique()),
            'category': 'low' if df[col].nunique() <= 5 else ('medium' if df[col].nunique() <= 20 else 'high')
        }
        for col in cat_cols
    }

    return stats


def generate_html_report(stats, output_path):
    """
    Generate a self-contained HTML report with dark theme styling.
    Includes all computed statistics in formatted tables.
    """
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RansomShield — Data Inspection Report</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', system-ui, sans-serif;
            background: #0a0a1a;
            color: #e8e8f0;
            padding: 40px;
            line-height: 1.6;
        }}
        h1 {{
            font-family: 'Consolas', monospace;
            color: #4afff0;
            font-size: 2rem;
            margin-bottom: 8px;
            border-bottom: 2px solid #2a2a5a;
            padding-bottom: 12px;
        }}
        .subtitle {{
            color: #a0a0c0;
            margin-bottom: 30px;
            font-size: 0.9rem;
        }}
        h2 {{
            color: #4a9eff;
            font-size: 1.3rem;
            margin: 30px 0 15px 0;
            padding-left: 10px;
            border-left: 3px solid #4a9eff;
        }}
        h3 {{
            color: #9a4aff;
            font-size: 1.1rem;
            margin: 20px 0 10px 0;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
            font-size: 0.9rem;
        }}
        th {{
            background: #1a1a3e;
            color: #4a9eff;
            padding: 10px 14px;
            text-align: left;
            border-bottom: 2px solid #4a4ae0;
            font-family: 'Consolas', monospace;
        }}
        td {{
            padding: 8px 14px;
            border-bottom: 1px solid #2a2a4a;
            font-family: 'Consolas', monospace;
            font-size: 0.85rem;
        }}
        tr:hover td {{ background: #161632; }}
        .highlight {{ color: #ff4a6a; font-weight: bold; }}
        .good {{ color: #4aff9a; }}
        .warn {{ color: #ffa04a; }}
        .stat-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }}
        .stat-card {{
            background: #161632;
            border: 1px solid #2a2a5a;
            border-radius: 8px;
            padding: 20px;
            text-align: center;
        }}
        .stat-value {{
            font-size: 2rem;
            font-weight: 700;
            color: #4afff0;
            font-family: 'Consolas', monospace;
        }}
        .stat-label {{
            color: #a0a0c0;
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-top: 5px;
        }}
        .badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 10px;
            font-size: 0.75rem;
            font-weight: 600;
        }}
        .badge-s {{ background: rgba(74, 255, 154, 0.15); color: #4aff9a; }}
        .badge-ss {{ background: rgba(74, 158, 255, 0.15); color: #4a9eff; }}
        .badge-a {{ background: rgba(255, 74, 106, 0.15); color: #ff4a6a; }}
    </style>
</head>
<body>
    <h1>RansomShield — Data Inspection Report</h1>
    <p class="subtitle">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | UGRansome Dataset Analysis</p>

    <!-- Overview Cards -->
    <h2>Dataset Overview</h2>
    <div class="stat-grid">
        <div class="stat-card">
            <div class="stat-value">{stats['shape']['rows']:,}</div>
            <div class="stat-label">Total Rows</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{stats['shape']['columns']}</div>
            <div class="stat-label">Columns</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{stats['memory_mb']} MB</div>
            <div class="stat-label">Memory Usage</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{stats['duplicate_rows']:,}</div>
            <div class="stat-label">Duplicate Rows</div>
        </div>
    </div>

    <!-- Column Types -->
    <h2>Column Data Types</h2>
    <table>
        <tr><th>Column</th><th>Data Type</th><th>Unique Values</th><th>Missing</th></tr>
"""

    for col in stats['columns']:
        missing_count = stats['missing_values'][col]['count']
        missing_pct = stats['missing_values'][col]['percentage']
        missing_cls = 'good' if missing_count == 0 else 'highlight'
        html += f"""        <tr>
            <td>{col}</td>
            <td>{stats['dtypes'][col]}</td>
            <td>{stats['unique_counts'][col]:,}</td>
            <td class="{missing_cls}">{missing_count} ({missing_pct}%)</td>
        </tr>\n"""

    html += """    </table>

    <!-- Label Distribution -->
    <h2>Label Distribution (Prediction)</h2>
    <table>
        <tr><th>Label</th><th>Description</th><th>Count</th><th>Percentage</th></tr>
"""

    label_descriptions = {
        'S': 'Signature (Normal)',
        'SS': 'Super Signature (Normal)',
        'A': 'Anomaly (Ransomware)'
    }
    badge_cls = {'S': 'badge-s', 'SS': 'badge-ss', 'A': 'badge-a'}

    for label, info in stats['label_distribution'].items():
        desc = label_descriptions.get(label, 'Unknown')
        bcls = badge_cls.get(label, '')
        html += f"""        <tr>
            <td><span class="badge {bcls}">{label}</span></td>
            <td>{desc}</td>
            <td>{info['count']:,}</td>
            <td>{info['percentage']}%</td>
        </tr>\n"""

    html += """    </table>

    <!-- Numeric Statistics -->
    <h2>Numeric Column Statistics</h2>
    <table>
        <tr><th>Column</th><th>Mean</th><th>Std</th><th>Min</th><th>25%</th><th>50%</th><th>75%</th><th>Max</th></tr>
"""

    for col in stats['numeric_columns']:
        d = stats['describe'][col]
        html += f"""        <tr>
            <td>{col}</td>
            <td>{d.get('mean', 0):.2f}</td>
            <td>{d.get('std', 0):.2f}</td>
            <td>{d.get('min', 0):.2f}</td>
            <td>{d.get('25%', 0):.2f}</td>
            <td>{d.get('50%', 0):.2f}</td>
            <td>{d.get('75%', 0):.2f}</td>
            <td>{d.get('max', 0):.2f}</td>
        </tr>\n"""

    html += """    </table>

    <!-- Skewness & Kurtosis -->
    <h2>Skewness & Kurtosis</h2>
    <p style="color: #a0a0c0; margin-bottom: 10px;">
        High skewness indicates asymmetric distribution. Netflow_Bytes is typically highly right-skewed.
    </p>
    <table>
        <tr><th>Column</th><th>Skewness</th><th>Kurtosis</th><th>Status</th></tr>
"""

    for col in stats['numeric_columns']:
        skew = stats['skewness'][col]
        kurt = stats['kurtosis'][col]
        status_cls = 'highlight' if abs(skew) > 2 else ('warn' if abs(skew) > 1 else 'good')
        status_text = 'HIGH SKEW' if abs(skew) > 2 else ('Moderate' if abs(skew) > 1 else 'OK')
        html += f"""        <tr>
            <td>{col}</td>
            <td class="{status_cls}">{skew}</td>
            <td>{kurt}</td>
            <td class="{status_cls}">{status_text}</td>
        </tr>\n"""

    html += """    </table>

    <!-- Zero-Value Analysis -->
    <h2>Zero-Value Analysis (Numeric Columns)</h2>
    <table>
        <tr><th>Column</th><th>Zero Count</th><th>Percentage</th></tr>
"""

    for col in stats['numeric_columns']:
        zc = stats['zero_counts'][col]
        html += f"""        <tr>
            <td>{col}</td>
            <td>{zc['count']:,}</td>
            <td>{zc['percentage']}%</td>
        </tr>\n"""

    html += """    </table>

    <!-- Categorical Cardinality -->
    <h2>Categorical Column Cardinality</h2>
    <table>
        <tr><th>Column</th><th>Unique Values</th><th>Cardinality</th></tr>
"""

    for col in stats['categorical_columns']:
        card = stats['cardinality'][col]
        html += f"""        <tr>
            <td>{col}</td>
            <td>{card['unique']}</td>
            <td>{card['category'].upper()}</td>
        </tr>\n"""

    html += """    </table>

    <!-- Unique Values for Low-Cardinality Columns -->
    <h2>Value Distributions (Low-Cardinality Columns)</h2>
"""

    for col, values in stats['unique_values'].items():
        if len(values) <= 20:
            html += f"""    <h3>{col}</h3>
    <table>
        <tr><th>Value</th><th>Count</th></tr>\n"""
            for val, count in values.items():
                html += f"""        <tr><td>{val}</td><td>{count:,}</td></tr>\n"""
            html += """    </table>\n"""

    html += """
    <!-- First 5 Rows -->
    <h2>Sample Data (First 5 Rows)</h2>
    <div style="overflow-x: auto;">
    <table>
        <tr>"""

    for col in stats['columns']:
        html += f"<th>{col}</th>"
    html += "</tr>\n"

    for row in stats['head']:
        html += "        <tr>"
        for col in stats['columns']:
            html += f"<td>{row.get(col, '')}</td>"
        html += "</tr>\n"

    html += """    </table>
    </div>

    <p style="color: #6a6a8a; margin-top: 40px; text-align: center; font-size: 0.8rem;">
        RansomShield Data Inspection Report | UGRansome Dataset
    </p>
</body>
</html>"""

    # Write the HTML report
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    print(f"[INSPECT] HTML report saved: {output_path}")


def run(csv_path, report_dir):
    """
    Main entry point for data inspection.

    Args:
        csv_path: Path to the raw CSV file
        report_dir: Directory to save the HTML report

    Returns:
        Tuple of (DataFrame, stats dict)
    """
    # Load the data
    df = load_dataset(csv_path)

    # Compute all statistics
    print("[INSPECT] Computing statistics...")
    stats = compute_stats(df)

    # Print key findings to console
    print("\n" + "=" * 60)
    print("  DATA INSPECTION SUMMARY")
    print("=" * 60)
    print(f"  Shape:           {stats['shape']['rows']:,} rows x {stats['shape']['columns']} columns")
    print(f"  Memory:          {stats['memory_mb']} MB")
    print(f"  Duplicates:      {stats['duplicate_rows']:,}")
    print(f"  Missing Values:  {sum(v['count'] for v in stats['missing_values'].values())}")
    print()
    print("  Label Distribution:")
    for label, info in stats['label_distribution'].items():
        print(f"    {label:4s} ->{info['count']:>8,}  ({info['percentage']}%)")
    print()
    print("  Skewness (numeric):")
    for col, skew in stats['skewness'].items():
        flag = " << HIGH!" if abs(skew) > 2 else ""
        print(f"    {col:20s} ->{skew:>8.4f}{flag}")
    print("=" * 60 + "\n")

    # Generate HTML report
    report_path = os.path.join(report_dir, 'data_inspection_report.html')
    generate_html_report(stats, report_path)

    return df, stats


if __name__ == '__main__':
    # Run standalone for testing
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, '..', 'data', 'dataset', 'final(2).csv')
    report_dir = os.path.join(script_dir, 'reports')
    run(csv_path, report_dir)
