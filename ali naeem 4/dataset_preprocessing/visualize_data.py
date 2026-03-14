"""
visualize_data.py — EDA Visualizations
========================================
Generates 8 exploratory data analysis charts using matplotlib/seaborn
with a dark cybersecurity-inspired theme. All charts saved as PNGs.

Output: reports/charts/*.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving PNGs
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as scipy_stats


# ============================================================
# Dark theme configuration
# ============================================================
DARK_THEME = {
    'figure.facecolor': '#0a0a1a',
    'axes.facecolor': '#12122a',
    'text.color': '#e0e0e0',
    'axes.labelcolor': '#e0e0e0',
    'xtick.color': '#a0a0c0',
    'ytick.color': '#a0a0c0',
    'axes.edgecolor': '#2a2a5a',
    'grid.color': '#1a1a3e',
    'grid.alpha': 0.5,
    'legend.facecolor': '#12122a',
    'legend.edgecolor': '#2a2a5a',
    'figure.dpi': 150,
}

# Neon accent colors for cybersecurity aesthetic
COLORS = {
    'S': '#4aff9a',     # Green for Normal (Signature)
    'SS': '#4a9eff',    # Blue for Normal (Super Signature)
    'A': '#ff4a6a',     # Red for Anomaly
}
PALETTE = ['#4a9eff', '#ff4a6a', '#4aff9a', '#9a4aff', '#ffa04a',
           '#4afff0', '#ff9a4a', '#9aff4a', '#ff4aff', '#4affff']


def setup_dark_theme():
    """Apply the dark cybersecurity theme to matplotlib."""
    plt.style.use('dark_background')
    plt.rcParams.update(DARK_THEME)
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.linestyle'] = '--'


# ============================================================
# Chart 1: Class Distribution
# ============================================================
def chart_class_distribution(df, output_path):
    """Bar chart of Prediction value counts with percentage annotations."""
    setup_dark_theme()
    fig, ax = plt.subplots(figsize=(8, 5))

    counts = df['Prediction'].value_counts()
    total = len(df)
    labels = counts.index.tolist()
    values = counts.values
    colors = [COLORS.get(l, '#4a9eff') for l in labels]

    bars = ax.bar(labels, values, color=colors, edgecolor='#2a2a5a', linewidth=1.5, width=0.5)

    # Add percentage annotations on top of each bar
    for bar, val in zip(bars, values):
        pct = val / total * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + total * 0.01,
                f'{val:,}\n({pct:.1f}%)', ha='center', va='bottom',
                fontsize=11, fontweight='bold', color='#e0e0e0')

    ax.set_title('Class Distribution (Prediction Labels)', fontsize=14, fontweight='bold', color='#4afff0')
    ax.set_xlabel('Prediction Class', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)

    # Add descriptions
    label_desc = {'S': 'Signature\n(Normal)', 'SS': 'Super Signature\n(Normal)', 'A': 'Anomaly\n(Ransomware)'}
    ax.set_xticklabels([f"{l}\n{label_desc.get(l, '')}" for l in labels], fontsize=10)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [CHART] Saved: {os.path.basename(output_path)}")


# ============================================================
# Chart 2: Netflow_Bytes Before/After Log Transform
# ============================================================
def chart_netflow_log_transform(df, output_path):
    """Side-by-side histograms showing distribution before and after np.log1p."""
    setup_dark_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    original = df['Netflow_Bytes'].dropna()
    transformed = np.log1p(original)

    skew_before = float(original.skew())
    skew_after = float(transformed.skew())

    # Before log transform
    ax1.hist(original, bins=80, color='#ff4a6a', alpha=0.8, edgecolor='#2a2a5a')
    ax1.set_title('Netflow_Bytes — Original', fontsize=12, fontweight='bold', color='#ff4a6a')
    ax1.set_xlabel('Value', fontsize=10)
    ax1.set_ylabel('Frequency', fontsize=10)
    ax1.text(0.95, 0.95, f'Skewness: {skew_before:.4f}',
             transform=ax1.transAxes, ha='right', va='top',
             fontsize=11, color='#ffa04a', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a1a3e', edgecolor='#ffa04a'))

    # After log transform
    ax2.hist(transformed, bins=80, color='#4aff9a', alpha=0.8, edgecolor='#2a2a5a')
    ax2.set_title('Netflow_Bytes — After log1p()', fontsize=12, fontweight='bold', color='#4aff9a')
    ax2.set_xlabel('log1p(Value)', fontsize=10)
    ax2.set_ylabel('Frequency', fontsize=10)
    ax2.text(0.95, 0.95, f'Skewness: {skew_after:.4f}',
             transform=ax2.transAxes, ha='right', va='top',
             fontsize=11, color='#4aff9a', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a1a3e', edgecolor='#4aff9a'))

    fig.suptitle('Netflow_Bytes: Effect of Log Transform on Skewness',
                 fontsize=14, fontweight='bold', color='#4afff0', y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [CHART] Saved: {os.path.basename(output_path)}")


# ============================================================
# Chart 3: Correlation Heatmap
# ============================================================
def chart_correlation_heatmap(df, output_path):
    """Triangular correlation heatmap of all numeric features."""
    setup_dark_theme()
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    # Create triangular mask
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(10, 8))

    cmap = sns.diverging_palette(250, 10, as_cmap=True)
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap=cmap,
                center=0, square=True, linewidths=0.5, linecolor='#2a2a5a',
                cbar_kws={'shrink': 0.8, 'label': 'Correlation'},
                ax=ax, annot_kws={'size': 9, 'color': '#e0e0e0'})

    ax.set_title('Correlation Heatmap (Numeric Features)',
                 fontsize=14, fontweight='bold', color='#4afff0', pad=15)
    ax.tick_params(axis='x', rotation=45)
    ax.tick_params(axis='y', rotation=0)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [CHART] Saved: {os.path.basename(output_path)}")


# ============================================================
# Chart 4: BTC & USD Distributions
# ============================================================
def chart_btc_usd_distribution(df, output_path):
    """Side-by-side histograms with KDE for BTC and USD distributions."""
    setup_dark_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # BTC distribution
    ax1.hist(df['BTC'].dropna(), bins=60, color='#ffa04a', alpha=0.7, edgecolor='#2a2a5a', density=True)
    try:
        sns.kdeplot(data=df['BTC'].dropna(), ax=ax1, color='#ffcc00', linewidth=2)
    except Exception:
        pass
    ax1.set_title('BTC Distribution', fontsize=12, fontweight='bold', color='#ffa04a')
    ax1.set_xlabel('BTC Value', fontsize=10)
    ax1.set_ylabel('Density', fontsize=10)

    # USD distribution
    ax2.hist(df['USD'].dropna(), bins=60, color='#4aff9a', alpha=0.7, edgecolor='#2a2a5a', density=True)
    try:
        sns.kdeplot(data=df['USD'].dropna(), ax=ax2, color='#00ff88', linewidth=2)
    except Exception:
        pass
    ax2.set_title('USD Distribution', fontsize=12, fontweight='bold', color='#4aff9a')
    ax2.set_xlabel('USD Value', fontsize=10)
    ax2.set_ylabel('Density', fontsize=10)

    fig.suptitle('Financial Feature Distributions (BTC & USD)',
                 fontsize=14, fontweight='bold', color='#4afff0', y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [CHART] Saved: {os.path.basename(output_path)}")


# ============================================================
# Chart 5: Protocol & Flag Counts
# ============================================================
def chart_protocol_flag_counts(df, output_path):
    """Horizontal bar charts for Protcol and Flag categorical columns."""
    setup_dark_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Protocol distribution
    prot_counts = df['Protcol'].value_counts()
    bars1 = ax1.barh(prot_counts.index, prot_counts.values,
                     color=PALETTE[:len(prot_counts)], edgecolor='#2a2a5a', height=0.5)
    ax1.set_title('Protocol Distribution', fontsize=12, fontweight='bold', color='#4a9eff')
    ax1.set_xlabel('Count', fontsize=10)
    for bar, val in zip(bars1, prot_counts.values):
        ax1.text(val + max(prot_counts.values) * 0.01, bar.get_y() + bar.get_height() / 2,
                 f'{val:,}', va='center', fontsize=10, color='#e0e0e0')

    # Flag distribution
    flag_counts = df['Flag'].value_counts()
    bars2 = ax2.barh(flag_counts.index, flag_counts.values,
                     color=PALETTE[:len(flag_counts)], edgecolor='#2a2a5a', height=0.6)
    ax2.set_title('Flag Distribution', fontsize=12, fontweight='bold', color='#9a4aff')
    ax2.set_xlabel('Count', fontsize=10)
    for bar, val in zip(bars2, flag_counts.values):
        ax2.text(val + max(flag_counts.values) * 0.01, bar.get_y() + bar.get_height() / 2,
                 f'{val:,}', va='center', fontsize=10, color='#e0e0e0')

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [CHART] Saved: {os.path.basename(output_path)}")


# ============================================================
# Chart 6: Feature Boxplots by Prediction Label
# ============================================================
def chart_feature_boxplots(df, output_path):
    """Boxplots of numeric features grouped by Prediction label."""
    setup_dark_theme()

    # Select numeric columns and scale them for comparable boxplots
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Normalize each column to 0-1 range for visualization
    df_norm = df[numeric_cols].copy()
    for col in numeric_cols:
        col_min = df_norm[col].min()
        col_max = df_norm[col].max()
        if col_max > col_min:
            df_norm[col] = (df_norm[col] - col_min) / (col_max - col_min)
    df_norm['Prediction'] = df['Prediction'].values

    # Melt for seaborn
    melted = df_norm.melt(id_vars='Prediction', var_name='Feature', value_name='Scaled Value')

    fig, ax = plt.subplots(figsize=(14, 7))
    palette = {'S': '#4aff9a', 'SS': '#4a9eff', 'A': '#ff4a6a'}

    sns.boxplot(data=melted, x='Feature', y='Scaled Value', hue='Prediction',
                palette=palette, ax=ax, fliersize=2, linewidth=0.8)

    ax.set_title('Feature Distributions by Prediction Class (Min-Max Scaled)',
                 fontsize=14, fontweight='bold', color='#4afff0')
    ax.set_xlabel('Feature', fontsize=11)
    ax.set_ylabel('Scaled Value (0-1)', fontsize=11)
    ax.tick_params(axis='x', rotation=45)
    ax.legend(title='Prediction', loc='upper right')

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [CHART] Saved: {os.path.basename(output_path)}")


# ============================================================
# Chart 7: Pairplot Sample
# ============================================================
def chart_pairplot(df, output_path):
    """Pairplot of selected features colored by Prediction (5000 row sample)."""
    setup_dark_theme()

    # Sample for speed
    sample_size = min(5000, len(df))
    df_sample = df.sample(n=sample_size, random_state=42)

    cols = ['BTC', 'USD', 'Netflow_Bytes', 'Clusters', 'Port', 'Prediction']
    # Make sure all columns exist
    cols = [c for c in cols if c in df_sample.columns]

    palette = {'S': '#4aff9a', 'SS': '#4a9eff', 'A': '#ff4a6a'}

    g = sns.pairplot(df_sample[cols], hue='Prediction', palette=palette,
                     diag_kind='kde', plot_kws={'alpha': 0.4, 's': 10},
                     diag_kws={'linewidth': 2})

    g.figure.suptitle('Pairplot of Key Features (5000 Sample)',
                      fontsize=14, fontweight='bold', color='#4afff0', y=1.02)

    # Style the pairplot with dark theme
    for ax_row in g.axes:
        for ax in ax_row:
            ax.set_facecolor('#12122a')
            ax.tick_params(colors='#a0a0c0')

    g.figure.set_facecolor('#0a0a1a')

    g.savefig(output_path, bbox_inches='tight', facecolor='#0a0a1a')
    plt.close(g.figure)
    print(f"  [CHART] Saved: {os.path.basename(output_path)}")


# ============================================================
# Chart 8: Skewness Comparison Before/After Preprocessing
# ============================================================
def chart_skewness_comparison(df, output_path):
    """Grouped bar chart showing skewness before and after preprocessing."""
    setup_dark_theme()
    fig, ax = plt.subplots(figsize=(12, 6))

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Before: raw skewness
    skew_before = {col: float(df[col].skew()) for col in numeric_cols}

    # After: apply log1p to Netflow_Bytes, MinMaxScale others
    df_processed = df[numeric_cols].copy()
    if 'Netflow_Bytes' in df_processed.columns:
        df_processed['Netflow_Bytes'] = np.log1p(df_processed['Netflow_Bytes'])
    # MinMax scale for comparison
    for col in numeric_cols:
        col_min = df_processed[col].min()
        col_max = df_processed[col].max()
        if col_max > col_min:
            df_processed[col] = (df_processed[col] - col_min) / (col_max - col_min)

    skew_after = {col: float(df_processed[col].skew()) for col in numeric_cols}

    # Plot grouped bars
    x = np.arange(len(numeric_cols))
    width = 0.35

    bars1 = ax.bar(x - width / 2, [skew_before[c] for c in numeric_cols],
                   width, label='Before', color='#ff4a6a', edgecolor='#2a2a5a', alpha=0.8)
    bars2 = ax.bar(x + width / 2, [skew_after[c] for c in numeric_cols],
                   width, label='After Preprocessing', color='#4aff9a', edgecolor='#2a2a5a', alpha=0.8)

    ax.set_title('Skewness Comparison: Before vs After Preprocessing',
                 fontsize=14, fontweight='bold', color='#4afff0')
    ax.set_xlabel('Feature', fontsize=11)
    ax.set_ylabel('Skewness', fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(numeric_cols, rotation=45, ha='right')
    ax.legend()
    ax.axhline(y=0, color='#4a4ae0', linestyle='--', linewidth=0.8, alpha=0.5)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [CHART] Saved: {os.path.basename(output_path)}")


# ============================================================
# Main runner
# ============================================================
def run(df, charts_dir):
    """
    Generate all 8 EDA charts and save them to the charts directory.

    Args:
        df: Loaded pandas DataFrame
        charts_dir: Output directory for PNG files

    Returns:
        List of saved file paths
    """
    os.makedirs(charts_dir, exist_ok=True)
    print(f"\n[VISUALIZE] Generating 8 EDA charts in: {charts_dir}")

    saved = []

    # Chart 1: Class Distribution
    path = os.path.join(charts_dir, 'class_distribution.png')
    chart_class_distribution(df, path)
    saved.append(path)

    # Chart 2: Netflow_Bytes log transform
    path = os.path.join(charts_dir, 'netflow_bytes_before_after_log.png')
    chart_netflow_log_transform(df, path)
    saved.append(path)

    # Chart 3: Correlation Heatmap
    path = os.path.join(charts_dir, 'correlation_heatmap.png')
    chart_correlation_heatmap(df, path)
    saved.append(path)

    # Chart 4: BTC & USD Distributions
    path = os.path.join(charts_dir, 'btc_usd_distribution.png')
    chart_btc_usd_distribution(df, path)
    saved.append(path)

    # Chart 5: Protocol & Flag Counts
    path = os.path.join(charts_dir, 'protocol_flag_counts.png')
    chart_protocol_flag_counts(df, path)
    saved.append(path)

    # Chart 6: Feature Boxplots
    path = os.path.join(charts_dir, 'feature_boxplots.png')
    chart_feature_boxplots(df, path)
    saved.append(path)

    # Chart 7: Pairplot
    path = os.path.join(charts_dir, 'pairplot_sample.png')
    chart_pairplot(df, path)
    saved.append(path)

    # Chart 8: Skewness Comparison
    path = os.path.join(charts_dir, 'skewness_comparison.png')
    chart_skewness_comparison(df, path)
    saved.append(path)

    print(f"[VISUALIZE] All 8 charts generated successfully!\n")
    return saved


if __name__ == '__main__':
    # Run standalone for testing
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, '..', 'data', 'dataset', 'final(2).csv')
    charts_dir = os.path.join(script_dir, 'reports', 'charts')

    df = pd.read_csv(csv_path, dtype={
        'BTC': 'float32', 'USD': 'float32', 'Netflow_Bytes': 'float32'
    })
    run(df, charts_dir)
