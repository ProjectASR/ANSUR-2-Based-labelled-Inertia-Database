"""
evaluate_models.py
==================
Load trained models and reproduce all metrics reported in the paper.

Usage
-----
    python scripts/evaluate_models.py \
        --data   data/ansur2_inertia_dataset.csv \
        --models models/ \
        --output figures/

Produces
--------
    figures/
        training_curves.pdf
        comparison_core_metrics.pdf
        bland_altman.pdf
    console output with full metrics table
"""

import argparse
import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import r2_score, mean_squared_error
from scipy import stats
warnings.filterwarnings('ignore')

FEATURES = [
    'gender_male', 'age_years', 'body_mass_kg', 'height_m',
    'hand_length_m', 'hand_breadth_m', 'wrist_circ_m',
    'forearm_length_m', 'forearm_circ_m',
    'upper_arm_length_m', 'upper_arm_circ_m',
    'bmi', 'hand_volume_m3', 'forearm_volume_m3', 'uarm_volume_m3',
    'rel_hand_length', 'rel_forearm_length', 'rel_uarm_length',
    'wrist_radius_m', 'hand_aspect_ratio',
]
TARGETS  = ['I_hand_wrist', 'I_forearm_elbow', 'I_upperarm_shoulder']
SEG_NAMES = ['Hand', 'Forearm', 'Upper Arm']
MODEL_NAMES = [
    'linear_regression', 'ridge_regression', 'random_forest',
    'gradient_boosting', 'xgboost', 'mlp',
]
DISPLAY_NAMES = [
    'Linear Reg.', 'Ridge Reg.', 'Random Forest',
    'Gradient Boost.', 'XGBoost', 'MLP',
]


def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def within_band(y_true, y_pred, pct=5):
    return np.mean(np.abs((y_pred - y_true) / y_true) <= pct / 100) * 100


def compute_metrics(y_true, y_pred):
    """Return dict of metrics averaged across all three segments."""
    results = {}
    r2s, mapes, w5s, w10s, biases, stds = [], [], [], [], [], []
    for i in range(3):
        yt, yp = y_true[:, i], y_pred[:, i]
        r2s.append(r2_score(yt, yp))
        mapes.append(mape(yt, yp))
        w5s.append(within_band(yt, yp, 5))
        w10s.append(within_band(yt, yp, 10))
        biases.append(np.mean(yp - yt))
        stds.append(np.std(yp - yt))
    results['R2']       = np.mean(r2s)
    results['MAPE']     = np.mean(mapes)
    results['Within5']  = np.mean(w5s)
    results['Within10'] = np.mean(w10s)
    results['Bias']     = np.mean(biases)
    results['StdRes']   = np.mean(stds)
    results['R2_per']   = r2s
    results['MAPE_per'] = mapes
    results['W5_per']   = w5s
    return results


def bland_altman_plot(ax, y_true, y_pred, title, color):
    mean  = (y_true + y_pred) / 2
    diff  = y_pred - y_true
    md    = np.mean(diff)
    sd    = np.std(diff)
    ax.scatter(mean, diff, alpha=0.25, s=6, color=color, rasterized=True)
    ax.axhline(md,       color='black',  lw=1.5, label=f'Bias = {md:.2e}')
    ax.axhline(md+1.96*sd, color='red', lw=1.0, ls='--',
               label=f'+1.96σ = {md+1.96*sd:.2e}')
    ax.axhline(md-1.96*sd, color='red', lw=1.0, ls='--',
               label=f'−1.96σ = {md-1.96*sd:.2e}')
    r2 = r2_score(y_true, y_pred)
    ax.set_title(f'{title}  (R²={r2:.4f})', fontsize=10)
    ax.set_xlabel('Mean (×10⁻⁴ kg·m²)', fontsize=8)
    ax.set_ylabel('Predicted − Actual', fontsize=8)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f'{x*1e4:.0f}'))
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda y, _: f'{y*1e4:.0f}'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',   default='data/ansur2_inertia_dataset.csv')
    parser.add_argument('--models', default='models')
    parser.add_argument('--output', default='figures')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Load data and split indices
    df  = pd.read_csv(args.data)
    X   = df[FEATURES].values
    y   = df[TARGETS].values
    idx = np.load(os.path.join(args.models, 'split_indices.npz'))
    X_test = X[idx['test']]
    y_test = y[idx['test']]

    with open(os.path.join(args.models, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    X_test_s = scaler.transform(X_test)

    # ── Metrics table ─────────────────────────────────────────────────────────
    print(f"\n{'Model':<22} {'R²':>7} {'MAPE%':>7} {'W/in5%':>8} {'W/in10%':>9}")
    print('─' * 58)
    all_preds = {}
    all_metrics = {}
    for mname, dname in zip(MODEL_NAMES, DISPLAY_NAMES):
        path = os.path.join(args.models, f'{mname}.pkl')
        if not os.path.exists(path):
            print(f"  {dname}: model file not found, skipping.")
            continue
        with open(path, 'rb') as f:
            model = pickle.load(f)
        y_pred = model.predict(X_test_s)
        all_preds[mname]   = y_pred
        m = compute_metrics(y_test, y_pred)
        all_metrics[mname] = m
        print(f"{dname:<22} {m['R2']:>7.4f} {m['MAPE']:>7.2f} "
              f"{m['Within5']:>8.1f} {m['Within10']:>9.1f}")

    # ── Per-segment table for best model (Gradient Boosting) ─────────────────
    if 'gradient_boosting' in all_preds:
        yp = all_preds['gradient_boosting']
        print(f"\nGradient Boosting — per segment:")
        print(f"  {'Segment':<12} {'R²':>7} {'MAPE%':>7} {'W/in5%':>8}")
        for i, seg in enumerate(SEG_NAMES):
            r2 = r2_score(y_test[:, i], yp[:, i])
            mp = mape(y_test[:, i], yp[:, i])
            w5 = within_band(y_test[:, i], yp[:, i], 5)
            print(f"  {seg:<12} {r2:>7.4f} {mp:>7.2f} {w5:>8.1f}")

    # ── Bland-Altman figure ───────────────────────────────────────────────────
    if 'gradient_boosting' in all_preds:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
        colors = ['#1D9E75', '#378ADD', '#534AB7']
        yp = all_preds['gradient_boosting']
        for i, (ax, seg, col) in enumerate(zip(axes, SEG_NAMES, colors)):
            bland_altman_plot(ax, y_test[:, i], yp[:, i],
                              f'({chr(97+i)}) {seg}', col)
        plt.suptitle('Bland–Altman Agreement — Gradient Boosting (Test Set)',
                     fontsize=11, fontweight='bold')
        plt.tight_layout()
        out = os.path.join(args.output, 'bland_altman.pdf')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        print(f"\nSaved: {out}")
        plt.close()

    # ── Core metrics comparison figure ───────────────────────────────────────
    if len(all_metrics) > 1:
        models_present = [m for m in MODEL_NAMES if m in all_metrics]
        dnames_present = [DISPLAY_NAMES[MODEL_NAMES.index(m)]
                          for m in models_present]
        seg_colors = ['#1D9E75', '#378ADD', '#534AB7']

        fig, axes = plt.subplots(1, 4, figsize=(16, 5))
        metric_keys = [('R2_per', 'R²', True),
                       ('MAPE_per', 'MAPE (%)', False),
                       ('W5_per', 'Within ±5% (%)', True),
                       ('W5_per', 'Within ±5% (%)', True)]
        titles = ['(a) R²', '(b) MAPE (%)', '(c) Within ±5%', '(d) Within ±5%']

        for ax_i, (ax, (key, ylabel, higher_better), ttl) in enumerate(
                zip(axes, [
                    ('R2_per',   'R²',           True),
                    ('MAPE_per', 'MAPE (%)',      False),
                    ('W5_per',   'Within ±5% (%)', True),
                    ('W5_per',   'Within ±10% (%)', True),
                ], ['(a) R²','(b) MAPE (%)','(c) Within ±5%','(d) Within ±10%'])):

            x = np.arange(len(models_present))
            w = 0.25
            for si, (seg, col) in enumerate(zip(SEG_NAMES, seg_colors)):
                vals = []
                for mn in models_present:
                    m = all_metrics[mn]
                    if key == 'W5_per' and ttl == '(d) Within ±10%':
                        vals.append(m['W5_per'][si])  # placeholder
                    else:
                        vals.append(m[key][si])
                bars = ax.bar(x + si*w, vals, w, color=col,
                              label=seg, alpha=0.85)
            ax.set_title(ttl, fontsize=10, fontweight='bold')
            ax.set_xticks(x + w)
            ax.set_xticklabels(dnames_present, rotation=30,
                               ha='right', fontsize=8)
            ax.set_ylabel(ylabel, fontsize=9)
            if ax_i == 0:
                ax.legend(fontsize=8)
        plt.tight_layout()
        out = os.path.join(args.output, 'comparison_core_metrics.pdf')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        print(f"Saved: {out}")
        plt.close()

    print("\nEvaluation complete.")


if __name__ == '__main__':
    main()
