'''
    Plotting script for adaptive sweep results (ESKF vs fixed-TAC vs adaptive-TAC).

    Reads sweep_summary.json and .npz files produced by main_adaptive.py.
    Generates per-dataset and cross-dataset combined figures.

    Per-dataset plots:
        heatmap_rms.pdf, heatmap_improvement.pdf, heatmap_nees.pdf
        bar_rms.pdf, trajectory_3d.pdf
        ate_cdf.pdf, rpe_curve.pdf
        nees_baseline.pdf, nees_best_tac.pdf, nees_adaptive.pdf
        nis_baseline.pdf, nis_best_tac.pdf, nis_adaptive.pdf
        theta_trajectory.pdf, adaptive_diagnostics.pdf
        per_config/tac/  (position & error time-series per TAC config)

    Combined plots (cross-dataset within a constellation):
        ate_rmse_bar.pdf, ate_cdf_overlay.pdf, rpe_curve_avg.pdf
        nees_summary_bar.pdf, nis_summary_bar.pdf
        avg_heatmap_rms.pdf, avg_heatmap_improvement.pdf, avg_heatmap_nees.pdf
        bar_rms_all_datasets.pdf, improvement_pct_all.pdf, boxplot_rms_all.pdf

    Usage:
        python plot_adaptive.py                                # defaults
        python plot_adaptive.py --results_dir results/adaptive_sweep
        python plot_adaptive.py --consts 3 --save_only
        python plot_adaptive.py --no_per_config
'''
#!/usr/bin/env python3
import argparse
import os
import sys
import json
import csv as csv_mod
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.patches import Rectangle, Patch
from collections import OrderedDict

# Import evaluation utilities (ATE, RPE, NEES, NIS computation)
cwd = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, cwd)
from dr_eval_util import (
    compute_ate, compute_rpe, compute_nees, compute_nis,
    Statistics, load_npz_data, evaluate_run,
)

# ---------- Publication-quality defaults ---------- #
plt.rcParams.update({
    'figure.facecolor': 'white',
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'cm',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'axes.linewidth': 0.6,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.major.size': 3,
    'ytick.major.size': 3,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.03,
    'text.usetex': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.4,
})

SINGLE_COL_W = 3.5
DOUBLE_COL_W = 7.16

PROJECT_ROOT = os.path.abspath(os.path.join(cwd, '..', '..'))
DEFAULT_RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results', 'adaptive_sweep')

# ---------- Colorblind-safe color scheme ---------- #
COLOR_ESKF = '#4878CF'
COLOR_TAC = '#2ca02c'
COLOR_ADAPTIVE = '#d62728'
COLOR_GT = '#333333'

STYLE_ESKF = dict(color=COLOR_ESKF, linestyle='-')
STYLE_TAC = dict(color=COLOR_TAC, linestyle='--')
STYLE_ADAPTIVE = dict(color=COLOR_ADAPTIVE, linestyle='-.')
STYLE_GT = dict(color=COLOR_GT, linestyle='-')

METHOD_STYLES = {
    'baseline':  dict(color=COLOR_ESKF, linestyle='-', label='ESKF'),
    'best_tac':  dict(color=COLOR_TAC, linestyle='--', label='DR-ESKF-TAC (best fixed)'),
    'adaptive':  dict(color=COLOR_ADAPTIVE, linestyle='-.', label='DR-ESKF-TAC (adaptive)'),
}

RPE_SEGMENTS = [8.0, 16.0, 24.0, 32.0]


# ============================================================
#  Helpers
# ============================================================
def _fmt_theta(val):
    import math
    exp = math.log10(val)
    if abs(exp - round(exp)) < 1e-9:
        return r'$10^{%d}$' % int(round(exp))
    return '%g' % val


def _short_ds_name(ds_name):
    return ds_name.replace('const', 'C').replace('trial', 'T').replace('tdoa', 'D')


def _get_const_name(ds_name):
    return ds_name.split('-')[0]


def _build_grid(method_dict, y_list, x_list, y_key_prefix='tw',
                x_key_prefix='tv', value_key='rms_all'):
    ny, nx = len(y_list), len(x_list)
    grid = np.full((ny, nx), np.nan)
    for i, yv in enumerate(y_list):
        for j, xv in enumerate(x_list):
            key = '%s%.0e_%s%.0e' % (y_key_prefix, yv, x_key_prefix, xv)
            if key in method_dict:
                grid[i, j] = method_dict[key][value_key]
    return grid


def _find_best_config(method_dict):
    if not method_dict:
        return None, None
    best_key = min(method_dict, key=lambda k: method_dict[k]['rms_all'])
    return best_key, method_dict[best_key]


def _compute_nees_pos_mean(data):
    pos_error = data.get('pos_error')
    Ppo = data.get('Ppo')
    if pos_error is None or Ppo is None:
        return np.nan
    if Ppo.ndim != 3 or Ppo.shape[1] < 3:
        return np.nan
    P_pos = Ppo[:, 0:3, 0:3]
    try:
        solved = np.linalg.solve(P_pos, pos_error[:, :, np.newaxis])
        nees = np.einsum('ki,ki->k', pos_error, solved.squeeze(-1))
        return float(np.mean(nees))
    except np.linalg.LinAlgError:
        return np.nan


# ============================================================
#  Data loading
# ============================================================
def load_adaptive_sweep_results(results_dir, filter_datasets=None,
                                filter_consts=None):
    '''Load sweep_summary.json and all .npz files from adaptive sweep.'''
    summary_file = os.path.join(results_dir, 'sweep_summary.json')
    with open(summary_file, 'r') as f:
        summary = json.load(f)

    if filter_consts:
        prefixes = tuple('const%d' % c for c in filter_consts)
        summary['datasets'] = [
            ds for ds in summary['datasets']
            if ds['dataset_name'].startswith(prefixes)
        ]
    if filter_datasets:
        summary['datasets'] = [
            ds for ds in summary['datasets']
            if ds['dataset_name'] in filter_datasets
        ]

    # Load npz data
    for ds in summary['datasets']:
        # Baseline
        bfile = ds['baseline']['file']
        ds['baseline']['data'] = dict(np.load(bfile, allow_pickle=True))
        ds['baseline']['nees_mean'] = _compute_nees_pos_mean(ds['baseline']['data'])

        # Fixed-theta TAC
        if 'dr_eskf_tac' not in ds:
            ds['dr_eskf_tac'] = {}
        for key, dr_info in list(ds['dr_eskf_tac'].items()):
            drfile = dr_info['file']
            if not os.path.isfile(drfile):
                print('  WARNING: missing TAC file %s, skipping' % drfile)
                del ds['dr_eskf_tac'][key]
                continue
            ds['dr_eskf_tac'][key]['data'] = dict(np.load(drfile, allow_pickle=True))
            ds['dr_eskf_tac'][key]['nees_mean'] = _compute_nees_pos_mean(
                ds['dr_eskf_tac'][key]['data'])

        # Adaptive TAC
        if 'dr_eskf_tac_adaptive' not in ds:
            ds['dr_eskf_tac_adaptive'] = {}
        adapt_info = ds['dr_eskf_tac_adaptive']
        if adapt_info and 'file' in adapt_info:
            afile = adapt_info['file']
            if os.path.isfile(afile):
                adapt_info['data'] = dict(np.load(afile, allow_pickle=True))
                adapt_info['nees_mean'] = _compute_nees_pos_mean(adapt_info['data'])
            else:
                print('  WARNING: missing adaptive file %s' % afile)

    return summary


# ============================================================
#  Heatmap drawing (TAC-only, single panel)
# ============================================================
def _draw_heatmap(ax, grid, y_list, x_list, cmap, norm=None,
                  annot_fmt='%.3f', baseline_val=None, mark_best=True,
                  x_label=r'$\theta_v$', y_label=r'$\theta_w$',
                  annot_fontsize=8.5):
    ny, nx = grid.shape
    ax.grid(False)
    im = ax.imshow(grid, cmap=cmap, norm=norm, aspect='equal',
                   interpolation='nearest', origin='lower')

    best_i, best_j = None, None
    if mark_best:
        masked = np.where(np.isnan(grid), np.inf if baseline_val is None else -np.inf, grid)
        best_flat = np.argmin(masked) if baseline_val is None else np.argmax(masked)
        best_i, best_j = divmod(best_flat, nx)

    for i in range(ny):
        for j in range(nx):
            val = grid[i, j]
            if np.isnan(val):
                continue
            rgba = im.cmap(im.norm(val))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            txt_color = 'white' if lum < 0.45 else '#222222'
            weight = 'bold' if mark_best and i == best_i and j == best_j else 'normal'
            ax.text(j, i, annot_fmt % val, ha='center', va='center',
                    fontsize=annot_fontsize, color=txt_color, fontweight=weight)

    if mark_best and best_i is not None:
        rect = Rectangle((best_j - 0.5, best_i - 0.5), 1, 1,
                          linewidth=2.0, edgecolor='#222222', facecolor='none', zorder=5)
        ax.add_patch(rect)

    ax.set_xticks(range(nx))
    ax.set_xticklabels([_fmt_theta(v) for v in x_list])
    ax.set_yticks(range(ny))
    ax.set_yticklabels([_fmt_theta(v) for v in y_list])
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


# ============================================================
#  Per-dataset: heatmaps (TAC only, with adaptive annotation)
# ============================================================
def plot_heatmaps(ds, theta_w_list, theta_v_list, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    bl_rms = ds['baseline']['rms_all']

    tac_rms = _build_grid(ds['dr_eskf_tac'], theta_w_list, theta_v_list, 'tw')
    tac_imp = (bl_rms - tac_rms) / bl_rms * 100.0

    adapt_info = ds.get('dr_eskf_tac_adaptive', {})
    adapt_rms = adapt_info.get('rms_all', np.nan)

    # --- RMS heatmap ---
    valid = tac_rms[~np.isnan(tac_rms)].ravel()
    if len(valid) > 0:
        vmin, vmax = valid.min(), valid.max()
        if not np.isnan(adapt_rms):
            vmin = min(vmin, adapt_rms)
            vmax = max(vmax, adapt_rms)
        rms_norm = Normalize(vmin=vmin, vmax=vmax)
    else:
        rms_norm = None

    nv = len(theta_v_list)
    nw = len(theta_w_list)
    cell_w, cell_h = 0.7, 0.6
    fig_w = nv * cell_w + 3.0
    fig_h = nw * cell_h + 2.5

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = _draw_heatmap(ax, tac_rms, theta_w_list, theta_v_list,
                       cmap='YlOrRd', norm=rms_norm)
    ax.set_title('DR-ESKF-TAC RMS', fontsize=10, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('RMS [m]', fontsize=9)

    suptitle = 'Baseline ESKF: %.3f m' % bl_rms
    if not np.isnan(adapt_rms):
        suptitle += '  |  Adaptive: %.3f m' % adapt_rms
    fig.suptitle(suptitle, fontsize=10, fontstyle='italic', color='#555555', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(fig_dir, 'heatmap_rms.pdf'))
    plt.close(fig)

    # --- Improvement % heatmap ---
    valid_imp = tac_imp[~np.isnan(tac_imp)].ravel()
    adapt_imp = (bl_rms - adapt_rms) / bl_rms * 100.0 if not np.isnan(adapt_rms) else np.nan
    all_imp = np.concatenate([valid_imp, [adapt_imp]]) if not np.isnan(adapt_imp) else valid_imp
    if len(all_imp) > 0:
        imp_min, imp_max = all_imp.min(), all_imp.max()
    else:
        imp_min, imp_max = -1.0, 1.0
    pad = max(abs(imp_min), abs(imp_max)) * 0.05
    if pad < 0.1:
        pad = 0.1
    imp_norm = TwoSlopeNorm(vmin=min(imp_min - pad, -pad), vcenter=0,
                            vmax=max(imp_max + pad, pad))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = _draw_heatmap(ax, tac_imp, theta_w_list, theta_v_list,
                       cmap='RdBu', norm=imp_norm, annot_fmt='%+.1f%%',
                       baseline_val=0.0, mark_best=True)
    ax.set_title('DR-ESKF-TAC Improvement', fontsize=10, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Improvement [%]', fontsize=9)

    suptitle = 'Positive = better than ESKF'
    if not np.isnan(adapt_imp):
        suptitle += '  |  Adaptive: %+.1f%%' % adapt_imp
    fig.suptitle(suptitle, fontsize=10, fontstyle='italic', color='#555555', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(fig_dir, 'heatmap_improvement.pdf'))
    plt.close(fig)

    # --- NEES heatmap ---
    tac_nees = _build_grid(ds['dr_eskf_tac'], theta_w_list, theta_v_list, 'tw',
                           value_key='nees_mean')
    bl_nees = ds['baseline'].get('nees_mean', np.nan)
    adapt_nees = adapt_info.get('nees_mean', np.nan)

    all_nees = tac_nees[~np.isnan(tac_nees)].ravel()
    for v in [bl_nees, adapt_nees]:
        if not np.isnan(v):
            all_nees = np.append(all_nees, v)

    if len(all_nees) > 0:
        dof = 3.0
        nees_min = max(all_nees.min(), 0.1)
        nees_max = all_nees.max()
        pad_n = 0.5
        nees_norm = TwoSlopeNorm(
            vmin=min(nees_min - pad_n, dof - pad_n), vcenter=dof,
            vmax=max(nees_max + pad_n, dof + pad_n))
    else:
        nees_norm = None

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = _draw_heatmap(ax, tac_nees, theta_w_list, theta_v_list,
                       cmap='RdBu_r', norm=nees_norm, annot_fmt='%.2f',
                       mark_best=False)
    ax.set_title('DR-ESKF-TAC NEES', fontsize=10, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Mean Position NEES', fontsize=9)

    parts = ['NEES (dof=3, ideal=3.0)']
    if not np.isnan(bl_nees):
        parts.append('Baseline: %.2f' % bl_nees)
    if not np.isnan(adapt_nees):
        parts.append('Adaptive: %.2f' % adapt_nees)
    fig.suptitle(' | '.join(parts), fontsize=10, fontstyle='italic',
                 color='#555555', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(fig_dir, 'heatmap_nees.pdf'))
    plt.close(fig)


# ============================================================
#  Per-dataset: bar chart (3-method comparison)
# ============================================================
def plot_bar_rms(ds, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    ds_name = ds['dataset_name']
    bl = ds['baseline']
    best_tac_key, best_tac_info = _find_best_config(ds['dr_eskf_tac'])
    adapt_info = ds.get('dr_eskf_tac_adaptive', {})

    eskf_vals = [bl['rms_x'], bl['rms_y'], bl['rms_z'], bl['rms_all']]
    tac_vals = ([best_tac_info['rms_x'], best_tac_info['rms_y'],
                 best_tac_info['rms_z'], best_tac_info['rms_all']]
                if best_tac_info else [0] * 4)
    adapt_vals = ([adapt_info['rms_x'], adapt_info['rms_y'],
                   adapt_info['rms_z'], adapt_info['rms_all']]
                  if adapt_info and 'rms_all' in adapt_info else [0] * 4)

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    axis_labels = ['X', 'Y', 'Z', 'Overall']
    for ax_i, (ax, lbl) in enumerate(zip(axes, axis_labels)):
        x = np.array([0, 1, 2])
        vals = [eskf_vals[ax_i], tac_vals[ax_i], adapt_vals[ax_i]]
        colors = [COLOR_ESKF, COLOR_TAC, COLOR_ADAPTIVE]
        bars = ax.bar(x, vals, width=0.6, color=colors,
                      edgecolor='black', linewidth=0.5)
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.001,
                        '%.4f' % h, ha='center', va='bottom', fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(['ESKF', 'TAC\n(best)', 'TAC\n(adapt.)'], fontsize=8)
        ax.set_title('%s-axis' % lbl if ax_i < 3 else lbl)
        if ax_i == 0:
            ax.set_ylabel('RMS Error [m]')

    subtitle = ds_name
    if best_tac_info:
        subtitle += r' | TAC best: $\theta_w$=%.0e, $\theta_v$=%.0e' % (
            best_tac_info['theta_w'], best_tac_info['theta_v'])
    fig.suptitle(subtitle, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(fig_dir, 'bar_rms.pdf'))
    plt.close(fig)


# ============================================================
#  Per-dataset: 3D trajectory
# ============================================================
def plot_trajectory_3d(ds, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    ds_name = ds['dataset_name']
    bl_data = ds['baseline']['data']
    pos_vicon = bl_data['pos_vicon']
    anchor_pos = bl_data['anchor_position']

    best_tac_key, best_tac_info = _find_best_config(ds['dr_eskf_tac'])
    adapt_info = ds.get('dr_eskf_tac_adaptive', {})

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.xaxis.set_pane_color((1, 1, 1, 0))
    ax.yaxis.set_pane_color((1, 1, 1, 0))
    ax.zaxis.set_pane_color((1, 1, 1, 0))

    ax.plot(pos_vicon[:, 0], pos_vicon[:, 1], pos_vicon[:, 2],
            linewidth=2.0, alpha=0.8, label='Ground Truth', **STYLE_GT)
    ax.plot(bl_data['Xpo'][:, 0], bl_data['Xpo'][:, 1], bl_data['Xpo'][:, 2],
            linewidth=1.5, alpha=0.7, label='ESKF', **STYLE_ESKF)

    if best_tac_key:
        dr = ds['dr_eskf_tac'][best_tac_key]['data']
        ax.plot(dr['Xpo'][:, 0], dr['Xpo'][:, 1], dr['Xpo'][:, 2],
                linewidth=1.5, alpha=0.7,
                label=r'TAC ($\theta_w$=%.0e, $\theta_v$=%.0e)' %
                      (best_tac_info['theta_w'], best_tac_info['theta_v']),
                **STYLE_TAC)

    if 'data' in adapt_info:
        ad = adapt_info['data']
        ax.plot(ad['Xpo'][:, 0], ad['Xpo'][:, 1], ad['Xpo'][:, 2],
                linewidth=1.5, alpha=0.7, label='TAC (adaptive)', **STYLE_ADAPTIVE)

    ax.scatter(anchor_pos[:, 0], anchor_pos[:, 1], anchor_pos[:, 2],
               color='teal', s=80, alpha=0.6, label='Anchors', edgecolors='black')
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.legend(loc='upper left', fontsize=8)
    ax.set_title('3D Trajectory — %s' % ds_name, fontsize=12)
    ax.view_init(24, -58)
    ax.set_box_aspect((1, 1, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'trajectory_3d.pdf'))
    plt.close(fig)


# ============================================================
#  Per-dataset: per-config time-series (TAC only)
# ============================================================
def plot_per_config(ds, fig_dir):
    ds_name = ds['dataset_name']
    bl = ds['baseline']['data']
    t_bl = bl['t']
    Xpo_bl = bl['Xpo']
    t_vicon = bl['t_vicon']
    pos_vicon = bl['pos_vicon']

    tac_dir = os.path.join(fig_dir, 'tac')
    os.makedirs(tac_dir, exist_ok=True)

    for key, dr_info in ds['dr_eskf_tac'].items():
        dr = dr_info['data']
        t_dr = dr['t']
        Xpo_dr = dr['Xpo']
        param_label = r'$\theta_w$=%.0e, $\theta_v$=%.0e' % (
            dr_info['theta_w'], dr_info['theta_v'])

        # Position
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        for i, (ax, lbl) in enumerate(zip(axes, ['X', 'Y', 'Z'])):
            ax.plot(t_vicon, pos_vicon[:, i], linewidth=1.5, alpha=0.8,
                    label='Ground Truth', **STYLE_GT)
            ax.plot(t_bl, Xpo_bl[:, i], linewidth=1.5, alpha=0.8,
                    label='ESKF', **STYLE_ESKF)
            ax.plot(t_dr, Xpo_dr[:, i], linewidth=1.5, alpha=0.8,
                    label='TAC (%s)' % param_label, **STYLE_TAC)
            ax.set_ylabel('%s [m]' % lbl)
            if i == 0:
                ax.legend(loc='upper right', fontsize=8)
        axes[-1].set_xlabel('Time [s]')
        fig.suptitle('Position: %s' % ds_name, fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(os.path.join(tac_dir, '%s_pos.pdf' % key))
        plt.close(fig)

        # Error
        err_bl = bl['pos_error']
        err_dr = dr['pos_error']
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        for i, (ax, lbl) in enumerate(zip(axes, ['X', 'Y', 'Z'])):
            ax.plot(t_bl, err_bl[:, i], linewidth=1.2, alpha=0.8,
                    label='ESKF', **STYLE_ESKF)
            ax.plot(t_dr, err_dr[:, i], linewidth=1.2, alpha=0.8,
                    label='TAC (%s)' % param_label, **STYLE_TAC)
            ax.axhline(0, color='gray', linewidth=0.5)
            ax.set_ylabel('Error %s [m]' % lbl)
            if i == 0:
                ax.legend(loc='upper right', fontsize=8)
        axes[-1].set_xlabel('Time [s]')
        fig.suptitle('Position Error: %s' % ds_name, fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(os.path.join(tac_dir, '%s_err.pdf' % key))
        plt.close(fig)


# ============================================================
#  Per-dataset: evaluation plots (ATE CDF, RPE, NEES, NIS)
# ============================================================
def plot_eval_per_dataset(ds, fig_dir, segment_lengths, alpha=0.05):
    '''Generate ATE CDF, RPE curve, NEES/NIS time-series for 3 methods.'''
    os.makedirs(fig_dir, exist_ok=True)
    ds_name = ds['dataset_name']

    # Build method dict: method_name -> (npz_file, style)
    methods = {}
    bl_file = ds['baseline']['file']
    if os.path.isfile(bl_file):
        methods['baseline'] = bl_file

    best_tac_key, best_tac_info = _find_best_config(ds['dr_eskf_tac'])
    if best_tac_info and os.path.isfile(best_tac_info['file']):
        methods['best_tac'] = best_tac_info['file']

    adapt_info = ds.get('dr_eskf_tac_adaptive', {})
    if adapt_info and 'file' in adapt_info and os.path.isfile(adapt_info['file']):
        methods['adaptive'] = adapt_info['file']

    eval_results = {}
    for method_name, npz_file in methods.items():
        res = evaluate_run(npz_file, segment_lengths, alpha=alpha)
        res['_npz_file'] = npz_file
        eval_results[method_name] = res

    if not eval_results:
        return eval_results

    # --- ATE CDF ---
    fig, ax = plt.subplots(figsize=(SINGLE_COL_W * 1.8, 3.5))
    for method_name, res in eval_results.items():
        style = METHOD_STYLES.get(method_name, {})
        ate_vals = np.sort(np.linalg.norm(
            load_npz_data(res['_npz_file'])['pos_error'], axis=1))
        cdf = np.arange(1, len(ate_vals) + 1) / len(ate_vals)
        ax.plot(ate_vals, cdf, linewidth=1.5,
                label='%s (RMSE=%.3f)' % (style.get('label', method_name),
                                           res['ate_pos']['rmse']),
                color=style.get('color'), linestyle=style.get('linestyle', '-'))
    ax.set_xlabel('ATE Position Error [m]')
    ax.set_ylabel('CDF')
    ax.set_title('ATE CDF — %s' % ds_name)
    ax.legend(loc='lower right', fontsize=8)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'ate_cdf.pdf'))
    plt.close(fig)

    # --- RPE curve ---
    fig, ax = plt.subplots(figsize=(SINGLE_COL_W * 1.8, 3.5))
    for method_name, res in eval_results.items():
        style = METHOD_STYLES.get(method_name, {})
        means = []
        for seg in segment_lengths:
            key = '%.1f' % seg
            if key in res['rpe'] and res['rpe'][key]['count'] > 0:
                means.append(res['rpe'][key]['mean'])
            else:
                means.append(np.nan)
        ax.plot(segment_lengths, means, marker='o', markersize=4, linewidth=1.5,
                label=style.get('label', method_name),
                color=style.get('color'), linestyle=style.get('linestyle', '-'))
    ax.set_xlabel('Segment Length [m]')
    ax.set_ylabel('RPE Mean [m]')
    ax.set_title('RPE — %s' % ds_name)
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'rpe_curve.pdf'))
    plt.close(fig)

    # --- NEES time-series ---
    for method_name, res in eval_results.items():
        style = METHOD_STYLES.get(method_name, {})
        t = res['t']
        nees_vals = res['nees_pos_values']
        bounds = res['nees_pos_bounds']
        fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 3.0))
        ax.plot(t, nees_vals, linewidth=0.6, alpha=0.7, color=style.get('color'),
                label='NEES (mean=%.2f)' % res['nees_pos']['mean'])
        ax.axhline(bounds[0], color='red', linewidth=0.8, linestyle='--',
                    label=r'$\chi^2$ bounds ($\alpha$=%.2f)' % alpha)
        ax.axhline(bounds[1], color='red', linewidth=0.8, linestyle='--')
        ax.axhline(res['nees_pos']['dof'], color='gray', linewidth=0.6, linestyle=':',
                    label='dof=%d' % res['nees_pos']['dof'])
        valid = nees_vals[~np.isnan(nees_vals)]
        ub_display = min(bounds[1] * 4, np.percentile(valid, 99) * 1.5) \
            if len(valid) > 0 else bounds[1] * 4
        ax.set_ylim(0, ub_display)
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('NEES (position)')
        ax.set_title('NEES — %s — %s (pass=%.1f%%)' %
                      (ds_name, style.get('label', method_name),
                       res['nees_pos']['pass_rate'] * 100))
        ax.legend(loc='upper right', fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, 'nees_%s.pdf' % method_name))
        plt.close(fig)

    # --- NIS time-series ---
    for method_name, res in eval_results.items():
        nis_data = res.get('nis_data')
        if nis_data is None:
            continue
        style = METHOD_STYLES.get(method_name, {})
        fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 3.0))
        ax.plot(nis_data['timestamps'], nis_data['values'],
                '.', markersize=1.5, alpha=0.4, color=style.get('color'),
                label='NIS (norm=%.3f)' % nis_data['norm_total'])
        lb, ub = nis_data['per_bounds']
        ax.axhline(lb, color='red', linewidth=0.8, linestyle='--',
                    label=r'$\chi^2$ bounds ($\alpha$=%.2f)' % alpha)
        ax.axhline(ub, color='red', linewidth=0.8, linestyle='--')
        ub_display = min(ub * 5, np.percentile(nis_data['values'], 99) * 1.5) \
            if len(nis_data['values']) > 0 else ub * 5
        ax.set_ylim(0, ub_display)
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('NIS')
        ax.set_title('NIS — %s — %s (pass=%.1f%%)' %
                      (ds_name, style.get('label', method_name),
                       nis_data['pass_rate'] * 100))
        ax.legend(loc='upper right', fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, 'nis_%s.pdf' % method_name))
        plt.close(fig)

    return eval_results


# ============================================================
#  Per-dataset: adaptive-specific plots
# ============================================================
def plot_theta_trajectory(ds, fig_dir):
    '''Plot theta_w and theta_v evolution from adaptive_theta.csv.'''
    adapt_info = ds.get('dr_eskf_tac_adaptive', {})
    theta_csv = adapt_info.get('theta_csv', '')
    if not theta_csv or not os.path.isfile(theta_csv):
        return

    data = np.loadtxt(theta_csv, delimiter=',', skiprows=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    uwb_idx = data[:, 0]
    tw = data[:, 1]
    tv = data[:, 2]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    fig.suptitle('Adaptive Theta Trajectory — %s' % ds['dataset_name'], fontsize=12)

    ax1.plot(uwb_idx, tw, color=COLOR_ADAPTIVE, linewidth=1.5)
    ax1.set_ylabel(r'$\theta_w$', fontsize=12)
    ax1.set_yscale('log')
    ax1.axhline(0.01, color='gray', linewidth=0.5, linestyle=':', label='bounds')
    ax1.axhline(5.0, color='gray', linewidth=0.5, linestyle=':')
    ax1.legend(loc='upper right', fontsize=7)

    ax2.plot(uwb_idx, tv, color=COLOR_ADAPTIVE, linewidth=1.5)
    ax2.set_ylabel(r'$\theta_v$', fontsize=12)
    ax2.set_xlabel('UWB update index', fontsize=11)
    ax2.set_yscale('log')
    ax2.axhline(0.01, color='gray', linewidth=0.5, linestyle=':')
    ax2.axhline(5.0, color='gray', linewidth=0.5, linestyle=':')

    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'theta_trajectory.pdf'))
    plt.close(fig)


def plot_adaptive_diagnostics(ds, fig_dir):
    '''Plot diagnostic evolution from adaptive_diag.csv (6-panel).'''
    adapt_info = ds.get('dr_eskf_tac_adaptive', {})
    diag_csv = adapt_info.get('diag_csv', '')
    if not diag_csv or not os.path.isfile(diag_csv):
        return

    import pandas as pd
    df = pd.read_csv(diag_csv)
    if len(df) == 0:
        return

    uwb_idx = df['uwb_idx'].values

    fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=True)
    fig.suptitle('Adaptive Diagnostics — %s' % ds['dataset_name'], fontsize=12)

    diagnostics = [
        ('nis_norm', 'NIS Normalized', 'tab:blue'),
        ('activity_v', 'Activity (meas. inflation)', 'tab:orange'),
        ('corr_norm', 'Correction Norm', 'tab:green'),
        ('zproxy', 'Innovation z-proxy', 'tab:red'),
        ('gain_ratio', 'Gain Ratio', 'tab:purple'),
        ('inflation_v', r'Inflation ($\Sigma_v / Q_{nom}$)', 'tab:brown'),
    ]

    for ax, (col, title, color) in zip(axes.ravel(), diagnostics):
        if col in df.columns:
            ax.plot(uwb_idx, df[col].values, linewidth=0.6, alpha=0.7, color=color)
            ax.set_title(title, fontsize=10)
            ax.set_ylabel(col)

    axes[-1, 0].set_xlabel('UWB update index')
    axes[-1, 1].set_xlabel('UWB update index')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(fig_dir, 'adaptive_diagnostics.pdf'))
    plt.close(fig)


# ============================================================
#  Combined plots (cross-dataset)
# ============================================================
def plot_combined_ate_bar(all_ds_results, const_name, fig_dir):
    method_names = []
    for ds_res in all_ds_results.values():
        for m in ds_res:
            if m not in method_names:
                method_names.append(m)

    ds_names = list(all_ds_results.keys())
    short_names = [_short_ds_name(n) for n in ds_names]
    n_ds = len(ds_names)
    n_methods = len(method_names)
    if n_ds == 0 or n_methods == 0:
        return

    fig, ax = plt.subplots(figsize=(max(6, n_ds * 1.8), 4.5))
    x = np.arange(n_ds)
    width = 0.7 / n_methods

    for mi, mn in enumerate(method_names):
        style = METHOD_STYLES.get(mn, {})
        vals = []
        for dsn in ds_names:
            res = all_ds_results[dsn].get(mn)
            vals.append(res['ate_pos']['rmse'] if res else np.nan)
        offset = (mi - (n_methods - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width,
                      label=style.get('label', mn),
                      color=style.get('color', '#999999'),
                      edgecolor='black', linewidth=0.5)
        for bar in bars:
            h = bar.get_height()
            if h > 0 and not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.002,
                        '%.3f' % h, ha='center', va='bottom', fontsize=7)

    ax.set_ylabel('ATE RMSE [m]')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=30, ha='right', fontsize=9)
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title('ATE RMSE — %s' % const_name)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'ate_rmse_bar.pdf'))
    plt.close(fig)


def plot_combined_ate_cdf(all_ds_results, const_name, fig_dir):
    method_names = []
    for ds_res in all_ds_results.values():
        for m in ds_res:
            if m not in method_names:
                method_names.append(m)
    if not method_names:
        return

    fig, ax = plt.subplots(figsize=(SINGLE_COL_W * 2.0, 4.0))
    x_grid = np.linspace(0, 1.5, 500)

    for mn in method_names:
        style = METHOD_STYLES.get(mn, {})
        cdf_interps = []
        for ds_res in all_ds_results.values():
            res = ds_res.get(mn)
            if res is None:
                continue
            ate_vals = np.sort(np.linalg.norm(
                load_npz_data(res['_npz_file'])['pos_error'], axis=1))
            cdf = np.arange(1, len(ate_vals) + 1) / len(ate_vals)
            ax.plot(ate_vals, cdf, linewidth=0.5, alpha=0.25,
                    color=style.get('color'))
            cdf_on_grid = np.interp(x_grid, ate_vals, cdf, left=0.0, right=1.0)
            cdf_interps.append(cdf_on_grid)
        if cdf_interps:
            mean_cdf = np.mean(cdf_interps, axis=0)
            ax.plot(x_grid, mean_cdf, linewidth=2.0,
                    label=style.get('label', mn),
                    color=style.get('color'), linestyle=style.get('linestyle', '-'))

    ax.set_xlabel('ATE Position Error [m]')
    ax.set_ylabel('CDF')
    ax.set_title('ATE CDF (combined) — %s' % const_name)
    ax.legend(loc='lower right', fontsize=8)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'ate_cdf_overlay.pdf'))
    plt.close(fig)


def plot_combined_rpe(all_ds_results, const_name, segment_lengths, fig_dir):
    method_names = []
    for ds_res in all_ds_results.values():
        for m in ds_res:
            if m not in method_names:
                method_names.append(m)
    if not method_names:
        return

    fig, ax = plt.subplots(figsize=(SINGLE_COL_W * 1.8, 3.5))
    for mn in method_names:
        style = METHOD_STYLES.get(mn, {})
        all_means = []
        for ds_res in all_ds_results.values():
            res = ds_res.get(mn)
            if res is None:
                continue
            means = []
            for seg in segment_lengths:
                key = '%.1f' % seg
                if key in res['rpe'] and res['rpe'][key]['count'] > 0:
                    means.append(res['rpe'][key]['mean'])
                else:
                    means.append(np.nan)
            all_means.append(means)
        if all_means:
            avg_means = np.nanmean(all_means, axis=0)
            ax.plot(segment_lengths, avg_means, marker='o', markersize=4,
                    linewidth=1.5, label=style.get('label', mn),
                    color=style.get('color'), linestyle=style.get('linestyle', '-'))

    ax.set_xlabel('Segment Length [m]')
    ax.set_ylabel('RPE Mean [m]')
    ax.set_title('RPE (avg) — %s' % const_name)
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'rpe_curve_avg.pdf'))
    plt.close(fig)


def plot_combined_nees_bar(all_ds_results, const_name, fig_dir):
    method_names = []
    for ds_res in all_ds_results.values():
        for m in ds_res:
            if m not in method_names:
                method_names.append(m)

    ds_names = list(all_ds_results.keys())
    short_names = [_short_ds_name(n) for n in ds_names]
    n_ds = len(ds_names)
    n_methods = len(method_names)
    if n_ds == 0 or n_methods == 0:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(8, n_ds * 2.0), 4.0))
    x = np.arange(n_ds)
    width = 0.7 / n_methods

    for mi, mn in enumerate(method_names):
        style = METHOD_STYLES.get(mn, {})
        means = []
        pass_rates = []
        for dsn in ds_names:
            res = all_ds_results[dsn].get(mn)
            if res:
                means.append(res['nees_pos']['mean'])
                pass_rates.append(res['nees_pos']['pass_rate'] * 100)
            else:
                means.append(np.nan)
                pass_rates.append(np.nan)
        offset = (mi - (n_methods - 1) / 2) * width
        ax1.bar(x + offset, means, width, label=style.get('label', mn),
                color=style.get('color', '#999999'), edgecolor='black', linewidth=0.5)
        ax2.bar(x + offset, pass_rates, width, label=style.get('label', mn),
                color=style.get('color', '#999999'), edgecolor='black', linewidth=0.5)

    first_res = next(iter(next(iter(all_ds_results.values())).values()))
    dof = first_res['nees_pos']['dof']
    ax1.axhline(dof, color='gray', linewidth=0.8, linestyle=':', label='dof=%d' % dof)
    ax1.set_ylabel('NEES Mean')
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=30, ha='right', fontsize=8)
    ax1.legend(loc='upper right', fontsize=7)
    ax1.set_title('NEES Mean')

    ax2.axhline(95, color='red', linewidth=0.8, linestyle='--', label='95% target')
    ax2.set_ylabel('Pass Rate [%]')
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=30, ha='right', fontsize=8)
    ax2.set_ylim(0, 105)
    ax2.legend(loc='lower right', fontsize=7)
    ax2.set_title('NEES Pass Rate')

    fig.suptitle('NEES Summary — %s' % const_name, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(fig_dir, 'nees_summary_bar.pdf'))
    plt.close(fig)


def plot_combined_nis_bar(all_ds_results, const_name, fig_dir):
    method_names = []
    for ds_res in all_ds_results.values():
        for m in ds_res:
            if m not in method_names:
                method_names.append(m)

    ds_names = list(all_ds_results.keys())
    short_names = [_short_ds_name(n) for n in ds_names]
    n_ds = len(ds_names)
    n_methods = len(method_names)

    has_nis = any(
        res.get('nis') is not None
        for ds_res in all_ds_results.values()
        for res in ds_res.values()
    )
    if not has_nis or n_ds == 0 or n_methods == 0:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(8, n_ds * 2.0), 4.0))
    x = np.arange(n_ds)
    width = 0.7 / n_methods

    for mi, mn in enumerate(method_names):
        style = METHOD_STYLES.get(mn, {})
        norms = []
        pass_rates = []
        for dsn in ds_names:
            res = all_ds_results[dsn].get(mn)
            nis = res.get('nis') if res else None
            norms.append(nis['norm_total'] if nis else np.nan)
            pass_rates.append(nis['pass_rate'] * 100 if nis else np.nan)
        offset = (mi - (n_methods - 1) / 2) * width
        ax1.bar(x + offset, norms, width, label=style.get('label', mn),
                color=style.get('color', '#999999'), edgecolor='black', linewidth=0.5)
        ax2.bar(x + offset, pass_rates, width, label=style.get('label', mn),
                color=style.get('color', '#999999'), edgecolor='black', linewidth=0.5)

    ax1.axhline(1.0, color='gray', linewidth=0.8, linestyle=':', label='ideal=1.0')
    ax1.set_ylabel('Normalized NIS')
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=30, ha='right', fontsize=8)
    ax1.legend(loc='upper right', fontsize=7)
    ax1.set_title('NIS Normalized')

    ax2.axhline(95, color='red', linewidth=0.8, linestyle='--', label='95% target')
    ax2.set_ylabel('Pass Rate [%]')
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=30, ha='right', fontsize=8)
    ax2.set_ylim(0, 105)
    ax2.legend(loc='lower right', fontsize=7)
    ax2.set_title('NIS Pass Rate')

    fig.suptitle('NIS Summary — %s' % const_name, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(fig_dir, 'nis_summary_bar.pdf'))
    plt.close(fig)


def plot_combined_heatmaps(summary, fig_dir):
    '''Averaged heatmaps across datasets (TAC only).'''
    os.makedirs(fig_dir, exist_ok=True)
    theta_w_list = sorted(summary['theta_w_list'])
    theta_v_list = sorted(summary['theta_v_list'])
    if not theta_w_list or not theta_v_list:
        return

    all_tac_rms = []
    all_tac_imp = []
    all_tac_nees = []
    bl_nees_all = []
    adapt_rms_all = []

    for ds in summary['datasets']:
        bl_rms = ds['baseline']['rms_all']
        tac_dict = ds.get('dr_eskf_tac', {})
        tac_grid = _build_grid(tac_dict, theta_w_list, theta_v_list, 'tw')
        all_tac_rms.append(tac_grid)
        all_tac_imp.append((bl_rms - tac_grid) / bl_rms * 100.0)
        all_tac_nees.append(_build_grid(tac_dict, theta_w_list, theta_v_list,
                                        'tw', value_key='nees_mean'))
        bl_nees_all.append(ds['baseline'].get('nees_mean', np.nan))
        adapt_info = ds.get('dr_eskf_tac_adaptive', {})
        adapt_rms_all.append(adapt_info.get('rms_all', np.nan))

    n_ds = len(summary['datasets'])
    avg_tac_rms = np.nanmean(all_tac_rms, axis=0)
    avg_tac_imp = np.nanmean(all_tac_imp, axis=0)
    avg_tac_nees = np.nanmean(all_tac_nees, axis=0)
    avg_bl_rms = np.mean([ds['baseline']['rms_all'] for ds in summary['datasets']])
    avg_adapt_rms = np.nanmean(adapt_rms_all)

    nv = len(theta_v_list)
    nw = len(theta_w_list)
    cell_w, cell_h = 0.7, 0.6
    fig_w = nv * cell_w + 3.0
    fig_h = nw * cell_h + 2.5

    # --- Avg RMS heatmap ---
    valid = avg_tac_rms[~np.isnan(avg_tac_rms)].ravel()
    if len(valid) > 0:
        vmin, vmax = valid.min(), valid.max()
        if not np.isnan(avg_adapt_rms):
            vmin = min(vmin, avg_adapt_rms)
            vmax = max(vmax, avg_adapt_rms)
        rms_norm = Normalize(vmin=vmin, vmax=vmax)
    else:
        rms_norm = None

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = _draw_heatmap(ax, avg_tac_rms, theta_w_list, theta_v_list,
                       cmap='YlOrRd', norm=rms_norm)
    ax.set_title('Avg DR-ESKF-TAC RMS (N=%d)' % n_ds, fontsize=10, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Avg RMS [m]', fontsize=9)
    suptitle = 'Baseline: %.3f m' % avg_bl_rms
    if not np.isnan(avg_adapt_rms):
        suptitle += '  |  Adaptive: %.3f m' % avg_adapt_rms
    fig.suptitle(suptitle, fontsize=10, fontstyle='italic', color='#555555', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(fig_dir, 'avg_heatmap_rms.pdf'))
    plt.close(fig)

    # --- Avg improvement heatmap ---
    valid_imp = avg_tac_imp[~np.isnan(avg_tac_imp)].ravel()
    adapt_imp_avg = (avg_bl_rms - avg_adapt_rms) / avg_bl_rms * 100.0 \
        if not np.isnan(avg_adapt_rms) else np.nan
    all_imp = np.concatenate([valid_imp, [adapt_imp_avg]]) \
        if not np.isnan(adapt_imp_avg) else valid_imp
    if len(all_imp) > 0:
        imp_min, imp_max = all_imp.min(), all_imp.max()
    else:
        imp_min, imp_max = -1.0, 1.0
    pad = max(abs(imp_min), abs(imp_max)) * 0.05
    if pad < 0.1:
        pad = 0.1
    imp_norm = TwoSlopeNorm(vmin=min(imp_min - pad, -pad), vcenter=0,
                            vmax=max(imp_max + pad, pad))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = _draw_heatmap(ax, avg_tac_imp, theta_w_list, theta_v_list,
                       cmap='RdBu', norm=imp_norm, annot_fmt='%+.1f%%',
                       baseline_val=0.0, mark_best=True)
    ax.set_title('Avg Improvement (N=%d)' % n_ds, fontsize=10, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Avg Improvement [%]', fontsize=9)
    suptitle = 'Positive = better than ESKF'
    if not np.isnan(adapt_imp_avg):
        suptitle += '  |  Adaptive: %+.1f%%' % adapt_imp_avg
    fig.suptitle(suptitle, fontsize=10, fontstyle='italic', color='#555555', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(fig_dir, 'avg_heatmap_improvement.pdf'))
    plt.close(fig)

    # --- Avg NEES heatmap ---
    all_nees = avg_tac_nees[~np.isnan(avg_tac_nees)].ravel()
    avg_bl_nees = np.nanmean(bl_nees_all)
    adapt_nees_vals = [ds.get('dr_eskf_tac_adaptive', {}).get('nees_mean', np.nan)
                       for ds in summary['datasets']]
    avg_adapt_nees = np.nanmean(adapt_nees_vals)
    for v in [avg_bl_nees, avg_adapt_nees]:
        if not np.isnan(v):
            all_nees = np.append(all_nees, v)

    if len(all_nees) > 0:
        dof = 3.0
        nees_min = max(all_nees.min(), 0.1)
        nees_max = all_nees.max()
        pad_n = 0.5
        nees_norm = TwoSlopeNorm(
            vmin=min(nees_min - pad_n, dof - pad_n), vcenter=dof,
            vmax=max(nees_max + pad_n, dof + pad_n))
    else:
        nees_norm = None

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = _draw_heatmap(ax, avg_tac_nees, theta_w_list, theta_v_list,
                       cmap='RdBu_r', norm=nees_norm, annot_fmt='%.2f',
                       mark_best=False)
    ax.set_title('Avg NEES (N=%d)' % n_ds, fontsize=10, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Avg Mean NEES', fontsize=9)
    parts = ['NEES (dof=3)']
    if not np.isnan(avg_bl_nees):
        parts.append('Baseline: %.2f' % avg_bl_nees)
    if not np.isnan(avg_adapt_nees):
        parts.append('Adaptive: %.2f' % avg_adapt_nees)
    fig.suptitle(' | '.join(parts), fontsize=10, fontstyle='italic',
                 color='#555555', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(fig_dir, 'avg_heatmap_nees.pdf'))
    plt.close(fig)


def plot_combined_sweep_bars(summary, fig_dir):
    '''Cross-dataset bar/box plots: ESKF vs best-TAC vs adaptive.'''
    os.makedirs(fig_dir, exist_ok=True)

    ds_names = [ds['dataset_name'] for ds in summary['datasets']]
    short_names = [_short_ds_name(n) for n in ds_names]
    n_ds = len(ds_names)

    bl_rms_all = []
    best_tac_rms_all = []
    adapt_rms_all = []
    best_tac_configs = []
    all_tac_rms_per_ds = []

    for ds in summary['datasets']:
        bl_rms_all.append(ds['baseline']['rms_all'])
        tac_dict = ds.get('dr_eskf_tac', {})
        _, best_info = _find_best_config(tac_dict)
        if best_info:
            best_tac_rms_all.append(best_info['rms_all'])
            best_tac_configs.append((best_info['theta_w'], best_info['theta_v']))
        else:
            best_tac_rms_all.append(np.nan)
            best_tac_configs.append((np.nan, np.nan))
        all_tac_rms_per_ds.append([v['rms_all'] for v in tac_dict.values()])

        adapt_info = ds.get('dr_eskf_tac_adaptive', {})
        adapt_rms_all.append(adapt_info.get('rms_all', np.nan))

    bl_rms_all = np.array(bl_rms_all)
    best_tac_rms_all = np.array(best_tac_rms_all)
    adapt_rms_all = np.array(adapt_rms_all)
    x = np.arange(n_ds)

    # --- Grouped bar chart ---
    fig, ax = plt.subplots(figsize=(max(6, n_ds * 1.8), 4.5))
    width = 0.22
    bars1 = ax.bar(x - width, bl_rms_all, width, label='ESKF',
                   color=COLOR_ESKF, edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x, best_tac_rms_all, width, label='DR-ESKF-TAC (best fixed)',
                   color=COLOR_TAC, edgecolor='black', linewidth=0.5)
    bars3 = ax.bar(x + width, adapt_rms_all, width, label='DR-ESKF-TAC (adaptive)',
                   color=COLOR_ADAPTIVE, edgecolor='black', linewidth=0.5)
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            if h > 0 and not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.002,
                        '%.3f' % h, ha='center', va='bottom', fontsize=7)
    ax.set_ylabel('RMS Position Error [m]')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=30, ha='right', fontsize=9)
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title('ESKF vs Fixed-TAC vs Adaptive-TAC: Overall Position RMS')
    valid_max = np.nanmax([bl_rms_all.max(), np.nanmax(best_tac_rms_all),
                           np.nanmax(adapt_rms_all)])
    ax.set_ylim(0, valid_max * 1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'bar_rms_all_datasets.pdf'))
    plt.close(fig)

    # --- Improvement % bars ---
    tac_imp_pct = (bl_rms_all - best_tac_rms_all) / bl_rms_all * 100.0
    adapt_imp_pct = (bl_rms_all - adapt_rms_all) / bl_rms_all * 100.0

    fig, ax = plt.subplots(figsize=(max(6, n_ds * 1.4), 4))
    width = 0.35
    ax.bar(x - width / 2, tac_imp_pct, width, label='Fixed-TAC (best)',
           color=COLOR_TAC, edgecolor='black', linewidth=0.5)
    ax.bar(x + width / 2, adapt_imp_pct, width, label='Adaptive-TAC',
           color=COLOR_ADAPTIVE, edgecolor='black', linewidth=0.5)
    ax.axhline(0, color='black', linewidth=0.8)
    for i in range(n_ds):
        for val, offset in [(tac_imp_pct[i], -width/2), (adapt_imp_pct[i], width/2)]:
            if not np.isnan(val):
                va = 'bottom' if val >= 0 else 'top'
                ax.text(i + offset, val + (0.2 if val >= 0 else -0.2),
                        '%+.1f%%' % val, ha='center', va=va, fontsize=7,
                        fontweight='bold')
    ax.set_ylabel('Improvement over Baseline [%]')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=30, ha='right', fontsize=9)
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title('DR-ESKF-TAC Improvement over ESKF Baseline')
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'improvement_pct_all.pdf'))
    plt.close(fig)

    # --- Box plot: TAC distribution + ESKF baseline + adaptive point ---
    fig, ax = plt.subplots(figsize=(max(6, n_ds * 1.4), 4.5))

    if any(len(v) > 0 for v in all_tac_rms_per_ds):
        bp = ax.boxplot(
            [v if len(v) > 0 else [np.nan] for v in all_tac_rms_per_ds],
            positions=x, widths=0.4, patch_artist=True, showmeans=True,
            meanprops=dict(marker='D', markerfacecolor=COLOR_TAC, markersize=4),
            medianprops=dict(color='black', linewidth=1.2))
        for patch in bp['boxes']:
            patch.set_facecolor(COLOR_TAC)
            patch.set_alpha(0.3)
            patch.set_edgecolor(COLOR_TAC)
            patch.set_linewidth(0.8)

    ax.scatter(x, bl_rms_all, color=COLOR_ESKF, marker='s', s=60, zorder=5,
               edgecolors='black', linewidths=0.5)
    ax.scatter(x, adapt_rms_all, color=COLOR_ADAPTIVE, marker='*', s=100, zorder=5,
               edgecolors='black', linewidths=0.5)

    legend_elements = [
        Patch(facecolor=COLOR_TAC, alpha=0.3, edgecolor=COLOR_TAC,
              label='Fixed-TAC distribution'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=COLOR_ESKF,
                    markersize=8, label='ESKF Baseline'),
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor=COLOR_ADAPTIVE,
                    markersize=10, label='Adaptive-TAC'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)
    ax.set_ylabel('RMS Position Error [m]')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=30, ha='right', fontsize=9)
    ax.set_title('DR-ESKF-TAC RMS Distribution vs Baseline & Adaptive')
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'boxplot_rms_all.pdf'))
    plt.close(fig)

    # --- Print summary table ---
    print('\n' + '=' * 110)
    print('  ADAPTIVE SWEEP RESULTS SUMMARY')
    print('=' * 110)
    print('%-25s  %10s  |  %10s  %8s  %-18s  |  %10s  %8s' %
          ('Dataset', 'ESKF RMS',
           'TAC RMS', 'Improv.', 'Best (tw, tv)',
           'Adapt RMS', 'Improv.'))
    print('-' * 110)
    for i, ds_name in enumerate(ds_names):
        ti = tac_imp_pct[i] if not np.isnan(tac_imp_pct[i]) else 0.0
        ai = adapt_imp_pct[i] if not np.isnan(adapt_imp_pct[i]) else 0.0
        tw, tv = best_tac_configs[i]

        tac_str = '%.4f' % best_tac_rms_all[i] if not np.isnan(best_tac_rms_all[i]) else '   N/A'
        adapt_str = '%.4f' % adapt_rms_all[i] if not np.isnan(adapt_rms_all[i]) else '   N/A'
        tac_imp_str = '%+7.1f%%' % ti if not np.isnan(best_tac_rms_all[i]) else '    N/A'
        adapt_imp_str = '%+7.1f%%' % ai if not np.isnan(adapt_rms_all[i]) else '    N/A'
        cfg_str = '(%.0e, %.0e)' % (tw, tv) if not np.isnan(tw) else 'N/A'

        print('%-25s  %10.4f  |  %10s  %8s  %-18s  |  %10s  %8s' %
              (ds_name, bl_rms_all[i],
               tac_str, tac_imp_str, cfg_str,
               adapt_str, adapt_imp_str))

    print('-' * 110)
    avg_tac = np.nanmean(best_tac_rms_all)
    avg_adapt = np.nanmean(adapt_rms_all)
    avg_ti = np.nanmean(tac_imp_pct)
    avg_ai = np.nanmean(adapt_imp_pct)
    print('%-25s  %10.4f  |  %10.4f  %+7.1f%%  %-18s  |  %10.4f  %+7.1f%%' %
          ('AVERAGE', np.mean(bl_rms_all),
           avg_tac, avg_ti, '',
           avg_adapt, avg_ai))
    print('=' * 110 + '\n')


# ============================================================
#  Main
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Plot adaptive sweep results (ESKF vs fixed-TAC vs adaptive-TAC)')
    parser.add_argument('--results_dir', type=str, default=DEFAULT_RESULTS_DIR,
                        help='Directory containing adaptive sweep results')
    parser.add_argument('--consts', type=int, nargs='+', default=None,
                        help='Filter by constellation number')
    parser.add_argument('--datasets', type=str, nargs='+', default=None,
                        help='Filter to specific datasets')
    parser.add_argument('--no_per_config', action='store_true',
                        help='Skip per-configuration time-series plots')
    parser.add_argument('--save_only', action='store_true',
                        help='Save figures without displaying (Agg backend)')
    parser.add_argument('--rpe_segments', type=str, default='8,16,24,32',
                        help='RPE segment lengths in meters (comma-separated)')
    parser.add_argument('--alpha', type=float, default=0.05,
                        help='Significance level for chi-square bounds')
    args = parser.parse_args()

    if args.save_only:
        matplotlib.use('Agg')

    segment_lengths = [float(x) for x in args.rpe_segments.split(',')]

    print('Loading adaptive sweep results from %s ...' % args.results_dir)
    summary = load_adaptive_sweep_results(
        args.results_dir, filter_datasets=args.datasets,
        filter_consts=args.consts)
    print('  Loaded %d datasets\n' % len(summary['datasets']))

    if not summary['datasets']:
        print('ERROR: No datasets found.')
        sys.exit(1)

    theta_w_list = sorted(summary['theta_w_list'])
    theta_v_list = sorted(summary['theta_v_list'])
    fig_base = os.path.join(args.results_dir, 'figures')

    # Group by constellation
    const_groups = OrderedDict()
    for ds in summary['datasets']:
        cname = ds.get('const_name', _get_const_name(ds['dataset_name']))
        if cname not in const_groups:
            const_groups[cname] = []
        const_groups[cname].append(ds)

    # Per-constellation, per-dataset
    for const_name, ds_list in const_groups.items():
        print('=== %s (%d datasets) ===' % (const_name, len(ds_list)))

        # Collect eval results for combined plots
        const_ds_eval = OrderedDict()

        for ds in ds_list:
            ds_name = ds['dataset_name']
            ds_fig_dir = os.path.join(fig_base, const_name, ds_name)
            print('  Plotting %s ...' % ds_name)

            # Per-config time-series
            if not args.no_per_config:
                pc_dir = os.path.join(ds_fig_dir, 'per_config')
                plot_per_config(ds, pc_dir)
                print('    per_config/ done')

            # Heatmaps
            plot_heatmaps(ds, theta_w_list, theta_v_list, ds_fig_dir)
            print('    heatmaps done')

            # Bar chart + 3D trajectory
            plot_bar_rms(ds, ds_fig_dir)
            plot_trajectory_3d(ds, ds_fig_dir)
            print('    bar_rms + trajectory done')

            # Evaluation plots (ATE, RPE, NEES, NIS)
            eval_res = plot_eval_per_dataset(ds, ds_fig_dir, segment_lengths,
                                             alpha=args.alpha)
            const_ds_eval[ds_name] = eval_res
            print('    eval plots done')

            # Adaptive-specific plots
            plot_theta_trajectory(ds, ds_fig_dir)
            plot_adaptive_diagnostics(ds, ds_fig_dir)
            print('    adaptive plots done')

        # Combined plots for this constellation
        if len(const_ds_eval) > 1:
            combined_dir = os.path.join(fig_base, const_name, 'combined')
            os.makedirs(combined_dir, exist_ok=True)
            print('\n  Generating combined plots for %s ...' % const_name)
            plot_combined_ate_bar(const_ds_eval, const_name, combined_dir)
            plot_combined_ate_cdf(const_ds_eval, const_name, combined_dir)
            plot_combined_rpe(const_ds_eval, const_name, segment_lengths, combined_dir)
            plot_combined_nees_bar(const_ds_eval, const_name, combined_dir)
            plot_combined_nis_bar(const_ds_eval, const_name, combined_dir)

            # Averaged heatmaps + sweep bars for this constellation
            const_summary = {
                'theta_w_list': summary['theta_w_list'],
                'theta_v_list': summary['theta_v_list'],
                'datasets': ds_list,
            }
            plot_combined_heatmaps(const_summary, combined_dir)
            plot_combined_sweep_bars(const_summary, combined_dir)
            print('    combined/ done')

    if not args.save_only:
        plt.show()

    print('\nDone. Figures saved to %s' % fig_base)
