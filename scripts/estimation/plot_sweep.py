'''
    Plotting script for sweep experiment results (three-method comparison).

    Reads sweep_summary.json and .npz files produced by sweep.py, then
    generates per-dataset heatmaps, bar charts, 3D trajectories, and
    cross-dataset combined summary figures for ESKF, DR-ESKF-TAC, and
    DR-ESKF-CDC.

    Output structure (per-constellation, per-dataset directories):
        figures/
        ├── const3/
        │   ├── const3-trial1-tdoa2/
        │   │   ├── per_config/
        │   │   │   ├── tac/       (TAC position & error time-series)
        │   │   │   └── cdc/       (CDC position & error time-series)
        │   │   ├── heatmap_rms.pdf
        │   │   ├── heatmap_improvement.pdf
        │   │   ├── bar_rms.pdf
        │   │   └── trajectory_3d.pdf
        │   ├── const3-trial2-tdoa2/
        │   │   └── ...
        │   └── combined/              (cross-trial summary within const3)
        ├── const1/
        │   └── ...
        └── combined/                  (cross-constellation summary)

    Usage:
        python3 plot_sweep.py                           # default results dir
        python3 plot_sweep.py --results_dir <path>
        python3 plot_sweep.py --consts 3                   # all datasets in const3
        python3 plot_sweep.py --consts 1 3                 # const1 and const3
        python3 plot_sweep.py --datasets const3-trial1-tdoa2 const3-trial2-tdoa2
        python3 plot_sweep.py --no_per_config           # skip per-config time-series
        python3 plot_sweep.py --save_only               # save figures, no display
'''
#!/usr/bin/env python3
import argparse
import os
import sys
import json
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.patches import Rectangle
from itertools import product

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

# IEEE single-column width ~3.5in, double-column ~7.16in
SINGLE_COL_W = 3.5
DOUBLE_COL_W = 7.16

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DEFAULT_RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results', 'sweep')

# ---------- Colorblind-safe color scheme ---------- #
COLOR_ESKF = '#4878CF'
COLOR_TAC = '#2ca02c'
COLOR_CDC = '#E8853D'
COLOR_GT = '#333333'

STYLE_ESKF = dict(color=COLOR_ESKF, linestyle='-')
STYLE_TAC = dict(color=COLOR_TAC, linestyle='--')
STYLE_CDC = dict(color=COLOR_CDC, linestyle='-.')
STYLE_GT = dict(color=COLOR_GT, linestyle='-')


# ============================================================
#  Helpers
# ============================================================
def _fmt_theta(val):
    '''Format theta value: exact powers of 10 as "$10^{n}$", others as plain numbers.'''
    import math
    exp = math.log10(val)
    if abs(exp - round(exp)) < 1e-9:
        return r'$10^{%d}$' % int(round(exp))
    return '%g' % val


def _build_grid(method_dict, y_list, x_list, y_key_prefix, x_key_prefix='tv',
                value_key='rms_all'):
    '''Construct a 2D array from a TAC or CDC config dict.

    Parameters
    ----------
    method_dict : dict  — e.g. ds['dr_eskf_tac'], keyed by "tw1e-03_tv1e-01"
    y_list      : list  — row values (theta_w for TAC, theta_x for CDC)
    x_list      : list  — column values (theta_v)
    y_key_prefix: str   — "tw" for TAC, "tx" for CDC
    x_key_prefix: str   — "tv" (shared)
    value_key   : str   — field to extract from each entry

    Returns
    -------
    grid : np.ndarray of shape (len(y_list), len(x_list)), NaN for missing keys
    '''
    ny, nx = len(y_list), len(x_list)
    grid = np.full((ny, nx), np.nan)
    for i, yv in enumerate(y_list):
        for j, xv in enumerate(x_list):
            key = '%s%.0e_%s%.0e' % (y_key_prefix, yv, x_key_prefix, xv)
            if key in method_dict:
                grid[i, j] = method_dict[key][value_key]
    return grid


def _find_best_config(method_dict):
    '''Return (best_key, best_info) with lowest rms_all. Guards empty dicts.'''
    if not method_dict:
        return None, None
    best_key = min(method_dict, key=lambda k: method_dict[k]['rms_all'])
    return best_key, method_dict[best_key]


def _compute_nees_pos_mean(data):
    '''Compute mean position NEES from loaded npz data.

    NEES_k = err_k^T @ P_pos_k^{-1} @ err_k,  dof = 3.
    Returns mean over all timesteps. E[NEES] = dof = 3 for a consistent filter.
    '''
    pos_error = data.get('pos_error')
    Ppo = data.get('Ppo')
    if pos_error is None or Ppo is None:
        return np.nan
    if Ppo.ndim != 3 or Ppo.shape[1] < 3 or Ppo.shape[2] < 3:
        return np.nan
    P_pos = Ppo[:, 0:3, 0:3]  # (K, 3, 3)
    try:
        solved = np.linalg.solve(P_pos, pos_error[:, :, np.newaxis])  # (K, 3, 1)
        nees = np.einsum('ki,ki->k', pos_error, solved.squeeze(-1))   # (K,)
        return float(np.mean(nees))
    except np.linalg.LinAlgError:
        return np.nan


def _draw_heatmap(ax, grid, y_list, x_list, cmap, norm=None,
                  annot_fmt='%.3f', baseline_val=None, mark_best=True,
                  x_label=r'$\theta_v$', y_label=r'$\theta_w$',
                  annot_fontsize=8.5):
    '''Draw a single publication-quality heatmap on the given axes.'''
    ny, nx = grid.shape
    ax.grid(False)

    im = ax.imshow(grid, cmap=cmap, norm=norm, aspect='equal',
                   interpolation='nearest', origin='lower')

    # Find best cell (skip NaN)
    best_i, best_j = None, None
    if mark_best:
        masked = np.where(np.isnan(grid), np.inf if baseline_val is None else -np.inf, grid)
        if baseline_val is None:
            best_flat = np.argmin(masked)
        else:
            best_flat = np.argmax(masked)
        best_i, best_j = divmod(best_flat, nx)

    for i in range(ny):
        for j in range(nx):
            val = grid[i, j]
            if np.isnan(val):
                continue
            rgba = im.cmap(im.norm(val))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            txt_color = 'white' if lum < 0.45 else '#222222'
            txt = annot_fmt % val
            weight = 'bold' if mark_best and i == best_i and j == best_j else 'normal'
            ax.text(j, i, txt, ha='center', va='center',
                    fontsize=annot_fontsize, color=txt_color, fontweight=weight,
                    fontfamily='serif')

    if mark_best and best_i is not None:
        rect = Rectangle((best_j - 0.5, best_i - 0.5), 1, 1,
                          linewidth=2.0, edgecolor='#222222', facecolor='none',
                          linestyle='-', zorder=5)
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


def _draw_sidebyside_heatmaps(tac_grid, cdc_grid, theta_w_list, theta_x_list,
                               theta_v_list, cmap, norm=None, annot_fmt='%.3f',
                               baseline_val=None, mark_best=True, suptitle=None,
                               cbar_label='RMS Position Error [m]',
                               annot_fontsize=8.5):
    '''Draw TAC (left) and CDC (right) heatmaps on one figure with shared colorbar.'''
    nv = len(theta_v_list)
    nw = len(theta_w_list)
    nx = len(theta_x_list)

    # Figure sizing
    cell_w = 0.7
    cell_h = 0.6
    left_w = nv * cell_w + 1.8
    right_w = nv * cell_w + 1.2
    cbar_w = 0.6
    fig_w = left_w + right_w + cbar_w + 0.6
    fig_h = max(nw, nx) * cell_h + 2.0

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = gridspec.GridSpec(1, 3, width_ratios=[left_w, right_w, cbar_w],
                           wspace=0.35)

    ax_tac = fig.add_subplot(gs[0])
    ax_cdc = fig.add_subplot(gs[1])
    ax_cbar = fig.add_subplot(gs[2])

    im_tac = _draw_heatmap(ax_tac, tac_grid, theta_w_list, theta_v_list,
                           cmap=cmap, norm=norm, annot_fmt=annot_fmt,
                           baseline_val=baseline_val, mark_best=mark_best,
                           x_label=r'$\theta_v$', y_label=r'$\theta_w$',
                           annot_fontsize=annot_fontsize)
    ax_tac.set_title('DR-ESKF-TAC', fontsize=10, fontweight='bold')

    im_cdc = _draw_heatmap(ax_cdc, cdc_grid, theta_x_list, theta_v_list,
                           cmap=cmap, norm=norm, annot_fmt=annot_fmt,
                           baseline_val=baseline_val, mark_best=mark_best,
                           x_label=r'$\theta_v$', y_label=r'$\theta_x$',
                           annot_fontsize=annot_fontsize)
    ax_cdc.set_title('DR-ESKF-CDC', fontsize=10, fontweight='bold')

    # Shared colorbar
    cbar = fig.colorbar(im_tac, cax=ax_cbar)
    cbar.ax.tick_params(labelsize=8, length=2, width=0.4)
    cbar.set_label(cbar_label, fontsize=9)
    cbar.outline.set_linewidth(0.4)

    if suptitle:
        fig.suptitle(suptitle, fontsize=10, fontstyle='italic', color='#555555',
                     y=0.98)

    fig.tight_layout(rect=[0, 0, 1, 0.95] if suptitle else [0, 0, 1, 1])
    return fig


# ============================================================
#  Data loading
# ============================================================
def load_sweep_results(results_dir, filter_datasets=None, filter_consts=None):
    '''Load sweep_summary.json and all .npz result files.

    Supports both new schema (dr_eskf_tac / dr_eskf_cdc) and old schema
    (dr_eskf only, migrated to dr_eskf_tac for backward compatibility).
    '''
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

    # Handle missing theta_x_list in old JSON
    if 'theta_x_list' not in summary:
        summary['theta_x_list'] = []

    # Load all npz data and handle backward compatibility
    for ds in summary['datasets']:
        bfile = ds['baseline']['file']
        ds['baseline']['data'] = dict(np.load(bfile, allow_pickle=True))
        ds['baseline']['nees_mean'] = _compute_nees_pos_mean(ds['baseline']['data'])

        # Backward compat: old schema has 'dr_eskf' → migrate to 'dr_eskf_tac'
        if 'dr_eskf' in ds and 'dr_eskf_tac' not in ds:
            ds['dr_eskf_tac'] = ds.pop('dr_eskf')
        if 'dr_eskf_tac' not in ds:
            ds['dr_eskf_tac'] = {}
        if 'dr_eskf_cdc' not in ds:
            ds['dr_eskf_cdc'] = {}

        for key, dr_info in list(ds['dr_eskf_tac'].items()):
            drfile = dr_info['file']
            if not os.path.isfile(drfile):
                print('  WARNING: missing TAC file %s, skipping' % drfile)
                del ds['dr_eskf_tac'][key]
                continue
            ds['dr_eskf_tac'][key]['data'] = dict(np.load(drfile, allow_pickle=True))
            ds['dr_eskf_tac'][key]['nees_mean'] = _compute_nees_pos_mean(
                ds['dr_eskf_tac'][key]['data'])

        for key, dr_info in list(ds['dr_eskf_cdc'].items()):
            drfile = dr_info['file']
            if not os.path.isfile(drfile):
                print('  WARNING: missing CDC file %s, skipping' % drfile)
                del ds['dr_eskf_cdc'][key]
                continue
            ds['dr_eskf_cdc'][key]['data'] = dict(np.load(drfile, allow_pickle=True))
            ds['dr_eskf_cdc'][key]['nees_mean'] = _compute_nees_pos_mean(
                ds['dr_eskf_cdc'][key]['data'])

    return summary


# ============================================================
#  Per-dataset: time-series plots (position & error)
# ============================================================
def plot_per_config(ds, fig_dir):
    '''Position and error time-series for one dataset, each DR config.

    Creates per_config/tac/ and per_config/cdc/ subdirectories.
    '''
    ds_name = ds['dataset_name']
    bl = ds['baseline']['data']
    t_bl = bl['t']
    Xpo_bl = bl['Xpo']
    t_vicon = bl['t_vicon']
    pos_vicon = bl['pos_vicon']

    for method_key, method_dict, method_style, method_label_prefix in [
        ('tac', ds['dr_eskf_tac'], STYLE_TAC, 'DR-ESKF-TAC'),
        ('cdc', ds['dr_eskf_cdc'], STYLE_CDC, 'DR-ESKF-CDC'),
    ]:
        method_dir = os.path.join(fig_dir, method_key)
        os.makedirs(method_dir, exist_ok=True)

        for key, dr_info in method_dict.items():
            dr = dr_info['data']
            t_dr = dr['t']
            Xpo_dr = dr['Xpo']

            # Build label from theta values
            if 'theta_w' in dr_info:
                param_label = r'$\theta_w$=%.0e, $\theta_v$=%.0e' % (
                    dr_info['theta_w'], dr_info['theta_v'])
            elif 'theta_x' in dr_info:
                param_label = r'$\theta_x$=%.0e, $\theta_v$=%.0e' % (
                    dr_info['theta_x'], dr_info['theta_v'])
            else:
                param_label = key

            # --- Position comparison ---
            fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
            labels_xyz = ['X', 'Y', 'Z']
            for i, ax in enumerate(axes):
                ax.plot(t_vicon, pos_vicon[:, i], linewidth=1.5, alpha=0.8,
                        label='Ground Truth', **STYLE_GT)
                ax.plot(t_bl, Xpo_bl[:, i], linewidth=1.5, alpha=0.8,
                        label='ESKF', **STYLE_ESKF)
                ax.plot(t_dr, Xpo_dr[:, i], linewidth=1.5, alpha=0.8,
                        label='%s (%s)' % (method_label_prefix, param_label),
                        **method_style)
                ax.set_ylabel('%s [m]' % labels_xyz[i])
                if i == 0:
                    ax.legend(loc='upper right', fontsize=8)
            axes[-1].set_xlabel('Time [s]')
            fig.suptitle('Position: %s' % ds_name, fontsize=13)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            fig.savefig(os.path.join(method_dir, '%s_pos.pdf' % key))
            plt.close(fig)

            # --- Error comparison ---
            err_bl = bl['pos_error']
            err_dr = dr['pos_error']
            fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
            for i, ax in enumerate(axes):
                ax.plot(t_bl, err_bl[:, i], linewidth=1.2, alpha=0.8,
                        label='ESKF', **STYLE_ESKF)
                ax.plot(t_dr, err_dr[:, i], linewidth=1.2, alpha=0.8,
                        label='%s (%s)' % (method_label_prefix, param_label),
                        **method_style)
                ax.axhline(0, color='gray', linewidth=0.5, linestyle='-')
                ax.set_ylabel('Error %s [m]' % labels_xyz[i])
                if i == 0:
                    ax.legend(loc='upper right', fontsize=8)
            axes[-1].set_xlabel('Time [s]')
            fig.suptitle('Position Error: %s' % ds_name, fontsize=13)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            fig.savefig(os.path.join(method_dir, '%s_err.pdf' % key))
            plt.close(fig)


# ============================================================
#  Per-dataset: side-by-side heatmaps
# ============================================================
def plot_heatmap_single(ds, theta_w_list, theta_x_list, theta_v_list, fig_dir):
    '''RMS and improvement heatmaps for one dataset (TAC left, CDC right).'''
    os.makedirs(fig_dir, exist_ok=True)

    bl_rms = ds['baseline']['rms_all']

    tac_rms = _build_grid(ds['dr_eskf_tac'], theta_w_list, theta_v_list, 'tw')
    cdc_rms = _build_grid(ds['dr_eskf_cdc'], theta_x_list, theta_v_list, 'tx')

    tac_imp = (bl_rms - tac_rms) / bl_rms * 100.0
    cdc_imp = (bl_rms - cdc_rms) / bl_rms * 100.0

    # --- RMS heatmap ---
    all_vals = np.concatenate([tac_rms[~np.isnan(tac_rms)].ravel(),
                                cdc_rms[~np.isnan(cdc_rms)].ravel()])
    if len(all_vals) > 0:
        rms_norm = Normalize(vmin=all_vals.min(), vmax=all_vals.max())
    else:
        rms_norm = None

    fig = _draw_sidebyside_heatmaps(
        tac_rms, cdc_rms, theta_w_list, theta_x_list, theta_v_list,
        cmap='YlOrRd', norm=rms_norm, annot_fmt='%.3f',
        suptitle='Baseline ESKF: %.3f m' % bl_rms,
        cbar_label='RMS Position Error [m]')
    fig.savefig(os.path.join(fig_dir, 'heatmap_rms.pdf'))
    plt.close(fig)

    # --- Improvement % heatmap ---
    all_imp = np.concatenate([tac_imp[~np.isnan(tac_imp)].ravel(),
                               cdc_imp[~np.isnan(cdc_imp)].ravel()])
    if len(all_imp) > 0:
        imp_min, imp_max = all_imp.min(), all_imp.max()
    else:
        imp_min, imp_max = -1.0, 1.0
    pad = max(abs(imp_min), abs(imp_max)) * 0.05
    if pad < 0.1:
        pad = 0.1
    norm = TwoSlopeNorm(
        vmin=min(imp_min - pad, -pad),
        vcenter=0,
        vmax=max(imp_max + pad, pad))

    fig = _draw_sidebyside_heatmaps(
        tac_imp, cdc_imp, theta_w_list, theta_x_list, theta_v_list,
        cmap='RdBu', norm=norm, annot_fmt='%+.1f%%',
        baseline_val=0.0, mark_best=True,
        suptitle='Positive = DR-ESKF better than ESKF',
        cbar_label='Improvement over Baseline [%]')
    fig.savefig(os.path.join(fig_dir, 'heatmap_improvement.pdf'))
    plt.close(fig)

    # --- NEES heatmap ---
    tac_nees = _build_grid(ds['dr_eskf_tac'], theta_w_list, theta_v_list, 'tw',
                           value_key='nees_mean')
    cdc_nees = _build_grid(ds['dr_eskf_cdc'], theta_x_list, theta_v_list, 'tx',
                           value_key='nees_mean')

    all_nees = np.concatenate([tac_nees[~np.isnan(tac_nees)].ravel(),
                               cdc_nees[~np.isnan(cdc_nees)].ravel()])
    bl_nees = ds['baseline'].get('nees_mean', np.nan)
    if not np.isnan(bl_nees):
        all_nees = np.concatenate([all_nees, [bl_nees]])

    if len(all_nees) > 0:
        nees_min = max(all_nees.min(), 0.1)  # floor to avoid 0
        nees_max = all_nees.max()
        # Diverging colormap centered at dof=3 (ideal NEES for position)
        dof = 3.0
        pad_nees = 0.5
        nees_norm = TwoSlopeNorm(
            vmin=min(nees_min - pad_nees, dof - pad_nees),
            vcenter=dof,
            vmax=max(nees_max + pad_nees, dof + pad_nees))
    else:
        nees_norm = None

    bl_nees_str = '%.2f' % bl_nees if not np.isnan(bl_nees) else 'N/A'
    fig = _draw_sidebyside_heatmaps(
        tac_nees, cdc_nees, theta_w_list, theta_x_list, theta_v_list,
        cmap='RdBu_r', norm=nees_norm, annot_fmt='%.2f',
        mark_best=False,
        suptitle='Position NEES (dof=3, ideal=3.0) | Baseline: %s' % bl_nees_str,
        cbar_label='Mean Position NEES')
    fig.savefig(os.path.join(fig_dir, 'heatmap_nees.pdf'))
    plt.close(fig)

    return tac_rms, cdc_rms, tac_imp, cdc_imp


# ============================================================
#  Per-dataset: publication figures (bar, trajectory)
# ============================================================
def plot_publication_single(ds, theta_w_list, theta_x_list, theta_v_list, fig_dir):
    '''Publication figures for a single dataset.'''
    os.makedirs(fig_dir, exist_ok=True)

    ds_name = ds['dataset_name']
    bl = ds['baseline']
    bl_rms = bl['rms_all']
    bl_rms_xyz = [bl['rms_x'], bl['rms_y'], bl['rms_z']]

    # Find best TAC and CDC configs
    best_tac_key, best_tac_info = _find_best_config(ds['dr_eskf_tac'])
    best_cdc_key, best_cdc_info = _find_best_config(ds['dr_eskf_cdc'])

    # ---- (a) Bar chart: ESKF vs best TAC vs best CDC (4 subplots) ----
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    axis_labels = ['X', 'Y', 'Z', 'Overall']

    eskf_vals = bl_rms_xyz + [bl_rms]
    tac_vals = ([best_tac_info['rms_x'], best_tac_info['rms_y'],
                 best_tac_info['rms_z'], best_tac_info['rms_all']]
                if best_tac_info else [0] * 4)
    cdc_vals = ([best_cdc_info['rms_x'], best_cdc_info['rms_y'],
                 best_cdc_info['rms_z'], best_cdc_info['rms_all']]
                if best_cdc_info else [0] * 4)

    for ax_i, (ax, lbl) in enumerate(zip(axes, axis_labels)):
        x = np.array([0, 1, 2])
        vals = [eskf_vals[ax_i], tac_vals[ax_i], cdc_vals[ax_i]]
        colors = [COLOR_ESKF, COLOR_TAC, COLOR_CDC]
        bars = ax.bar(x, vals, width=0.6, color=colors,
                      edgecolor='black', linewidth=0.5)
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.001,
                        '%.4f' % h, ha='center', va='bottom', fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(['ESKF', 'TAC', 'CDC'], fontsize=9)
        ax.set_title('%s-axis' % lbl if ax_i < 3 else lbl)
        if ax_i == 0:
            ax.set_ylabel('RMS Error [m]')

    subtitle_parts = [ds_name]
    if best_tac_info:
        subtitle_parts.append(
            r'TAC best: $\theta_w$=%.0e, $\theta_v$=%.0e' %
            (best_tac_info['theta_w'], best_tac_info['theta_v']))
    if best_cdc_info:
        subtitle_parts.append(
            r'CDC best: $\theta_x$=%.0e, $\theta_v$=%.0e' %
            (best_cdc_info['theta_x'], best_cdc_info['theta_v']))
    fig.suptitle(' | '.join(subtitle_parts), fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(fig_dir, 'bar_rms.pdf'))
    plt.close(fig)

    # ---- (b) 3D trajectory: GT + ESKF + best TAC + best CDC ----
    bl_data = ds['baseline']['data']
    pos_vicon = bl_data['pos_vicon']
    anchor_pos = bl_data['anchor_position']

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.xaxis._axinfo["grid"]['color'] = (0.5, 0.5, 0.5, 0.3)
    ax.yaxis._axinfo["grid"]['color'] = (0.5, 0.5, 0.5, 0.3)
    ax.zaxis._axinfo["grid"]['color'] = (0.5, 0.5, 0.5, 0.3)

    ax.plot(pos_vicon[:, 0], pos_vicon[:, 1], pos_vicon[:, 2],
            linewidth=2.0, alpha=0.8, label='Ground Truth', **STYLE_GT)
    ax.plot(bl_data['Xpo'][:, 0], bl_data['Xpo'][:, 1], bl_data['Xpo'][:, 2],
            linewidth=1.5, alpha=0.7, label='ESKF', **STYLE_ESKF)

    if best_tac_key:
        dr_tac = ds['dr_eskf_tac'][best_tac_key]['data']
        ax.plot(dr_tac['Xpo'][:, 0], dr_tac['Xpo'][:, 1], dr_tac['Xpo'][:, 2],
                linewidth=1.5, alpha=0.7,
                label=r'DR-ESKF-TAC ($\theta_w$=%.0e, $\theta_v$=%.0e)' %
                (best_tac_info['theta_w'], best_tac_info['theta_v']),
                **STYLE_TAC)

    if best_cdc_key:
        dr_cdc = ds['dr_eskf_cdc'][best_cdc_key]['data']
        ax.plot(dr_cdc['Xpo'][:, 0], dr_cdc['Xpo'][:, 1], dr_cdc['Xpo'][:, 2],
                linewidth=1.5, alpha=0.7,
                label=r'DR-ESKF-CDC ($\theta_x$=%.0e, $\theta_v$=%.0e)' %
                (best_cdc_info['theta_x'], best_cdc_info['theta_v']),
                **STYLE_CDC)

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
#  Combined: cross-dataset summary figures
# ============================================================
def plot_combined(summary, fig_dir):
    '''Cross-dataset summary: averaged heatmaps, grouped bars, boxplot.'''
    os.makedirs(fig_dir, exist_ok=True)

    theta_w_list = sorted(summary['theta_w_list'])
    theta_v_list = sorted(summary['theta_v_list'])
    theta_x_list = sorted(summary.get('theta_x_list', []))
    has_tac = len(theta_w_list) > 0
    has_cdc = len(theta_x_list) > 0

    ds_names = []
    bl_rms_all = []
    bl_rms_xyz = []
    best_tac_rms_all = []
    best_tac_rms_xyz = []
    best_tac_configs = []
    best_cdc_rms_all = []
    best_cdc_rms_xyz = []
    best_cdc_configs = []
    all_tac_rms_per_ds = []
    all_cdc_rms_per_ds = []
    all_tac_rms_grids = []
    all_cdc_rms_grids = []
    all_tac_imp_grids = []
    all_cdc_imp_grids = []
    all_tac_nees_grids = []
    all_cdc_nees_grids = []
    bl_nees_all = []

    for ds in summary['datasets']:
        ds_name = ds['dataset_name']
        ds_names.append(ds_name)
        bl_rms_val = ds['baseline']['rms_all']
        bl_rms_all.append(bl_rms_val)
        bl_rms_xyz.append([ds['baseline']['rms_x'],
                           ds['baseline']['rms_y'],
                           ds['baseline']['rms_z']])

        # TAC
        tac_dict = ds.get('dr_eskf_tac', {})
        best_tac_key, best_tac_info = _find_best_config(tac_dict)
        if best_tac_info:
            best_tac_rms_all.append(best_tac_info['rms_all'])
            best_tac_rms_xyz.append([best_tac_info['rms_x'],
                                     best_tac_info['rms_y'],
                                     best_tac_info['rms_z']])
            best_tac_configs.append((best_tac_info['theta_w'],
                                     best_tac_info['theta_v']))
        else:
            best_tac_rms_all.append(np.nan)
            best_tac_rms_xyz.append([np.nan, np.nan, np.nan])
            best_tac_configs.append((np.nan, np.nan))
        all_tac_rms_per_ds.append([v['rms_all'] for v in tac_dict.values()])

        bl_nees_all.append(ds.get('baseline', {}).get('nees_mean', np.nan))

        if has_tac:
            tac_grid = _build_grid(tac_dict, theta_w_list, theta_v_list, 'tw')
            all_tac_rms_grids.append(tac_grid)
            all_tac_imp_grids.append((bl_rms_val - tac_grid) / bl_rms_val * 100.0)
            tac_nees_grid = _build_grid(tac_dict, theta_w_list, theta_v_list, 'tw',
                                        value_key='nees_mean')
            all_tac_nees_grids.append(tac_nees_grid)

        # CDC
        cdc_dict = ds.get('dr_eskf_cdc', {})
        best_cdc_key, best_cdc_info = _find_best_config(cdc_dict)
        if best_cdc_info:
            best_cdc_rms_all.append(best_cdc_info['rms_all'])
            best_cdc_rms_xyz.append([best_cdc_info['rms_x'],
                                     best_cdc_info['rms_y'],
                                     best_cdc_info['rms_z']])
            best_cdc_configs.append((best_cdc_info['theta_x'],
                                     best_cdc_info['theta_v']))
        else:
            best_cdc_rms_all.append(np.nan)
            best_cdc_rms_xyz.append([np.nan, np.nan, np.nan])
            best_cdc_configs.append((np.nan, np.nan))
        all_cdc_rms_per_ds.append([v['rms_all'] for v in cdc_dict.values()])

        if has_cdc:
            cdc_grid = _build_grid(cdc_dict, theta_x_list, theta_v_list, 'tx')
            all_cdc_rms_grids.append(cdc_grid)
            all_cdc_imp_grids.append((bl_rms_val - cdc_grid) / bl_rms_val * 100.0)
            cdc_nees_grid = _build_grid(cdc_dict, theta_x_list, theta_v_list, 'tx',
                                        value_key='nees_mean')
            all_cdc_nees_grids.append(cdc_nees_grid)

    ds_names = np.array(ds_names)
    bl_rms_all = np.array(bl_rms_all)
    bl_rms_xyz = np.array(bl_rms_xyz)
    best_tac_rms_all = np.array(best_tac_rms_all)
    best_cdc_rms_all = np.array(best_cdc_rms_all)
    best_tac_rms_xyz = np.array(best_tac_rms_xyz)
    best_cdc_rms_xyz = np.array(best_cdc_rms_xyz)
    n_ds = len(ds_names)

    short_names = []
    for name in ds_names:
        short_names.append(name.replace('const', 'C').replace('trial', 'T').replace('tdoa', 'D'))

    # ---- Averaged side-by-side heatmaps ----
    if has_tac and all_tac_rms_grids:
        avg_tac_rms = np.nanmean(all_tac_rms_grids, axis=0)
        avg_tac_imp = np.nanmean(all_tac_imp_grids, axis=0)
    else:
        avg_tac_rms = np.full((len(theta_w_list), len(theta_v_list)), np.nan)
        avg_tac_imp = np.full((len(theta_w_list), len(theta_v_list)), np.nan)

    if has_cdc and all_cdc_rms_grids:
        avg_cdc_rms = np.nanmean(all_cdc_rms_grids, axis=0)
        avg_cdc_imp = np.nanmean(all_cdc_imp_grids, axis=0)
    else:
        avg_cdc_rms = np.full((len(theta_x_list), len(theta_v_list)), np.nan)
        avg_cdc_imp = np.full((len(theta_x_list), len(theta_v_list)), np.nan)

    avg_bl_rms = np.mean(bl_rms_all)

    if has_tac and has_cdc:
        # Avg RMS heatmap
        all_vals = np.concatenate([avg_tac_rms[~np.isnan(avg_tac_rms)].ravel(),
                                    avg_cdc_rms[~np.isnan(avg_cdc_rms)].ravel()])
        if len(all_vals) > 0:
            rms_norm = Normalize(vmin=all_vals.min(), vmax=all_vals.max())
        else:
            rms_norm = None

        fig = _draw_sidebyside_heatmaps(
            avg_tac_rms, avg_cdc_rms, theta_w_list, theta_x_list, theta_v_list,
            cmap='YlOrRd', norm=rms_norm, annot_fmt='%.3f',
            suptitle='Avg over %d datasets (Baseline: %.3f m)' % (n_ds, avg_bl_rms),
            cbar_label='Avg RMS Position Error [m]')
        fig.savefig(os.path.join(fig_dir, 'avg_heatmap_rms.pdf'))
        plt.close(fig)

        # Avg improvement heatmap
        all_imp = np.concatenate([avg_tac_imp[~np.isnan(avg_tac_imp)].ravel(),
                                   avg_cdc_imp[~np.isnan(avg_cdc_imp)].ravel()])
        if len(all_imp) > 0:
            imp_min, imp_max = all_imp.min(), all_imp.max()
        else:
            imp_min, imp_max = -1.0, 1.0
        pad = max(abs(imp_min), abs(imp_max)) * 0.05
        if pad < 0.1:
            pad = 0.1
        norm = TwoSlopeNorm(
            vmin=min(imp_min - pad, -pad), vcenter=0,
            vmax=max(imp_max + pad, pad))

        fig = _draw_sidebyside_heatmaps(
            avg_tac_imp, avg_cdc_imp, theta_w_list, theta_x_list, theta_v_list,
            cmap='RdBu', norm=norm, annot_fmt='%+.1f%%',
            baseline_val=0.0, mark_best=True,
            suptitle='Positive = DR-ESKF better (N=%d datasets)' % n_ds,
            cbar_label='Avg Improvement over Baseline [%]')
        fig.savefig(os.path.join(fig_dir, 'avg_heatmap_improvement.pdf'))
        plt.close(fig)

    # ---- Averaged NEES heatmap ----
    if has_tac and all_tac_nees_grids:
        avg_tac_nees = np.nanmean(all_tac_nees_grids, axis=0)
    else:
        avg_tac_nees = np.full((len(theta_w_list), len(theta_v_list)), np.nan)
    if has_cdc and all_cdc_nees_grids:
        avg_cdc_nees = np.nanmean(all_cdc_nees_grids, axis=0)
    else:
        avg_cdc_nees = np.full((len(theta_x_list), len(theta_v_list)), np.nan)

    if has_tac and has_cdc:
        all_nees_vals = np.concatenate([
            avg_tac_nees[~np.isnan(avg_tac_nees)].ravel(),
            avg_cdc_nees[~np.isnan(avg_cdc_nees)].ravel()])
        avg_bl_nees = np.nanmean(bl_nees_all)
        if not np.isnan(avg_bl_nees):
            all_nees_vals = np.concatenate([all_nees_vals, [avg_bl_nees]])

        if len(all_nees_vals) > 0:
            dof = 3.0
            nees_min = max(all_nees_vals.min(), 0.1)
            nees_max = all_nees_vals.max()
            pad_nees = 0.5
            nees_norm = TwoSlopeNorm(
                vmin=min(nees_min - pad_nees, dof - pad_nees),
                vcenter=dof,
                vmax=max(nees_max + pad_nees, dof + pad_nees))
        else:
            nees_norm = None

        bl_nees_str = '%.2f' % avg_bl_nees if not np.isnan(avg_bl_nees) else 'N/A'
        fig = _draw_sidebyside_heatmaps(
            avg_tac_nees, avg_cdc_nees, theta_w_list, theta_x_list, theta_v_list,
            cmap='RdBu_r', norm=nees_norm, annot_fmt='%.2f',
            mark_best=False,
            suptitle='Avg Position NEES (dof=3, ideal=3.0) | Baseline: %s (N=%d)' %
                     (bl_nees_str, n_ds),
            cbar_label='Avg Mean Position NEES')
        fig.savefig(os.path.join(fig_dir, 'avg_heatmap_nees.pdf'))
        plt.close(fig)

    # ---- Grouped bar chart: 3-group bars per dataset ----
    fig, ax = plt.subplots(figsize=(max(6, n_ds * 1.8), 4.5))
    x = np.arange(n_ds)
    width = 0.25
    bars1 = ax.bar(x - width, bl_rms_all, width,
                   label='ESKF', color=COLOR_ESKF, edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x, best_tac_rms_all, width,
                   label='DR-ESKF-TAC (Best)', color=COLOR_TAC,
                   edgecolor='black', linewidth=0.5)
    bars3 = ax.bar(x + width, best_cdc_rms_all, width,
                   label='DR-ESKF-CDC (Best)', color=COLOR_CDC,
                   edgecolor='black', linewidth=0.5)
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
    ax.set_title('ESKF vs DR-ESKF-TAC vs DR-ESKF-CDC: Overall Position RMS')
    valid_max = np.nanmax([bl_rms_all.max(),
                           np.nanmax(best_tac_rms_all),
                           np.nanmax(best_cdc_rms_all)])
    ax.set_ylim(0, valid_max * 1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'bar_rms_all_datasets.pdf'))
    plt.close(fig)

    # ---- Paired improvement % bars per dataset ----
    tac_imp_pct = (bl_rms_all - best_tac_rms_all) / bl_rms_all * 100.0
    cdc_imp_pct = (bl_rms_all - best_cdc_rms_all) / bl_rms_all * 100.0

    fig, ax = plt.subplots(figsize=(max(6, n_ds * 1.4), 4))
    width = 0.35
    bars_tac = ax.bar(x - width / 2, tac_imp_pct, width,
                      label='DR-ESKF-TAC', color=COLOR_TAC,
                      edgecolor='black', linewidth=0.5)
    bars_cdc = ax.bar(x + width / 2, cdc_imp_pct, width,
                      label='DR-ESKF-CDC', color=COLOR_CDC,
                      edgecolor='black', linewidth=0.5)
    ax.axhline(0, color='black', linewidth=0.8)
    for bars in [bars_tac, bars_cdc]:
        for bar in bars:
            h = bar.get_height()
            if np.isnan(h):
                continue
            va = 'bottom' if h >= 0 else 'top'
            ax.text(bar.get_x() + bar.get_width() / 2, h + (0.2 if h >= 0 else -0.2),
                    '%+.1f%%' % h, ha='center', va=va, fontsize=7, fontweight='bold')
    ax.set_ylabel('Improvement over Baseline [%]')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=30, ha='right', fontsize=9)
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title('DR-ESKF Improvement over ESKF Baseline')
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'improvement_pct_all.pdf'))
    plt.close(fig)

    # ---- Box plot: TAC and CDC distributions with ESKF baseline ----
    fig, ax = plt.subplots(figsize=(max(6, n_ds * 1.4), 4.5))
    positions_tac = x - 0.2
    positions_cdc = x + 0.2
    box_width = 0.3

    if any(len(v) > 0 for v in all_tac_rms_per_ds):
        bp_tac = ax.boxplot(
            [v if len(v) > 0 else [np.nan] for v in all_tac_rms_per_ds],
            positions=positions_tac, widths=box_width,
            patch_artist=True, showmeans=True,
            meanprops=dict(marker='D', markerfacecolor=COLOR_TAC, markersize=4),
            medianprops=dict(color='black', linewidth=1.2))
        for patch in bp_tac['boxes']:
            patch.set_facecolor(COLOR_TAC)
            patch.set_alpha(0.3)
            patch.set_edgecolor(COLOR_TAC)
            patch.set_linewidth(0.8)

    if any(len(v) > 0 for v in all_cdc_rms_per_ds):
        bp_cdc = ax.boxplot(
            [v if len(v) > 0 else [np.nan] for v in all_cdc_rms_per_ds],
            positions=positions_cdc, widths=box_width,
            patch_artist=True, showmeans=True,
            meanprops=dict(marker='D', markerfacecolor=COLOR_CDC, markersize=4),
            medianprops=dict(color='black', linewidth=1.2))
        for patch in bp_cdc['boxes']:
            patch.set_facecolor(COLOR_CDC)
            patch.set_alpha(0.3)
            patch.set_edgecolor(COLOR_CDC)
            patch.set_linewidth(0.8)

    ax.scatter(x, bl_rms_all, color=COLOR_ESKF, marker='s', s=60, zorder=5,
               label='ESKF Baseline', edgecolors='black', linewidths=0.5)

    # Legend patches
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLOR_TAC, alpha=0.3, edgecolor=COLOR_TAC, label='TAC distribution'),
        Patch(facecolor=COLOR_CDC, alpha=0.3, edgecolor=COLOR_CDC, label='CDC distribution'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=COLOR_ESKF,
                    markersize=8, label='ESKF Baseline'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

    ax.set_ylabel('RMS Position Error [m]')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=30, ha='right', fontsize=9)
    ax.set_title('DR-ESKF RMS Distribution vs Baseline')
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'boxplot_rms_all.pdf'))
    plt.close(fig)

    # ---- Print summary table ----
    print('\n' + '=' * 130)
    print('  SWEEP RESULTS SUMMARY')
    print('=' * 130)
    print('%-25s  %10s  |  %10s  %8s  %-18s  |  %10s  %8s  %-18s' %
          ('Dataset', 'ESKF RMS',
           'TAC RMS', 'Improv.', 'Best (tw, tv)',
           'CDC RMS', 'Improv.', 'Best (tx, tv)'))
    print('-' * 130)
    for i, ds_name in enumerate(ds_names):
        tac_imp = tac_imp_pct[i] if not np.isnan(tac_imp_pct[i]) else 0.0
        cdc_imp = cdc_imp_pct[i] if not np.isnan(cdc_imp_pct[i]) else 0.0
        tw, tv_tac = best_tac_configs[i]
        tx, tv_cdc = best_cdc_configs[i]

        tac_rms_str = '%.4f' % best_tac_rms_all[i] if not np.isnan(best_tac_rms_all[i]) else '   N/A'
        cdc_rms_str = '%.4f' % best_cdc_rms_all[i] if not np.isnan(best_cdc_rms_all[i]) else '   N/A'
        tac_imp_str = '%+7.1f%%' % tac_imp if not np.isnan(best_tac_rms_all[i]) else '    N/A'
        cdc_imp_str = '%+7.1f%%' % cdc_imp if not np.isnan(best_cdc_rms_all[i]) else '    N/A'
        tac_cfg_str = '(%.0e, %.0e)' % (tw, tv_tac) if not np.isnan(tw) else 'N/A'
        cdc_cfg_str = '(%.0e, %.0e)' % (tx, tv_cdc) if not np.isnan(tx) else 'N/A'

        print('%-25s  %10.4f  |  %10s  %8s  %-18s  |  %10s  %8s  %-18s' %
              (ds_name, bl_rms_all[i],
               tac_rms_str, tac_imp_str, tac_cfg_str,
               cdc_rms_str, cdc_imp_str, cdc_cfg_str))

    print('-' * 130)
    avg_tac = np.nanmean(best_tac_rms_all)
    avg_cdc = np.nanmean(best_cdc_rms_all)
    avg_tac_imp = np.nanmean(tac_imp_pct)
    avg_cdc_imp = np.nanmean(cdc_imp_pct)
    print('%-25s  %10.4f  |  %10.4f  %+7.1f%%  %-18s  |  %10.4f  %+7.1f%%  %-18s' %
          ('AVERAGE', np.mean(bl_rms_all),
           avg_tac, avg_tac_imp, '',
           avg_cdc, avg_cdc_imp, ''))
    print('=' * 130 + '\n')


def get_const_name(ds_name):
    '''Extract constellation name, e.g. "const1-trial1-tdoa2" -> "const1".'''
    return ds_name.split('-')[0]


def get_tdoa_mode(ds_name):
    '''Extract TDoA mode, e.g. "const3-trial1-tdoa2" -> "tdoa2".'''
    for part in ds_name.split('-'):
        if part.startswith('tdoa'):
            return part
    return 'unknown'


# ============================================================
#  Main
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot sweep experiment results')
    parser.add_argument('--results_dir', type=str, default=DEFAULT_RESULTS_DIR,
                        help='Directory containing sweep results (default: results/sweep)')
    parser.add_argument('--consts', type=int, nargs='+', default=None,
                        help='Filter by constellation number (e.g. --consts 3)')
    parser.add_argument('--datasets', type=str, nargs='+', default=None,
                        help='Only plot these datasets (e.g. const1-trial1-tdoa2)')
    parser.add_argument('--no_per_config', action='store_true',
                        help='Skip per-configuration time-series plots')
    parser.add_argument('--save_only', action='store_true',
                        help='Save figures without displaying')
    args = parser.parse_args()

    if args.save_only:
        matplotlib.use('Agg')

    print('Loading sweep results from %s ...' % args.results_dir)
    summary = load_sweep_results(args.results_dir, filter_datasets=args.datasets,
                                  filter_consts=args.consts)
    print('  Loaded %d datasets\n' % len(summary['datasets']))

    if not summary['datasets']:
        print('ERROR: No datasets found. Check --datasets filter.')
        sys.exit(1)

    theta_w_list = sorted(summary['theta_w_list'])
    theta_v_list = sorted(summary['theta_v_list'])
    theta_x_list = sorted(summary.get('theta_x_list', []))
    fig_base = os.path.join(args.results_dir, 'figures')

    # Group datasets by constellation
    from collections import OrderedDict
    const_groups = OrderedDict()
    for ds in summary['datasets']:
        ds_name = ds['dataset_name']
        cname = ds.get('const_name', get_const_name(ds_name))
        if cname not in const_groups:
            const_groups[cname] = []
        const_groups[cname].append(ds)

    # ---- Per-constellation, per-dataset directories ----
    for const_name, ds_list in const_groups.items():
        print('=== %s (%d datasets) ===' % (const_name, len(ds_list)))

        for ds in ds_list:
            ds_name = ds['dataset_name']
            ds_fig_dir = os.path.join(fig_base, const_name, ds_name)
            print('  Plotting %s ...' % ds_name)

            if not args.no_per_config:
                pc_dir = os.path.join(ds_fig_dir, 'per_config')
                plot_per_config(ds, pc_dir)
                print('    per_config/ done')

            plot_heatmap_single(ds, theta_w_list, theta_x_list, theta_v_list,
                                ds_fig_dir)
            print('    heatmaps done')

            plot_publication_single(ds, theta_w_list, theta_x_list, theta_v_list,
                                    ds_fig_dir)
            print('    publication figs done')

        # Per-constellation combined, separated by TDoA mode
        tdoa_groups = OrderedDict()
        for ds in ds_list:
            tdoa = get_tdoa_mode(ds['dataset_name'])
            if tdoa not in tdoa_groups:
                tdoa_groups[tdoa] = []
            tdoa_groups[tdoa].append(ds)

        for tdoa, tdoa_ds_list in tdoa_groups.items():
            if len(tdoa_ds_list) > 1:
                combined_dir = os.path.join(fig_base, const_name, 'combined_%s' % tdoa)
                print('  Plotting %s %s combined ...' % (const_name, tdoa))
                tdoa_summary = {
                    'theta_w_list': summary['theta_w_list'],
                    'theta_v_list': summary['theta_v_list'],
                    'theta_x_list': summary.get('theta_x_list', []),
                    'datasets': tdoa_ds_list,
                }
                plot_combined(tdoa_summary, combined_dir)
                print('    combined_%s/ done' % tdoa)

    # ---- Global combined across all constellations ----
    if len(const_groups) > 1:
        global_combined_dir = os.path.join(fig_base, 'combined')
        print('\nPlotting global combined figures (all constellations) ...')
        plot_combined(summary, global_combined_dir)
        print('  combined/ done')

    if not args.save_only:
        plt.show()

    print('\nDone. Figures saved to %s' % fig_base)
