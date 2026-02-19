'''
    DR-ESKF Evaluation Pipeline

    Computes standard evaluation metrics (ATE, RPE, NEES, NIS) from sweep
    results produced by sweep.py.  Ports the mathematical approach from
    ov_eval (C++/ROS) to pure-Python (numpy/scipy).

    Usage:
        python dr_eval_util.py                             # defaults
        python dr_eval_util.py --results_dir results/sweep
        python dr_eval_util.py --consts 3 --methods baseline best_tac best_cdc
        python dr_eval_util.py --rpe_segments 8,16,24,32 --alpha 0.05
        python dr_eval_util.py --save_only                 # Agg backend

    Output structure:
        results/eval/
        ├── eval_summary.json
        ├── eval_summary.csv
        └── figures/
            └── const3/
                ├── const3-trial1-tdoa2/
                │   ├── ate_cdf.pdf
                │   ├── rpe_curve.pdf
                │   ├── nees_baseline.pdf
                │   ├── nees_best_tac.pdf
                │   ├── ...
                │   ├── nis_baseline.pdf
                │   └── ...
                ├── const3-trial2-tdoa2/
                │   └── ...
                └── combined/
                    ├── ate_rmse_bar.pdf
                    ├── ate_cdf_overlay.pdf
                    ├── rpe_curve_avg.pdf
                    ├── nees_summary_bar.pdf
                    └── nis_summary_bar.pdf
'''
#!/usr/bin/env python3
import argparse
import os
import sys
import json
import csv
import numpy as np
from collections import OrderedDict
from scipy import interpolate
from scipy.stats import chi2

import matplotlib
import matplotlib.pyplot as plt

# ---------- Publication-quality defaults (same as plot_sweep.py) ---------- #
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

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DEFAULT_RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results', 'sweep')
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, 'results', 'eval')

# Colorblind-safe color scheme (same as plot_sweep.py)
COLOR_ESKF = '#4878CF'
COLOR_TAC = '#2ca02c'
COLOR_CDC = '#E8853D'
COLOR_GT = '#333333'

METHOD_STYLES = {
    'baseline': dict(color=COLOR_ESKF, linestyle='-', label='ESKF'),
    'best_tac': dict(color=COLOR_TAC, linestyle='--', label='DR-ESKF-TAC'),
    'best_cdc': dict(color=COLOR_CDC, linestyle='-.', label='DR-ESKF-CDC'),
}


def _get_const_name(ds_name):
    '''Extract constellation name, e.g. "const3-trial1-tdoa2" -> "const3".'''
    return ds_name.split('-')[0]


def _short_ds_name(ds_name):
    '''Short name for axis labels, e.g. "const3-trial1-tdoa2" -> "C3-T1-D2".'''
    return ds_name.replace('const', 'C').replace('trial', 'T').replace('tdoa', 'D')


# ============================================================
#  Statistics class (port of ov_eval::Statistics)
# ============================================================
class Statistics:
    '''Scalar time-series statistics, ported from ov_eval::Statistics.

    Improvements over ov_eval:
      - Proper percentiles via np.percentile (ov_eval uses mean + 2.326*std)
      - Vectorized numpy operations
      - to_dict() for JSON serialization
    '''

    def __init__(self, values=None, timestamps=None):
        self.timestamps = np.array(timestamps) if timestamps is not None else np.array([])
        self.values = np.array(values, dtype=float) if values is not None else np.array([])
        self.rmse = 0.0
        self.mean = 0.0
        self.median = 0.0
        self.std = 0.0
        self.max = 0.0
        self.min = 0.0
        self.p90 = 0.0
        self.p95 = 0.0
        self.p99 = 0.0
        if len(self.values) > 0:
            self.calculate()

    def calculate(self):
        v = self.values
        if len(v) == 0:
            return
        self.mean = float(np.mean(v))
        self.rmse = float(np.sqrt(np.mean(v ** 2)))
        self.median = float(np.median(v))
        self.std = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        self.min = float(np.min(v))
        self.max = float(np.max(v))
        self.p90 = float(np.percentile(v, 90))
        self.p95 = float(np.percentile(v, 95))
        self.p99 = float(np.percentile(v, 99))

    def to_dict(self):
        return {
            'count': len(self.values),
            'rmse': self.rmse,
            'mean': self.mean,
            'median': self.median,
            'std': self.std,
            'min': self.min,
            'max': self.max,
            'p90': self.p90,
            'p95': self.p95,
            'p99': self.p99,
        }


# ============================================================
#  ATE computation (port of ResultTrajectory::calculate_ate)
# ============================================================
def compute_ate(pos_error, q_list=None, q_gt=None):
    '''Compute Absolute Trajectory Error.

    Parameters
    ----------
    pos_error : (K, 3) array — already computed position error from npz
    q_list    : (K, 4) array — estimated quaternions [w, x, y, z] (optional)
    q_gt      : (K, 4) array — GT quaternions at estimate times (optional)

    Returns
    -------
    ate_pos : Statistics — position ATE (L2 norm per timestep)
    ate_ori : Statistics or None — orientation ATE in degrees (if quats available)
    '''
    ate_pos_vals = np.linalg.norm(pos_error, axis=1)
    ate_pos = Statistics(ate_pos_vals)

    ate_ori = None
    if q_list is not None and q_gt is not None:
        ori_errs = []
        for i in range(len(q_list)):
            ori_err = _quat_angle_error(q_list[i], q_gt[i])
            ori_errs.append(ori_err)
        ate_ori = Statistics(np.array(ori_errs))

    return ate_pos, ate_ori


def _quat_to_rot(q):
    '''Convert quaternion [w, x, y, z] to 3x3 rotation matrix.'''
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)]
    ])


def _log_so3(R):
    '''Logarithmic map SO(3) -> so(3). Returns 3-vector (rotation vector).'''
    cos_angle = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos_angle)
    if abs(angle) < 1e-10:
        return np.zeros(3)
    factor = angle / (2.0 * np.sin(angle))
    return factor * np.array([R[2, 1] - R[1, 2],
                              R[0, 2] - R[2, 0],
                              R[1, 0] - R[0, 1]])


def _quat_angle_error(q_est, q_gt):
    '''Orientation error in degrees: ||log(R_est^T * R_gt)||.'''
    R_est = _quat_to_rot(q_est)
    R_gt = _quat_to_rot(q_gt)
    e_R = R_est.T @ R_gt
    return np.degrees(np.linalg.norm(_log_so3(e_R)))


# ============================================================
#  RPE computation (port of ResultTrajectory::calculate_rpe)
# ============================================================
def compute_rpe(t, Xpo, t_vicon, pos_vicon, segment_lengths):
    '''Compute Relative Pose Error for given segment lengths.

    Uses binary search (O(N log N)) instead of ov_eval's O(N^2) scan.

    Parameters
    ----------
    t            : (K,) array — filter timestamps
    Xpo          : (K, 6) array — posterior states [x,y,z,vx,vy,vz]
    t_vicon      : (M,) array — GT timestamps
    pos_vicon    : (M, 3) array — GT positions
    segment_lengths : list of float — segment lengths in meters

    Returns
    -------
    rpe_results : dict of {segment_length: Statistics}
    '''
    # Interpolate GT to estimate timestamps
    f_x = interpolate.splrep(t_vicon, pos_vicon[:, 0], s=0.5)
    f_y = interpolate.splrep(t_vicon, pos_vicon[:, 1], s=0.5)
    f_z = interpolate.splrep(t_vicon, pos_vicon[:, 2], s=0.5)
    gt_x = interpolate.splev(t, f_x)
    gt_y = interpolate.splev(t, f_y)
    gt_z = interpolate.splev(t, f_z)
    gt_pos = np.column_stack([gt_x, gt_y, gt_z])

    # Compute accumulated distances along GT trajectory
    diffs = np.diff(gt_pos, axis=0)
    seg_dists = np.linalg.norm(diffs, axis=1)
    accum = np.zeros(len(gt_pos))
    accum[1:] = np.cumsum(seg_dists)

    est_pos = Xpo[:, 0:3]

    rpe_results = {}
    for distance in segment_lengths:
        rpe_vals = []
        max_dist_diff = 0.5  # same tolerance as ov_eval

        for i in range(len(accum)):
            target = accum[i] + distance
            # Binary search for closest match
            j = np.searchsorted(accum, target)
            # Check j-1 and j for closest
            best_idx = -1
            best_err = max_dist_diff
            for candidate in [j - 1, j]:
                if 0 <= candidate < len(accum) and candidate > i:
                    err = abs(accum[candidate] - target)
                    if err < best_err:
                        best_err = err
                        best_idx = candidate

            if best_idx == -1:
                continue

            # Relative position: translation from start to end
            rel_gt = gt_pos[best_idx] - gt_pos[i]
            rel_est = est_pos[best_idx] - est_pos[i]
            rpe_vals.append(np.linalg.norm(rel_gt - rel_est))

        if len(rpe_vals) > 0:
            rpe_results[distance] = Statistics(np.array(rpe_vals))
        else:
            rpe_results[distance] = Statistics()

    return rpe_results


# ============================================================
#  NEES computation (port of ResultTrajectory::calculate_nees)
# ============================================================
def compute_nees(pos_error, Ppo, q_list=None, q_gt=None, alpha=0.05):
    '''Compute Normalized Estimation Error Squared.

    Parameters
    ----------
    pos_error : (K, 3) array
    Ppo       : (K, 9, 9) array — posterior covariance (error-state)
    q_list    : (K, 4) optional — estimated quaternions
    q_gt      : (K, 4) optional — GT quaternions at estimate times
    alpha     : float — significance level for chi-square bounds

    Returns
    -------
    nees_pos : dict with 'values', 'mean', 'pass_rate', 'in_band', 'dof', 'bounds'
    nees_ori : dict or None (same structure)
    '''
    K = len(pos_error)

    # Position NEES: err^T P_pos^{-1} err, dof=3
    P_pos = Ppo[:, 0:3, 0:3]

    # Batched solve: np.linalg.solve(P_pos, pos_error) for each k
    # pos_error is (K,3), need (K,3,1) for solve
    pos_err_col = pos_error[:, :, np.newaxis]  # (K, 3, 1)
    try:
        solved = np.linalg.solve(P_pos, pos_err_col)  # (K, 3, 1)
        nees_pos_vals = np.squeeze(
            np.einsum('kij,kij->k', pos_err_col, solved).reshape(-1))
    except np.linalg.LinAlgError:
        # Fallback: per-timestep with pseudoinverse
        nees_pos_vals = np.zeros(K)
        for k in range(K):
            try:
                s = np.linalg.solve(P_pos[k], pos_error[k])
                nees_pos_vals[k] = pos_error[k] @ s
            except np.linalg.LinAlgError:
                nees_pos_vals[k] = np.nan

    # Filter out NaN
    valid_mask = ~np.isnan(nees_pos_vals)
    nees_pos_valid = nees_pos_vals[valid_mask]

    dof_pos = 3
    lb_pos = chi2.ppf(alpha / 2, dof_pos)
    ub_pos = chi2.ppf(1 - alpha / 2, dof_pos)

    in_band_pos = np.sum((nees_pos_valid >= lb_pos) & (nees_pos_valid <= ub_pos))
    pass_rate_pos = float(in_band_pos / len(nees_pos_valid)) if len(nees_pos_valid) > 0 else 0.0

    # Time-averaged band check
    N = len(nees_pos_valid)
    mean_nees_pos = float(np.mean(nees_pos_valid)) if N > 0 else 0.0
    if N > 0:
        lb_avg = chi2.ppf(alpha / 2, N * dof_pos) / N
        ub_avg = chi2.ppf(1 - alpha / 2, N * dof_pos) / N
        mean_in_band_pos = bool(lb_avg <= mean_nees_pos <= ub_avg)
    else:
        lb_avg, ub_avg = 0.0, 0.0
        mean_in_band_pos = False

    nees_pos = {
        'values': nees_pos_vals,
        'mean': mean_nees_pos,
        'pass_rate': pass_rate_pos,
        'in_band': mean_in_band_pos,
        'dof': dof_pos,
        'bounds': (float(lb_pos), float(ub_pos)),
        'avg_bounds': (float(lb_avg), float(ub_avg)),
    }

    # Orientation NEES
    nees_ori = None
    if q_list is not None and q_gt is not None:
        dof_ori = 3
        P_ori = Ppo[:, 6:9, 6:9]
        ori_errors = np.zeros((K, 3))
        for k in range(K):
            R_gt = _quat_to_rot(q_gt[k])
            R_est = _quat_to_rot(q_list[k])
            # e_R = -log(R_gt * R_est^T)  (matches ov_eval convention)
            e_R = R_gt @ R_est.T
            ori_errors[k] = -_log_so3(e_R)

        nees_ori_vals = np.zeros(K)
        for k in range(K):
            try:
                s = np.linalg.solve(P_ori[k], ori_errors[k])
                nees_ori_vals[k] = ori_errors[k] @ s
            except np.linalg.LinAlgError:
                nees_ori_vals[k] = np.nan

        valid_ori = ~np.isnan(nees_ori_vals)
        nees_ori_valid = nees_ori_vals[valid_ori]

        lb_ori = chi2.ppf(alpha / 2, dof_ori)
        ub_ori = chi2.ppf(1 - alpha / 2, dof_ori)
        in_band_ori = np.sum((nees_ori_valid >= lb_ori) & (nees_ori_valid <= ub_ori))
        pass_rate_ori = float(in_band_ori / len(nees_ori_valid)) if len(nees_ori_valid) > 0 else 0.0

        N_ori = len(nees_ori_valid)
        mean_nees_ori = float(np.mean(nees_ori_valid)) if N_ori > 0 else 0.0
        if N_ori > 0:
            lb_avg_ori = chi2.ppf(alpha / 2, N_ori * dof_ori) / N_ori
            ub_avg_ori = chi2.ppf(1 - alpha / 2, N_ori * dof_ori) / N_ori
            mean_in_band_ori = bool(lb_avg_ori <= mean_nees_ori <= ub_avg_ori)
        else:
            lb_avg_ori, ub_avg_ori = 0.0, 0.0
            mean_in_band_ori = False

        nees_ori = {
            'values': nees_ori_vals,
            'mean': mean_nees_ori,
            'pass_rate': pass_rate_ori,
            'in_band': mean_in_band_ori,
            'dof': dof_ori,
            'bounds': (float(lb_ori), float(ub_ori)),
            'avg_bounds': (float(lb_avg_ori), float(ub_avg_ori)),
        }

    return nees_pos, nees_ori


# ============================================================
#  NIS computation (new — no ov_eval equivalent)
# ============================================================
def compute_nis(nis_csv_path, alpha=0.05):
    '''Compute NIS statistics from a .nis.csv file.

    Parameters
    ----------
    nis_csv_path : str — path to .nis.csv
    alpha        : float — significance level

    Returns
    -------
    nis_result : dict or None
    '''
    if not os.path.isfile(nis_csv_path):
        return None

    try:
        data = np.loadtxt(nis_csv_path, delimiter=',', skiprows=1)
    except Exception:
        return None

    if data.ndim == 1:
        data = data.reshape(1, -1)
    if len(data) == 0:
        return None

    timestamps = data[:, 0]
    nis_values = data[:, 1]
    dofs = data[:, 2].astype(int)

    # Per-update chi-square gate check (most are dof=1)
    in_band = 0
    for i in range(len(nis_values)):
        dof = dofs[i]
        lb = chi2.ppf(alpha / 2, dof)
        ub = chi2.ppf(1 - alpha / 2, dof)
        if lb <= nis_values[i] <= ub:
            in_band += 1

    pass_rate = float(in_band / len(nis_values))

    # Aggregated: normalized = sum(nis) / sum(dof)
    total_nis = float(np.sum(nis_values))
    total_dof = int(np.sum(dofs))
    norm_total = total_nis / total_dof if total_dof > 0 else 0.0

    # Check if aggregated mean is in chi-square band
    if total_dof > 0:
        lb_agg = chi2.ppf(alpha / 2, total_dof) / total_dof
        ub_agg = chi2.ppf(1 - alpha / 2, total_dof) / total_dof
        norm_in_band = bool(lb_agg <= norm_total <= ub_agg)
    else:
        lb_agg, ub_agg = 0.0, 0.0
        norm_in_band = False

    # Per-update bounds (assuming most common dof=1)
    common_dof = int(np.median(dofs))
    lb_per = chi2.ppf(alpha / 2, common_dof)
    ub_per = chi2.ppf(1 - alpha / 2, common_dof)

    return {
        'timestamps': timestamps,
        'values': nis_values,
        'dofs': dofs,
        'pass_rate': pass_rate,
        'norm_total': norm_total,
        'norm_in_band': norm_in_band,
        'count': len(nis_values),
        'total_dof': total_dof,
        'per_bounds': (float(lb_per), float(ub_per)),
        'agg_bounds': (float(lb_agg), float(ub_agg)),
    }


# ============================================================
#  Data loading (adapted from plot_sweep.py)
# ============================================================
def _find_best_config(method_dict, criterion='rms_all'):
    '''Return (best_key, best_info) by the given criterion.

    Supported criteria (from sweep_summary.json, no re-evaluation needed):
      - rms_all, rms_x, rms_y, rms_z: minimize the given RMS field
    '''
    if not method_dict:
        return None, None
    best_key = min(method_dict, key=lambda k: method_dict[k].get(criterion, float('inf')))
    return best_key, method_dict[best_key]


def _find_best_config_nees(method_dict, segment_lengths, alpha=0.05):
    '''Return (best_key, best_info) by NEES closest to dof=3.

    Requires evaluating each config's NEES — more expensive than RMS-based selection.
    '''
    if not method_dict:
        return None, None

    dof = 3  # position NEES dof
    best_key = None
    best_dist = float('inf')

    for key, info in method_dict.items():
        npz_file = info.get('file', '')
        if not os.path.isfile(npz_file):
            continue
        try:
            data = load_npz_data(npz_file)
            pos_error = data['pos_error']
            Ppo = data['Ppo']
            nees_pos, _ = compute_nees(pos_error, Ppo, alpha=alpha)
            dist = abs(nees_pos['mean'] - dof)
            if dist < best_dist:
                best_dist = dist
                best_key = key
        except Exception:
            continue

    if best_key is None:
        return None, None
    return best_key, method_dict[best_key]


def _find_best_config_nees_constrained(method_dict, segment_lengths, alpha=0.05):
    '''Return (best_key, best_info) by: min RMS among NEES-consistent configs.

    1. Evaluate NEES for all configs
    2. Filter to configs where NEES mean is within the chi-square band
    3. Among those, pick minimum rms_all
    4. If no config passes the band, fall back to NEES closest to dof
    '''
    if not method_dict:
        return None, None

    dof = 3
    N_threshold = 100  # need enough samples for band to be meaningful
    lb_dof = chi2.ppf(alpha / 2, dof)
    ub_dof = chi2.ppf(1 - alpha / 2, dof)

    # Phase 1: evaluate NEES for all configs
    config_nees = []  # (key, nees_mean, in_band, rms_all)
    for key, info in method_dict.items():
        npz_file = info.get('file', '')
        if not os.path.isfile(npz_file):
            continue
        try:
            data = load_npz_data(npz_file)
            pos_error = data['pos_error']
            Ppo = data['Ppo']
            nees_pos, _ = compute_nees(pos_error, Ppo, alpha=alpha)
            config_nees.append((key, nees_pos['mean'], nees_pos['in_band'],
                                info.get('rms_all', float('inf'))))
        except Exception:
            continue

    if not config_nees:
        return None, None

    # Phase 2: filter to configs within NEES band
    in_band_configs = [(k, nm, rms) for k, nm, ib, rms in config_nees if ib]

    if in_band_configs:
        # Phase 3: among in-band configs, pick minimum rms_all
        best = min(in_band_configs, key=lambda x: x[2])
        best_key = best[0]
        print('      nees_constrained: %d/%d configs in band, '
              'selected %s (NEES=%.2f, RMS=%.4f)' %
              (len(in_band_configs), len(config_nees),
               best_key, best[1], best[2]))
    else:
        # Phase 4: fallback — pick closest to dof
        best = min(config_nees, key=lambda x: abs(x[1] - dof))
        best_key = best[0]
        print('      nees_constrained: 0/%d configs in band, '
              'fallback to closest NEES: %s (NEES=%.2f, RMS=%.4f)' %
              (len(config_nees), best_key, best[1], best[3]))

    return best_key, method_dict[best_key]


def load_sweep_summary(results_dir):
    '''Load sweep_summary.json (metadata only, no npz data).'''
    summary_file = os.path.join(results_dir, 'sweep_summary.json')
    with open(summary_file, 'r') as f:
        summary = json.load(f)
    if 'theta_x_list' not in summary:
        summary['theta_x_list'] = []
    for ds in summary['datasets']:
        # Backward compat
        if 'dr_eskf' in ds and 'dr_eskf_tac' not in ds:
            ds['dr_eskf_tac'] = ds.pop('dr_eskf')
        if 'dr_eskf_tac' not in ds:
            ds['dr_eskf_tac'] = {}
        if 'dr_eskf_cdc' not in ds:
            ds['dr_eskf_cdc'] = {}
    return summary


def load_npz_data(npz_file):
    '''Load a single npz file into a dict. Memory-efficient (one at a time).'''
    data = dict(np.load(npz_file, allow_pickle=True))
    return data


# ============================================================
#  Evaluate a single run
# ============================================================
def evaluate_run(npz_file, segment_lengths, alpha=0.05):
    '''Evaluate a single .npz result file.

    Returns a dict of all metrics.
    '''
    data = load_npz_data(npz_file)
    t = data['t']
    Xpo = data['Xpo']
    Ppo = data['Ppo']
    pos_error = data['pos_error']
    t_vicon = data['t_vicon']
    pos_vicon = data['pos_vicon']

    # Check for q_list (may not exist in old npz files)
    q_list = data.get('q_list', None)
    if q_list is not None and np.all(q_list == 0):
        q_list = None

    result = {}

    # --- ATE ---
    ate_pos, ate_ori = compute_ate(pos_error, q_list=None, q_gt=None)
    result['ate_pos'] = ate_pos.to_dict()
    result['ate_ori'] = ate_ori.to_dict() if ate_ori is not None else None

    # --- RPE ---
    rpe = compute_rpe(t, Xpo, t_vicon, pos_vicon, segment_lengths)
    result['rpe'] = {}
    for seg_len, stats in rpe.items():
        result['rpe']['%.1f' % seg_len] = stats.to_dict()

    # --- NEES ---
    nees_pos, nees_ori = compute_nees(pos_error, Ppo, q_list=None, q_gt=None,
                                       alpha=alpha)
    result['nees_pos'] = {
        'mean': nees_pos['mean'],
        'pass_rate': nees_pos['pass_rate'],
        'in_band': nees_pos['in_band'],
        'dof': nees_pos['dof'],
        'bounds': nees_pos['bounds'],
    }
    result['nees_pos_values'] = nees_pos['values']  # for plotting
    result['nees_pos_bounds'] = nees_pos['bounds']

    if nees_ori is not None:
        result['nees_ori'] = {
            'mean': nees_ori['mean'],
            'pass_rate': nees_ori['pass_rate'],
            'in_band': nees_ori['in_band'],
            'dof': nees_ori['dof'],
            'bounds': nees_ori['bounds'],
        }
        result['nees_ori_values'] = nees_ori['values']
    else:
        result['nees_ori'] = None

    # --- NIS ---
    nis_csv = npz_file.replace('.npz', '.nis.csv')
    nis = compute_nis(nis_csv, alpha=alpha)
    if nis is not None:
        result['nis'] = {
            'pass_rate': nis['pass_rate'],
            'norm_total': nis['norm_total'],
            'norm_in_band': nis['norm_in_band'],
            'count': nis['count'],
            'per_bounds': nis['per_bounds'],
        }
        result['nis_data'] = nis  # for plotting
    else:
        result['nis'] = None
        result['nis_data'] = None

    # Store time vector for plotting
    result['t'] = t

    return result


# ============================================================
#  Per-dataset plotting functions
# ============================================================
def plot_ate_cdf(eval_results, ds_name, fig_dir):
    '''ATE position error CDF per method (overlaid).'''
    fig, ax = plt.subplots(figsize=(SINGLE_COL_W * 1.8, 3.5))

    for method_name, res in eval_results.items():
        style = METHOD_STYLES.get(method_name, {})
        ate_vals = np.sort(np.linalg.norm(
            load_npz_data(res['_npz_file'])['pos_error'], axis=1))
        cdf = np.arange(1, len(ate_vals) + 1) / len(ate_vals)
        label = '%s (RMSE=%.3f)' % (style.get('label', method_name),
                                     res['ate_pos']['rmse'])
        ax.plot(ate_vals, cdf, linewidth=1.5, label=label,
                color=style.get('color', None),
                linestyle=style.get('linestyle', '-'))

    ax.set_xlabel('ATE Position Error [m]')
    ax.set_ylabel('CDF')
    ax.set_title('ATE CDF — %s' % ds_name)
    ax.legend(loc='lower right', fontsize=8)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'ate_cdf.pdf'))
    plt.close(fig)


def plot_rpe_curve(eval_results, ds_name, segment_lengths, fig_dir):
    '''RPE vs segment length curve per method.'''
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
        ax.plot(segment_lengths, means, marker='o', markersize=4,
                linewidth=1.5,
                label=style.get('label', method_name),
                color=style.get('color', None),
                linestyle=style.get('linestyle', '-'))

    ax.set_xlabel('Segment Length [m]')
    ax.set_ylabel('RPE Mean [m]')
    ax.set_title('RPE vs Segment Length — %s' % ds_name)
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'rpe_curve.pdf'))
    plt.close(fig)


def plot_nees_timeseries(eval_results, ds_name, alpha, fig_dir):
    '''NEES time series with chi-square bounds (per dataset, per method).'''
    for method_name, res in eval_results.items():
        style = METHOD_STYLES.get(method_name, {})
        t = res['t']
        nees_vals = res['nees_pos_values']
        bounds = res['nees_pos_bounds']

        fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 3.0))
        ax.plot(t, nees_vals, linewidth=0.6, alpha=0.7,
                color=style.get('color', None),
                label='NEES (mean=%.2f)' % res['nees_pos']['mean'])
        ax.axhline(bounds[0], color='red', linewidth=0.8, linestyle='--',
                    label=r'$\chi^2$ bounds ($\alpha$=%.2f)' % alpha)
        ax.axhline(bounds[1], color='red', linewidth=0.8, linestyle='--')
        ax.axhline(res['nees_pos']['dof'], color='gray', linewidth=0.6,
                    linestyle=':', label='dof=%d' % res['nees_pos']['dof'])

        # Clip y-axis for readability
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


def plot_nis_timeseries(eval_results, ds_name, alpha, fig_dir):
    '''NIS time series with bounds (if data available).'''
    for method_name, res in eval_results.items():
        nis_data = res.get('nis_data')
        if nis_data is None:
            continue
        style = METHOD_STYLES.get(method_name, {})

        fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 3.0))
        ax.plot(nis_data['timestamps'], nis_data['values'],
                '.', markersize=1.5, alpha=0.4,
                color=style.get('color', None),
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


# ============================================================
#  Combined plotting functions (cross-dataset within a constellation)
# ============================================================
def plot_combined_ate_bar(all_ds_results, const_name, fig_dir):
    '''Grouped bar chart: ATE RMSE per method across datasets.'''
    # Collect methods that appear in all datasets
    method_names = []
    for ds_name, ds_res in all_ds_results.items():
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

    for mi, method_name in enumerate(method_names):
        style = METHOD_STYLES.get(method_name, {})
        vals = []
        for ds_name in ds_names:
            res = all_ds_results[ds_name].get(method_name)
            vals.append(res['ate_pos']['rmse'] if res else np.nan)
        offset = (mi - (n_methods - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width,
                      label=style.get('label', method_name),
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
    '''Overlaid ATE CDFs: thin per-dataset lines + thick mean CDF per method.'''
    method_names = []
    for ds_name, ds_res in all_ds_results.items():
        for m in ds_res:
            if m not in method_names:
                method_names.append(m)

    if not method_names:
        return

    fig, ax = plt.subplots(figsize=(SINGLE_COL_W * 2.0, 4.0))

    # Common x grid for averaging
    x_grid = np.linspace(0, 1.5, 500)

    for method_name in method_names:
        style = METHOD_STYLES.get(method_name, {})
        cdf_interps = []

        for ds_name, ds_res in all_ds_results.items():
            res = ds_res.get(method_name)
            if res is None:
                continue
            ate_vals = np.sort(np.linalg.norm(
                load_npz_data(res['_npz_file'])['pos_error'], axis=1))
            cdf = np.arange(1, len(ate_vals) + 1) / len(ate_vals)
            # Plot thin per-dataset line
            ax.plot(ate_vals, cdf, linewidth=0.5, alpha=0.25,
                    color=style.get('color', None))
            # Interpolate to common grid for averaging
            cdf_on_grid = np.interp(x_grid, ate_vals, cdf,
                                     left=0.0, right=1.0)
            cdf_interps.append(cdf_on_grid)

        # Mean CDF (thick line)
        if cdf_interps:
            mean_cdf = np.mean(cdf_interps, axis=0)
            ax.plot(x_grid, mean_cdf, linewidth=2.0,
                    label=style.get('label', method_name),
                    color=style.get('color', None),
                    linestyle=style.get('linestyle', '-'))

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
    '''Average RPE curve across datasets per method.'''
    method_names = []
    for ds_name, ds_res in all_ds_results.items():
        for m in ds_res:
            if m not in method_names:
                method_names.append(m)

    if not method_names:
        return

    fig, ax = plt.subplots(figsize=(SINGLE_COL_W * 1.8, 3.5))

    for method_name in method_names:
        style = METHOD_STYLES.get(method_name, {})
        all_means = []  # list of arrays, one per dataset

        for ds_name, ds_res in all_ds_results.items():
            res = ds_res.get(method_name)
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
                    linewidth=1.5,
                    label=style.get('label', method_name),
                    color=style.get('color', None),
                    linestyle=style.get('linestyle', '-'))

    ax.set_xlabel('Segment Length [m]')
    ax.set_ylabel('RPE Mean [m]')
    ax.set_title('RPE (avg over datasets) — %s' % const_name)
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'rpe_curve_avg.pdf'))
    plt.close(fig)


def plot_combined_nees_bar(all_ds_results, const_name, fig_dir):
    '''NEES summary: grouped bar chart of mean NEES + pass rate per dataset.'''
    method_names = []
    for ds_name, ds_res in all_ds_results.items():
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

    for mi, method_name in enumerate(method_names):
        style = METHOD_STYLES.get(method_name, {})
        means = []
        pass_rates = []
        for ds_name in ds_names:
            res = all_ds_results[ds_name].get(method_name)
            if res:
                means.append(res['nees_pos']['mean'])
                pass_rates.append(res['nees_pos']['pass_rate'] * 100)
            else:
                means.append(np.nan)
                pass_rates.append(np.nan)
        offset = (mi - (n_methods - 1) / 2) * width
        ax1.bar(x + offset, means, width,
                label=style.get('label', method_name),
                color=style.get('color', '#999999'),
                edgecolor='black', linewidth=0.5)
        ax2.bar(x + offset, pass_rates, width,
                label=style.get('label', method_name),
                color=style.get('color', '#999999'),
                edgecolor='black', linewidth=0.5)

    # NEES mean subplot
    if n_ds > 0 and n_methods > 0:
        first_res = next(iter(next(iter(all_ds_results.values())).values()))
        dof = first_res['nees_pos']['dof']
        ax1.axhline(dof, color='gray', linewidth=0.8, linestyle=':',
                     label='dof=%d' % dof)
    ax1.set_ylabel('NEES Mean')
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=30, ha='right', fontsize=8)
    ax1.legend(loc='upper right', fontsize=7)
    ax1.set_title('NEES Mean')

    # Pass rate subplot
    ax2.axhline(95, color='red', linewidth=0.8, linestyle='--',
                label='95% target')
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
    '''NIS summary: grouped bar of normalized NIS + pass rate per dataset.'''
    method_names = []
    for ds_name, ds_res in all_ds_results.items():
        for m in ds_res:
            if m not in method_names:
                method_names.append(m)

    ds_names = list(all_ds_results.keys())
    short_names = [_short_ds_name(n) for n in ds_names]
    n_ds = len(ds_names)
    n_methods = len(method_names)

    # Check if any NIS data exists
    has_nis = False
    for ds_name, ds_res in all_ds_results.items():
        for m, res in ds_res.items():
            if res.get('nis') is not None:
                has_nis = True
                break
        if has_nis:
            break
    if not has_nis or n_ds == 0 or n_methods == 0:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(8, n_ds * 2.0), 4.0))
    x = np.arange(n_ds)
    width = 0.7 / n_methods

    for mi, method_name in enumerate(method_names):
        style = METHOD_STYLES.get(method_name, {})
        norms = []
        pass_rates = []
        for ds_name in ds_names:
            res = all_ds_results[ds_name].get(method_name)
            nis = res.get('nis') if res else None
            if nis:
                norms.append(nis['norm_total'])
                pass_rates.append(nis['pass_rate'] * 100)
            else:
                norms.append(np.nan)
                pass_rates.append(np.nan)
        offset = (mi - (n_methods - 1) / 2) * width
        ax1.bar(x + offset, norms, width,
                label=style.get('label', method_name),
                color=style.get('color', '#999999'),
                edgecolor='black', linewidth=0.5)
        ax2.bar(x + offset, pass_rates, width,
                label=style.get('label', method_name),
                color=style.get('color', '#999999'),
                edgecolor='black', linewidth=0.5)

    ax1.axhline(1.0, color='gray', linewidth=0.8, linestyle=':',
                label='ideal=1.0')
    ax1.set_ylabel('Normalized NIS')
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=30, ha='right', fontsize=8)
    ax1.legend(loc='upper right', fontsize=7)
    ax1.set_title('NIS Normalized')

    ax2.axhline(95, color='red', linewidth=0.8, linestyle='--',
                label='95% target')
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


# ============================================================
#  Summary output
# ============================================================
def build_csv_row(ds_name, method_name, config_name, res, segment_lengths):
    '''Build a flat dict for one row of the CSV.'''
    row = {
        'dataset': ds_name,
        'method': method_name,
        'config': config_name,
    }

    # ATE
    ate = res['ate_pos']
    row['ate_pos_rmse'] = ate['rmse']
    row['ate_pos_mean'] = ate['mean']
    row['ate_pos_median'] = ate['median']
    row['ate_pos_p90'] = ate['p90']
    row['ate_pos_p95'] = ate['p95']
    row['ate_pos_p99'] = ate['p99']
    row['ate_pos_max'] = ate['max']

    ate_ori = res.get('ate_ori')
    row['ate_ori_rmse'] = ate_ori['rmse'] if ate_ori else ''

    # RPE
    for seg in segment_lengths:
        key = '%.1f' % seg
        rpe_entry = res['rpe'].get(key, {})
        col = 'rpe_pos_mean_%dm' % int(seg)
        row[col] = rpe_entry.get('mean', '')

    # NEES
    nees = res['nees_pos']
    row['nees_pos_mean'] = nees['mean']
    row['nees_pos_pass_rate'] = nees['pass_rate']
    row['nees_pos_in_band'] = nees['in_band']

    nees_ori = res.get('nees_ori')
    row['nees_ori_mean'] = nees_ori['mean'] if nees_ori else ''
    row['nees_ori_pass_rate'] = nees_ori['pass_rate'] if nees_ori else ''
    row['nees_ori_in_band'] = nees_ori['in_band'] if nees_ori else ''

    # NIS
    nis = res.get('nis')
    row['nis_norm_total'] = nis['norm_total'] if nis else ''
    row['nis_pass_rate'] = nis['pass_rate'] if nis else ''
    row['nis_norm_in_band'] = nis['norm_in_band'] if nis else ''

    return row


def print_summary_table(all_results):
    '''Print evaluation summary to stdout.'''
    print('\n' + '=' * 120)
    print('  EVALUATION SUMMARY')
    print('=' * 120)
    print('%-25s  %-12s  %-18s  %9s  %9s  %9s  %7s  %5s' %
          ('Dataset', 'Method', 'Config',
           'ATE RMSE', 'ATE p95', 'NEES Mean', 'Pass%', 'Band?'))
    print('-' * 120)

    prev_ds = None
    for entry in all_results:
        ds = entry['dataset']
        method = entry['method']
        config = entry['config']
        ate_rmse = entry['ate_pos_rmse']
        ate_p95 = entry['ate_pos_p95']
        nees_mean = entry['nees_pos_mean']
        pass_rate = entry['nees_pos_pass_rate']
        in_band = entry['nees_pos_in_band']

        ds_str = ds if ds != prev_ds else ''
        prev_ds = ds

        nis_str = ''
        if entry.get('nis_pass_rate') != '':
            nis_str = '  NIS: %.1f%%' % (entry['nis_pass_rate'] * 100)

        print('%-25s  %-12s  %-18s  %9.4f  %9.4f  %9.2f  %6.1f%%  %-5s%s' %
              (ds_str, method, config[:18],
               ate_rmse, ate_p95, nees_mean,
               pass_rate * 100,
               'Yes' if in_band else 'No',
               nis_str))

    print('=' * 120 + '\n')


# ============================================================
#  JSON serialization helper
# ============================================================
def _make_serializable(obj):
    '''Recursively convert numpy types for JSON serialization.'''
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_make_serializable(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# ============================================================
#  Main pipeline
# ============================================================
def run_evaluation(results_dir, out_dir, filter_datasets=None,
                   filter_consts=None, methods=None,
                   segment_lengths=None, alpha=0.05,
                   best_criterion='rms_all',
                   no_plots=False, save_only=False):
    '''Run full evaluation pipeline.'''

    if save_only:
        matplotlib.use('Agg')

    if segment_lengths is None:
        segment_lengths = [8.0, 16.0, 24.0, 32.0]

    if methods is None:
        methods = ['baseline', 'best_tac', 'best_cdc']

    # Load summary
    summary = load_sweep_summary(results_dir)

    # Filter datasets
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

    if not summary['datasets']:
        print('ERROR: No datasets found after filtering.')
        sys.exit(1)

    print('Best config criterion: %s' % best_criterion)
    if best_criterion == 'nees':
        print('  (NEES-based: evaluating all configs to find NEES closest to dof=3)')
    elif best_criterion == 'nees_constrained':
        print('  (NEES-constrained: min RMS among configs with NEES in chi-square band; '
              'fallback to closest NEES if none pass)')

    os.makedirs(out_dir, exist_ok=True)
    fig_base = os.path.join(out_dir, 'figures')

    # Collect all results
    all_json_results = {}
    all_csv_rows = []

    # Group datasets by constellation for directory structure
    const_groups = OrderedDict()
    for ds in summary['datasets']:
        cname = _get_const_name(ds['dataset_name'])
        if cname not in const_groups:
            const_groups[cname] = []
        const_groups[cname].append(ds)

    # Process each constellation
    for const_name, ds_list in const_groups.items():
        print('\n=== %s (%d datasets) ===' % (const_name, len(ds_list)))

        # Collect per-dataset results within this constellation for combined plots
        const_ds_results = OrderedDict()  # ds_name -> {method_name -> eval_result}

        for ds in ds_list:
            ds_name = ds['dataset_name']
            print('\n  Evaluating %s ...' % ds_name)

            ds_results = {}  # method_name -> eval result

            # Build method list with npz file paths
            method_runs = []  # (method_name, config_name, npz_file)

            if 'baseline' in methods or 'all' in methods:
                bl_file = ds['baseline']['file']
                if os.path.isfile(bl_file):
                    method_runs.append(('baseline', 'baseline', bl_file))

            # TAC
            tac_dict = ds.get('dr_eskf_tac', {})
            if 'best_tac' in methods or 'all' in methods:
                if best_criterion == 'nees':
                    best_key, best_info = _find_best_config_nees(
                        tac_dict, segment_lengths, alpha=alpha)
                elif best_criterion == 'nees_constrained':
                    best_key, best_info = _find_best_config_nees_constrained(
                        tac_dict, segment_lengths, alpha=alpha)
                else:
                    best_key, best_info = _find_best_config(
                        tac_dict, criterion=best_criterion)
                if best_info and os.path.isfile(best_info['file']):
                    method_runs.append(('best_tac', best_key, best_info['file']))
            if 'all_tac' in methods or 'all' in methods:
                for key, info in tac_dict.items():
                    if os.path.isfile(info['file']):
                        method_runs.append(('tac_%s' % key, key, info['file']))

            # CDC
            cdc_dict = ds.get('dr_eskf_cdc', {})
            if 'best_cdc' in methods or 'all' in methods:
                if best_criterion == 'nees':
                    best_key, best_info = _find_best_config_nees(
                        cdc_dict, segment_lengths, alpha=alpha)
                elif best_criterion == 'nees_constrained':
                    best_key, best_info = _find_best_config_nees_constrained(
                        cdc_dict, segment_lengths, alpha=alpha)
                else:
                    best_key, best_info = _find_best_config(
                        cdc_dict, criterion=best_criterion)
                if best_info and os.path.isfile(best_info['file']):
                    method_runs.append(('best_cdc', best_key, best_info['file']))
            if 'all_cdc' in methods or 'all' in methods:
                for key, info in cdc_dict.items():
                    if os.path.isfile(info['file']):
                        method_runs.append(('cdc_%s' % key, key, info['file']))

            for method_name, config_name, npz_file in method_runs:
                print('    %s (%s) ...' % (method_name, config_name))
                res = evaluate_run(npz_file, segment_lengths, alpha=alpha)
                res['_npz_file'] = npz_file  # for plotting

                ds_results[method_name] = res

                # Build CSV row
                csv_row = build_csv_row(ds_name, method_name, config_name,
                                        res, segment_lengths)
                all_csv_rows.append(csv_row)

            # JSON results for this dataset (strip numpy arrays)
            ds_json = {}
            for method_name, res in ds_results.items():
                ds_json[method_name] = {
                    k: v for k, v in res.items()
                    if k not in ('nees_pos_values', 'nees_ori_values',
                                 'nis_data', 't', '_npz_file')
                }
            all_json_results[ds_name] = ds_json

            # --- Per-dataset plots ---
            if not no_plots:
                ds_fig_dir = os.path.join(fig_base, const_name, ds_name)
                os.makedirs(ds_fig_dir, exist_ok=True)
                plot_ate_cdf(ds_results, ds_name, ds_fig_dir)
                plot_rpe_curve(ds_results, ds_name, segment_lengths, ds_fig_dir)
                plot_nees_timeseries(ds_results, ds_name, alpha, ds_fig_dir)
                plot_nis_timeseries(ds_results, ds_name, alpha, ds_fig_dir)
                print('    plots saved to %s/' % os.path.relpath(ds_fig_dir, out_dir))

            const_ds_results[ds_name] = ds_results

        # --- Combined plots for this constellation ---
        if not no_plots and len(const_ds_results) > 1:
            combined_dir = os.path.join(fig_base, const_name, 'combined')
            os.makedirs(combined_dir, exist_ok=True)
            print('\n  Generating combined plots for %s ...' % const_name)
            plot_combined_ate_bar(const_ds_results, const_name, combined_dir)
            plot_combined_ate_cdf(const_ds_results, const_name, combined_dir)
            plot_combined_rpe(const_ds_results, const_name, segment_lengths,
                              combined_dir)
            plot_combined_nees_bar(const_ds_results, const_name, combined_dir)
            plot_combined_nis_bar(const_ds_results, const_name, combined_dir)
            print('    combined plots saved to %s/' %
                  os.path.relpath(combined_dir, out_dir))

    # --- Save JSON summary ---
    json_file = os.path.join(out_dir, 'eval_summary.json')
    with open(json_file, 'w') as f:
        json.dump(_make_serializable(all_json_results), f, indent=2)
    print('\nJSON summary saved to %s' % json_file)

    # --- Save CSV summary ---
    csv_file = os.path.join(out_dir, 'eval_summary.csv')
    if all_csv_rows:
        fieldnames = list(all_csv_rows[0].keys())
        with open(csv_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in all_csv_rows:
                writer.writerow(row)
        print('CSV summary saved to %s' % csv_file)

    # --- Print summary table ---
    print_summary_table(all_csv_rows)

    if not no_plots:
        print('Figures saved to %s' % fig_base)

    return all_json_results, all_csv_rows


# ============================================================
#  CLI
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='DR-ESKF Evaluation Pipeline')
    parser.add_argument('--results_dir', type=str, default=DEFAULT_RESULTS_DIR,
                        help='Directory containing sweep results (default: results/sweep)')
    parser.add_argument('--datasets', type=str, nargs='+', default=None,
                        help='Filter to specific datasets')
    parser.add_argument('--consts', type=int, nargs='+', default=None,
                        help='Filter by constellation number')
    parser.add_argument('--methods', type=str, nargs='+',
                        default=['baseline', 'best_tac', 'best_cdc'],
                        help='Methods to evaluate (baseline, best_tac, best_cdc, '
                             'all_tac, all_cdc, all)')
    parser.add_argument('--rpe_segments', type=str, default='8,16,24,32',
                        help='RPE segment lengths in meters (comma-separated)')
    parser.add_argument('--alpha', type=float, default=0.05,
                        help='Significance level for chi-square bounds')
    parser.add_argument('--best_criterion', type=str, default='rms_all',
                        choices=['rms_all', 'rms_x', 'rms_y', 'rms_z',
                                 'nees', 'nees_constrained'],
                        help='Criterion for selecting "best" config: '
                             'rms_* = min RMS (fast); '
                             'nees = NEES closest to dof; '
                             'nees_constrained = min RMS among NEES-consistent configs')
    parser.add_argument('--out_dir', type=str, default=DEFAULT_OUT_DIR,
                        help='Output directory (default: results/eval)')
    parser.add_argument('--no_plots', action='store_true',
                        help='Skip plot generation')
    parser.add_argument('--save_only', action='store_true',
                        help='Agg backend, no display')
    args = parser.parse_args()

    segment_lengths = [float(x) for x in args.rpe_segments.split(',')]

    run_evaluation(
        results_dir=args.results_dir,
        out_dir=args.out_dir,
        filter_datasets=args.datasets,
        filter_consts=args.consts,
        methods=args.methods,
        segment_lengths=segment_lengths,
        alpha=args.alpha,
        best_criterion=args.best_criterion,
        no_plots=args.no_plots,
        save_only=args.save_only,
    )
