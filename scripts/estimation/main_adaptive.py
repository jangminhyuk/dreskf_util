'''
    Sweep + adaptive estimation runner for DR-ESKF-TAC.

    Runs three filter types across discovered datasets:
      1. Baseline ESKF
      2. DR-ESKF-TAC with fixed (theta_w, theta_v) grid
      3. Adaptive DR-ESKF-TAC (online theta tuning)

    Output directory structure (mirrors sweep.py):
        <output_dir>/
            <const_name>/
                <ds_name>/
                    baseline_eskf.npz
                    baseline_eskf.nis.csv
                    dr_eskf_tac_tw1e-01_tv1e-01.npz
                    dr_eskf_tac_tw1e-01_tv1e-01.nis.csv
                    ...
                    dr_eskf_tac_adaptive.npz
                    dr_eskf_tac_adaptive.nis.csv
                    dr_eskf_tac_adaptive_diag.csv
                    dr_eskf_tac_adaptive_theta.csv
            sweep_summary.json

    Usage examples:
        # Default grids on const3
        python main_adaptive.py

        # Specific constellation and trials
        python main_adaptive.py --consts 1 2 --trials 1 2 3 --tdoa 2

        # Custom theta grids
        python main_adaptive.py --theta_w 0.01 0.1 1.0 --theta_v 0.01 0.1

        # Single dataset mode (bypass dataset discovery)
        python main_adaptive.py -i anchor.npz data.csv
'''
#!/usr/bin/env python3
import argparse
import os
import sys
import glob
import time
import json
import math
import numpy as np
from itertools import product

from pyquaternion import Quaternion
from scipy import interpolate
from sklearn.metrics import mean_squared_error

cwd = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, cwd)
sys.path.insert(0, os.path.join(cwd, '..'))

from main import run_estimation, isin, downsamp
from utility.praser import extract_gt, extract_tdoa, extract_acc, extract_gyro, interp_meas, extract_tdoa_meas
from dr_eskf_class_tac import DR_ESKF_TAC
from adaptive_theta_tac import AdaptiveThetaTAC


# --------------------------------------------------------------------------- #
#  Paths (same as sweep.py)
# --------------------------------------------------------------------------- #
PROJECT_ROOT = os.path.abspath(os.path.join(cwd, '..', '..'))
DATASET_DIR = os.path.join(PROJECT_ROOT, 'dataset', 'flight-dataset')
CSV_DIR = os.path.join(DATASET_DIR, 'csv-data')
SURVEY_DIR = os.path.join(DATASET_DIR, 'survey-results')
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'results', 'adaptive_sweep')


# --------------------------------------------------------------------------- #
#  Dataset discovery (same logic as sweep.py)
# --------------------------------------------------------------------------- #
def get_const_name(ds_name):
    '''Extract constellation name, e.g. "const3-trial1-tdoa2" -> "const3".'''
    return ds_name.split('-')[0]


def discover_datasets(consts, trials, tdoa, csv_dir=CSV_DIR, survey_dir=SURVEY_DIR):
    '''Discover matching (anchor_npz, csv_file, dataset_name) tuples.'''
    datasets = []
    for c in consts:
        anchor_npz = os.path.join(survey_dir, 'anchor_const%d.npz' % c)
        if not os.path.isfile(anchor_npz):
            print('WARNING: anchor file not found: %s' % anchor_npz)
            continue
        const_dir = os.path.join(csv_dir, 'const%d' % c)
        if not os.path.isdir(const_dir):
            print('WARNING: const dir not found: %s' % const_dir)
            continue
        for tr in trials:
            pattern = os.path.join(const_dir, 'const%d-trial%d-tdoa%d*.csv' % (c, tr, tdoa))
            matches = sorted(glob.glob(pattern))
            for csv_file in matches:
                name = os.path.splitext(os.path.basename(csv_file))[0]
                datasets.append((anchor_npz, csv_file, name))
    return datasets


# --------------------------------------------------------------------------- #
#  NIS CSV helper (same as sweep.py)
# --------------------------------------------------------------------------- #
def _save_nis_csv(npz_file, nis_log, t):
    '''Save NIS log as csv alongside an npz file.'''
    if not nis_log:
        return
    nis_file = npz_file.replace('.npz', '.nis.csv')
    rows = []
    for idx, nv, dof in nis_log:
        rows.append([float(t[int(idx)]), float(nv), int(dof)])
    np.savetxt(nis_file, np.array(rows),
               delimiter=',', header='timestamp,nis_value,dof', comments='')


# --------------------------------------------------------------------------- #
#  Result saving helper
# --------------------------------------------------------------------------- #
def _save_result_npz(filepath, result, extra_fields=None):
    '''Save estimation result as .npz with standard fields.'''
    fields = dict(
        t=result['t'],
        Xpo=result['Xpo'],
        Ppo=result['Ppo'],
        q_list=result['q_list'],
        t_vicon=result['t_vicon'],
        pos_vicon=result['pos_vicon'],
        anchor_position=result['anchor_position'],
        pos_error=result['pos_error'],
        rms_x=result['rms_x'],
        rms_y=result['rms_y'],
        rms_z=result['rms_z'],
        rms_all=result['rms_all'],
    )
    if extra_fields:
        fields.update(extra_fields)
    np.savez(filepath, **fields)


# --------------------------------------------------------------------------- #
#  Adaptive estimation (data loading duplicated from main.py to avoid
#  modifying it; the filter loop injects AdaptiveThetaTAC)
# --------------------------------------------------------------------------- #
def run_adaptive_estimation(anchor_npz, csv_file,
                            theta_w_init=0.1, theta_v_init=0.1,
                            window_size=50, dr_solver='fw_exact',
                            adapter_kwargs=None,
                            verbose=True):
    '''
    Run adaptive DR-ESKF-TAC estimation on a single dataset.

    Returns a dict with all results plus adaptive tuning info.
    '''
    adapter_kwargs = adapter_kwargs or {}

    # --- Data loading (duplicated from main.py lines 64-131) ---
    anchor_survey = np.load(anchor_npz)
    anchor_position = anchor_survey['an_pos']
    if verbose:
        anchor_file = os.path.split(anchor_npz)[1]
        print("\nselecting anchor constellation " + str(anchor_file))

    df = __import__('pandas').read_csv(csv_file)
    if verbose:
        csv_name = os.path.split(csv_file)[1]
        print("Adaptive DR-ESKF-TAC estimation with: " + str(csv_name))

    TDOA2 = True

    gt_pose = extract_gt(df)
    tdoa    = extract_tdoa(df)
    acc     = extract_acc(df)
    gyr     = extract_gyro(df)

    t_vicon = gt_pose[:, 0];    pos_vicon = gt_pose[:, 1:4]

    t_imu = acc[:, 0]
    gyr_x_syn = interp_meas(gyr[:, 0], gyr[:, 1], t_imu).reshape(-1, 1)
    gyr_y_syn = interp_meas(gyr[:, 0], gyr[:, 2], t_imu).reshape(-1, 1)
    gyr_z_syn = interp_meas(gyr[:, 0], gyr[:, 3], t_imu).reshape(-1, 1)

    imu = np.concatenate((acc[:, 1:], gyr_x_syn, gyr_y_syn, gyr_z_syn), axis=1)

    min_t = min(tdoa[0, 0], t_imu[0], t_vicon[0])
    t_vicon = np.array(t_vicon)
    idx = np.argwhere(t_vicon > min_t)
    t_vicon = t_vicon[idx]
    pos_vicon = np.squeeze(np.array(pos_vicon)[idx, :])

    t_vicon = (t_vicon - min_t).reshape(-1, 1)
    t_imu = (t_imu - min_t).reshape(-1, 1)
    tdoa[:, 0] = tdoa[:, 0] - min_t

    t_imu = downsamp(t_imu)
    imu   = downsamp(imu)

    if TDOA2:
        tdoa_70, tdoa_01, tdoa_12, tdoa_23, tdoa_34, tdoa_45, tdoa_56, tdoa_67 = extract_tdoa_meas(tdoa[:, 0], tdoa[:, 1:4])
        tdoa_70_ds = downsamp(tdoa_70);    tdoa_01_ds = downsamp(tdoa_01)
        tdoa_12_ds = downsamp(tdoa_12);    tdoa_23_ds = downsamp(tdoa_23)
        tdoa_34_ds = downsamp(tdoa_34);    tdoa_45_ds = downsamp(tdoa_45)
        tdoa_56_ds = downsamp(tdoa_56);    tdoa_67_ds = downsamp(tdoa_67)
        tdoa_c = np.concatenate((tdoa_70_ds, tdoa_01_ds, tdoa_12_ds, tdoa_23_ds,
                                 tdoa_34_ds, tdoa_45_ds, tdoa_56_ds, tdoa_67_ds), axis=0)
    else:
        tdoa_c = downsamp(tdoa)

    sort_id = np.argsort(tdoa_c[:, 0])
    t_uwb = tdoa_c[sort_id, 0].reshape(-1, 1)
    uwb   = tdoa_c[sort_id, 1:4]

    # --- Initialization ---
    t_all = np.sort(np.concatenate((t_imu, t_uwb)))
    t = np.unique(t_all)
    K = t.shape[0]

    X0 = np.zeros((6, 1))
    X0[0] = 1.25;  X0[1] = 0.0;  X0[2] = 0.07

    q0 = Quaternion([1, 0, 0, 0])
    std_xy0 = 0.1;       std_z0 = 0.1;      std_vel0 = 0.1
    std_rp0 = 0.1;       std_yaw0 = 0.1
    P0 = np.diag([std_xy0**2,  std_xy0**2,  std_z0**2,
                  std_vel0**2, std_vel0**2, std_vel0**2,
                  std_rp0**2,  std_rp0**2,  std_yaw0**2])

    # Create DR-ESKF-TAC filter with initial thetas
    eskf = DR_ESKF_TAC(X0, q0, P0, K,
                       theta_w=theta_w_init, theta_v=theta_v_init,
                       solver=dr_solver)

    # Create adaptive tuner
    adapter = AdaptiveThetaTAC(
        theta_w_init=theta_w_init,
        theta_v_init=theta_v_init,
        window_size=window_size,
        verbose=verbose,
        **adapter_kwargs
    )

    if verbose:
        print('DR-ESKF-TAC (adaptive) with theta_w_init=%.4f, theta_v_init=%.4f, W=%d, solver=%s' %
              (theta_w_init, theta_v_init, window_size, dr_solver))
        print('timestep: %d' % K)
        print('Start adaptive state estimation')

    # --- Main estimation loop ---
    for k in range(1, K):
        imu_k,  imu_check  = isin(t_imu, t[k-1])
        uwb_k,  uwb_check  = isin(t_uwb, t[k-1])
        dt = t[k] - t[k-1]

        eskf.predict(imu[imu_k, :], dt, imu_check, k)

        if uwb_check:
            eskf.UWB_correct(uwb[uwb_k, :], anchor_position, k)
            # Adaptive tuning injection
            tw, tv = adapter.step(eskf, k)
            eskf.theta_w = tw
            eskf.theta_v = tv

    if verbose:
        print('Finish the adaptive state estimation')
        print('DR-ESKF diagnostics:')
        print('  DR solves: %d' % eskf.dr_solve_count)
        print('  Fallbacks to vanilla: %d' % eskf.dr_fallback_count)
        print('  Adaptive updates: %d' % adapter._success_count)
        print('  Final theta_w=%.4f  theta_v=%.4f' % (adapter.theta_w, adapter.theta_v))

    # --- Compute error ---
    f_x = interpolate.splrep(t_vicon, pos_vicon[:, 0], s=0.5)
    f_y = interpolate.splrep(t_vicon, pos_vicon[:, 1], s=0.5)
    f_z = interpolate.splrep(t_vicon, pos_vicon[:, 2], s=0.5)
    x_interp = interpolate.splev(t, f_x, der=0)
    y_interp = interpolate.splev(t, f_y, der=0)
    z_interp = interpolate.splev(t, f_z, der=0)

    x_error = eskf.Xpo[:, 0] - x_interp
    y_error = eskf.Xpo[:, 1] - y_interp
    z_error = eskf.Xpo[:, 2] - z_interp

    pos_error = np.concatenate((x_error.reshape(-1, 1), y_error.reshape(-1, 1), z_error.reshape(-1, 1)), axis=1)

    rms_x = math.sqrt(mean_squared_error(x_interp, eskf.Xpo[:, 0]))
    rms_y = math.sqrt(mean_squared_error(y_interp, eskf.Xpo[:, 1]))
    rms_z = math.sqrt(mean_squared_error(z_interp, eskf.Xpo[:, 2]))
    rms_all = math.sqrt(rms_x**2 + rms_y**2 + rms_z**2)

    if verbose:
        print('RMS error: x=%.4f  y=%.4f  z=%.4f  all=%.4f [m]' % (rms_x, rms_y, rms_z, rms_all))

    return {
        't': t,
        'Xpo': eskf.Xpo,
        'Ppo': eskf.Ppo,
        'q_list': eskf.q_list,
        'nis_log': eskf.nis_log,
        't_vicon': np.squeeze(t_vicon),
        'pos_vicon': pos_vicon,
        'anchor_position': anchor_position,
        'pos_error': pos_error,
        'rms_x': rms_x,
        'rms_y': rms_y,
        'rms_z': rms_z,
        'rms_all': rms_all,
        'filter_type': 'dr_eskf_tac_adaptive',
        'theta_w_init': theta_w_init,
        'theta_v_init': theta_v_init,
        'theta_w_final': adapter.theta_w,
        'theta_v_final': adapter.theta_v,
        'dr_solver': dr_solver,
        'dr_solve_count': eskf.dr_solve_count,
        'dr_fallback_count': eskf.dr_fallback_count,
        'adaptive_updates': adapter._success_count,
        'adapter': adapter,
    }


# --------------------------------------------------------------------------- #
#  Sweep runner
# --------------------------------------------------------------------------- #
def run_adaptive_sweep(datasets, theta_w_list, theta_v_list,
                       theta_w_init, theta_v_init, window_size,
                       dr_solver, output_dir, verbose=True):
    '''
    Run baseline ESKF, DR-ESKF-TAC grid, and adaptive DR-ESKF-TAC
    across all datasets. Saves results to output_dir.
    '''
    os.makedirs(output_dir, exist_ok=True)

    summary = {
        'theta_w_list': theta_w_list,
        'theta_v_list': theta_v_list,
        'adaptive_theta_w_init': theta_w_init,
        'adaptive_theta_v_init': theta_v_init,
        'adaptive_window_size': window_size,
        'dr_solver': dr_solver,
        'datasets': [],
    }

    n_tac = len(theta_w_list) * len(theta_v_list)
    total_configs = 1 + n_tac + 1  # baseline + TAC grid + adaptive
    total_runs = len(datasets) * total_configs
    run_idx = 0

    for ds_idx, (anchor_npz, csv_file, ds_name) in enumerate(datasets):
        const_name = get_const_name(ds_name)
        ds_output_dir = os.path.join(output_dir, const_name, ds_name)
        os.makedirs(ds_output_dir, exist_ok=True)

        ds_summary = {
            'dataset_name': ds_name,
            'const_name': const_name,
            'anchor_npz': anchor_npz,
            'csv_file': csv_file,
            'baseline': {},
            'dr_eskf_tac': {},
            'dr_eskf_tac_adaptive': {},
        }

        # ---- 1. Baseline ESKF ----
        run_idx += 1
        print('\n[%d/%d] Baseline ESKF on %s' % (run_idx, total_runs, ds_name))
        t_start = time.time()
        result = run_estimation(
            anchor_npz, csv_file,
            filter_type='eskf', verbose=verbose
        )
        elapsed = time.time() - t_start
        print('  -> RMS=%.4f [m]  (%.1fs)' % (result['rms_all'], elapsed))

        baseline_file = os.path.join(ds_output_dir, 'baseline_eskf.npz')
        _save_result_npz(baseline_file, result)
        _save_nis_csv(baseline_file, result['nis_log'], result['t'])

        ds_summary['baseline'] = {
            'rms_x': result['rms_x'],
            'rms_y': result['rms_y'],
            'rms_z': result['rms_z'],
            'rms_all': result['rms_all'],
            'file': baseline_file,
        }

        # ---- 2. DR-ESKF-TAC grid (theta_w x theta_v) ----
        for tw, tv in product(theta_w_list, theta_v_list):
            run_idx += 1
            config_name = 'dr_eskf_tac_tw%.0e_tv%.0e' % (tw, tv)
            print('\n[%d/%d] DR-ESKF-TAC (tw=%.1e, tv=%.1e) on %s' %
                  (run_idx, total_runs, tw, tv, ds_name))
            t_start = time.time()
            result = run_estimation(
                anchor_npz, csv_file,
                filter_type='dr_eskf_tac',
                theta_w=tw, theta_v=tv,
                dr_solver=dr_solver,
                verbose=verbose
            )
            elapsed = time.time() - t_start
            print('  -> RMS=%.4f [m]  (%.1fs)  DR_solves=%d  fallbacks=%d' %
                  (result['rms_all'], elapsed,
                   result['dr_solve_count'], result['dr_fallback_count']))

            dr_file = os.path.join(ds_output_dir, config_name + '.npz')
            _save_result_npz(dr_file, result, extra_fields=dict(
                theta_w=tw, theta_v=tv, dr_solver=dr_solver,
                dr_solve_count=result['dr_solve_count'],
                dr_fallback_count=result['dr_fallback_count']))
            _save_nis_csv(dr_file, result['nis_log'], result['t'])

            key = 'tw%.0e_tv%.0e' % (tw, tv)
            ds_summary['dr_eskf_tac'][key] = {
                'theta_w': tw,
                'theta_v': tv,
                'rms_x': result['rms_x'],
                'rms_y': result['rms_y'],
                'rms_z': result['rms_z'],
                'rms_all': result['rms_all'],
                'dr_solve_count': result['dr_solve_count'],
                'dr_fallback_count': result['dr_fallback_count'],
                'file': dr_file,
            }

        # ---- 3. Adaptive DR-ESKF-TAC ----
        run_idx += 1
        print('\n[%d/%d] Adaptive DR-ESKF-TAC (tw_init=%.1e, tv_init=%.1e, W=%d) on %s' %
              (run_idx, total_runs, theta_w_init, theta_v_init, window_size, ds_name))
        t_start = time.time()
        result = run_adaptive_estimation(
            anchor_npz, csv_file,
            theta_w_init=theta_w_init,
            theta_v_init=theta_v_init,
            window_size=window_size,
            dr_solver=dr_solver,
            verbose=verbose,
        )
        elapsed = time.time() - t_start
        print('  -> RMS=%.4f [m]  (%.1fs)  DR_solves=%d  fallbacks=%d  adaptive_updates=%d' %
              (result['rms_all'], elapsed,
               result['dr_solve_count'], result['dr_fallback_count'],
               result['adaptive_updates']))
        print('     Final theta_w=%.4f  theta_v=%.4f' %
              (result['theta_w_final'], result['theta_v_final']))

        adaptive_file = os.path.join(ds_output_dir, 'dr_eskf_tac_adaptive.npz')
        _save_result_npz(adaptive_file, result, extra_fields=dict(
            theta_w_init=theta_w_init, theta_v_init=theta_v_init,
            theta_w_final=result['theta_w_final'],
            theta_v_final=result['theta_v_final'],
            window_size=window_size, dr_solver=dr_solver,
            dr_solve_count=result['dr_solve_count'],
            dr_fallback_count=result['dr_fallback_count'],
            adaptive_updates=result['adaptive_updates']))
        _save_nis_csv(adaptive_file, result['nis_log'], result['t'])

        # Save adaptive diagnostic CSVs
        adapter = result['adapter']
        diag_csv = os.path.join(ds_output_dir, 'dr_eskf_tac_adaptive_diag.csv')
        theta_csv = os.path.join(ds_output_dir, 'dr_eskf_tac_adaptive_theta.csv')
        adapter.save_diag_csv(diag_csv)
        adapter.save_theta_csv(theta_csv)

        ds_summary['dr_eskf_tac_adaptive'] = {
            'theta_w_init': theta_w_init,
            'theta_v_init': theta_v_init,
            'theta_w_final': result['theta_w_final'],
            'theta_v_final': result['theta_v_final'],
            'window_size': window_size,
            'rms_x': result['rms_x'],
            'rms_y': result['rms_y'],
            'rms_z': result['rms_z'],
            'rms_all': result['rms_all'],
            'dr_solve_count': result['dr_solve_count'],
            'dr_fallback_count': result['dr_fallback_count'],
            'adaptive_updates': result['adaptive_updates'],
            'file': adaptive_file,
            'diag_csv': diag_csv,
            'theta_csv': theta_csv,
        }

        summary['datasets'].append(ds_summary)

    # Save JSON summary
    summary_file = os.path.join(output_dir, 'sweep_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print('\n=== Sweep complete. Summary saved to %s ===' % summary_file)

    return summary


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Sweep baseline ESKF + fixed-theta DR-ESKF-TAC + adaptive DR-ESKF-TAC')

    # Dataset discovery (sweep mode)
    parser.add_argument('--consts', type=int, nargs='+', default=[3],
                        help='Anchor constellations to test (default: [3])')
    parser.add_argument('--trials', type=int, nargs='+', default=[1, 2, 3, 4, 5],
                        help='Trial numbers to test (default: [1,2,3,4,5])')
    parser.add_argument('--tdoa', type=int, default=2, choices=[2, 3],
                        help='TDoA mode (default: 2)')

    # Single dataset mode (overrides discovery)
    parser.add_argument('-i', action='store', nargs=2, default=None,
                        help='Single dataset mode: anchor_npz csv_file')

    # Fixed-theta grid
    parser.add_argument('--theta_w', type=float, nargs='+',
                        default=[0.001, 0.01, 0.1, 1.0, 5.0],
                        help='TAC: BW ball radii on Q_w for grid sweep')
    parser.add_argument('--theta_v', type=float, nargs='+',
                        default=[0.001, 0.01, 0.1, 1.0, 5.0],
                        help='TAC: BW ball radii on Sigma_v for grid sweep')

    # Adaptive parameters
    parser.add_argument('--theta_w_init', type=float, default=0.1,
                        help='Adaptive: initial theta_w (default: 0.1)')
    parser.add_argument('--theta_v_init', type=float, default=0.1,
                        help='Adaptive: initial theta_v (default: 0.1)')
    parser.add_argument('--window_size', type=int, default=50,
                        help='Adaptive: sliding window size (default: 50)')

    # Shared
    parser.add_argument('--dr_solver', choices=['fw', 'fw_exact'], default='fw_exact',
                        help='DR-MMSE solver (default: fw_exact)')
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR,
                        help='Output directory for results (default: results/adaptive_sweep)')
    parser.add_argument('--quiet', action='store_true',
                        help='Suppress per-step verbose output')
    args = parser.parse_args()

    # Resolve datasets
    if args.i is not None:
        # Single dataset mode
        anchor_npz, csv_file = args.i
        ds_name = os.path.splitext(os.path.basename(csv_file))[0]
        datasets = [(anchor_npz, csv_file, ds_name)]
    else:
        # Discovery mode
        datasets = discover_datasets(args.consts, args.trials, args.tdoa)
        if not datasets:
            print('ERROR: No datasets found for consts=%s, trials=%s, tdoa=%d' %
                  (args.consts, args.trials, args.tdoa))
            sys.exit(1)

    n_tac = len(args.theta_w) * len(args.theta_v)
    n_configs = 1 + n_tac + 1  # baseline + TAC grid + adaptive

    print('=== Adaptive Sweep Configuration ===')
    print('  Datasets:  %d' % len(datasets))
    for _, _, name in datasets:
        print('    - %s' % name)
    print('  TAC theta_w: %s' % args.theta_w)
    print('  TAC theta_v: %s' % args.theta_v)
    print('  Adaptive:    tw_init=%.4f  tv_init=%.4f  W=%d' %
          (args.theta_w_init, args.theta_v_init, args.window_size))
    print('  DR solver:   %s' % args.dr_solver)
    print('  Output:      %s' % args.output_dir)
    print('  Configs per dataset: 1 baseline + %d TAC + 1 adaptive = %d' %
          (n_tac, n_configs))
    print('  Total runs: %d datasets x %d configs = %d' %
          (len(datasets), n_configs, len(datasets) * n_configs))
    print('====================================\n')

    run_adaptive_sweep(
        datasets=datasets,
        theta_w_list=args.theta_w,
        theta_v_list=args.theta_v,
        theta_w_init=args.theta_w_init,
        theta_v_init=args.theta_v_init,
        window_size=args.window_size,
        dr_solver=args.dr_solver,
        output_dir=args.output_dir,
        verbose=not args.quiet,
    )
