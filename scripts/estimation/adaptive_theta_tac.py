'''
    Adaptive theta tuning for DR-ESKF-TAC.

    Adjusts theta_w (process noise ambiguity radius) and theta_v (measurement
    noise ambiguity radius) online using filter diagnostics: NIS, solver
    inflation, correction magnitude, innovation autocorrelation, and
    measurement informativeness.

    Usage:
        adapter = AdaptiveThetaTAC(theta_w_init=0.1, theta_v_init=0.1)
        ...
        for k in range(1, K):
            eskf.predict(...)
            if uwb_check:
                eskf.UWB_correct(...)
                tw, tv = adapter.step(eskf, k)
                eskf.theta_w = tw
                eskf.theta_v = tv
'''
import numpy as np
from math import log, exp


class AdaptiveThetaTAC:
    def __init__(self, theta_w_init=0.1, theta_v_init=0.1,
                 window_size=50, Q_nom=0.05,
                 log_theta_min=None, log_theta_max=None,
                 # Thresholds
                 activity_up=0.85, activity_down=0.25,
                 nis_up=1.6, nis_down=0.4,
                 gain_down=0.01,
                 corr_up=9.0, corr_down=3.0,
                 autocorr_up=0.20, autocorr_down=0.05,
                 # Log-domain step sizes
                 step_tv_up=0.15, step_tv_down=0.07,
                 step_tw_up=0.10, step_tw_down=0.05,
                 verbose=False):
        # Log-domain theta state
        self.log_tw = log(theta_w_init)
        self.log_tv = log(theta_v_init)

        # Bounds
        self.log_theta_min = log_theta_min if log_theta_min is not None else log(1e-2)
        self.log_theta_max = log_theta_max if log_theta_max is not None else log(5.0)

        # Window
        self.window_size = window_size
        self.Q_nom = Q_nom

        # Thresholds
        self.activity_up = activity_up
        self.activity_down = activity_down
        self.nis_up = nis_up
        self.nis_down = nis_down
        self.gain_down = gain_down
        self.corr_up = corr_up
        self.corr_down = corr_down
        self.autocorr_up = autocorr_up
        self.autocorr_down = autocorr_down

        # Step sizes
        self.step_tv_up = step_tv_up
        self.step_tv_down = step_tv_down
        self.step_tw_up = step_tw_up
        self.step_tw_down = step_tw_down

        self.verbose = verbose

        # Sliding-window buffers
        self._buf_nis = []
        self._buf_activity = []
        self._buf_corr = []
        self._buf_zproxy = []
        self._buf_gain = []

        # Count of successful DR updates processed
        self._success_count = 0

        # Per-update diagnostic log
        self.diag_log = []
        # Per-update theta log
        self.theta_log = []

    @property
    def theta_w(self):
        return exp(self.log_tw)

    @property
    def theta_v(self):
        return exp(self.log_tv)

    def step(self, eskf, k):
        '''
        Called after eskf.UWB_correct(). Reads eskf._last_dr_diagnostics,
        computes diagnostics, and periodically updates thetas.

        Returns (theta_w, theta_v).
        '''
        diag = eskf._last_dr_diagnostics
        if diag is None or not diag.get('success', False):
            return self.theta_w, self.theta_v

        # Extract solver outputs
        err_uwb = diag['err_uwb']
        wc_Sigma_v = diag['wc_Sigma_v']
        S_star = diag['S_star']
        derror = diag['derror']
        dk = diag['k']

        # Covariance matrices
        Ppr_k = eskf.Ppr[dk]
        Ppo_k = eskf.Ppo[dk]

        # --- Compute 5 diagnostics ---

        # 1. NIS normalized
        nis_norm = err_uwb**2 / S_star if S_star > 0 else 0.0

        # 2. Activity (solver inflation on measurement noise)
        trace_sv = float(np.trace(wc_Sigma_v))
        ratio = trace_sv / self.Q_nom - 1.0
        activity_v = 1.0 - exp(-max(ratio, 0.0))

        # 3. Correction norm (process model mismatch)
        try:
            Ppr_inv = np.linalg.solve(Ppr_k, np.eye(Ppr_k.shape[0]))
            corr_norm = float(derror @ Ppr_inv @ derror)
        except np.linalg.LinAlgError:
            corr_norm = 0.0

        # 4. Innovation z-proxy for autocorrelation
        zproxy = err_uwb / np.sqrt(S_star) if S_star > 0 else 0.0

        # 5. Gain ratio (measurement informativeness)
        tr_pr = float(np.trace(Ppr_k))
        tr_po = float(np.trace(Ppo_k))
        gain_ratio = (tr_pr - tr_po) / tr_pr if tr_pr > 0 else 0.0

        # Append to buffers
        self._buf_nis.append(nis_norm)
        self._buf_activity.append(activity_v)
        self._buf_corr.append(corr_norm)
        self._buf_zproxy.append(zproxy)
        self._buf_gain.append(gain_ratio)

        self._success_count += 1

        # Log per-update diagnostics
        self.diag_log.append({
            'uwb_idx': self._success_count,
            'k': dk,
            'nis_norm': nis_norm,
            'activity_v': activity_v,
            'inflation_v': trace_sv / self.Q_nom,
            'corr_norm': corr_norm,
            'zproxy': zproxy,
            'gain_ratio': gain_ratio,
            'theta_w': self.theta_w,
            'theta_v': self.theta_v,
        })

        # Log theta trajectory
        self.theta_log.append({
            'uwb_idx': self._success_count,
            'theta_w': self.theta_w,
            'theta_v': self.theta_v,
        })

        # Update thetas every window_size successful updates
        if self._success_count % self.window_size == 0:
            self._update_thetas()

        return self.theta_w, self.theta_v

    def _update_thetas(self):
        '''Apply rule-based theta update from sliding-window statistics.'''
        W = self.window_size
        buf_nis = self._buf_nis[-W:]
        buf_act = self._buf_activity[-W:]
        buf_corr = self._buf_corr[-W:]
        buf_zproxy = self._buf_zproxy[-W:]
        buf_gain = self._buf_gain[-W:]

        A = float(np.mean(buf_act))
        N = float(np.median(buf_nis))
        C = float(np.median(buf_corr))
        G = float(np.median(buf_gain))
        R = abs(self._lag1_autocorr(buf_zproxy))

        if self.verbose:
            print('[AdaptiveThetaTAC] window @%d: A=%.3f N=%.3f C=%.3f G=%.4f R=%.3f' %
                  (self._success_count, A, N, C, G, R))

        # theta_v (measurement radius)
        if (A > self.activity_up) or (N > self.nis_up):
            self.log_tv += self.step_tv_up
            if self.verbose:
                print('  -> theta_v GROW to %.4f' % self.theta_v)
        elif (A < self.activity_down) and (N < self.nis_down) and (G < self.gain_down):
            self.log_tv -= self.step_tv_down
            if self.verbose:
                print('  -> theta_v SHRINK to %.4f' % self.theta_v)

        # theta_w (process radius)
        if (C > self.corr_up) or (R > self.autocorr_up):
            self.log_tw += self.step_tw_up
            if self.verbose:
                print('  -> theta_w GROW to %.4f' % self.theta_w)
        elif (C < self.corr_down) and (R < self.autocorr_down):
            self.log_tw -= self.step_tw_down
            if self.verbose:
                print('  -> theta_w SHRINK to %.4f' % self.theta_w)

        # Clamp
        self.log_tw = max(self.log_theta_min, min(self.log_theta_max, self.log_tw))
        self.log_tv = max(self.log_theta_min, min(self.log_theta_max, self.log_tv))

    @staticmethod
    def _lag1_autocorr(buf):
        '''Compute normalized lag-1 sample autocorrelation.'''
        if len(buf) < 3:
            return 0.0
        x = np.array(buf, dtype=float)
        mu = np.mean(x)
        xc = x - mu
        var = np.dot(xc, xc)
        if var < 1e-15:
            return 0.0
        cov1 = np.dot(xc[:-1], xc[1:])
        return cov1 / var

    def save_diag_csv(self, filepath):
        '''Write per-update diagnostics to CSV.'''
        if not self.diag_log:
            return
        import csv
        keys = ['uwb_idx', 'k', 'nis_norm', 'activity_v', 'inflation_v',
                'corr_norm', 'zproxy', 'gain_ratio', 'theta_w', 'theta_v']
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for row in self.diag_log:
                writer.writerow(row)

    def save_theta_csv(self, filepath):
        '''Write theta trajectory to CSV.'''
        if not self.theta_log:
            return
        import csv
        keys = ['uwb_idx', 'theta_w', 'theta_v']
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for row in self.theta_log:
                writer.writerow(row)
