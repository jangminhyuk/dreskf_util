'''
    DR-ESKF-CDC class: Distributionally Robust Error-State Kalman Filter (CDC variant)
    Subclasses ESKF, replacing only the measurement update with a
    CDC-style DR-MMSE estimator via the C++ Frank-Wolfe solver.

    CDC: Ambiguity set on prior state covariance X_prior (9x9) and measurement
    noise Sigma_v (1x1). FW optimizes directly over (X_prior, Sigma_v).
    The nominal X_prior_hat = APA + sum_k G_k Q_base G_k^T is computed using
    the same G_list decomposition as TAC.

    When theta_x = theta_v = 0, reduces exactly to vanilla ESKF.
'''
import numpy as np
import math
import sys
import os
from scipy import linalg
from pyquaternion import Quaternion

from eskf_class import ESKF, w_accxyz, w_gyro_rpy, DEG_TO_RAD, GRAVITY_MAGNITUDE

# Add drekf_cpp build directory to path
cwd = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(cwd, '..', 'drekf_cpp', 'build'))
import dr_ekf_cpp


class DR_ESKF_CDC(ESKF):
    def __init__(self, X0, q0, P0, K, theta_x=0.1, theta_v=0.1,
                 solver='fw_exact', fw_params=None):
        super().__init__(X0, q0, P0, K)

        # DR parameters
        self.theta_x = theta_x
        self.theta_v = theta_v
        self.solver = solver
        self.fw_params = fw_params or {}

        # APA decomposition tracking
        # Phi accumulates the product of Fx matrices between measurement updates
        self._Phi = np.eye(9)
        # G_list accumulates G_k = Phi_{N,k+1} @ Fi * dt_k matrices between meas updates
        self._G_list = []
        # Q_base: nominal noise in reduced 6x6 space (no dt factor — dt is in G_k)
        self._Q_base = np.diag([w_accxyz**2]*3 + [w_gyro_rpy**2]*3)
        # P_post at last accepted measurement
        self._P_post_last_meas = P0.copy()

        # Warm-start: CDC only warm-starts Sigma_v (not X_prior)
        self._warm_Sigma_v = None

        # NIS logging (override parent's list since we log from DR path too)
        self.nis_log = []

        # Diagnostics
        self.dr_solve_count = 0
        self.dr_fallback_count = 0

    def predict(self, imu, dt, imu_check, k):
        '''
        Override predict to track Phi and G_list for APA decomposition.
        Computes Fx BEFORE calling super().predict(), which is safe
        because super().predict(k) writes q_list[k] but reads q_list[k-1].
        '''
        # Compute Fx (state transition Jacobian) using q_list[k-1]
        if imu_check:
            omega_k = imu[3:] * DEG_TO_RAD
            f_k = imu[0:3] * GRAVITY_MAGNITUDE
            dw = omega_k * dt
            R_prev = Quaternion(self.q_list[k - 1, :]).rotation_matrix
            Fx = np.block([
                [np.eye(3),       dt * np.eye(3),  -0.5 * dt**2 * R_prev.dot(self.cross(f_k))],
                [np.zeros((3,3)), np.eye(3),       -dt * R_prev.dot(self.cross(f_k))          ],
                [np.zeros((3,3)), np.zeros((3,3)), linalg.expm(self.cross(dw)).T               ]
            ])
        else:
            Fx = np.eye(9)

        # Update APA decomposition tracking:
        # Propagate existing G_k matrices through this Fx
        for i in range(len(self._G_list)):
            self._G_list[i] = Fx.dot(self._G_list[i])
        # Append new G_k = Fi * dt  (9x6, dt absorbed into G_k)
        self._G_list.append(self.Fi * dt)
        self._Phi = Fx.dot(self._Phi)

        # Call vanilla ESKF predict (unchanged)
        super().predict(imu, dt, imu_check, k)

    def UWB_correct(self, uwb, anchor_position, k):
        '''
        Override UWB_correct to use CDC DR-MMSE measurement update.
        Gates with nominal S first, then calls C++ solver for robust update.
        Falls back to vanilla ESKF on solver failure.
        '''
        an_A = anchor_position[int(uwb[0]), :]
        an_B = anchor_position[int(uwb[1]), :]

        qk_pr = Quaternion(self.q_list[k])
        C_iv = qk_pr.rotation_matrix

        # Measurement model (same as parent)
        p_uwb = C_iv.dot(self.t_uv) + self.Xpr[k, 0:3].reshape(-1, 1)
        d_A = linalg.norm(an_A - np.squeeze(p_uwb))
        d_B = linalg.norm(an_B - np.squeeze(p_uwb))
        predicted = d_B - d_A
        err_uwb = uwb[2] - predicted

        # Measurement Jacobian G (1 x 9)
        G = self.computeG_grad(an_A, an_B, self.t_uv, self.Xpr[k, 0:3], self.q_list[k])

        # Nominal gating (use nominal covariances)
        Q = self.std_uwb_tdoa**2
        M = np.squeeze(G.dot(self.Ppr[k]).dot(G.T) + Q)
        d_m = math.sqrt(err_uwb**2 / M)

        if d_m < 5:
            # Build solver inputs
            APA = self._Phi.dot(self._P_post_last_meas).dot(self._Phi.T)
            APA = 0.5 * (APA + APA.T)  # symmetrize

            # Compute nominal X_prior_hat = APA + sum_k G_k @ Q_base @ G_k^T
            X_prior_hat = APA.copy()
            for G_k in self._G_list:
                X_prior_hat += G_k.dot(self._Q_base).dot(G_k.T)
            X_prior_hat = 0.5 * (X_prior_hat + X_prior_hat.T)  # symmetrize

            Sigma_v_hat = np.array([[Q]])  # 1x1
            C_mat = G.reshape(1, 9)

            try:
                result = dr_ekf_cpp.solve_dr_mmse_cdc(
                    X_prior_hat, C_mat, Sigma_v_hat,
                    self.theta_x, self.theta_v,
                    self.solver,
                    self._warm_Sigma_v,
                    **self.fw_params
                )

                if result.success:
                    # Robust Kalman update
                    wc_Xprior = result.wc_Xprior
                    wc_Sigma_v = result.wc_Sigma_v
                    S_star = C_mat.dot(wc_Xprior).dot(C_mat.T) + wc_Sigma_v  # 1x1
                    # NIS using robust innovation covariance
                    nis_value = float(err_uwb**2 / S_star[0, 0])
                    self.nis_log.append((k, nis_value, 1))
                    Kk = (wc_Xprior.dot(C_mat.T) / S_star[0, 0]).reshape(-1, 1)  # 9x1
                    derror = Kk * err_uwb

                    # Update posterior covariance
                    self.Ppo[k] = result.wc_Xpost
                    self.Ppo[k] = 0.5 * (self.Ppo[k] + self.Ppo[k].T)

                    # Update nominal states
                    self.Xpo[k] = self.Xpr[k] + np.squeeze(derror[0:6])

                    # Quaternion injection (same as parent)
                    dq_k = Quaternion(self.zeta(np.squeeze(derror[6:])))
                    qk_po = qk_pr * dq_k
                    self.q_list[k] = np.array([qk_po.w, qk_po.x, qk_po.y, qk_po.z])

                    # Reset tracking for next inter-measurement interval
                    self._Phi = np.eye(9)
                    self._G_list = []
                    self._P_post_last_meas = self.Ppo[k].copy()

                    # Update warm-start: CDC only warm-starts Sigma_v
                    self._warm_Sigma_v = result.wc_Sigma_v.copy()

                    self.dr_solve_count += 1
                    return

            except Exception:
                pass

            # Fallback to vanilla ESKF on solver failure
            self.dr_fallback_count += 1
            super().UWB_correct(uwb, anchor_position, k)
            # Reset tracking after vanilla update too
            self._Phi = np.eye(9)
            self._G_list = []
            self._P_post_last_meas = self.Ppo[k].copy()
        else:
            # Gating rejected: keep prior, do NOT reset tracking
            self.Xpo[k] = self.Xpr[k]
            self.Ppo[k] = self.Ppr[k]
