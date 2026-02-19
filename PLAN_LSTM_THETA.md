# Offline LSTM Theta Predictor for DR-ESKF-TAC

## Context

The DR-ESKF-TAC filter needs (theta_w, theta_v) tuned per operating condition. Sweep results show the RMSE-optimal theta varies across datasets and over time within a run.

**Goal**: Train an LSTM (PyTorch) offline on per-step filter diagnostics to predict the RMSE-minimizing (theta_w, theta_v). Deploy online as a forward pass.

---

## Files

| File | Action |
|------|--------|
| `scripts/estimation/dr_eskf_class_tac.py` | **Modify** — cache solver inputs in diagnostics |
| `scripts/estimation/theta_predictor_model.py` | **Create** — PyTorch LSTM model |
| `scripts/estimation/theta_offline_trainer.py` | **Create** — data generation + training pipeline |

Reference files (read-only):
- `scripts/estimation/main.py` — data loading, `run_estimation()`, `isin()`, `downsamp()`
- `scripts/estimation/main_adaptive.py` — instrumented filter loop pattern, `discover_datasets()`
- `scripts/estimation/adaptive_theta_tac.py` — diagnostic computation patterns
- `scripts/estimation/eskf_class.py` — base ESKF class, `Fi`, noise constants

---

## Step 1: Cache solver inputs in `dr_eskf_class_tac.py`

In `UWB_correct()` (line ~167), add `'solver_cache'` to `_last_dr_diagnostics` dict on success:

```python
'solver_cache': {
    'APA': APA.copy(),
    'C_mat': C_mat.copy(),
    'G_list': [g.copy() for g in self._G_list],
    'Sigma_v_hat': Sigma_v_hat.copy(),
    'Q_base': self._Q_base,
}
```

Insert inside the existing `_last_dr_diagnostics = { ... }` block, before `return`.

---

## Step 2: Create `scripts/estimation/theta_predictor_model.py`

### LSTM Model

```python
class ThetaPredictor(nn.Module):
    def __init__(self, input_dim=10, hidden_dim=64, num_layers=2, dropout=0.2):
        # LSTM -> fc(hidden_dim, 32) -> ReLU -> Dropout -> fc(32, 2)
    def forward(self, x):  # x: (batch, seq_len, input_dim) -> (batch, 2)
```

**Input**: sequence of W=50 UWB-rate feature vectors, each D=10.
**Output**: `[log(theta_w*), log(theta_v*)]`.

### Per-step feature vector (D=10, no redundancy)

| # | Feature | Source | Why |
|---|---------|--------|-----|
| 0 | `err_uwb / sqrt(S_star)` | Standardized innovation (z-proxy) | Signed filter mismatch -- over/under-confident |
| 1 | `corr_norm` | Mahalanobis norm of state correction | Process model mismatch -> relates to theta_w |
| 2 | `gain_ratio` | `(tr(Ppr) - tr(Ppo)) / tr(Ppr)` | Measurement informativeness |
| 3 | `log(trace(Ppr))` | Prior uncertainty level | Absolute uncertainty scale |
| 4 | `speed` | `norm(Xpo[k, 3:6])` | Motion regime (fast -> more process mismatch) |
| 5 | `acc_mag_mean` | Mean IMU accel magnitude since last UWB | Instantaneous aggressiveness |
| 6 | `gyro_mag_mean` | Mean IMU gyro magnitude since last UWB | Rotation aggressiveness |
| 7 | `log(theta_w)` | Current theta_w | Context: what theta produced these diagnostics |
| 8 | `log(theta_v)` | Current theta_v | Context |
| 9 | `dt_uwb` | Time since last UWB update | Prediction horizon length |

Removed vs original D=15: `err_uwb` (unnormalized), `NIS` (= z-proxy^2), `S_star` (geometry-dependent), `log(trace(Ppo))` (redundant with features 2+3), `vel_x/y/z` (collapsed to speed).

Added: `dt_uwb` (time between UWB updates -- longer gap = more process noise accumulation, directly relevant to theta_w).

### Feature extraction function

```python
def extract_features(eskf, k, theta_w, theta_v, acc_mag_accum, gyro_mag_accum,
                     imu_count, last_uwb_time, current_time):
    """Extract D=10 feature vector after a successful UWB update at step k."""
    diag = eskf._last_dr_diagnostics
    err_uwb = diag['err_uwb']
    S_star = diag['S_star']
    derror = diag['derror']
    Ppr_k = eskf.Ppr[k]
    Ppo_k = eskf.Ppo[k]

    z_proxy = err_uwb / np.sqrt(S_star) if S_star > 0 else 0.0
    corr_norm = float(derror @ np.linalg.solve(Ppr_k, derror))
    tr_pr = float(np.trace(Ppr_k))
    tr_po = float(np.trace(Ppo_k))
    gain_ratio = (tr_pr - tr_po) / tr_pr if tr_pr > 0 else 0.0
    speed = float(np.linalg.norm(eskf.Xpo[k, 3:6]))
    acc_mean = acc_mag_accum / max(imu_count, 1)
    gyro_mean = gyro_mag_accum / max(imu_count, 1)
    dt_uwb = current_time - last_uwb_time

    return np.array([z_proxy, corr_norm, gain_ratio, np.log(tr_pr),
                     speed, acc_mean, gyro_mean,
                     np.log(theta_w), np.log(theta_v), dt_uwb])
```

### Feature normalization

`StandardScaler` (sklearn), fit on training data, saved with checkpoint.

---

## Step 3: Create `scripts/estimation/theta_offline_trainer.py`

### 3.1 `run_instrumented(anchor_npz, csv_file, theta_w, theta_v, window_size, dr_solver)`

An instrumented filter loop (pattern from `main_adaptive.py` lines 144-316):
1. Load data using same logic as `main.py` (extract_gt, extract_tdoa, etc.)
2. Run DR-ESKF-TAC with fixed theta
3. At each UWB update: extract D=10 feature vector, accumulate IMU stats between UWB steps
4. At each window boundary (every W UWB updates): compute window RMSE vs Vicon
5. Return list of records: `{ds_name, theta_w, theta_v, window_idx, features_seq: (W, D), window_rmse}`

Reuse from existing code:
- `discover_datasets()` from `main_adaptive.py` (line 80)
- `isin()`, `downsamp()` from `main.py`
- Data loading pattern from `main_adaptive.py` lines 156-210
- `extract_gt`, `extract_tdoa`, `extract_acc`, `extract_gyro`, `interp_meas`, `extract_tdoa_meas` from `utility/praser.py`

### 3.2 `generate_training_data(datasets, theta_w_grid, theta_v_grid, ...)`

Loop over all (dataset, theta_w, theta_v) combinations, calling `run_instrumented()` for each. Parallelizable per-dataset with progress logging.

### 3.3 `build_training_pairs(records, reference_theta=(0.1, 0.1))`

For each (dataset, window_idx):
- Find `theta* = argmin(window_rmse)` over the theta grid
- Use feature sequence from the reference theta run (not oracle)
- Training pair: `(features_seq, [log(theta_w*), log(theta_v*)])`

### 3.4 `ThetaDataset(Dataset)`

Standard PyTorch Dataset wrapping `(X_list, y_array, scaler)`. Applies StandardScaler transform in `__getitem__`.

### 3.5 `train_model(train_dataset, val_dataset, model, ...)`

- Adam optimizer, lr=1e-3, weight_decay=1e-4
- ReduceLROnPlateau scheduler (patience=10, factor=0.5)
- MSELoss on log-theta predictions
- Early stopping with patience=20
- Gradient clipping (max_norm=1.0)
- Data augmentation: small Gaussian noise on features (std=0.01)

### 3.6 Cross-validation: Leave-One-Constellation-Out (LOCO)

- Fold 1: train const2+3, test const1
- Fold 2: train const1+3, test const2
- Fold 3: train const1+2, test const3

Within each fold, split training constellations 80/20 by trial for train/val (early stopping).

Report per fold: MSE on log-theta predictions, and filter RMSE when using predicted theta vs oracle best.

### 3.7 Saving

```python
torch.save({
    'model_state_dict': model.state_dict(),
    'model_config': {'input_dim': 10, 'hidden_dim': 64, 'num_layers': 2},
    'scaler': scaler,
    'training_info': {theta grids, datasets used, cv results},
}, 'results/theta_predictor.pt')
```

### 3.8 CLI

```
python theta_offline_trainer.py \
    --consts 1 2 3 --trials 1 2 3 4 5 --tdoa 2 \
    --theta_w_grid 0.001 0.01 0.05 0.1 0.5 1.0 2.0 5.0 \
    --theta_v_grid 0.001 0.01 0.05 0.1 0.5 1.0 2.0 5.0 \
    --window_size 50 --hidden_dim 64 --num_layers 2 \
    --epochs 200 --lr 1e-3 --batch_size 32 \
    --cv --output results/theta_predictor.pt
```

---

## Training Data Size Estimate

- 15 datasets x 64 theta pairs = 960 filter runs (~80 min at 5s/run)
- ~2,250 training samples (feature_seq, best_theta)
- Small LSTM (~25K params with D=10) -- appropriate for this data size

---

## Verification

1. `python3 -m py_compile theta_predictor_model.py && python3 -m py_compile theta_offline_trainer.py`
2. Small test: 1 dataset, 2x2 theta grid -- verify shapes and training loop
3. Full training: all datasets, 8x8 grid
4. CV report: held-out RMSE with predicted theta within ~10% of oracle
