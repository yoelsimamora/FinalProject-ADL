"""FL-XGB Fusion companion for main_spatial_hurdle.R.

The gate and Bayesian-regularized temperature calibration are trained only on
spatial out-of-fold base predictions. The final DNN and XGBoost branches are
then refit on all outer-training observations. This avoids fitting the gate or
temperature to in-sample predictions of its own base learners.
"""
from __future__ import annotations

import copy
import gc
import random
from typing import Dict, Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb


def tune_xgb_optuna_py(X_train, y_train, inner_fold_id,
                       n_trials=40, max_rounds=2000, early_stop=50,
                       nthread=4, seed=2025):
    """Run Optuna TPE hyperparameter tuning for XGBoost natively in Python.

    Running the Optuna loop natively in Python avoids reticulate R<->Python
    callback memory accumulation (std::bad_alloc) and frees C++ buffers cleanly.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    Xtr = np.asarray(X_train, dtype=np.float32)
    y = np.asarray(y_train, dtype=np.float32).reshape(-1)
    fold_id = np.asarray(inner_fold_id).reshape(-1)
    unique_folds = np.unique(fold_id)
    folds = []
    for f in unique_folds:
        va = np.flatnonzero(fold_id == f).tolist()
        tr = np.flatnonzero(fold_id != f).tolist()
        folds.append((tr, va))

    dtrain = xgb.DMatrix(Xtr, label=y)
    sampler = optuna.samplers.TPESampler(seed=int(seed))
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial):
        params = {
            "booster": "gbtree",
            "tree_method": "hist",
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "eta": trial.suggest_float("eta", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "gamma": trial.suggest_float("gamma", 1e-8, 5.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "max_delta_step": trial.suggest_float("max_delta_step", 0.0, 5.0),
            "seed": int(seed),
            "nthread": int(nthread),
            "verbosity": 0,
        }
        cv_df = xgb.cv(
            params=params,
            dtrain=dtrain,
            num_boost_round=int(max_rounds),
            folds=folds,
            early_stopping_rounds=int(early_stop),
            verbose_eval=False,
        )
        scores = cv_df["test-aucpr-mean"].to_numpy(dtype=np.float64)
        best_idx = int(np.nanargmax(scores))
        best_score = float(scores[best_idx])
        best_iter = max(30, best_idx + 1)
        trial.set_user_attr("nrounds", int(best_iter))
        del cv_df
        gc.collect()
        return best_score

    study.optimize(objective, n_trials=int(n_trials))
    bp = dict(study.best_trial.params)
    best_params = {
        "booster": "gbtree",
        "tree_method": "hist",
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "eta": float(bp["eta"]),
        "max_depth": int(bp["max_depth"]),
        "min_child_weight": float(bp["min_child_weight"]),
        "subsample": float(bp["subsample"]),
        "colsample_bytree": float(bp["colsample_bytree"]),
        "gamma": float(bp["gamma"]),
        "reg_alpha": float(bp["reg_alpha"]),
        "reg_lambda": float(bp["reg_lambda"]),
        "max_delta_step": float(bp["max_delta_step"]),
        "seed": int(seed),
        "nthread": int(nthread),
        "verbosity": 0,
    }
    best_nrounds = max(50, int(study.best_trial.user_attrs["nrounds"]))

    trials_list = []
    for t in study.trials:
        if t.value is None:
            continue
        row = {
            "trial": int(t.number),
            "aucpr": float(t.value),
            "nrounds": int(t.user_attrs.get("nrounds", best_nrounds)),
        }
        for k, v in t.params.items():
            row[k] = float(v) if not isinstance(v, int) else int(v)
        trials_list.append(row)

    del dtrain
    gc.collect()
    return {
        "params": best_params,
        "nrounds": int(best_nrounds),
        "best_aucpr": float(study.best_value),
        "trials": trials_list,
    }


def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / np.log(2.0)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _fit_bayesian_temperature(p_oof: np.ndarray, y: np.ndarray,
                              device: torch.device,
                              prior_sd: float = 0.5,
                              steps: int = 150) -> float:
    """MAP temperature scaling on spatial OOF fused probabilities.

    Uses a Normal(0, prior_sd^2) prior on log(T) to regularize calibration
    towards T = 1.0 and prevent extreme scaling on finite folds.
    """
    logits = torch.as_tensor(_logit(p_oof), dtype=torch.float32, device=device)
    targets = torch.as_tensor(y, dtype=torch.float32, device=device)
    log_t = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([log_t], lr=0.05)
    bce_logits = nn.BCEWithLogitsLoss()
    n_obs = max(float(len(y)), 1.0)
    prior_var = float(prior_sd) ** 2

    for _ in range(int(steps)):
        temp = torch.exp(torch.clamp(log_t, -1.4, 1.6))
        nll = bce_logits(logits / temp, targets)
        prior_pen = 0.5 * (log_t ** 2) / (prior_var * n_obs)
        loss = nll + prior_pen
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        t_val = float(torch.exp(torch.clamp(log_t, -1.4, 1.6)).item())
    return float(np.clip(t_val, 0.25, 5.0))


class _FocalNet(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(), nn.Dropout(0.20),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.10), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


class _Gate(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features + 4, 64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def _train_dnn(X: np.ndarray, y: np.ndarray, epochs: int, batch_size: int,
               seed: int, device: torch.device) -> _FocalNet:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    random.seed(int(seed))
    net = _FocalNet(X.shape[1]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32),
                       torch.as_tensor(y, dtype=torch.float32))
    generator = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(ds, batch_size=int(batch_size), shuffle=True, generator=generator)
    prevalence = float(np.mean(y))
    alpha_target = min(0.90, max(0.60, 1.0 - 5.0 * prevalence))
    for epoch in range(1, int(epochs) + 1):
        alpha = 0.5 + (alpha_target - 0.5) * min(1.0, epoch / 5.0)
        gamma = 1.0 if epoch <= 3 else 1.0 + 2.0 * min(1.0, (epoch - 3) / 15.0)
        net.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            prob = torch.sigmoid(net(xb))
            pt = torch.where(yb > 0.5, prob, 1.0 - prob)
            at = torch.where(yb > 0.5, torch.full_like(yb, alpha),
                             torch.full_like(yb, 1.0 - alpha))
            loss = (-at * (1.0 - pt).pow(gamma) *
                    torch.log(torch.clamp(pt, min=1e-7))).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
    return net


def _predict_dnn(model: _FocalNet, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out = torch.sigmoid(model(torch.as_tensor(X, dtype=torch.float32, device=device)))
    return out.detach().cpu().numpy().astype(np.float64)


def _train_xgb(X: np.ndarray, y: np.ndarray, params: Dict[str, Any], nrounds: int):
    p = copy.deepcopy(params or {})
    for int_key in ("max_depth", "nthread", "seed", "verbosity"):
        if int_key in p and p[int_key] is not None:
            p[int_key] = int(p[int_key])
    p.update({"objective": "binary:logistic", "eval_metric": "aucpr",
              "tree_method": "hist", "verbosity": 0})
    p["scale_pos_weight"] = float(np.sum(y == 0)) / max(float(np.sum(y == 1)), 1.0)
    return xgb.train(p, xgb.DMatrix(X, label=y), num_boost_round=int(nrounds))


def _base_oof(X: np.ndarray, y: np.ndarray, fold_id: np.ndarray,
              params: Dict[str, Any], nrounds: int, epochs: int,
              batch_size: int, seed: int, device: torch.device):
    unique_folds = np.unique(fold_id)
    if len(unique_folds) < 2:
        raise ValueError("inner_fold_id harus memuat minimal dua fold.")
    p_dnn = np.full(len(y), np.nan, dtype=np.float64)
    p_xgb = np.full(len(y), np.nan, dtype=np.float64)
    for j, fold in enumerate(unique_folds):
        va = np.flatnonzero(fold_id == fold)
        tr = np.flatnonzero(fold_id != fold)
        if len(np.unique(y[tr])) < 2:
            raise ValueError(f"Fold {fold}: training hanya memiliki satu kelas.")
        dnn = _train_dnn(X[tr], y[tr], epochs, batch_size, seed + 10 + j, device)
        xgb_model = _train_xgb(X[tr], y[tr], params, nrounds)
        p_dnn[va] = _predict_dnn(dnn, X[va], device)
        p_xgb[va] = xgb_model.predict(xgb.DMatrix(X[va]))
    if not np.all(np.isfinite(p_dnn)) or not np.all(np.isfinite(p_xgb)):
        raise RuntimeError("Spatial OOF predictions tidak lengkap; gate tidak boleh dilatih in-sample.")
    return np.clip(p_dnn, 1e-6, 1 - 1e-6), np.clip(p_xgb, 1e-6, 1 - 1e-6)


def fl_xgb_predict(X_train, y_train, X_test, inner_fold_id,
                   xgb_params=None, nrounds=300, epochs=35,
                   batch_size=128, seed=2025):
    """Train spatial-OOF gate and return fused probabilities for X_test."""
    Xtr = np.asarray(X_train, dtype=np.float32)
    Xte = np.asarray(X_test, dtype=np.float32)
    y = np.asarray(y_train, dtype=np.float32).reshape(-1)
    fold_id = np.asarray(inner_fold_id).reshape(-1)
    if Xtr.ndim != 2 or Xte.ndim != 2 or Xtr.shape[1] != Xte.shape[1]:
        raise ValueError("X_train/X_test harus matriks 2D dengan jumlah fitur sama.")
    if len(y) != len(Xtr) or len(fold_id) != len(y):
        raise ValueError("Panjang y_train dan inner_fold_id harus sama dengan X_train.")
    if len(np.unique(y)) < 2 or not np.array_equal(np.unique(y), np.array([0.0, 1.0])):
        raise ValueError("y_train harus memuat label biner 0 dan 1.")
    if not np.all(np.isfinite(Xtr)) or not np.all(np.isfinite(Xte)):
        raise ValueError("Matriks fitur mengandung nilai non-finite.")

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    random.seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Spatial cross-fitted predictions for gate training.
    p_dnn_oof, p_xgb_oof = _base_oof(
        Xtr, y, fold_id, xgb_params or {}, int(nrounds), int(epochs),
        int(batch_size), int(seed), device
    )
    gate_features = np.column_stack([
        p_dnn_oof, p_xgb_oof, _entropy(p_dnn_oof), _entropy(p_xgb_oof), Xtr
    ]).astype(np.float32)

    # 2) Train gate on OOF predictions only.
    gate = _Gate(Xtr.shape[1]).to(device)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-3)
    zg = torch.as_tensor(gate_features, dtype=torch.float32, device=device)
    yg = torch.as_tensor(y, dtype=torch.float32, device=device)
    p_dnn_oof_t = torch.as_tensor(p_dnn_oof, device=device, dtype=torch.float32)
    p_xgb_oof_t = torch.as_tensor(p_xgb_oof, device=device, dtype=torch.float32)
    gate.train()
    for _ in range(150):
        raw = gate(zg)
        weight_dnn = torch.clamp(torch.sigmoid(raw), 0.10, 0.90)
        fused = weight_dnn * p_dnn_oof_t + (1.0 - weight_dnn) * p_xgb_oof_t
        bce = nn.functional.binary_cross_entropy(torch.clamp(fused, 1e-7, 1 - 1e-7), yg)
        regularizer = 0.05 * ((weight_dnn - 0.5) ** 2).mean()
        loss = bce + regularizer
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
        optimizer.step()

    # 3) Fit MAP Bayesian temperature scaling on OOF fused probabilities.
    gate.eval()
    with torch.no_grad():
        w_oof = torch.clamp(torch.sigmoid(gate(zg)), 0.10, 0.90).cpu().numpy()
    fused_oof = np.clip(w_oof * p_dnn_oof + (1.0 - w_oof) * p_xgb_oof, 1e-6, 1 - 1e-6)
    temperature = _fit_bayesian_temperature(fused_oof, y, device)

    # 4) Refit both base learners on all outer-training data.
    dnn_full = _train_dnn(Xtr, y, epochs, batch_size, seed + 5000, device)
    xgb_full = _train_xgb(Xtr, y, xgb_params or {}, nrounds)
    p_dnn_test = _predict_dnn(dnn_full, Xte, device)
    p_xgb_test = xgb_full.predict(xgb.DMatrix(Xte))
    test_features = np.column_stack([
        p_dnn_test, p_xgb_test, _entropy(p_dnn_test), _entropy(p_xgb_test), Xte
    ]).astype(np.float32)
    gate.eval()
    with torch.no_grad():
        raw_test = gate(torch.as_tensor(test_features, device=device))
        weight_test = torch.clamp(torch.sigmoid(raw_test), 0.10, 0.90).cpu().numpy()
    fused_raw_test = np.clip(
        weight_test * p_dnn_test + (1.0 - weight_test) * p_xgb_test,
        1e-6, 1 - 1e-6
    )
    fused_test = _sigmoid(_logit(fused_raw_test) / temperature)

    return {
        "p_fused": np.clip(fused_test, 1e-6, 1 - 1e-6),
        "p_fused_raw": fused_raw_test,
        "p_dnn": np.clip(p_dnn_test, 1e-6, 1 - 1e-6),
        "p_xgb": np.clip(p_xgb_test, 1e-6, 1 - 1e-6),
        "w_dnn": weight_test.astype(np.float64),
        "temperature": float(temperature),
    }
