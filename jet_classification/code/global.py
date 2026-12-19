import time
from typing import List, Tuple, Dict, Optional, Tuple as Tup
# Global rule4ml estimator (loaded once)
GLOBAL_ESTIMATOR = None
# ------------------------------------------------------------
# HLS config helpers and rule4ml predict signature fallback
# ------------------------------------------------------------
DEFAULT_HLS_CONFIG = {"Board": "alveo-u200", "Precision": "ap_fixed<8,3>", "ReuseFactor": 1, "Strategy": "Latency"} # changed rf to 1 from 2 to match ultra results

def _make_hls_config_single(board: str, precision: str, reuse: int, strategy: str, style: str = "old") -> Dict:
    """Construct an HLS config for rule4ml.
    style="old" → {"model": {"precision": ..., "reuse_factor": ..., "strategy": ...}, "board": ...}
    style="new" → {"Board": ..., "Precision": ..., "ReuseFactor": ..., "Strategy": ...}
    """
    if style == "old":
        return {
            "model": {"precision": precision, "reuse_factor": int(reuse), "strategy": strategy},
            "board": board,
        }
    else:
        return {"Board": board, "Precision": precision, "ReuseFactor": int(reuse), "Strategy": strategy}

def _predict_rule4ml(est, model, hls_config):
    """Try both rule4ml predict signatures and return a DataFrame or raise."""
    # Legacy signature first (matches your global_old.py)
    try:
        return est.predict([model], [hls_config])
    except Exception:
        # Newer dict-based signature
        return est.predict([{"model": model, "hls_config": hls_config}])
# ------------------------------------------------------------
# Hardware estimation via rule4ml MultiModelEstimator
# ------------------------------------------------------------

def _get_or_make_estimator():
    global GLOBAL_ESTIMATOR
    if GLOBAL_ESTIMATOR is not None:
        return GLOBAL_ESTIMATOR
    try:
        from rule4ml.models.estimators import MultiModelEstimator  # type: ignore
        est = MultiModelEstimator()
        try:
            est.load_default_models()
        except Exception as e:
            print(f"[HW] load_default_models failed: {e}")
        GLOBAL_ESTIMATOR = est
        return est
    except Exception:
        return None
#!/usr/bin/env python3
"""
Simple, global search over MLPs on the jet dataset.

- Uses a *sample-level stratified* train/val split (not file boundaries)
- Preserves one-hot labels end-to-end (CategoricalCrossentropy + categorical_accuracy)
- Reads a YAML search space like:

num_layers: [2, 3, 4, 5, 6, 7]
hidden_units_options: [8, 16, 32, 64, 128]
activation_options: ["relu", "tanh", "sigmoid"]
batchnorm_options: [true, false]
learning_rate: [0.0001, 0.001, 0.01]
dropout_rate: [0.0, 0.1, 0.2, 0.3]

hardware_targets:  # ignored for accuracy-only optimization
  boards: ["pynq-z2", "zcu102", "alveo-u200"]
  precisions: ["ap_fixed<2,1>", "ap_fixed<8,3>", "ap_fixed<16,6>"]
  reuse_factors: [1, 2, 4, 8, 16, 32, 64]
  strategies: ["Latency", "Resource"]

Usage:
  python compact/global_search_simple.py \
    --data_dir ./data/normalized_data3 \
    --base jet_images_c8_minpt2_ptetaphi_robust_fast \
    --space examples/space.yaml \
    --results ./results_simple \
    --n_trials 20 --epochs 10

Outputs:
  - CSV at {results}/trials.csv with one row per trial
  - Prints best trial summary to stdout
"""
import os, sys, json, math, time, argparse, itertools
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Tuple as Tup

import numpy as np
import yaml
import optuna
from optuna.samplers import NSGAIISampler, TPESampler

import tensorflow as tf
from tensorflow import keras as K
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------
# Data utilities (standalone; no other project deps)
# ------------------------------------------------------------

def load_arrays(data_dir: str, base: str):
    x_train = os.path.join(data_dir, f"x_train_{base}.npy")
    y_train = os.path.join(data_dir, f"y_train_{base}.npy")
    if not os.path.exists(x_train) or not os.path.exists(y_train):
        raise FileNotFoundError(f"Missing npy files: {x_train} or {y_train}")
    X_tr = np.load(x_train)
    Y_tr = np.load(y_train)

    x_test = os.path.join(data_dir, f"x_test_{base}.npy")
    y_test = os.path.join(data_dir, f"y_test_{base}.npy")
    X_te = np.load(x_test) if os.path.exists(x_test) else None
    Y_te = np.load(y_test) if os.path.exists(y_test) else None
    if (X_te is None) != (Y_te is None):
        print("[WARN] Only one of test features/labels exists; skipping test eval.")
        X_te, Y_te = None, None
    return X_tr, Y_tr, X_te, Y_te


def maybe_to_pf(X: np.ndarray, P: int = 8, F: int = 3) -> np.ndarray:
    # Expect either (N, P*F) or (N, P, F)
    if X.ndim == 2 and X.shape[1] == P * F:
        return X.reshape(-1, P, F).astype("float32")
    if X.ndim == 3:
        return X.astype("float32")
    raise ValueError(f"Unexpected X shape {X.shape}; expected (N,{P*F}) or (N,{P},{F})")


def stratified_split(X: np.ndarray, Y: np.ndarray, train_frac: float = 0.8, seed: int = 42):
    if Y.ndim == 2:
        y_ids = Y.argmax(axis=1)
        num_classes = Y.shape[1]
    else:
        y_ids = Y.astype(int)
        num_classes = int(y_ids.max()) + 1
    X_tr, X_va, Y_tr, Y_va = train_test_split(
        X, Y, test_size=(1.0 - train_frac), random_state=seed, stratify=y_ids
    )
    # Debug histograms
    def hist(ids):
        u, c = np.unique(ids, return_counts=True)
        return dict(zip(u.tolist(), c.tolist()))
    print("[SPLIT] train class counts:", hist(Y_tr.argmax(axis=1) if Y_tr.ndim == 2 else Y_tr))
    print("[SPLIT] valid class counts:", hist(Y_va.argmax(axis=1) if Y_va.ndim == 2 else Y_va))
    return X_tr, X_va, Y_tr, Y_va, num_classes


def make_ds(X: np.ndarray, Y: np.ndarray, batch: int, shuffle: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((X, Y))
    if shuffle:
        ds = ds.shuffle(min(len(X), 4096), seed=42, reshuffle_each_iteration=True)
    ds = ds.batch(batch).prefetch(tf.data.AUTOTUNE)
    return ds


def to_vec(ds: tf.data.Dataset, num_classes: int) -> tf.data.Dataset:
    def _map(x, y):
        x = tf.reshape(x, [tf.shape(x)[0], -1])
        if y.shape.rank == 2:
            y = tf.cast(y, tf.float32)
            y.set_shape([None, num_classes])
        else:
            y = tf.cast(tf.reshape(y, [-1]), tf.int32)
            y.set_shape([None])
        return x, y
    return ds.map(_map)

# ------------------------------------------------------------
# Hardware estimation via rule4ml MultiModelEstimator
# ------------------------------------------------------------

def _patch_model_input_shapes_for_rule4ml(model: K.Model, input_size: Optional[int] = None):
    """Patch layers with minimal input shape info so rule4ml can traverse the graph."""
    for layer in model.layers:
        try:
            if hasattr(layer, "input_spec") and getattr(layer.input_spec, "shape", None):
                layer._build_shapes_dict = {"input": layer.input_spec.shape}
            elif hasattr(layer, "input_shape") and layer.input_shape is not None:
                layer._build_shapes_dict = {"input": layer.input_shape}
            else:
                inferred = getattr(model, "input_shape", None)
                if input_size is not None and (inferred is None or inferred == (None,)):
                    layer._build_shapes_dict = {"input": (None, input_size)}
                else:
                    layer._build_shapes_dict = {"input": inferred or (None, 1)}
        except Exception:
            continue


def estimate_avg_resource(model: K.Model, hw_cfg: Optional[Dict], input_size: Optional[int] = None) -> Tup[float, Dict[str, float]]:
    """Estimate average hardware resource over YAML hardware_targets using rule4ml.
    Returns (avg_resource, summary_dict). Falls back to parameter count if rule4ml is unavailable.
    """
    if not hw_cfg:
        p = float(model.count_params())
        return p, {"params": p}

    est = _get_or_make_estimator()
    if est is None:
        p = float(model.count_params())
        print("[HW] rule4ml not available; using parameter count as proxy.")
        return p, {"params": p}

    # Use a single, known-good combo (ignore grids)
    b = (hw_cfg.get("boards") or [DEFAULT_HLS_CONFIG["Board"]])[0]
    q = (hw_cfg.get("precisions") or [DEFAULT_HLS_CONFIG["Precision"]])[0]
    r = int((hw_cfg.get("reuse_factors") or [DEFAULT_HLS_CONFIG["ReuseFactor"]])[0])
    s = (hw_cfg.get("strategies") or [DEFAULT_HLS_CONFIG["Strategy"]])[0]
    # Build HLS config in the old style first (as in global_old.py)
    hls_config_old = _make_hls_config_single(b, q, r, s, style="old")
    hls_config_new = _make_hls_config_single(b, q, r, s, style="new")

    _patch_model_input_shapes_for_rule4ml(model, input_size)

    try:
        # Try legacy signature + old-style config
        try:
            pred_df = _predict_rule4ml(est, model, hls_config_old)
        except Exception:
            pred_df = _predict_rule4ml(est, model, hls_config_new)
        if pred_df is None or pred_df.empty:
            p = float(model.count_params())
            print(f"[HW] Estimator returned empty DF for {(b,q,r,s)}; using param proxy.")
            return p, {"params": p}
        row = pred_df.iloc[0]
        lut  = float(row.get("LUT (%)", 0.0))
        ff   = float(row.get("FF (%)", 0.0))
        bram = float(row.get("BRAM (%)", 0.0))
        dsp  = float(row.get("DSP (%)", 0.0))
        # Robust cycles extraction across rule4ml variants
        cyc = None
        for key in row.index:
            lk = str(key).lower()
            if "cycle" in lk or "latency" in lk:
                try:
                    cyc = float(row.get(key, 0.0))
                    break
                except Exception:
                    pass
        if cyc is None:
            cyc = float(row.get("CYCLES", 0.0))
        avg  = float(np.mean([lut, ff, bram, dsp]))
        summary = {"avg_resource": avg, "LUT (%)": lut, "FF (%)": ff, "BRAM (%)": bram, "DSP (%)": dsp, "CYCLES": cyc}
        print(
            "[HW] Resources →",
            f"LUT={lut:.2f}", f"FF={ff:.2f}", f"BRAM={bram:.2f}", f"DSP={dsp:.2f}", f"CYCLES={cyc:.0f}",
            f"avg_resource={avg:.3f}",
        )
        if cyc == 0.0:
            try:
                print("[HW] Note: 'CYCLES' not found or zero. Columns:", list(pred_df.columns))
            except Exception:
                pass
        return avg, summary
    except Exception as e:
        print(f"[HW] Estimation failed for {(b,q,r,s)}: {e}  → using parameter-count proxy; cycles unavailable")
        p = float(model.count_params())
        return p, {"params": p}
# ------------------------------------------------------------
# BOPs calculator
# ------------------------------------------------------------
def estimate_bops(input_dim: int, units: List[int], num_classes: int) -> int:
    # Sum of MACs ~ connections between fully-connected layers
    if not units:
        return input_dim * num_classes
    total = input_dim * units[0]
    for i in range(1, len(units)):
        total += units[i-1] * units[i]
    total += units[-1] * num_classes
    return int(total)

# ------------------------------------------------------------
# One-time rule4ml sanity check (prints first successful row)
# ------------------------------------------------------------


# ------------------------------------------------------------
# Baseline 8-layer MLP (for comparison with search)
# ------------------------------------------------------------
HIDDEN_SIZES = [120, 60, 32, 64, 64, 64, 32, 44]
L1_COEFF = 1.31e-5
LR = 0.0013

def build_mlp_8layer(input_dim, num_classes, l1=L1_COEFF, use_softmax=True):
    """Construct the baseline 8-layer MLP with relu activations and L1 regularization."""
    reg = (tf.keras.regularizers.l1(l1) if l1 and l1 > 0 else None)
    inp = K.Input(shape=(input_dim,))
    x = inp
    for units in HIDDEN_SIZES:
        x = K.layers.Dense(units, activation="relu", kernel_regularizer=reg)(x)
    out = K.layers.Dense(num_classes, activation="softmax" if use_softmax else None)(x)
    return K.Model(inp, out, name="mlp_baseline")

def run_baseline(data_dir, base, results_dir, batch_size=128, epochs=3, train_frac=0.8, l1_coeff=L1_COEFF, lr=LR):
    """Train and evaluate the baseline 8-layer MLP and log results."""
    print("\n[Baseline] Training/evaluating baseline 8-layer MLP...")
    os.makedirs(results_dir, exist_ok=True)
    # Load data
    X, Y, X_te, Y_te = load_arrays(data_dir, base)
    X_pf = maybe_to_pf(X, 8, 3)
    X_tr, X_va, Y_tr, Y_va, num_classes = stratified_split(X_pf, Y, train_frac=train_frac, seed=42)
    train_ds = make_ds(X_tr, Y_tr, batch=batch_size, shuffle=True)
    val_ds   = make_ds(X_va, Y_va, batch=batch_size, shuffle=False)
    train_vec = to_vec(train_ds, num_classes)
    val_vec   = to_vec(val_ds,   num_classes)
    input_dim = int(next(iter(train_vec))[0].shape[-1])
    # Build model
    model = build_mlp_8layer(input_dim, num_classes, l1=l1_coeff)
    model.compile(optimizer=K.optimizers.Adam(lr),
                  loss=K.losses.CategoricalCrossentropy(),
                  metrics=["categorical_accuracy"])
    # Train
    monitor_metric = "val_categorical_accuracy"
    callbacks = [
        K.callbacks.EarlyStopping(monitor=monitor_metric, patience=5, restore_best_weights=True, verbose=0),
        K.callbacks.ReduceLROnPlateau(monitor=monitor_metric, factor=0.5, patience=3, verbose=0)
    ]
    ckpt_path = os.path.join(results_dir, f"baseline_best.weights.h5")
    callbacks.append(
        K.callbacks.ModelCheckpoint(
            filepath=ckpt_path,
            monitor=monitor_metric,
            save_best_only=True,
            save_weights_only=True,
            verbose=0,
        )
    )
    hist = model.fit(
        train_vec,
        epochs=epochs,
        validation_data=val_vec,
        verbose=1,
        callbacks=callbacks,
    )
    # Evaluate on validation set
    val_metrics = model.evaluate(val_vec, verbose=0, return_dict=True)
    val_acc = float(val_metrics.get("categorical_accuracy", 0.0))
    # Hardware estimation
    hw_cfg = {
        "boards": [DEFAULT_HLS_CONFIG["Board"]],
        "precisions": [DEFAULT_HLS_CONFIG["Precision"]],
        "reuse_factors": [DEFAULT_HLS_CONFIG["ReuseFactor"]],
        "strategies": [DEFAULT_HLS_CONFIG["Strategy"]],
    }
    avg_res, hw_summary = estimate_avg_resource(model, hw_cfg, input_size=input_dim)
    cycles = float(hw_summary.get("CYCLES", 0.0))
    # BOPs
    bops = estimate_bops(input_dim, HIDDEN_SIZES, num_classes)
    # Test set eval if available
    test_metrics = None
    if X_te is not None and Y_te is not None:
        X_te_pf = maybe_to_pf(X_te, 8, 3)
        test_ds = make_ds(X_te_pf, Y_te, batch=batch_size, shuffle=False)
        test_vec = to_vec(test_ds, num_classes)
        test_metrics = model.evaluate(test_vec, verbose=0, return_dict=True)
        test_acc = float(test_metrics.get("categorical_accuracy", 0.0))
    else:
        test_acc = None
    # Save CSV row
    import pandas as pd
    csv_path = os.path.join(results_dir, "trials.csv")
    # Append to CSV if exists, else create
    row = {
        "trial": "Baseline",
        "state": "TrialState.COMPLETE",
        "val_acc": val_acc,
        "avg_resource": avg_res,
        "clock_cycles": cycles,
        "bops": bops,
        "units": json.dumps(HIDDEN_SIZES),
        "acts": json.dumps(["relu"] * 8),
        "num_layers": 8,
        "learning_rate": lr,
        "dropout_rate": 0.0,
        "batchnorm": False,
        "LUT (%)": hw_summary.get("LUT (%)"),
        "FF (%)": hw_summary.get("FF (%)"),
        "BRAM (%)": hw_summary.get("BRAM (%)"),
        "DSP (%)": hw_summary.get("DSP (%)"),
        # per-layer fields for consistency with optuna trials
        "hidden_units_1": HIDDEN_SIZES[0],
        "hidden_units_2": HIDDEN_SIZES[1],
        "hidden_units_3": HIDDEN_SIZES[2],
        "hidden_units_4": HIDDEN_SIZES[3],
        "hidden_units_5": HIDDEN_SIZES[4],
        "hidden_units_6": HIDDEN_SIZES[5],
        "hidden_units_7": HIDDEN_SIZES[6],
        "hidden_units_8": HIDDEN_SIZES[7],
        "activation_1": "relu",
        "activation_2": "relu",
        "activation_3": "relu",
        "activation_4": "relu",
        "activation_5": "relu",
        "activation_6": "relu",
        "activation_7": "relu",
        "activation_8": "relu",
    }
    if test_acc is not None:
        row["test_acc"] = test_acc
    try:
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        else:
            df = pd.DataFrame([row])
        df.to_csv(csv_path, index=False)
        print(f"[Baseline] Appended to: {csv_path}")
    except Exception as e:
        print("[Baseline] Could not save baseline to CSV:", e)
    # Append to trials.txt
    log_path = os.path.join(results_dir, "trials.txt")
    params_blob = {
        "num_layers": 8,
        "learning_rate": lr,
        "dropout_rate": 0.0,
        "batchnorm": False,
    }
    for i, u in enumerate(HIDDEN_SIZES):
        params_blob[f"hidden_units_{i+1}"] = u
        params_blob[f"activation_{i+1}"] = "relu"
    metrics_blob = {
        "val_acc": float(val_acc),
        "avg_resource": float(avg_res),
        "clock_cycles": float(cycles),
        "bops": int(bops),
    }
    for k in ("LUT (%)", "FF (%)", "BRAM (%)", "DSP (%)"):
        if k in hw_summary:
            metrics_blob[k] = float(hw_summary[k])
    if test_acc is not None:
        metrics_blob["test_acc"] = float(test_acc)
    line = (
        f"Baseline | params={json.dumps(params_blob, sort_keys=True)} | "
        f"metrics={json.dumps(metrics_blob, sort_keys=True)} | checkpoint={ckpt_path}"
    )
    try:
        with open(log_path, "a") as fh:
            fh.write(line + "\n")
    except Exception as e:
        print("[Baseline] Could not append baseline to trials.txt:", e)
    # Print summary
    print("\n=== BASELINE SUMMARY ===")
    print(f"val_acc={val_acc:.4f}  avg_resource={avg_res:.4f}  cycles={cycles:.0f}  bops={bops}")
    for k in ("LUT (%)", "FF (%)", "BRAM (%)", "DSP (%)"):
        if k in hw_summary:
            print(f"  {k}: {hw_summary[k]:.2f}")
    if test_acc is not None:
        print(f"test_acc={test_acc:.4f}")
    print("========================")

# ------------------------------------------------------------
# Model factory
# ------------------------------------------------------------

@dataclass
class SearchSpace:
    num_layers: List[int]
    hidden_units_options: List[int]
    activation_options: List[str]
    batchnorm_options: List[bool]
    learning_rate: List[float]
    dropout_rate: List[float]
    # Optional: per-layer hidden units options (list of lists). If provided, it overrides hidden_units_options
    hidden_units_layer_options: Optional[List[List[int]]] = None
    # Optional: L1 coefficients to sample per trial
    l1_options: Optional[List[float]] = None


def build_mlp(input_dim: int, num_classes: int, layers: int, units_per_layer: List[int],
              activation_per_layer: List[str], use_batchnorm: bool, dropout_rate: float,
              l1_coeff: float = 0.0) -> K.Model:
    try:
        l1_val = float(l1_coeff) if l1_coeff is not None else 0.0
    except (TypeError, ValueError):
        l1_val = 0.0
    reg = (tf.keras.regularizers.l1(l1_val) if l1_val > 0.0 else None)
    inp = K.Input(shape=(input_dim,))
    x = inp
    for i in range(layers):
        x = K.layers.Dense(units_per_layer[i], activation=activation_per_layer[i],
                           kernel_regularizer=reg)(x)
        if use_batchnorm:
            x = K.layers.BatchNormalization()(x)
        if dropout_rate and dropout_rate > 0:
            x = K.layers.Dropout(dropout_rate)(x)
    out = K.layers.Dense(num_classes, activation="softmax")(x)
    return K.Model(inp, out, name="mlp_search")

# ------------------------------------------------------------
# Optuna objective
# ------------------------------------------------------------

def make_objective(space: SearchSpace, X: np.ndarray, Y: np.ndarray, *,
                   batch_size: int, epochs: int, train_frac: float, results_dir: str,
                   l1_coeff: float = 0.0, space_cfg: Optional[Dict] = None,
                   hardware_weight: float = 0.0, multi_objective: bool = False,
                   mo_targets: str = "hardware",
                   objectives: Optional[List[str]] = None):
    # Build datasets once (same split for all trials)
    X = maybe_to_pf(X, 8, 3)
    X_tr, X_va, Y_tr, Y_va, num_classes = stratified_split(X, Y, train_frac=train_frac, seed=42)
    train_ds = make_ds(X_tr, Y_tr, batch=batch_size, shuffle=True)
    val_ds   = make_ds(X_va, Y_va, batch=batch_size, shuffle=False)

    # Vectorize features and keep one-hot
    train_vec = to_vec(train_ds, num_classes)
    val_vec   = to_vec(val_ds,   num_classes)

    # Verify label format
    _, sample_y = next(iter(train_vec))
    both_one_hot = (sample_y.shape.rank == 2)
    assert both_one_hot, "This script expects one-hot labels for categorical accuracy."

    input_dim = int(next(iter(train_vec))[0].shape[-1])

    # Normalize objectives (new flexible API). If not provided, fall back to legacy flags
    valid_objectives = {"acc", "avg_resource", "cycles", "bops"}
    legacy_mode = False
    if objectives is None:
        legacy_mode = True
        if multi_objective:
            objectives_list = ["acc", "avg_resource", "cycles"] if mo_targets == "hardware" else ["acc", "bops"]
        else:
            objectives_list = ["acc"]
    else:
        # sanitize and dedupe while preserving order
        cleaned = []
        for o in objectives:
            o2 = str(o).strip().lower()
            if not o2:
                continue
            if o2 not in valid_objectives:
                raise ValueError(f"Unknown objective '{o2}'. Valid: {sorted(valid_objectives)}")
            if o2 not in cleaned:
                cleaned.append(o2)
        if not cleaned:
            raise ValueError("At least one objective must be specified")
        objectives_list = cleaned

    want_acc = ("acc" in objectives_list)
    want_bops = ("bops" in objectives_list)
    want_hw   = any(o in ("avg_resource", "cycles") for o in objectives_list)

    def objective(trial: optuna.Trial):
        # Sample hyperparams from space
        L = trial.suggest_categorical("num_layers", space.num_layers)
        lr = trial.suggest_categorical("learning_rate", space.learning_rate)
        dr = trial.suggest_categorical("dropout_rate", space.dropout_rate)
        use_bn = trial.suggest_categorical("batchnorm", space.batchnorm_options)
        if space.hidden_units_layer_options:
            # Use per-layer options; truncate to L layers if needed
            per_layer = space.hidden_units_layer_options
            if len(per_layer) < L:
                raise ValueError(f"hidden_units_layer_options has {len(per_layer)} layers, but sampled L={L}")
            units = [
                trial.suggest_categorical(
                    f"hidden_units_{i+1}", per_layer[i]
                ) for i in range(L)
            ]
        else:
            units = [trial.suggest_categorical(f"hidden_units_{i+1}", space.hidden_units_options) for i in range(L)]
        acts  = [trial.suggest_categorical(f"activation_{i+1}", space.activation_options) for i in range(L)]

        # L1 coefficient: sample from space if provided, else use CLI default
        trial_l1 = trial.suggest_categorical("l1_coeff", space.l1_options) if space.l1_options else l1_coeff
        # Ensure numeric
        try:
            trial_l1 = float(trial_l1)
        except (TypeError, ValueError):
            trial_l1 = float(l1_coeff) if l1_coeff is not None else 0.0

        src = "per-layer" if space.hidden_units_layer_options else "global"
        print(
            f"\n[Trial {trial.number}] L={L} | units={units} ({src}) | acts={acts} | "
            f"batchnorm={use_bn} | dropout={dr} | lr={lr} | l1={trial_l1:g}"
        )

        bops = estimate_bops(input_dim, units, num_classes)
        print(f"[Trial {trial.number}] estimated BOPs (proxy): {bops}")

        model = build_mlp(input_dim, num_classes, L, units, acts, use_bn, dr, l1_coeff=trial_l1)
        model.compile(optimizer=K.optimizers.Adam(lr),
                      loss=K.losses.CategoricalCrossentropy(),
                      metrics=["categorical_accuracy"]) 

        monitor_metric = "val_categorical_accuracy"
        callbacks = [
            K.callbacks.EarlyStopping(monitor=monitor_metric, patience=5, restore_best_weights=True, verbose=0),
            K.callbacks.ReduceLROnPlateau(monitor=monitor_metric, factor=0.5, patience=3, verbose=0)
        ]

        ckpt_path = os.path.join(results_dir, f"trial_{trial.number}_best.weights.h5")
        callbacks.append(
            K.callbacks.ModelCheckpoint(
                filepath=ckpt_path,
                monitor=monitor_metric,
                save_best_only=True,
                save_weights_only=True,
                verbose=0,
            )
        )

        val_acc: Optional[float] = None
        if want_acc:
            hist = model.fit(
                train_vec,
                epochs=epochs,
                validation_data=val_vec,
                verbose=1,  # show per-epoch progress bar
                callbacks=callbacks,
            )
            eval_dict = model.evaluate(val_vec, verbose=0, return_dict=True)
            val_acc = float(eval_dict.get("categorical_accuracy", 0.0))
            trial.set_user_attr("val_acc", float(val_acc))
        else:
            print("[Trial] Skipping training/eval (accuracy not in objectives)")

        # --- Objective targets and optional hardware estimation ---
        # Always persist BOPs
        trial.set_user_attr("bops", int(bops))

        avg_hw = None
        cycles = None
        if want_hw:
            hw_cfg = {
                "boards": [DEFAULT_HLS_CONFIG["Board"]],
                "precisions": [DEFAULT_HLS_CONFIG["Precision"]],
                "reuse_factors": [DEFAULT_HLS_CONFIG["ReuseFactor"]],
                "strategies": [DEFAULT_HLS_CONFIG["Strategy"]],
            }
            t0 = time.time()
            avg_res, hw_summary = estimate_avg_resource(model, hw_cfg, input_size=input_dim)
            t1 = time.time()
            avg_hw = float(hw_summary.get('avg_resource', avg_res))
            cycles = float(hw_summary.get('CYCLES', 0.0))
            print(f"[HW] Estimation time: {t1 - t0:.2f}s; avg_resource={avg_hw} ; cycles={cycles:.0f}")

            # Persist metrics
            trial.set_user_attr("avg_resource", avg_hw)
            trial.set_user_attr("clock_cycles", cycles)
            for k in ("LUT (%)", "FF (%)", "BRAM (%)", "DSP (%)"):
                if k in hw_summary:
                    trial.set_user_attr(k, float(hw_summary[k]))

        # One-line summary for the trial
        summary_bits = []
        if want_acc and val_acc is not None:
            summary_bits.append(f"Acc={val_acc:.4f}")
        if want_bops:
            summary_bits.append(f"BOPs={bops}")
        if want_hw and avg_hw is not None:
            summary_bits.append(f"AvgRes={avg_hw:.4f}")
        if want_hw and cycles is not None:
            summary_bits.append(f"Cycles={cycles:.0f}")
        if summary_bits:
            print(f"Trial {trial.number}: " + ", ".join(summary_bits))

        trial.set_user_attr("params_detail", {
            "layers": L,
            "units": units,
            "acts": acts,
            "batchnorm": use_bn,
            "dropout": dr,
            "lr": lr,
            "l1": trial_l1,
        })
        if ckpt_path:
            trial.set_user_attr("checkpoint", ckpt_path)

        # Append a parse-friendly line to trials.txt
        try:
            log_path = os.path.join(results_dir, "trials.txt")
            params_blob = {
                "num_layers": L,
                "learning_rate": lr,
                "dropout_rate": dr,
                "batchnorm": use_bn,
                "l1_coeff": trial_l1,
            }
            for i in range(L):
                params_blob[f"hidden_units_{i+1}"] = units[i]
                params_blob[f"activation_{i+1}"] = acts[i]

            metrics_blob = {"val_acc": float(val_acc), "bops": int(bops)}
            if avg_hw is not None:
                metrics_blob["avg_resource"] = float(avg_hw)
            if cycles is not None:
                metrics_blob["clock_cycles"] = float(cycles)
            # add HW breakdown only if we ran estimation
            if mo_targets == "hardware":
                for k in ("LUT (%)", "FF (%)", "BRAM (%)", "DSP (%)"):
                    if k in hw_summary:
                        metrics_blob[k] = float(hw_summary[k])

            line = (
                f"Trial {trial.number} | params={json.dumps(params_blob, sort_keys=True)} | "
                f"metrics={json.dumps(metrics_blob, sort_keys=True)} | checkpoint={ckpt_path}"
            )
            with open(log_path, "a") as fh:
                fh.write(line + "\n")
        except Exception as e:
            print(f"[LOG] Could not append to trials.txt: {e}")

        # Return objective(s)
        if objectives_list:
            vals = []
            for o in objectives_list:
                if o == "acc":
                    if val_acc is None:
                        raise RuntimeError("'acc' is in objectives but was not computed")
                    vals.append(float(val_acc))
                elif o == "bops":
                    vals.append(float(bops))
                elif o == "avg_resource":
                    vals.append(float(avg_res if avg_hw is None else avg_hw))
                elif o == "cycles":
                    vals.append(float(cycles if cycles is not None else 0.0))
            if len(vals) == 1:
                return vals[0]
            return tuple(vals)

        # Legacy fallback
        if multi_objective:
            if mo_targets == "hardware":
                return val_acc, float(avg_res), float(cycles)  # acc ↑, resource ↓, cycles ↓
            else:
                return val_acc, float(bops)  # acc ↑, BOPs ↓
        if hardware_weight and hardware_weight > 0.0 and mo_targets == "hardware":
            return float(val_acc - hardware_weight * avg_res)
        return val_acc

    return objective, num_classes, input_dim

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data/normalized_data3")
    ap.add_argument("--base", default="jet_images_c8_minpt2_ptetaphi_robust_fast")
    ap.add_argument("--space", default="space.yaml", help="YAML search space path")
    ap.add_argument("--results", default="./results/results_8-28_clean_500trial_5epoch_20pop_nac")
    ap.add_argument("--n_trials", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--train_frac", type=float, default=0.8)
    ap.add_argument("--l1", type=float, default=0.0, help="Optional L1 regularization on hidden weights")
    # Multi-objective is the default; use --acc-only to disable
    ap.add_argument("--multi-objective", dest="multi_objective", action="store_true", default=True,
                    help="Optimize accuracy (max) and avg_resource (min). (default)")
    ap.add_argument("--acc-only", dest="multi_objective", action="store_false",
                    help="Disable multi-objective: optimize accuracy only")
    ap.add_argument("--hardware_weight", type=float, default=0.0,
                    help="Scalarize objective as acc - w * avg_resource (legacy, ignored if --objectives is set or multi-objective is enabled)")
    ap.add_argument("--mo-targets", choices=["hardware", "bops"], default="hardware",
                    help="Legacy multi-objective targets (ignored if --objectives is set)")
    ap.add_argument(
        "--objectives",
        default=None,
        help=("Comma-separated objectives in desired order. "
              "Valid: acc, avg_resource, cycles, bops. "
              "If multiple given → multi-objective. Directions: acc=maximize; others=minimize.")
    )
    ap.add_argument("--seed", type=int, default=42, help="Random seed for samplers")
    ap.add_argument("--popsize", type=int, default=20, help="NSGA-II population size (multi-objective)")
    ap.add_argument("--crossover_prob", type=float, default=0.9, help="NSGA-II crossover probability")
    ap.add_argument("--mutation_prob", type=float, default=0.1, help="NSGA-II mutation probability (None=auto)")
    ap.add_argument("--swapping_prob", type=float, default=0.5, help="NSGA-II swapping probability")
    ap.add_argument("--run_baseline", action="store_true", default=True,
                    help="Also train/evaluate the fixed 8-layer baseline and log it to trials.csv/txt")
    ap.add_argument("--baseline_epochs", type=int, default=5,
                    help="Epochs for the baseline model (if --run_baseline)")
    args = ap.parse_args()

    os.makedirs(args.results, exist_ok=True)

    # Load search space
    with open(args.space, "r") as f:
        space_cfg = yaml.safe_load(f)
    space = SearchSpace(
        num_layers=space_cfg["num_layers"],
        hidden_units_options=space_cfg["hidden_units_options"],
        activation_options=space_cfg["activation_options"],
        batchnorm_options=space_cfg["batchnorm_options"],
        learning_rate=space_cfg["learning_rate"],
        dropout_rate=space_cfg["dropout_rate"],
        hidden_units_layer_options=space_cfg.get("hidden_units_layer_options"),
        l1_options=space_cfg.get("l1_options"),
    )

    # Load data
    X, Y = load_arrays(args.data_dir, args.base)[:2]

    # Compute dim info once for sanity-check (same as inside make_objective)
    X_pf = maybe_to_pf(X, 8, 3)
    X_tr, X_va, Y_tr, Y_va, num_classes_probe = stratified_split(X_pf, Y, train_frac=args.train_frac, seed=42)
    train_ds_probe = make_ds(X_tr, Y_tr, batch=args.batch_size, shuffle=True)
    train_vec_probe = to_vec(train_ds_probe, num_classes_probe)
    input_dim_probe = int(next(iter(train_vec_probe))[0].shape[-1])

    # Optional: run and log the fixed 8-layer baseline so it appears in plots/comparisons
    if args.run_baseline:
        run_baseline(
            data_dir=args.data_dir,
            base=args.base,
            results_dir=args.results,
            batch_size=args.batch_size,
            epochs=args.baseline_epochs,
            train_frac=args.train_frac,
            l1_coeff=L1_COEFF,  # use the baseline's published L1
            lr=LR,              # use the baseline's published LR
        )

    # Build objective
    # Parse flexible objectives list (if provided)
    obj_list: Optional[List[str]] = None
    if args.objectives:
        obj_list = [o.strip().lower() for o in str(args.objectives).split(',') if o.strip()]

    objective, num_classes, input_dim = make_objective(
        space, X, Y,
        batch_size=args.batch_size,
        epochs=args.epochs,
        train_frac=args.train_frac,
        results_dir=args.results,
        l1_coeff=args.l1,
        space_cfg=space_cfg,
        hardware_weight=args.hardware_weight,
        multi_objective=args.multi_objective,
        mo_targets=args.mo_targets,
        objectives=obj_list,
    )

    # Run Optuna
    # Determine optimization directions based on objectives
    if obj_list is not None:
        # sanitize and dedupe
        cleaned = []
        for o in obj_list:
            if o not in cleaned:
                cleaned.append(o)
        obj_list = cleaned
        dirs = ["maximize" if o == "acc" else "minimize" for o in obj_list]
        if len(obj_list) > 1:
            sampler = NSGAIISampler(
                population_size=args.popsize,
                mutation_prob=args.mutation_prob,
                crossover_prob=args.crossover_prob,
                swapping_prob=args.swapping_prob,
                seed=args.seed,
            )
            study = optuna.create_study(directions=dirs, sampler=sampler)
        else:
            sampler = TPESampler(seed=args.seed)
            study = optuna.create_study(direction=dirs[0], sampler=sampler)
    elif args.multi_objective:
        sampler = NSGAIISampler(
            population_size=args.popsize,
            mutation_prob=args.mutation_prob,
            crossover_prob=args.crossover_prob,
            swapping_prob=args.swapping_prob,
            seed=args.seed,
        )
        if args.mo_targets == "hardware":
            directions = ["maximize", "minimize", "minimize"]
        else:
            directions = ["maximize", "minimize"]
        study = optuna.create_study(
            directions=directions,
            sampler=sampler,
        )
    else:
        sampler = TPESampler(seed=args.seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
    print("Starting global search…")
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=True)

    # Collect results
    records = []
    for t in study.trials:
        rec = {"trial": t.number, "state": str(t.state)}
        if obj_list is not None and isinstance(t.values, (list, tuple)):
            # Map returned values to named columns
            for i, name in enumerate(obj_list):
                col = ("clock_cycles" if name == "cycles" else name)
                if i < len(t.values):
                    rec[col] = t.values[i]
        elif obj_list is not None and t.value is not None:
            # single-objective with custom objective name
            name = obj_list[0]
            col = ("clock_cycles" if name == "cycles" else name)
            rec.update({"objective": t.value, col: t.value})
        elif args.multi_objective and isinstance(t.values, (list, tuple)):
            if args.mo_targets == "hardware":
                rec.update({
                    "val_acc": t.values[0],
                    "avg_resource": t.values[1],
                    "clock_cycles": t.values[2] if len(t.values) > 2 else t.user_attrs.get("clock_cycles"),
                })
            else:
                rec.update({
                    "val_acc": t.values[0],
                    "bops": t.values[1],
                })
        else:
            rec.update({
                "objective": t.value,
                "val_acc": t.user_attrs.get("val_acc"),
                "avg_resource": t.user_attrs.get("avg_resource"),
            })
        rec.update({k: v for k, v in t.params.items()})
        # include detailed sampled lists
        if "params_detail" in t.user_attrs:
            rec.update({
                "units": json.dumps(t.user_attrs["params_detail"]["units"]),
                "acts": json.dumps(t.user_attrs["params_detail"]["acts"]),
            })
        for k in ["bops", "clock_cycles", "LUT (%)", "FF (%)", "BRAM (%)", "DSP (%)"]:
            v = t.user_attrs.get(k)
            if v is not None:
                rec[k] = v
        records.append(rec)

    # Save CSV — merge with any existing rows (e.g., Baseline appended earlier)
    try:
        import pandas as pd
        new_df = pd.DataFrame.from_records(records)
        csv_path = os.path.join(args.results, "trials.csv")
        if os.path.exists(csv_path):
            try:
                old_df = pd.read_csv(csv_path)
                df = pd.concat([old_df, new_df], ignore_index=True)
            except Exception as e:
                print(f"[WARN] Could not read existing CSV, overwriting: {e}")
                df = new_df
        else:
            df = new_df
        df.to_csv(csv_path, index=False)
        print(f"Saved: {csv_path}")
    except Exception as e:
        print("Could not save CSV:", e)

    # Best trial summary (only for single-objective runs)
    if not args.multi_objective:
        if study.best_trial is not None:
            bt = study.best_trial
            print("\n=== BEST TRIAL ===")
            print(f"trial={bt.number}  objective={bt.value:.6f}  val_acc={bt.user_attrs.get('val_acc', 'n/a')}  avg_resource={bt.user_attrs.get('avg_resource', 'n/a')}")
            print("params:")
            for k, v in bt.params.items():
                print(f"  {k}: {v}")
            if "params_detail" in bt.user_attrs:
                det = bt.user_attrs["params_detail"]
                print(f"  units: {det['units']}")
                print(f"  acts:  {det['acts']}")
            for k in ["bops", "avg_resource", "clock_cycles", "LUT (%)", "FF (%)", "BRAM (%)", "DSP (%)"]:
                if k in bt.user_attrs:
                    print(f"  {k}: {bt.user_attrs[k]}")
        else:
            print("[INFO] No best trial available.")
    else:
        print("[INFO] Multi-objective study: skipping single best-trial summary. Use pareto tools/plots.")

    # Rebuild best model and evaluate if accuracy is an objective in single-objective mode
    acc_in_single = False
    try:
        if obj_list is None:
            # legacy single-objective implies accuracy
            acc_in_single = not args.multi_objective
        else:
            acc_in_single = (len(obj_list) == 1 and obj_list[0] == "acc")
    except Exception:
        acc_in_single = False

    if not args.multi_objective and acc_in_single:
        try:
            bt = study.best_trial
            detail = bt.user_attrs.get("params_detail", {})
            L = bt.params.get("num_layers")
            units = detail.get("units")
            acts  = detail.get("acts")
            if units is None or acts is None:
                units = [bt.params[f"hidden_units_{i+1}"] for i in range(L)]
                acts  = [bt.params[f"activation_{i+1}"] for i in range(L)]
            use_bn = bt.params.get("batchnorm", False)
            dr     = bt.params.get("dropout_rate", 0.0)
            lr     = bt.params.get("learning_rate", 0.001)

            X_pf = maybe_to_pf(X, 8, 3)
            X_tr, X_va, Y_tr, Y_va, num_classes2 = stratified_split(X_pf, Y, train_frac=args.train_frac, seed=42)
            train_ds = make_ds(X_tr, Y_tr, batch=args.batch_size, shuffle=True)
            val_ds   = make_ds(X_va, Y_va, batch=args.batch_size, shuffle=False)
            train_vec = to_vec(train_ds, num_classes2)
            val_vec   = to_vec(val_ds,   num_classes2)

            best_model = build_mlp(input_dim, num_classes2, L, units, acts, use_bn, dr, l1_coeff=args.l1)
            best_model.compile(optimizer=K.optimizers.Adam(lr),
                               loss=K.losses.CategoricalCrossentropy(),
                               metrics=["categorical_accuracy"]) 
            ckpt_path = bt.user_attrs.get("checkpoint")
            if ckpt_path and os.path.exists(ckpt_path):
                best_model.load_weights(ckpt_path)
            else:
                print(f"[WARN] Best checkpoint not found at {ckpt_path}; using last-epoch weights.")

            val_metrics = best_model.evaluate(val_vec, verbose=0, return_dict=True)
            print(f"\n[BEST] Validation metrics: {val_metrics}")

            X_tr_all, Y_tr_all, X_te, Y_te = X, Y, None, None
            try:
                _, _, X_te, Y_te = load_arrays(args.data_dir, args.base)
            except Exception:
                pass
            if X_te is not None and Y_te is not None:
                X_te = maybe_to_pf(X_te, 8, 3)
                test_ds = make_ds(X_te, Y_te, batch=args.batch_size, shuffle=False)
                test_vec = to_vec(test_ds, num_classes2)
                test_metrics = best_model.evaluate(test_vec, verbose=0, return_dict=True)
                print(f"[BEST] Test metrics:       {test_metrics}")
            else:
                print("[BEST] Test set not found; skipping test evaluation.")

            save_dir = os.path.join(args.results, "best_model")
            try:
                best_model.save(save_dir)
                print(f"[BEST] Saved model to: {save_dir}")
            except Exception as e:
                print("[BEST] Could not save best model:", e)
        except Exception as e:
            print("[BEST] Post-search evaluation failed:", e)
    else:
        print("[INFO] Multi-objective study: skipping best-model reconstruction.")


if __name__ == "__main__":
    main()
