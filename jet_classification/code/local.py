# # to run:

# python local.py --csv ../results/results_8-27_clean_200trial_10epoch_20pop_snac-pack/trials.csv --trial 83 --data_dir ../../data/normalized_data3 --base jet_images_c8_minpt2_ptetaphi_robust_fast

# python local.py --csv ../results/results_8-28_clean_500trial_5epoch_20pop_snac-pack/trials.csv --trial 479 --data_dir ../../data/normalized_data3 --base jet_images_c8_minpt2_ptetaphi_robust_fast

#!/usr/bin/env python3
import argparse, ast, json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras as K
from datetime import datetime

def _ensure_save_dir(args):
    if not args.save_dir:
        args.save_dir = os.path.join(
            "runs",
            f"trial_{args.trial}_{datetime.now():%Y%m%d_%H%M%S}"
        )
    os.makedirs(args.save_dir, exist_ok=True)
    return args.save_dir

# Optional deps (only needed if you use --qat or --prune)
try:
    import tensorflow_model_optimization as tfmot
except Exception:
    tfmot = None
try:
    from qkeras import QDense, QActivation, quantizers
    from qkeras.qlayers import Clip
    from tensorflow.keras.utils import get_custom_objects
    get_custom_objects().update({
        "QDense": QDense, "QActivation": QActivation,
        "quantized_bits": quantizers.quantized_bits,
        "quantized_relu": quantizers.quantized_relu, "Clip": Clip,
    })
except Exception:
    QDense = QActivation = quantizers = Clip = None

# ---------------- data utils ----------------
def load_arrays(data_dir: str, base: str):
    x_tr = os.path.join(data_dir, f"x_train_{base}.npy")
    y_tr = os.path.join(data_dir, f"y_train_{base}.npy")
    X = np.load(x_tr); Y = np.load(y_tr)
    x_te = os.path.join(data_dir, f"x_test_{base}.npy")
    y_te = os.path.join(data_dir, f"y_test_{base}.npy")
    Xte = np.load(x_te) if os.path.exists(x_te) else None
    Yte = np.load(y_te) if os.path.exists(y_te) else None
    if (Xte is None) != (Yte is None): Xte, Yte = None, None
    return X.astype("float32"), Y, Xte, Yte

def maybe_to_pf(X: np.ndarray, P: int = 8, F: int = 3) -> np.ndarray:
    if X.ndim == 2 and X.shape[1] == P * F: return X.reshape(-1, P, F).astype("float32")
    if X.ndim == 3: return X.astype("float32")
    return X.astype("float32")

def stratified_split(X, Y, train_frac=0.8, seed=42):
    if Y.ndim == 2:
        y_ids = Y.argmax(axis=1); num_classes = Y.shape[1]
    else:
        y_ids = Y.astype(int).ravel(); num_classes = int(y_ids.max()) + 1
    Xtr, Xva, Ytr, Yva = train_test_split(X, Y, test_size=(1-train_frac), random_state=seed, stratify=y_ids)
    return Xtr, Xva, Ytr, Yva, num_classes

def to_vec(X, Y, num_classes):
    X = X.reshape(len(X), -1).astype("float32")
    if Y.ndim == 2:
        loss = K.losses.CategoricalCrossentropy(); metrics = ["categorical_accuracy"]
    else:
        Y = Y.astype("int64").ravel()
        loss = K.losses.SparseCategoricalCrossentropy(from_logits=False); metrics = ["sparse_categorical_accuracy"]
    return X, Y, loss, metrics

# ---------------- CSV parsing ----------------
def _parse_list(s):
    if isinstance(s, (list, tuple)): return list(s)
    if pd.isna(s): return None
    s = str(s).strip()
    try: return ast.literal_eval(s)
    except Exception:
        try: return json.loads(s)
        except Exception: return [x.strip() for x in s.strip("[]()").split(",") if x.strip()]

def extract_arch(row: pd.Series):
    units = _parse_list(row.get("units"))
    acts  = _parse_list(row.get("acts"))
    if units is None:
        units = []
        for i in range(1, 9):
            v = row.get(f"hidden_units_{i}")
            if pd.notna(v): units.append(int(float(v)))
    if acts is None:
        acts = []
        for i in range(1, 9):
            v = row.get(f"activation_{i}")
            if pd.notna(v): acts.append(str(v).lower())
    if pd.notna(row.get("num_layers", np.nan)):
        L = int(row["num_layers"]); units = units[:L]; acts = acts[:L] if acts else acts
    return units, acts

# ---------------- models ----------------
def build_mlp(input_dim, num_classes, units, acts, batchnorm=False, dropout=0.0, l1_coeff=0.0):
    reg = (K.regularizers.l1(float(l1_coeff)) if l1_coeff and float(l1_coeff) > 0 else None)
    inp = K.Input(shape=(input_dim,)); x = inp
    for i, h in enumerate(units):
        x = K.layers.Dense(int(h), activation=None, kernel_regularizer=reg)(x)
        if batchnorm: x = K.layers.BatchNormalization()(x)
        act = (acts[i].lower() if acts and i < len(acts) else "relu")
        x = K.layers.Activation(act)(x)
        if dropout and dropout > 0: x = K.layers.Dropout(float(dropout))(x)
    out = K.layers.Dense(num_classes, activation="softmax")(x)
    return K.Model(inp, out, name="mlp_from_csv")

def build_qmlp(input_dim, num_classes, units, acts, dropout=0.0, l1_coeff=0.0, bits=8, ibits=3, quantize_acts=True):
    assert QDense is not None and quantizers is not None, "--qat requires qkeras installed"
    wq = quantizers.quantized_bits(bits, ibits, 1)
    bq = quantizers.quantized_bits(bits, ibits, 1)
    inp = K.Input(shape=(input_dim,)); x = inp
    for i, h in enumerate(units):
        x = QDense(int(h), kernel_quantizer=wq, bias_quantizer=bq, name=f"qdense_{i+1}")(x)
        act_name = (acts[i].lower() if acts and i < len(acts) else "relu")
        if quantize_acts and act_name == "relu":
            x = QActivation(quantizers.quantized_relu(bits, ibits), name=f"qact_{i+1}")(x)
        else:
            x = K.layers.Activation(act_name)(x)
        if dropout and dropout > 0: x = K.layers.Dropout(float(dropout))(x)
    x = QDense(num_classes, kernel_quantizer=wq, bias_quantizer=bq, name="qdense_out")(x)
    out = K.layers.Softmax()(x)
    return K.Model(inp, out, name="qmlp_from_csv")

# ---------------- pruning helpers ----------------
def rewind_weights(model, original_weights):
    curr = model.get_weights()
    new = []
    for orig, c in zip(original_weights, curr):
        if isinstance(c, np.ndarray):
            mask = (c != 0).astype(c.dtype)
            new.append(orig * mask)
        else:
            new.append(orig)
    model.set_weights(new)

# --- replace iterative_prune_train with this version ---
def iterative_prune_train(base_model, Xtr, Ytr, Xva, Yva, loss, metrics, lr,
                          iters=5, prune_rate=0.2, epochs_per_iter=1, batch_size=128, save_dir=None):
    assert tfmot is not None, "--prune requires tensorflow-model-optimization installed"
    opt = K.optimizers.Adam(lr)
    original_weights = base_model.get_weights()
    best_acc = -1.0; best_weights = None
    monitor = metrics[0]

    print("\n========== PRUNING STAGE (float model) ==========")
    print(f"Prune {prune_rate:.0%} of the **remaining** weights per iteration; {iters} iterations total.\n")

    prune_logs = []

    for t in range(iters):
        target = 1.0 - ((1.0 - prune_rate) ** (t + 1))   # cumulative sparsity
        print(f"[PRUNE] >>> Iteration {t+1}/{iters}  (target cumulative sparsity = {target:.4f})")

        pruning_params = {
            "pruning_schedule": tfmot.sparsity.keras.ConstantSparsity(
                target_sparsity=target, begin_step=0, frequency=100
            )
        }
        pruned = tfmot.sparsity.keras.prune_low_magnitude(base_model, **pruning_params)
        pruned.compile(optimizer=opt, loss=loss, metrics=metrics)

        callbacks = [tfmot.sparsity.keras.UpdatePruningStep()]
        pruned.fit(Xtr, Ytr, validation_data=(Xva, Yva),
                   epochs=epochs_per_iter, batch_size=batch_size, verbose=1, callbacks=callbacks)

        # Strip wrappers → measure real sparsity & evaluate
        stripped = tfmot.sparsity.keras.strip_pruning(pruned)
        stripped.compile(optimizer=opt, loss=loss, metrics=metrics)
        eval_dict = stripped.evaluate(Xva, Yva, verbose=0, return_dict=True)
        val_acc = float(eval_dict.get(monitor, 0.0))
        cur_spar = compute_sparsity(stripped)
        print(f"[PRUNE] Iter {t+1}: {monitor}={val_acc:.4f} | measured sparsity={cur_spar:.4f}\n")

        # Log one row per iteration  <— NEW
        prune_logs.append({
            "iteration": t + 1,
            "target_sparsity": target,
            "measured_sparsity": cur_spar,
            "val_metric": monitor,
            "val_score": val_acc,
        })

        if val_acc > best_acc:
            best_acc = val_acc
            best_weights = stripped.get_weights()

        # Rewind surviving weights back to original init
        base_model.set_weights(stripped.get_weights())
        rewind_weights(base_model, original_weights)

    if best_weights is not None:
        base_model.set_weights(best_weights)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            base_model.save(os.path.join(save_dir, "best_pruned.keras"))
            print(f"[SAVE] best pruned model → {os.path.join(save_dir, 'best_pruned.keras')}")
    return base_model, best_acc, prune_logs

def transfer_dense_to_qdense(float_model, q_model):
    """Best-effort Dense→QDense weight transfer by shape."""
    f_ws = {l.name: l.get_weights() for l in float_model.layers if hasattr(l, "get_weights")}
    for ql in q_model.layers:
        if not hasattr(ql, "set_weights"):
            continue
        # try exact name match first
        if ql.name in f_ws:
            fw = f_ws[ql.name]
            try:
                if fw:
                    ql.set_weights(fw)
                continue
            except Exception:
                pass
        # otherwise try any Dense with same kernel shape
        for nm, fw in f_ws.items():
            try:
                if fw and ql.weights and fw[0].shape == ql.weights[0].shape:
                    ql.set_weights(fw)
                    break
            except Exception:
                continue

# --- add near the other helpers ---
def compute_sparsity(model) -> float:
    """Fraction of zeros over all trainable weights (kernels + biases)."""
    total, zeros = 0, 0
    for w in model.trainable_weights:
        arr = w.numpy()
        total += arr.size
        zeros += (arr == 0).sum()
    return (zeros / total) if total else 0.0

def main():

    np.random.seed(42); tf.random.set_seed(42)

    ap = argparse.ArgumentParser(description="Recreate & (optionally QAT/prune) train an architecture from trials.csv")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--trial", required=True, help="Trial id or 'Baseline'")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--train_frac", type=float, default=0.8)
    ap.add_argument("--save_dir", type=str, default=None)
    # keep args for completeness, but we’ll force defaults below
    ap.add_argument("--qat", action="store_true")
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--ibits", type=int, default=3)
    ap.add_argument("--quantize-acts", action="store_true")
    ap.add_argument("--prune", action="store_true")
    ap.add_argument("--prune-iters", type=int, default=5)
    ap.add_argument("--prune-rate", type=float, default=0.2)
    ap.add_argument("--prune-epochs", type=int, default=5)
    args = ap.parse_args()

    # Force defaults: prune first (float), then QAT(8,3)
    args.prune = True
    args.prune_iters = 10
    args.prune_rate = 0.2
    args.prune_epochs = 10
    args.qat = True
    args.bits = 8
    args.ibits = 3
    args.quantize_acts = True

    if args.prune and tfmot is None:
        raise SystemExit("Pruning is enabled by default: pip install tensorflow-model-optimization")
    if args.qat and (QDense is None or quantizers is None):
        raise SystemExit("QAT is enabled by default: pip install qkeras")

    save_dir = _ensure_save_dir(args)

    # pick row
    df = pd.read_csv(args.csv)
    row = df[df["trial"].astype(str) == str(args.trial)]
    if row.empty:
        raise SystemExit(f"[ERR] trial '{args.trial}' not found in {args.csv}")
    row = row.iloc[0]

    units, acts = extract_arch(row)
    lr        = float(row.get("learning_rate", 0.001) or 0.001)
    dropout   = float(row.get("dropout_rate", 0.0) or 0.0)
    batchnorm = bool(row.get("batchnorm", False))
    l1_coeff  = float(row.get("l1_coeff", 0.0) or 0.0)

    print(f"[INFO] trial={args.trial} | units={units} | acts={acts} | lr={lr} | dropout={dropout} | "
          f"batchnorm={batchnorm} | l1={l1_coeff} | qat={args.qat} | prune={args.prune}")

    # data
    X, Y, _, _ = load_arrays(args.data_dir, args.base)
    X = maybe_to_pf(X, 8, 3)
    Xtr, Xva, Ytr, Yva, num_classes = stratified_split(X, Y, train_frac=args.train_frac, seed=42)
    Xtr, Ytr, loss, metrics = to_vec(Xtr, Ytr, num_classes)
    Xva, Yva, _, _ = to_vec(Xva, Yva, num_classes)

    # --- ALWAYS build a FLOAT model for pruning ---
    float_model = build_mlp(
        input_dim=Xtr.shape[1], num_classes=num_classes,
        units=units, acts=acts, batchnorm=batchnorm, dropout=dropout, l1_coeff=l1_coeff
    )
    float_model.compile(optimizer=K.optimizers.Adam(lr), loss=loss, metrics=metrics)

    # (1) optional float warm-up before pruning
    float_model.fit(Xtr, Ytr, validation_data=(Xva, Yva),
                    epochs=5, batch_size=args.batch_size, verbose=1)

    # --- in main(), just before calling iterative_prune_train ---
    print(f"[INFO] trial={args.trial} | units={units} | acts={acts} | lr={lr} | "
        f"dropout={dropout} | batchnorm={batchnorm} | l1={l1_coeff} | qat={args.qat} | prune={args.prune}")

    if args.prune:
        float_model, _, prune_logs = iterative_prune_train(
            float_model, Xtr, Ytr, Xva, Yva, loss, metrics, lr,
            iters=args.prune_iters, prune_rate=args.prune_rate,
            epochs_per_iter=args.prune_epochs, batch_size=args.batch_size,
            save_dir=args.save_dir
        )
        # Save prune logs to CSV (with metadata)
        pd.DataFrame(prune_logs).assign(
            trial=str(args.trial),
            prune_rate=args.prune_rate,
            prune_iters=args.prune_iters
        ).to_csv(os.path.join(save_dir, "prune_log.csv"), index=False)
        print(f"[SAVE] prune log → {os.path.join(save_dir, 'prune_log.csv')}")
    else:
        float_model.fit(
            Xtr, Ytr, validation_data=(Xva, Yva), epochs=args.epochs,
            batch_size=args.batch_size, verbose=1,
            callbacks=[
                K.callbacks.EarlyStopping(monitor=metrics[0], mode="max", patience=5, restore_best_weights=True),
                K.callbacks.ReduceLROnPlateau(monitor=metrics[0], mode="max", factor=0.5, patience=3)
            ]
        )
    # (3) brief float fine-tune after pruning
    float_model.fit(Xtr, Ytr, validation_data=(Xva, Yva),
                    epochs=3, batch_size=args.batch_size, verbose=1)

    # Evaluate/prune result on float model
    val_float = float_model.evaluate(Xva, Yva, verbose=0, return_dict=True)
    print("[VAL float]", {k: float(v) for k, v in val_float.items()})

    float_path = os.path.join(save_dir, "model_float.keras")
    float_model.save(float_path)
    print(f"[SAVE] float model → {float_path}")

    pd.DataFrame([val_float]).assign(
        trial=str(args.trial),
        stage="float"
    ).to_csv(os.path.join(save_dir, "val_float.csv"), index=False)

    # --- QAT STAGE ---
    if args.qat:
        print("\n============== QAT STAGE (QKeras) ==============")
        print(f"Quantization: weights/acts = ({args.bits},{args.ibits})\n")

        # 1) build quantized model
        qmodel = build_qmlp(
            input_dim=Xtr.shape[1], num_classes=num_classes,
            units=units, acts=acts, dropout=dropout, l1_coeff=l1_coeff,
            bits=args.bits, ibits=args.ibits, quantize_acts=args.quantize_acts
        )

        # 2) transfer float → quantized weights
        transfer_dense_to_qdense(float_model, qmodel)

        # (4) QAT: smaller LR + more epochs
        qat_lr = max(1e-4, lr * 0.1)
        qmodel.compile(optimizer=K.optimizers.Adam(qat_lr), loss=loss, metrics=metrics)

        # optional: sanity eval after compile, before training
        val_before = qmodel.evaluate(Xva, Yva, verbose=0, return_dict=True)
        print("[QAT] pre-train eval:", {k: float(v) for k, v in val_before.items()})

        qat_epochs = max(10, args.epochs)
        qmodel.fit(
            Xtr, Ytr, validation_data=(Xva, Yva),
            epochs=qat_epochs, batch_size=args.batch_size, verbose=1,
            callbacks=[
                K.callbacks.EarlyStopping(monitor=metrics[0], mode="max", patience=5, restore_best_weights=True),
                K.callbacks.ReduceLROnPlateau(monitor=metrics[0], mode="max", factor=0.5, patience=3),
            ],
        )

        # # 3) compile
        # qmodel.compile(optimizer=K.optimizers.Adam(lr), loss=loss, metrics=metrics)

        # # 4) (optional) sanity eval before QAT fine-tune
        # val_before = qmodel.evaluate(Xva, Yva, verbose=0, return_dict=True)
        # print("[QAT] pre-train eval (after init & transfer):", {k: float(v) for k, v in val_before.items()})

        # # 5) QAT fine-tune
        # qmodel.fit(
        #     Xtr, Ytr, validation_data=(Xva, Yva),
        #     epochs=max(1, args.epochs), batch_size=args.batch_size, verbose=1,
        #     callbacks=[
        #         K.callbacks.EarlyStopping(monitor=metrics[0], mode="max", patience=5, restore_best_weights=True),
        #         K.callbacks.ReduceLROnPlateau(monitor=metrics[0], mode="max", factor=0.5, patience=3),
        #     ],
        # )

        val_q = qmodel.evaluate(Xva, Yva, verbose=0, return_dict=True)
        print("[VAL QAT]", {k: float(v) for k, v in val_q.items()})

        qat_path = os.path.join(save_dir, f"model_qat_{args.bits}_{args.ibits}.keras")
        qmodel.save(qat_path)
        print(f"[SAVE] QAT model → {qat_path}")

        pd.DataFrame([val_q]).assign(
            trial=str(args.trial),
            stage=f"qat_{args.bits}_{args.ibits}"
        ).to_csv(os.path.join(save_dir, "val_qat.csv"), index=False)

    else:
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            float_model.save(os.path.join(args.save_dir, "model_float.keras"))
            print(f"[SAVE] float model → {os.path.join(args.save_dir, 'model_float.keras')}")

    with open(os.path.join(save_dir, "run_config.json"), "w") as f:
        json.dump({
            "trial": str(args.trial),
            "units": units, "acts": acts,
            "learning_rate": lr, "dropout": dropout,
            "batchnorm": batchnorm, "l1_coeff": l1_coeff,
            "prune": {"iters": args.prune_iters, "rate": args.prune_rate, "epochs_per_iter": args.prune_epochs},
            "qat": {"bits": args.bits, "ibits": args.ibits, "quantize_acts": args.quantize_acts},
            "data": {"base": args.base, "train_frac": args.train_frac, "batch_size": args.batch_size},
        }, f, indent=2)
    print(f"[SAVE] config → {os.path.join(save_dir, 'run_config.json')}")

if __name__ == "__main__":
    # lazy imports used in save block
    import json, pandas as pd
    main()