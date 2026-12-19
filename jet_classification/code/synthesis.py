#!/usr/bin/env python3
import argparse, json, os
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras as K

# ---- Optional QKeras (we'll still work without it, but can load QK models) ----
QK_CUSTOMS = {}
try:
    from qkeras import QDense, QActivation, quantizers
    from qkeras.qlayers import Clip
    from tensorflow.keras.utils import get_custom_objects
    get_custom_objects().update({
        "QDense": QDense, "QActivation": QActivation,
        "quantized_bits": quantizers.quantized_bits,
        "quantized_relu": quantizers.quantized_relu, "Clip": Clip,
    })
    QK_CUSTOMS = {
        "QDense": QDense, "QActivation": QActivation,
        "quantized_bits": quantizers.quantized_bits,
        "quantized_relu": quantizers.quantized_relu, "Clip": Clip,
    }
except Exception:
    pass

try:
    import hls4ml
except Exception as e:
    raise SystemExit("hls4ml is required. pip install hls4ml[hls5]") from e


# ---------------- data / csv utils ----------------
def load_arrays(data_dir: str, base: str):
    x_tr = os.path.join(data_dir, f"x_train_{base}.npy")
    y_tr = os.path.join(data_dir, f"y_train_{base}.npy")
    X = np.load(x_tr); Y = np.load(y_tr)
    return X.astype("float32"), Y

def maybe_to_pf(X: np.ndarray, P: int = 8, F: int = 3) -> np.ndarray:
    if X.ndim == 2 and X.shape[1] == P * F: return X.reshape(-1, P, F).astype("float32")
    if X.ndim == 3: return X.astype("float32")
    return X.astype("float32")

def _parse_list(s):
    if isinstance(s, (list, tuple)): return list(s)
    if pd.isna(s): return None
    s = str(s).strip()
    import ast, json as _json
    try: return ast.literal_eval(s)
    except Exception:
        try: return _json.loads(s)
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
    return units or [], acts or []


# ---------------- model builder (with Flatten for (8,3) etc.) ----------------
def build_mlp_for_hls(input_shape, num_classes, units, acts, l1_coeff=0.0, batchnorm=False, dropout=0.0, use_softmax=True):
    reg = (K.regularizers.l1(float(l1_coeff)) if l1_coeff and float(l1_coeff) > 0 else None)
    inp = K.Input(shape=input_shape, name="x_in")
    x = inp
    if len(input_shape) > 1:
        x = K.layers.Flatten(name="flatten")(x)
    for i, h in enumerate(units):
        x = K.layers.Dense(int(h), activation=None, kernel_regularizer=reg, name=f"dense_{i+1}")(x)
        if batchnorm: x = K.layers.BatchNormalization(name=f"bn_{i+1}")(x)
        # act = (acts[i].lower() if acts and i < len(acts) else "relu")
        act_raw = (acts[i].lower() if acts and i < len(acts) else "relu")
        act = "relu" if act_raw == "tanh" else act_raw
        x = K.layers.Activation(act, name=f"act_{i+1}")(x)
        if dropout and dropout > 0: x = K.layers.Dropout(float(dropout), name=f"drop_{i+1}")(x)
    head_act = "softmax" if use_softmax else None
    out = K.layers.Dense(num_classes, activation=head_act, name="y_out")(x)
    return K.Model(inp, out, name="mlp_from_csv")


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(description="Build arch from CSV trial, load Keras weights, convert/compile with hls4ml")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--trial", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--base", required=True, help="Used to infer input shape from your saved arrays")
    ap.add_argument("--weights", default=None, help="(optional) path to Keras model/weights")
    # ap.add_argument("--io_type", choices=["io_parallel","io_stream"], default="io_parallel")
    ap.add_argument("--output_dir", default=None)
    # hls4ml knobs
    ap.add_argument("--backend", choices=["Vivado","Vitis","Quartus"], default="Vitis")
    ap.add_argument("--default_precision", default="ap_fixed<8,3>")
    ap.add_argument("--reuse_factor", type=int, default=1)
    ap.add_argument("--strategy", choices=["Latency","Resource"], default="Latency")
    ap.add_argument("--io_type", choices=["io_parallel","io_stream"], default="io_parallel")
    ap.add_argument("--clock_period", type=float, default=5.0)
    ap.add_argument("--board", type=str, default=None)  # e.g. alveo-u200
    ap.add_argument("--part", type=str, default=None)   # e.g. xcu200-fsgd2104-2-e
    ap.add_argument("--build", action="store_true", help="Run HLS synthesis (requires vendor tools)")
    args = ap.parse_args()

    # output dir
    outdir = args.output_dir or os.path.join(
        "hls4ml_projects", f"trial_{args.trial}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    os.makedirs(outdir, exist_ok=True)

    # load trial row
    df = pd.read_csv(args.csv)
    row = df[df["trial"].astype(str) == str(args.trial)]
    if row.empty:
        raise SystemExit(f"[ERR] trial '{args.trial}' not found in {args.csv}")
    row = row.iloc[0]

    units, acts = extract_arch(row)
    dropout   = float(row.get("dropout_rate", 0.0) or 0.0)
    batchnorm = bool(row.get("batchnorm", False))
    l1_coeff  = float(row.get("l1_coeff", 0.0) or 0.0)

    # infer input/output dims from your train arrays
    X, Y = load_arrays(args.data_dir, args.base)
    X = maybe_to_pf(X, 8, 3)  # keeps (8,3) if that’s your layout
    input_shape = X.shape[1:]
    num_classes = (Y.shape[1] if Y.ndim == 2 else int(Y.max()) + 1)

    print(f"[INFO] trial={args.trial} | units={units} | acts={acts} | "
          f"dropout={dropout} | batchnorm={batchnorm} | l1={l1_coeff}")
    print(f"[INFO] input_shape={input_shape}  num_classes={num_classes}")
    print(f"[INFO] weights={args.weights}")

    # build the SAME architecture as in training
    model = build_mlp_for_hls(
        input_shape=input_shape, num_classes=num_classes,
        units=units, acts=acts, l1_coeff=l1_coeff,
        batchnorm=batchnorm, dropout=dropout, use_softmax=False  # softmax not needed for HW estimate
    )

    print(f"[INFO] weights={args.weights}")
    if args.weights:
        try:
            model.load_weights(args.weights)
            print("[LOAD] loaded weights into CSV-built architecture.")
        except Exception as e1:
            try:
                full = K.models.load_model(args.weights, compile=False, custom_objects=(QK_CUSTOMS or None))
                sw = [w for l in full.layers for w in (l.get_weights() or [])]
                idx = 0
                for l in model.layers:
                    tw = l.get_weights()
                    if not tw: continue
                    n = len(tw)
                    l.set_weights(sw[idx:idx+n]); idx += n
                print("[LOAD] loaded from full Keras model by copying layer weights.")
            except Exception as e2:
                print(f"[WARN] Skipping weights load: {e1} / {e2}")
    else:
        print("[INFO] no weights provided; using random init.")

    model.summary()

    # ---------------- hls4ml config ----------------
    print("[HLS] Generating base config…")
    cfg = hls4ml.utils.config_from_keras_model(
        model, granularity="name", default_precision=args.default_precision, backend=args.backend
    )

    # global model settings
    cfg["Model"]["Precision"]   = args.default_precision
    cfg["Model"]["ReuseFactor"] = int(args.reuse_factor)
    cfg["Model"]["Strategy"]    = args.strategy
    cfg["Model"]["IOType"]      = args.io_type 

    # force per-layer precision + reuse
    for lname, lcfg in cfg.get("LayerName", {}).items():
        # precision fields vary by layer; normalize any present fields
        if "Precision" in lcfg:
            for key in list(lcfg["Precision"].keys()):
                lcfg["Precision"][key] = args.default_precision
        # also set generic 'Precision' if it’s a single string
        elif isinstance(lcfg.get("Precision", None), str):
            lcfg["Precision"] = args.default_precision
        # reuse
        lcfg["ReuseFactor"] = int(args.reuse_factor)

    # Save the edited hls4ml config json
    with open(os.path.join(outdir, "hls_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # ---------------- convert / compile ----------------
    print("[HLS] Converting…")
    conv_kwargs = dict(
        model=model,
        hls_config=cfg,
        backend=args.backend,
        output_dir=outdir,
        io_type=args.io_type,
        clock_period=args.clock_period,
    )
    if args.part:  conv_kwargs["part"]  = args.part
    if args.board: conv_kwargs["board"] = args.board

    hls_model = hls4ml.converters.convert_from_keras_model(**conv_kwargs)

    print("[HLS] Writing project…")
    hls_model.write()

    print("[HLS] Compiling C-model…")
    hls_model.compile()

    if args.build:
        print("[HLS] Running vendor synthesis…")
        hls_model.build(csim=False, cosim=False, synth=True, vsynth=False)

    meta = {
        "trial": str(args.trial),
        "units": units, "acts": acts,
        "dropout": dropout, "batchnorm": batchnorm, "l1_coeff": l1_coeff,
        "input_shape": list(input_shape), "num_classes": int(num_classes),
        "weights": args.weights, "project_dir": outdir,
        "backend": args.backend, "io_type": args.io_type,
        "default_precision": args.default_precision, "reuse_factor": int(args.reuse_factor),
        "strategy": args.strategy, "clock_period": float(args.clock_period),
        "board": args.board, "part": args.part,
    }
    with open(os.path.join(outdir, "synthesis_config.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[DONE] HLS project at: {outdir}")


if __name__ == "__main__":
    np.random.seed(42); tf.random.set_seed(42)
    main()

#     python synthesis.py \
#   --csv ../results/results_8-27_clean_200trial_10epoch_20pop_snac-pack/trials.csv \
#   --trial 83 \
#   --data_dir ../../data/normalized_data3 \
#   --base jet_images_c8_minpt2_ptetaphi_robust_fast \
#   --weights runs/trial_83_20250828_175711/best_pruned.keras \
#   --backend Vitis --part xcu200-fsgd2104-2-e --io_type io_stream \
#   --default_precision "ap_fixed<8,3>" --reuse_factor 1 --strategy Latency

# remove tanh and replace with relu
# define io_type to be parallel, should improve latency compared to stream
# low reuse factor should be best for lowest latency (increaeses resource usage)

#     python synthesis.py \
#   --csv ../results/results_8-27_clean_200trial_10epoch_20pop_snac-pack/trials.csv \
#   --trial 83 \
#   --data_dir ../../data/normalized_data3 \
#   --base jet_images_c8_minpt2_ptetaphi_robust_fast \
#   --backend Vitis --part xcu200-fsgd2104-2-e --io_type io_parallel \
#   --default_precision "ap_fixed<8,3>" --reuse_factor 1 --strategy Latency