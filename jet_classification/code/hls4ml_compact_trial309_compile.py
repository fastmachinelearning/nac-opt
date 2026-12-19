#!/usr/bin/env python3
"""
Build and hls4ml-compile the **nac-opt compact search trial 309** MLP at fixed-point
**ap_fixed<8,3>** (8 total bits, 3 integer bits).

Architecture (from ``trials.csv`` row 309): flat input -> four hidden blocks
``Dense + Activation`` with widths ``[64, 32, 16, 32]`` and activations
``relu, relu, relu, sigmoid``, then a linear ``Dense(num_classes)`` head — same
layout as ``nac-opt_tutorial/nac-opt/compact/utils/synthesis.py`` (``tanh`` is
mapped to ``relu`` there for HLS; this trial has no ``tanh``).

Default **input_features=26** and **num_classes=1** match the reported **4768**
BOPs in that search (``26*64 + … + 32*1``). Override if your deployment differs.

Default **FPGA** target is **``xcvu13p-flga2577-2-e``** using the **``Vivado``** backend (plain
HLS IP). The **``VivadoAccelerator``** backend only supports boards listed in hls4ml’s
``supported_boards.json`` (e.g. ``zcu102``); use ``--backend VivadoAccelerator --board zcu102``
for that flow.

This script runs **``hls_model.compile()``** (HLS C synthesis). Pass ``--vivado-synth``
to also run **``hls_model.build(..., synth=True)``** (requires Vivado in ``PATH`` /
``XILINX_VIVADO``).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    import hls4ml
except ModuleNotFoundError as e:
    raise SystemExit(
        "hls4ml is required (e.g. activate your conda env with hls4ml installed, "
        "then: pip install 'hls4ml[hls5]')"
    ) from e

from tensorflow import keras
from tensorflow.keras import layers


# Trial 309 (nac-opt compact, results_8-28_clean_500trial_5epoch_20pop_snac-pack)
DEFAULT_UNITS = [64, 32, 16, 32]
DEFAULT_ACTS = ["relu", "relu", "relu", "sigmoid"]
DEFAULT_TRIAL_CSV = Path(
    "/home/users/jdweitz/nac-opt_tutorial/nac-opt/compact/results/"
    "results_8-28_clean_500trial_5epoch_20pop_snac-pack/trials.csv"
)


def _parse_list(raw: str | float | int | None):
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        return list(raw)
    import ast

    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return None
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return None


def load_arch_from_csv(csv_path: Path, trial: str) -> tuple[list[int], list[str], float, bool, float]:
    """Return units, acts, dropout_rate, batchnorm, l1_coeff from a trials row."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    row = df[df["trial"].astype(str) == str(trial)]
    if row.empty:
        raise SystemExit(f"No trial {trial!r} in {csv_path}")
    r = row.iloc[0]
    units = _parse_list(r.get("units"))
    acts = _parse_list(r.get("acts"))
    if not units or not acts:
        raise SystemExit("CSV row missing units or acts")
    nl = int(float(r["num_layers"])) if "num_layers" in r and str(r["num_layers"]).strip() else len(units)
    units = [int(float(u)) for u in units[:nl]]
    acts = [str(a).strip().lower() for a in acts[:nl]]
    dropout = float(r.get("dropout_rate", 0.0) or 0.0)
    batchnorm = bool(r.get("batchnorm", False))
    l1_coeff = float(r.get("l1_coeff", 0.0) or 0.0)
    return units, acts, dropout, batchnorm, l1_coeff


def build_mlp_for_hls(
    input_dim: int,
    num_classes: int,
    units: list[int],
    acts: list[str],
    *,
    l1_coeff: float = 0.0,
    batchnorm: bool = False,
    dropout: float = 0.0,
) -> keras.Model:
    """Match ``compact/utils/synthesis.py::build_mlp_for_hls`` (no softmax on head)."""
    reg = keras.regularizers.l1(float(l1_coeff)) if l1_coeff and float(l1_coeff) > 0 else None
    inp = layers.Input(shape=(input_dim,), name="x_in")
    x = inp
    for i, h in enumerate(units):
        x = layers.Dense(int(h), activation=None, kernel_regularizer=reg, name=f"dense_{i + 1}")(x)
        if batchnorm:
            x = layers.BatchNormalization(name=f"bn_{i + 1}")(x)
        act_raw = acts[i].lower() if acts and i < len(acts) else "relu"
        act = "relu" if act_raw == "tanh" else act_raw
        x = layers.Activation(act, name=f"act_{i + 1}")(x)
        if dropout and dropout > 0:
            x = layers.Dropout(float(dropout), name=f"drop_{i + 1}")(x)
    out = layers.Dense(num_classes, activation=None, name="y_out")(x)
    return keras.Model(inp, out, name="compact_trial309_mlp")


def build_hls_config(model: keras.Model, ap: str, reuse: int, strategy: str, backend: str) -> dict:
    cfg = hls4ml.utils.config_from_keras_model(
        model,
        granularity="name",
        default_precision=ap,
        backend=backend,
    )
    cfg["Model"]["Precision"] = ap
    cfg["Model"]["ReuseFactor"] = int(reuse)
    cfg["Model"]["Strategy"] = strategy

    for _, lcfg in cfg.get("LayerName", {}).items():
        if "Precision" in lcfg and isinstance(lcfg["Precision"], dict):
            for key in list(lcfg["Precision"].keys()):
                lcfg["Precision"][key] = ap
        elif isinstance(lcfg.get("Precision"), str):
            lcfg["Precision"] = ap
        lcfg["ReuseFactor"] = int(reuse)

    return cfg


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-csv",
        type=Path,
        default=DEFAULT_TRIAL_CSV if DEFAULT_TRIAL_CSV.is_file() else None,
        help="Path to trials.csv (loads units/acts/hyperparams for --trial)",
    )
    parser.add_argument("--trial", default="309", help="Trial id when using --from-csv")
    parser.add_argument(
        "--input-features",
        type=int,
        default=26,
        help="Flattened input size (default 26 matches BOPs=4768 for this arch in the search)",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=1,
        help="Output dimension of final Dense (default 1 for that search)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(here / "hls4ml_compact_trial309_ap8_3_vu13p_5ns"),
    )
    parser.add_argument("--project-name", default="NN")
    parser.add_argument(
        "--part",
        default="xcvu13p-flga2577-2-e",
        help="FPGA part string for Vivado HLS (ignored in favor of board part if using VivadoAccelerator).",
    )
    parser.add_argument("--clock-period", type=float, default=5.0)
    parser.add_argument("--io-type", default="io_parallel")
    parser.add_argument(
        "--backend",
        default="Vivado",
        help="Vivado = arbitrary --part (default VU13P). VivadoAccelerator requires --board from supported_boards.json.",
    )
    parser.add_argument(
        "--board",
        default=None,
        metavar="NAME",
        help="Only for VivadoAccelerator: board key (e.g. zcu102, zcu216). Omit when using backend Vivado.",
    )
    parser.add_argument(
        "--interface",
        default="axi_stream",
        help="Only used with VivadoAccelerator (axi_stream, axi_master, axi_lite).",
    )
    parser.add_argument("--default-precision", default="ap_fixed<8,3>")
    parser.add_argument("--reuse-factor", type=int, default=1)
    parser.add_argument("--strategy", choices=("Latency", "Resource"), default="Latency")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional Keras weights file (.keras / .h5) compatible with this graph",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Write hls4ml plot to <output-dir>/hls_model.png",
    )
    parser.add_argument(
        "--vivado-synth",
        action="store_true",
        help="After compile, run hls_model.build(..., synth=True) (needs Vivado)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if "XILINX_VIVADO" in os.environ:
        vivado_bin = os.path.join(os.environ["XILINX_VIVADO"], "bin")
        os.environ["PATH"] = vivado_bin + os.pathsep + os.environ["PATH"]

    if args.from_csv is not None:
        units, acts, dropout, batchnorm, l1_coeff = load_arch_from_csv(args.from_csv, args.trial)
    else:
        units, acts = list(DEFAULT_UNITS), list(DEFAULT_ACTS)
        dropout, batchnorm, l1_coeff = 0.0, False, 0.0

    keras.utils.set_random_seed(32)
    model = build_mlp_for_hls(
        args.input_features,
        args.num_classes,
        units,
        acts,
        l1_coeff=l1_coeff,
        batchnorm=batchnorm,
        dropout=dropout,
    )
    model.summary()
    if args.weights is not None:
        if not args.weights.is_file():
            raise SystemExit(f"--weights not found: {args.weights}")
        model.load_weights(str(args.weights))
        print("[LOAD]", args.weights)

    ap = args.default_precision
    hls_config = build_hls_config(model, ap, args.reuse_factor, args.strategy, args.backend)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "hls_config.json"), "w", encoding="utf-8") as f:
        json.dump(hls_config, f, indent=2)

    meta = {
        "trial": str(args.trial),
        "from_csv": str(args.from_csv) if args.from_csv else None,
        "units": units,
        "acts": acts,
        "dropout": dropout,
        "batchnorm": batchnorm,
        "l1_coeff": l1_coeff,
        "input_features": args.input_features,
        "num_classes": args.num_classes,
        "default_precision": ap,
        "reuse_factor": args.reuse_factor,
        "strategy": args.strategy,
        "backend": args.backend,
        "board": args.board,
        "part": args.part,
    }
    with open(os.path.join(args.output_dir, "compile_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    conv_kw: dict = {
        "model": model,
        "hls_config": hls_config,
        "output_dir": args.output_dir,
        "part": args.part,
        "io_type": args.io_type,
        "clock_period": args.clock_period,
        "backend": args.backend,
        "project_name": args.project_name,
    }
    if args.backend.lower() == "vivadoaccelerator":
        if not args.board:
            raise SystemExit(
                "VivadoAccelerator requires --board (see hls4ml "
                "backends/vivado_accelerator/supported_boards.json), e.g. --board zcu102"
            )
        conv_kw["board"] = args.board
        conv_kw["interface"] = args.interface

    hls_model = hls4ml.converters.convert_from_keras_model(**conv_kw)

    if args.plot:
        plot_path = os.path.join(args.output_dir, "hls_model.png")
        hls4ml.utils.plot_model(
            hls_model,
            show_shapes=True,
            show_precision=True,
            to_file=plot_path,
        )

    print(f"[HLS] compile() -> {args.output_dir}")
    hls_model.compile()
    print("[HLS] C synthesis (compile) complete.")

    if args.vivado_synth:
        print("[HLS] Running Vivado synthesis (this can take a long time)…")
        hls_model.build(csim=False, cosim=False, synth=True, vsynth=False)
        print("[HLS] Vivado synth step finished.")

    print("[DONE] Project:", os.path.abspath(args.output_dir))


if __name__ == "__main__":
    main()
