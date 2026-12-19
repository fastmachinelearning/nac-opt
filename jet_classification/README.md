# Jet classification: SNAC-Pack 2.0 case study

This folder holds the code, global-search results and synthesis reports for the jet-classification
case study (§4.1, Tables 1–2, Fig. 2) of
*SNAC-Pack 2.0: Scaled-Out Surrogate Neural Architecture Codesign* (arXiv:2605.16138).

The experiment uses a standalone set of scripts in `code/`, written for this task. It doesn't use the
SNAC-Pack library in `utils/`.

---

## Contents

```
jet_classification/
├── code/
│   ├── global.py                          # global search (Optuna NSGA-II + rule4ml)
│   ├── space.yaml                         # search space (paper Table 5)
│   ├── local.py                           # local search: iterative pruning + QAT
│   ├── synthesis.py                       # hls4ml project generation (trials 479, NAC 449)
│   ├── hls4ml_compact_trial309_compile.py # hls4ml project generation (trial 309)
│   ├── print_low_resource_high_acc_trials.py  # low-resource candidate selection
│   ├── plot.py                            # pairwise / 3D Pareto plots (Fig. 2)
│   ├── prune_plot.py                      # pruning curves
│   └── pareto_selection/                  # pareto_select.py, plot_pareto_select.py
├── data/
│   ├── tf_jetdataset.py                   # dataset helper
│   └── hyperparameters.json               # preprocessing metadata for the .npy files
├── results/
│   ├── global_search/
│   │   ├── snac-pack/                     # 500-trial SNAC-Pack run: trials.csv, trials.txt, plots
│   │   │   └── selected_weights/          # FP32 weights of trials 479 and 309
│   │   └── nac/                           # 500-trial NAC run: trials.csv, trials.txt, plots
│   │       └── selected_weights/          # FP32 weights of NAC trial 449
│   ├── pareto_selection/                  # Pareto CSVs + plots for both runs
│   └── logs/                              # search logs (Keras progress bars removed)
└── synthesis/
    ├── snac_trial479_optimal_accuracy_vu13p/
    ├── nac_trial449_optimal_nac_vu13p/
    └── snac_trial309_optimal_resource_vu13p_5ns/
        # each: reports/<top>_csynth.rpt (HLS), vivado_synth.rpt (logic synthesis),
        #       hls4ml/HLS configs, tool logs, generated firmware/
```

Not included because of size:
- **The dataset:** see [Data](#data) below for the download link (189 MB).
- **Weights for all 500 trials of each run:** only the selected trials and the baseline are included.
- **Full HLS/Vivado project directories:** only the reports, configs, logs and firmware are included.

---

## Data

### Download
The preprocessed arrays (folder `normalized_data3/`, about 189 MB) are on Google Drive:

**https://drive.google.com/drive/folders/1OrVEYa1JV8k6wtnq4qem1ZsMWLrAsYtx**

You may need to sign in with an account the folder is shared with. Download the folder and pass its
path to the scripts with `--data_dir`.

| File | Shape | dtype |
|---|---|---|
| `x_train_jet_images_c8_minpt2_ptetaphi_robust_fast.npy` | (601055, 8, 3) | float64 |
| `y_train_jet_images_c8_minpt2_ptetaphi_robust_fast.npy` | (601055, 5), one-hot | float64 |
| `x_test_jet_images_c8_minpt2_ptetaphi_robust_fast.npy` | (252340, 8, 3) | float64 |
| `y_test_jet_images_c8_minpt2_ptetaphi_robust_fast.npy` | (252340, 5), one-hot | float64 |

`global.py` uses the training arrays and splits them 80/20 (stratified) into train and validation.

### Origin
- **Source dataset:** the public **hls4ml LHC jet dataset (150 particles)**: J. M. Duarte et al.,
  2020, Zenodo, [doi:10.5281/zenodo.3602260](https://doi.org/10.5281/zenodo.3602260).
  - Jets come from five origins (gluon, light quark, W, Z, top) and have up to 150 constituents each.
  - Initial-state partons and bosons have pT ≈ 1 TeV, with CMS-like detector smearing.
- **Preprocessing:** the procedure of P. Odagiu et al., *Ultrafast jet classification at the
  HL-LHC*, Mach. Learn. Sci. Tech. 5 (2024) 035017
  ([arXiv:2402.01876](https://arxiv.org/abs/2402.01876)). Its code is
  [fastmachinelearning/l1-jet-id](https://github.com/fastmachinelearning/l1-jet-id)
  ([doi:10.5281/zenodo.10553804](https://doi.org/10.5281/zenodo.10553804)). The steps are:
  1. Keep the **N = 8** highest-pT constituents with **pT > 2 GeV**, zero-padding jets with fewer.
  2. Use three features per constituent: **pT, η<sub>rel</sub>, φ<sub>rel</sub>**, relative to the jet axis.
  3. Normalize each feature by its **[5, 95]% interquantile range** (robust normalization).

  The file-name tags (`c8`, `minpt2`, `ptetaphi`, `robust_fast`) and `data/hyperparameters.json`
  record these settings.
- **Earlier use:** the same 8-constituent inputs were used for the deep-sets jet-tagging study in
  J. Weitz et al., *Neural architecture codesign for fast physics applications*, Mach. Learn.: Sci.
  Technol. 6 (2025) 035009 ([arXiv:2501.05515](https://arxiv.org/abs/2501.05515)). The baseline MLP
  in this case study is the 8-constituent MLP from Odagiu et al. (2024).

---

## Models in the paper

The SNAC-Pack and NAC runs number their trials independently, so trial numbers are given with the
run they come from.

| Paper row (Tables 1–2) | Run | Trial | Hidden layers | Activations | Synthesis folder |
|---|---|---|---|---|---|
| Optimal Accuracy SNAC-Pack | `snac-pack` | 479 | 128, 32, 16, 32 | relu, relu, relu, relu | `synthesis/snac_trial479_optimal_accuracy_vu13p` |
| Optimal Resource SNAC-Pack | `snac-pack` | 309 | 64, 32, 16, 32 | relu, relu, relu, sigmoid | `synthesis/snac_trial309_optimal_resource_vu13p_5ns` |
| Optimal NAC | `nac` | 449 | 120, 32, 16, 32 | relu, tanh, tanh, sigmoid | `synthesis/nac_trial449_optimal_nac_vu13p` |
| Baseline (Odagiu et al. 2024) | — | — | 8-layer MLP | relu | published values |

### Global-search values, from `results/global_search/*/trials.csv`

| Trial | val_acc | BOPs | avg_resource (%) | clock_cycles |
|---|---|---|---|---|
| SNAC-Pack 479 | 0.6384 | 8352 | 3.12 | 72.24 |
| SNAC-Pack 309 | 0.6230 | 4768 | 1.96 | 56.59 |
| NAC 449 | 0.6381 | 7904 | — | — |

These values are the ones reported in Table 1 of the paper. The NAC run optimizes accuracy and BOPs
only, so its CSV has no hardware-estimate columns.

### Synthesis values, from `synthesis/*`

- **Latency and II:** from the top-level HLS report (`reports/myproject_csynth.rpt` or `reports/NN_csynth.rpt`).
- **Resources:** from the Vivado logic-synthesis report (`vivado_synth.rpt`).
- **Converting to ns:** latency in ns = cycles × clock period. Trial 479 uses the HLS-estimated period
  of 5.814 ns; the other two use the 5 ns target.

| Model | Latency (cc) | II (cc) | LUT | FF | BRAM tiles | DSP |
|---|---|---|---|---|---|---|
| SNAC-Pack 479 | 24 | 12 | 57728 (3.34%) | 12605 (0.36%) | 0 | 0 |
| NAC 449 | 25 | 12 | 54075 (3.13%) | 12016 (0.35%) | 8 (0.30%) | 0 |
| SNAC-Pack 309 | 10 | 1 | 34472 (1.99%) | 5061 (0.15%) | 7 (0.26%) | 0 |

These match Table 2 of the paper (latency, II, LUT, FF, DSP), with one exception: BRAM for the
Optimal Resource model (trial 309).

**BRAM note:**
- Table 2 lists 0 BRAM for trial 309, but `vivado_synth.rpt` reports **7 Block RAM tiles
  (14 × RAMB18E2, 0.26%)**.
- The 0 was likely taken from the report's `RAMB36/FIFO` row, which reads 0 because all of this
  design's BRAM is RAMB18.
- The BRAM holds the lookup tables for the sigmoid activation, the same as in NAC trial 449.
  Trial 479 has no sigmoid and uses no BRAM.

---

## Pipeline

1. **Data.**
   - hls4ml LHC jet dataset (Pierini et al. 2020), preprocessed to the 8 highest-pT constituents ×
     (pT, η, φ): `jet_images_c8_minpt2_ptetaphi_robust_fast`.
   - That gives 24 input features and 5 classes (g, q, t, W, Z).
   - `global.py` loads `x_train_*.npy` / `y_train_*.npy` and makes a stratified 80/20
     train/validation split (seed 42).
2. **Global search** (`global.py`).
   - Optuna NSGA-II: population 20, 500 trials, 5 epochs per trial, batch size 128.
   - Search space: `space.yaml` (4–8 layers, per-layer widths, activation, batchnorm, learning
     rate, L1, dropout).
   - A fixed 8-layer baseline MLP is trained and logged as the `Baseline` row.
   - Hardware estimates come from rule4ml (`MultiModelEstimator`, `alveo-u200`, `ap_fixed<8,3>`,
     reuse factor 1, Latency strategy).
   - Objectives:
     - **SNAC-Pack run:** maximize accuracy; minimize avg_resource (mean of LUT/FF/BRAM/DSP %) and clock cycles. BOPs are also logged.
     - **NAC run:** maximize accuracy; minimize BOPs.
3. **Selection.**
   - **Optimal Accuracy:** trial 479, the highest-accuracy non-dominated trial.
   - **Optimal Resource:** trial 309.
     - `print_low_resource_high_acc_trials.py` keeps trials with val_acc ≥ 0.62, a single
       sigmoid on the final hidden layer and at least one width-16 layer.
     - It then reports the cost-Pareto set over avg_resource, clock cycles and BOPs: trials 412,
       282 and 309.
     - Trial 309 is the most accurate of these.
4. **Local search** (`local.py`): iterative magnitude pruning (10 iterations at 20%, 10 epochs each),
   then quantization-aware training at `ap_fixed<8,3>` with quantized activations.
5. **Synthesis.**
   - hls4ml settings: Xilinx VU13P (`xcvu13p-flga2577-2-e`), `io_parallel`, Latency strategy, reuse
     factor 1, `ap_fixed<8,3>`, 5 ns clock target.
   - HLS C synthesis:
     - **Trials 479 and NAC 449:** Vitis HLS 2020.1 via `synthesis.py`, with 24 inputs and 5 outputs.
     - **Trial 309:** Vivado HLS 2020.1 via `hls4ml_compact_trial309_compile.py`, with 26 inputs and 1 output (`--input-features`, `--num-classes`).
   - Vivado logic synthesis: `vivado_synth.tcl` runs `synth_design`, `opt_design` and `report_utilization`.
   - The projects were generated from the searched architectures. `synthesis.py` replaces `tanh`
     with `relu` for HLS.

---

## How to run

**Environment:** TensorFlow 2.x, Optuna, QKeras, tensorflow-model-optimization, rule4ml, hls4ml.
Synthesis also needs Vitis/Vivado 2020.1.

**Paths:** run from `jet_classification/code/`. The scripts' default paths assume the original
directory layout, so pass paths explicitly as below:

```bash
DATA=/path/to/normalized_data3      # downloaded from the Drive link in "Data"
BASE=jet_images_c8_minpt2_ptetaphi_robust_fast
```

The settings below (500 trials, 5 epochs, population 20) are also the defaults in `global.py`.

### 1. Global search
```bash
# SNAC-Pack (accuracy, avg_resource, clock cycles)
python global.py --data_dir $DATA --base $BASE --space space.yaml \
  --results ./results/results_8-28_clean_500trial_5epoch_20pop_snac-pack \
  --n_trials 500 --epochs 5 --popsize 20 --mo-targets hardware

# NAC (accuracy, BOPs)
python global.py --data_dir $DATA --base $BASE --space space.yaml \
  --results ./results/results_8-28_clean_500trial_5epoch_20pop_nac \
  --n_trials 500 --epochs 5 --popsize 20 --mo-targets bops
```
`--objectives acc,avg_resource,cycles` (or `acc,bops`) sets the objectives explicitly.

### 2. Selection and plots
```bash
python print_low_resource_high_acc_trials.py ../results/global_search/snac-pack/trials.csv
python pareto_selection/pareto_select.py --csv ../results/global_search/snac-pack/trials.csv --out pareto.csv
python plot.py --csv ../results/global_search/snac-pack/trials.csv
```

### 3. Local search
```bash
python local.py --csv ../results/global_search/snac-pack/trials.csv --trial 479 \
  --data_dir $DATA --base $BASE \
  --prune --prune-iters 10 --prune-rate 0.2 --prune-epochs 10 \
  --qat --bits 8 --ibits 3 --quantize-acts
```
For NAC trial 449, use `--csv ../results/global_search/nac/trials.csv --trial 449`.

### 4. Synthesis
```bash
python synthesis.py --csv ../results/global_search/snac-pack/trials.csv --trial 479 \
  --data_dir $DATA --base $BASE \
  --backend Vitis --part xcvu13p-flga2577-2-e --io_type io_parallel \
  --default_precision "ap_fixed<8,3>" --reuse_factor 1 --strategy Latency --clock_period 5 \
  --build  [--weights <trained .keras model>]

# then, inside the generated project directory:
vivado -mode batch -source vivado_synth.tcl     # writes vivado_synth.rpt
```
Trial 309 was built with:
```bash
python hls4ml_compact_trial309_compile.py \
  --from-csv ../results/global_search/snac-pack/trials.csv --trial 309 --vivado-synth
```
