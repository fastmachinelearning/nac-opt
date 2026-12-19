"""
TensorFlow-friendly dataset builders mirroring the PyTorch DeepSetDataset/DataLoader pattern.

This module loads one or more .npy files for data/targets, applies a file-wise
train/val/test split (by *files*, like the PyTorch version), optionally transposes
the per-event matrices, and returns `tf.data.Dataset` objects ready for training.

Typical usage (DeepSets):

    from data.tf_deepsets_dataset import setup_tf_datasets_deepsets
    train_ds, val_ds, test_ds = setup_tf_datasets_deepsets(
        base_file_name="jet_images_c8_minpt2_ptetaphi_robust_fast",
        data_dir="./data/normalized_data3",
        batch_size=128,
        transpose_pf=False,      # set True if your arrays are (F, P) and you want (P, F)
        shuffle_buffer=4096,
    )

If you need only one split, call `make_split_ds(...)` directly.
"""
from __future__ import annotations

from typing import List, Tuple, Optional
import os
import numpy as np
import tensorflow as tf

__all__ = [
    "make_split_ds",
    "setup_tf_datasets_deepsets",
    "setup_tf_datasets_mlp",
    "mlp_arrays_loader",
    "datasets_info",
]


def _load_npy(path: str) -> np.ndarray:
    arr = np.load(path)
    # Ensure C-contiguous float32 for features, leave labels as-is (int or one-hot)
    return arr


def _concat_files(data_files: List[str], target_files: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for dx, dy in zip(data_files, target_files):
        xs.append(_load_npy(dx))
        ys.append(_load_npy(dy))
    x = np.concatenate(xs, axis=0) if len(xs) > 1 else xs[0]
    y = np.concatenate(ys, axis=0) if len(ys) > 1 else ys[0]
    return x, y


def _split_by_file_indices(
    data_files: List[str], target_files: List[str], use: str,
    train_frac: float, test_frac: float
) -> Tuple[List[str], List[str]]:
    total = len(data_files)
    train_end = int(train_frac * total)
    test_start = int((1 - test_frac) * total)

    if use == "train":
        sti, edi = 0, train_end
    elif use == "validation":
        sti, edi = train_end, test_start
    elif use == "test":
        sti, edi = test_start, None
    else:
        raise ValueError("use must be one of 'train', 'validation', 'test'")

    return data_files[sti:edi], target_files[sti:edi]


def make_split_ds(
    data_files, target_files, use="train",
    train_frac=0.8, test_frac=0.1,
    batch_size=32, shuffle=True, shuffle_buffer=4096,
    prefetch=tf.data.AUTOTUNE, num_parallel_calls=tf.data.AUTOTUNE,
    transpose_pf=False,
):
    # File-wise split
    df_sel, tf_sel = _split_by_file_indices(data_files, target_files, use, train_frac, test_frac)

    # Guard: if file-wise split produced an empty selection (e.g., only one file & train_frac<1),
    # fall back to sample-wise split below.
    fallback_sample_split = False
    if len(df_sel) == 0:
        df_sel, tf_sel = data_files, target_files
        fallback_sample_split = True

    x, y = _concat_files(df_sel, tf_sel)

    # Features to float32; keep labels as-is
    x = x.astype("float32", copy=False)

    # Optional sample-wise split for train/val when needed
    if fallback_sample_split and use in ("train", "validation"):
        split_seed = 42
        do_stratify = True

        n = len(x)
        if do_stratify:
            # Build per-class indices from y (supports one-hot or int labels)
            if y.ndim == 2:
                labels = y.argmax(axis=1)
                num_classes = y.shape[1]
            else:
                labels = y.astype(int)
                num_classes = int(labels.max()) + 1

            idx_train = []
            idx_val = []
            rng = np.random.RandomState(split_seed)
            for c in range(num_classes):
                cls_idx = np.flatnonzero(labels == c)
                n_c = cls_idx.size
                if n_c == 0:
                    continue
                rng.shuffle(cls_idx)
                # initial cut
                cut = int(round(train_frac * n_c))
                # ensure both splits get at least 1 example when possible
                if n_c >= 2:
                    cut = max(1, min(cut, n_c - 1))
                else:
                    # n_c == 1: put the single sample into train (consistent between calls)
                    cut = 1
                idx_train.append(cls_idx[:cut])
                idx_val.append(cls_idx[cut:])
            idx_train = np.concatenate(idx_train) if idx_train else np.array([], dtype=int)
            idx_val   = np.concatenate(idx_val)   if idx_val   else np.array([], dtype=int)

            # deterministically select the same partitioning in both calls by using the same seed
            sel = idx_train if use == "train" else idx_val
            x, y = x[sel], y[sel]

            # Debug: print class histograms for this split
            try:
                if y.ndim == 2:
                    y_ids = y.argmax(axis=1)
                else:
                    y_ids = y.astype(int)
                unique, counts = np.unique(y_ids, return_counts=True)
                print(f"[SPLIT] {use} class counts:", dict(zip(unique.tolist(), counts.tolist())))
            except Exception as e:
                print("[SPLIT] histogram failed:", e)
        else:
            rng = np.random.RandomState(split_seed)
            perm = rng.permutation(n)
            cut = int(train_frac * n)
            idx_train, idx_val = perm[:cut], perm[cut:]
            sel = idx_train if use == "train" else idx_val
            x, y = x[sel], y[sel]

    # Ensure shape: (B, P, F)
    if x.ndim == 2:
        x = x[:, None, :]
    elif x.ndim == 3:
        pass
    else:
        raise ValueError(f"Expected x to be 2D or 3D, got shape {x.shape}")

    if transpose_pf:
        x = np.transpose(x, (0, 2, 1))

    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(min(shuffle_buffer, len(x)), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(prefetch)
    return ds


def setup_tf_datasets_deepsets(
    base_file_name: str,
    data_dir: str = "./data/normalized_data3",
    batch_size: int = 32,
    train_frac: float = 0.8,
    test_frac: float = 0.2,
    num_parallel_calls: int = tf.data.AUTOTUNE,
    prefetch: int = tf.data.AUTOTUNE,
    shuffle_buffer: int = 4096,
    pin_memory: bool = False,  # kept for API similarity; not used in tf.data
    transpose_pf: bool = False,
    one_hot_perm: Optional[List[int]] = None,
    one_hot_align: Optional[str] = None,  # 'auto' to infer permutation from histograms
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Mirror of `setup_data_loaders_deepsets` but returns TensorFlow datasets.

    It assumes files named like:
        x_train_{base}.npy, y_train_{base}.npy,
        x_test_{base}.npy,  y_test_{base}.npy

    The file-wise split fractions (`train_frac`, `test_frac`) only matter when you
    pass *multiple* files for a split; if you only have one file per split, the
    behavior matches the PyTorch version (train uses training file; validation is
    carved from the end of the training file range if you provide multiple files).
    """
    train_data_files   = [os.path.join(data_dir, f"x_train_{base_file_name}.npy")]
    train_target_files = [os.path.join(data_dir, f"y_train_{base_file_name}.npy")]
    test_data_files    = [os.path.join(data_dir, f"x_test_{base_file_name}.npy")]
    test_target_files  = [os.path.join(data_dir, f"y_test_{base_file_name}.npy")]

    # --- Sample-level stratified shuffle+split for train/validation ---
    # Load full training arrays, then split by samples per-class with minimums
    x_tr_all, y_tr_all = _concat_files(train_data_files, train_target_files)
    x_tr_all = x_tr_all.astype("float32", copy=False)

    # Ensure shape: (N, P, F)
    if x_tr_all.ndim == 2:
        x_tr_all = x_tr_all[:, None, :]
    elif x_tr_all.ndim != 3:
        raise ValueError(f"Expected x_tr_all to be 2D or 3D, got shape {x_tr_all.shape}")

    if transpose_pf:
        x_tr_all = np.transpose(x_tr_all, (0, 2, 1))

    # Build stratification labels
    if y_tr_all.ndim == 2:
        labels = y_tr_all.argmax(axis=1)
        num_classes = y_tr_all.shape[1]
    else:
        labels = y_tr_all.astype(int)
        num_classes = int(labels.max()) + 1

    # Per-class stratified split with deterministic RNG
    rng = np.random.RandomState(42)
    idx_train = []
    idx_val = []
    for c in range(num_classes):
        cls_idx = np.flatnonzero(labels == c)
        n_c = cls_idx.size
        if n_c == 0:
            continue
        rng.shuffle(cls_idx)
        cut = int(round(train_frac * n_c))
        if n_c >= 2:
            cut = max(1, min(cut, n_c - 1))  # ensure both splits get at least 1
        else:
            cut = 1  # only one sample → put in train
        idx_train.append(cls_idx[:cut])
        idx_val.append(cls_idx[cut:])
    idx_train = np.concatenate(idx_train) if idx_train else np.array([], dtype=int)
    idx_val   = np.concatenate(idx_val)   if idx_val   else np.array([], dtype=int)

    # Build datasets
    ds_train = tf.data.Dataset.from_tensor_slices((x_tr_all[idx_train], y_tr_all[idx_train]))
    ds_valid = tf.data.Dataset.from_tensor_slices((x_tr_all[idx_val],   y_tr_all[idx_val]))

    if shuffle_buffer is None:
        shuffle_buffer = 4096
    ds_train = ds_train.shuffle(min(shuffle_buffer, len(idx_train)), seed=42, reshuffle_each_iteration=True)

    ds_train = ds_train.batch(batch_size).prefetch(prefetch)
    ds_valid = ds_valid.batch(batch_size).prefetch(prefetch)

    # Debug: print class histograms for both splits
    try:
        y_ids_tr = (y_tr_all[idx_train].argmax(axis=1) if y_tr_all.ndim == 2 else y_tr_all[idx_train].astype(int))
        y_ids_va = (y_tr_all[idx_val].argmax(axis=1)   if y_tr_all.ndim == 2 else y_tr_all[idx_val].astype(int))
        u_tr, c_tr = np.unique(y_ids_tr, return_counts=True)
        u_va, c_va = np.unique(y_ids_va, return_counts=True)
        print("[SPLIT] train class counts:", dict(zip(u_tr.tolist(), c_tr.tolist())))
        print("[SPLIT] valid class counts:", dict(zip(u_va.tolist(), c_va.tolist())))
    except Exception as e:
        print("[SPLIT] histogram failed:", e)

    ds_test = make_split_ds(
        test_data_files, test_target_files, use="test",
        train_frac=train_frac, test_frac=test_frac,
        batch_size=batch_size, shuffle=False, shuffle_buffer=shuffle_buffer,
        prefetch=prefetch, num_parallel_calls=num_parallel_calls,
        transpose_pf=transpose_pf,
    )

    def _estimate_perm_from_hist(ds_ref: tf.data.Dataset, ds_tar: tf.data.Dataset, max_batches: int = 200) -> Optional[List[int]]:
        """Estimate a permutation that best aligns one-hot class columns between two datasets
        by matching column-sum histograms. Returns a list permuting target -> ref or None.
        """
        try:
            # Accumulate column sums
            ref_sum = None
            tar_sum = None
            b = 0
            for _, yb in ds_ref.take(max_batches):
                if yb.shape.rank != 2:
                    return None
                ref_sum = (tf.reduce_sum(yb, axis=0) if ref_sum is None else ref_sum + tf.reduce_sum(yb, axis=0))
                b += 1
            for _, yb in ds_tar.take(max_batches):
                if yb.shape.rank != 2:
                    return None
                tar_sum = (tf.reduce_sum(yb, axis=0) if tar_sum is None else tar_sum + tf.reduce_sum(yb, axis=0))
            if ref_sum is None or tar_sum is None:
                return None
            ref = ref_sum.numpy().astype(float)
            tar = tar_sum.numpy().astype(float)
            C = ref.shape[0]
            import itertools, numpy as np
            best_perm, best_score = None, float('inf')
            for perm in itertools.permutations(range(C)):
                score = float(np.sum(np.abs(ref - tar[list(perm)])))
                if score < best_score:
                    best_score, best_perm = score, list(perm)
            return best_perm
        except Exception as e:
            print("[AUTO-ALIGN] failed to estimate permutation:", e)
            return None

    # Auto-detect permutation from class histograms and apply to validation/test only
    if one_hot_align == 'auto' and one_hot_perm is None:
        perm_est = _estimate_perm_from_hist(ds_train, ds_valid)
        if perm_est is not None:
            print(f"[AUTO-ALIGN] inferred val/test permutation: {perm_est}")
            one_hot_perm = perm_est
        else:
            print("[AUTO-ALIGN] could not infer permutation; proceeding without remap")

    if one_hot_perm is not None:
        perm = tf.constant(one_hot_perm, dtype=tf.int32)
        def _remap(ds):
            def _map(x, y):
                # Use static rank; one-hot labels are rank 2: [B, C]
                if y.shape.rank == 2:
                    y = tf.gather(y, indices=perm, axis=-1)
                return x, y
            return ds.map(_map, num_parallel_calls=num_parallel_calls).prefetch(prefetch)
        # IMPORTANT: align validation/test to the training basis only
        ds_valid = _remap(ds_valid)
        ds_test  = _remap(ds_test)

        # --- Verification: print one batch per split to confirm shapes and ranges ---
        try:
            for _, yb in ds_train.take(1):
                print("[VERIFY] train y shape:", yb.shape, "min/max",
                      float(tf.reduce_min(yb)), float(tf.reduce_max(yb)))
                break
            for _, yb in ds_valid.take(1):
                print("[VERIFY] valid y shape:", yb.shape, "min/max",
                      float(tf.reduce_min(yb)), float(tf.reduce_max(yb)))
                break
        except Exception as e:
            print("[VERIFY] label check failed:", e)

    return ds_train, ds_valid, ds_test


def setup_tf_datasets_mlp(
    base_file_name: str,
    data_dir: str = "./data/normalized_data3",
    batch_size: int = 32,
    train_frac: float = 0.8,
    test_frac: float = 0.2,
    num_parallel_calls: int = tf.data.AUTOTUNE,
    prefetch: int = tf.data.AUTOTUNE,
    shuffle_buffer: int = 4096,
    transpose_pf: bool = False,
    one_hot_perm: Optional[List[int]] = None,
    one_hot_align: Optional[str] = None,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Build tf.data datasets like setup_tf_datasets_deepsets, then map inputs to
    flattened vectors for MLPs: (P, F) -> (P*F,).
    Labels are passed through unchanged (one-hot or integer).
    """
    train_ds, val_ds, test_ds = setup_tf_datasets_deepsets(
        base_file_name=base_file_name,
        data_dir=data_dir,
        batch_size=batch_size,
        train_frac=train_frac,
        test_frac=test_frac,
        num_parallel_calls=num_parallel_calls,
        prefetch=prefetch,
        shuffle_buffer=shuffle_buffer,
        transpose_pf=transpose_pf,
        one_hot_perm=one_hot_perm,
        one_hot_align=one_hot_align,
    )

    def _flatten_batch(x, y):
        # x: (B, P, F) or (B, 1, F) depending on upstream; flatten per sample
        b = tf.shape(x)[0]
        flat = tf.reshape(x, (b, -1))
        return flat, y

    train_ds = train_ds.map(_flatten_batch, num_parallel_calls=num_parallel_calls).prefetch(prefetch)
    val_ds   = val_ds.map(_flatten_batch, num_parallel_calls=num_parallel_calls).prefetch(prefetch)
    test_ds  = test_ds.map(_flatten_batch, num_parallel_calls=num_parallel_calls).prefetch(prefetch)
    return train_ds, val_ds, test_ds


def mlp_arrays_loader(
    base_file_name: str,
    data_dir: str = "./data/normalized_data3",
    batch_size: int = 128,
    train_frac: float = 0.8,
    test_frac: float = 0.2,
    transpose_pf: bool = False,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    one_hot_perm: Optional[List[int]] = None,
    one_hot_align: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience loader for GlobalSearchTF MLP objective which expects arrays.
    It builds TF datasets, flattens to (P*F,), then materializes to NumPy.
    Optional max_* allow downsampling for quick searches.
    """
    train_ds, val_ds, _ = setup_tf_datasets_mlp(
        base_file_name=base_file_name,
        data_dir=data_dir,
        batch_size=batch_size,
        train_frac=train_frac,
        test_frac=test_frac,
        transpose_pf=transpose_pf,
        one_hot_perm=one_hot_perm,
        one_hot_align=one_hot_align,
    )

    if max_train is not None:
        train_ds = train_ds.take(int(np.ceil(max_train / batch_size)))
    if max_val is not None:
        val_ds = val_ds.take(int(np.ceil(max_val / batch_size)))

    xs_tr, ys_tr, xs_va, ys_va = [], [], [], []

    for xb, yb in train_ds:
        xs_tr.append(xb.numpy()); ys_tr.append(yb.numpy())
    for xb, yb in val_ds:
        xs_va.append(xb.numpy()); ys_va.append(yb.numpy())

    x_train = np.concatenate(xs_tr, axis=0) if xs_tr else np.zeros((0,), dtype=np.float32)
    y_train = np.concatenate(ys_tr, axis=0) if ys_tr else np.zeros((0,), dtype=np.float32)
    x_val   = np.concatenate(xs_va, axis=0) if xs_va else np.zeros((0,), dtype=np.float32)
    y_val   = np.concatenate(ys_va, axis=0) if ys_va else np.zeros((0,), dtype=np.float32)

    return x_train, y_train, x_val, y_val


def datasets_info(train_ds: tf.data.Dataset,
                  val_ds: tf.data.Dataset,
                  test_ds: tf.data.Dataset) -> None:
    """
    Print a compact summary (events count, per-event shapes, label format) for each split.
    """
    def split_info(ds):
        n = 0
        x_shape = None
        y_shape = None
        for xb, yb in ds.take(1):
            x_shape = tuple(xb.shape[1:].as_list())
            y_shape = tuple(yb.shape[1:].as_list())
        for xb, _ in ds:
            n += int(xb.shape[0])
        return n, x_shape, y_shape

    n_tr, x_tr, y_tr = split_info(train_ds)
    n_va, x_va, y_va = split_info(val_ds)
    n_te, x_te, y_te = split_info(test_ds)

    print(f"TRAIN: {n_tr} events | x per-event {x_tr} | y per-event {y_tr}")
    print(f"VAL  : {n_va} events | x per-event {x_va} | y per-event {y_va}")
    print(f"TEST : {n_te} events | x per-event {x_te} | y per-event {y_te}")
