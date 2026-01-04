import numpy as np




def apply_feature_mask(X: np.ndarray, features_mask) -> np.ndarray:
    """Apply a boolean/index feature mask if available. X: (N, D)."""
    if features_mask is None:
        return X
    if hasattr(features_mask, "dtype") and features_mask.dtype == bool:
        if features_mask.shape[-1] != X.shape[-1]:
            raise ValueError(f"[online] Boolean features_mask length {features_mask.shape[-1]} != feature dim {X.shape[-1]}")
        return X[:, features_mask]
    return X[:, np.asarray(features_mask).astype(int)]


def gather_feature_arrays(node):
    """
    Recursively collect 2D numpy arrays that look like per-epoch feature matrices.
    Accepts dicts/lists/arrays; returns list of (N, D) arrays.
    """
    out = []
    if node is None:
        return out
    if isinstance(node, dict):
        for v in node.values():
            out.extend(gather_feature_arrays(v))
    elif isinstance(node, (list, tuple)):
        for v in node:
            out.extend(gather_feature_arrays(v))
    elif isinstance(node, np.ndarray) and node.ndim == 2:
        out.append(node)
    return out

def extract_online_splits(splits: dict):
    """
    Normalize online subject dicts into:
    calib_labeled_X, calib_labeled_y, calib_unlabeled_Xu, eval_unlabeled_Xu, eval_X, eval_y
    """
    def _xy(ep):
        return ep.get_data(), ep.events[:, -1]

    out = {
        "calib_labeled_X": None, "calib_labeled_y": None,
        "calib_unlabeled_Xu": None,
        "eval_unlabeled_Xu": None,
        "eval_X": None, "eval_y": None
    }

    if "day1" in splits and "day2" in splits:
        d1, d2 = splits["day1"], splits["day2"]
        if "train" in d1:
            X, y = _xy(d1["train"])
            out["calib_labeled_X"], out["calib_labeled_y"] = X, y
        if "unlabeled" in d1:
            out["calib_unlabeled_Xu"] = d1["unlabeled"].get_data()
        if "test" in d2:
            Xte, yte = _xy(d2["test"])
            out["eval_X"], out["eval_y"] = Xte, yte
        if "unlabeled" in d2:
            out["eval_unlabeled_Xu"] = d2["unlabeled"].get_data()
        # conservative fallbacks
        if out["eval_unlabeled_Xu"] is None and "train" in d2:
            out["eval_unlabeled_Xu"] = d2["train"].get_data()
        if out["calib_unlabeled_Xu"] is None and "train" in d1:
            out["calib_unlabeled_Xu"] = d1["train"].get_data()
    elif "train" in splits and "test" in splits:
        Xtr, ytr = _xy(splits["train"])
        Xte, yte = _xy(splits["test"])
        out["calib_labeled_X"], out["calib_labeled_y"] = Xtr, ytr
        out["calib_unlabeled_Xu"] = Xtr
        out["eval_unlabeled_Xu"] = Xte
        out["eval_X"], out["eval_y"] = Xte, yte
    else:
        raise RuntimeError("Expected day1/day2 or train/test keys.")
    return out

def split_k_shot_rest(X: np.ndarray, y: np.ndarray, k: int, seed: int):
    """
    Stratified k-per-class selection for calibration; remaining trials used for evaluation.
    """
    rng = np.random.default_rng(seed)
    take_idx = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        if len(idx) < k:
            raise ValueError(f"Class {cls}: need {k}, have {len(idx)}")
        take_idx.extend(rng.choice(idx, size=k, replace=False))
    take_idx = np.array(sorted(take_idx))
    mask = np.ones(len(y), dtype=bool)
    mask[take_idx] = False
    Xc, yc = X[take_idx], y[take_idx]
    Xt, yt = X[mask], y[mask]
    return (Xc, yc), (Xt, yt)
