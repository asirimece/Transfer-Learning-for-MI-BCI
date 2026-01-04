from typing import Optional
import numpy as np

from lib.tl.in_session import gather_feature_arrays


def repr_from_precomputed_features(self, subject_id, prefer_eval=True):
    """
    Build the subject representation from PRECOMPUTED features:
        F (N,D0) --mask--> Fm --scaler--> Z --pca--> P  ; rep = mean(P, axis=0)
    Requires that cluster_wrapper.model was trained in the same space.
    """
    if subject_id not in self.online_features:
        raise KeyError(f"[online] features for subject '{subject_id}' not found in online_features_file.")

    cand = self.online_features[subject_id]
    arrays = []
    if isinstance(cand, dict) and ("day2" in cand or "day1" in cand):
        if prefer_eval and "day2" in cand:
            arrays = gather_feature_arrays(cand["day2"])
        elif not prefer_eval and "day1" in cand:
            arrays = gather_feature_arrays(cand["day1"])
    if not arrays:
        arrays = gather_feature_arrays(cand)

    if not arrays:
        raise RuntimeError(f"[online] No 2D feature arrays found for subject '{subject_id}'.")

    F = np.concatenate(arrays, axis=0)  # (N, D0)

    if self.features_mask is not None:
        F = self._apply_feature_mask(F)

    if self._feat_scaler is not None:
        F = self._feat_scaler.transform(F)
    if self._feat_pca is not None:
        F = self._feat_pca.transform(F)

    km = getattr(self.cluster_wrapper, "model", None)
    if km is not None and hasattr(km, "n_features_in_"):
        if F.shape[1] != km.n_features_in_:
            raise RuntimeError(
                f"[online] Feature dim {F.shape[1]} ≠ KMeans expects {km.n_features_in_}. "
                "Persist scaler/pca (and mask) in cluster_wrapper, or ensure online features are in the same space."
            )

    return F.mean(axis=0)  # (D,)

def compute_subject_repr_from_epochs(self, X: np.ndarray) -> np.ndarray:
    """
    Strict featurization from unlabeled epochs:
        X --featurizer--> F --mask--> Fm --scaler--> Fs --pca--> Z → mean(Z)
    """
    if self.cluster_wrapper is None or not hasattr(self.cluster_wrapper, "model"):
        raise RuntimeError("[online] cluster_wrapper with a fitted .model (KMeans) is required.")
    kmeans = self.cluster_wrapper.model
    needed = getattr(kmeans, "n_features_in_", None)
    if needed is None:
        raise RuntimeError("[online] KMeans model lacks n_features_in_.")

    if not hasattr(self.cluster_wrapper, "featurizer"):
        raise RuntimeError("[online] cluster_wrapper.featurizer missing.")

    feat = self.cluster_wrapper.featurizer

    def _call_feat(f, x):
        try:
            return f(x)
        except Exception:
            try:
                return f(x.reshape(x.shape[0], -1))
            except Exception as e:
                raise RuntimeError(f"[online] featurizer failed on unlabeled epochs: {e}")

    if hasattr(feat, "compute_features"):
        F = _call_feat(feat.compute_features, X)
    elif hasattr(feat, "transform"):
        F = _call_feat(feat.transform, X)
    elif callable(feat):
        F = _call_feat(feat, X)
    else:
        raise RuntimeError("[online] featurizer lacks compute_features/transform/callable.")

    if not isinstance(F, np.ndarray) or F.ndim != 2:
        raise RuntimeError(f"[online] featurizer returned shape {getattr(F,'shape',None)}; expected (N, D0).")

    Fm = self._apply_feature_mask(F)
    Fs = self._feat_scaler.transform(Fm) if (self._feat_scaler is not None and hasattr(self._feat_scaler, "transform")) else Fm
    Z  = self._feat_pca.transform(Fs) if (self._feat_pca is not None and hasattr(self._feat_pca, "transform")) else Fs

    rep = Z.mean(axis=0)
    if rep.shape[0] != needed:
        raise ValueError(
            f"[online] representation has {rep.shape[0]} dims, but KMeans expects {needed}. "
            "Ensure featurizer/mask/scaler/pca match the offline pipeline."
        )
    return rep

def assign_cluster_online(self, subject_id: int | str, unlabeled_epochs: Optional[np.ndarray], prefer_eval=True):
    """
    online cluster assignment with support for precomputed features. Priority:
        1) online_features[subject_id]
        2) featurizer on unlabeled_epochs
    """
    if self.cluster_wrapper is None or not hasattr(self.cluster_wrapper, "model"):
        raise RuntimeError("[online] Cluster assignment requires cluster_wrapper.model.")

    if subject_id in self.online_features:
        rep = self._repr_from_precomputed_features(subject_id, prefer_eval=prefer_eval)
    else:
        if unlabeled_epochs is None:
            raise RuntimeError("[online] No online features for subject and no unlabeled epochs provided.")
        rep = self._compute_subject_repr_from_epochs(unlabeled_epochs)

    km = self.cluster_wrapper.model
    cid = int(km.predict(rep[None, :])[0])
    dist = float(np.min(km.transform(rep[None, :])[0])) if hasattr(km, "transform") else None
    return cid, dist


def assign_cluster(subject_id: int, cluster_wrapper, get_subject_repr_fn):
    """
    Assign a subject to a cluster using provided cluster wrapper and representation extractor.
    
    Parameters:
        subject_id (int): ID of the subject to assign.
        cluster_wrapper (Any): Object containing `.model` trained clustering model.
        get_subject_repr_fn (Callable): Function that returns the subject representation vector.

    Returns:
        (cluster_id, distance)
    """
    if cluster_wrapper is None:
        raise RuntimeError("Cluster assignment requested but no cluster wrapper provided.")
    
    model = getattr(cluster_wrapper, "model", None)
    if model is None:
        raise RuntimeError("cluster_wrapper.model missing.")
    
    rep = get_subject_repr_fn(subject_id)[None, :]  # (1, D)
    cid = int(model.predict(rep)[0])

    # Optional distance logging
    dist = None
    if hasattr(model, "transform"):
        drow = model.transform(rep)[0]  # distances to all centroids
        dist = float(np.min(drow))

    return cid, dist


def get_subject_repr(subject_id, features, cluster_wrapper):
    """
    Return D-dim vector used for clustering/assignment (offline).
    Prefer wrapper's stored representations; else rebuild from features.pkl.
    """
    if cluster_wrapper and hasattr(cluster_wrapper, "subject_representations"):
        if subject_id in cluster_wrapper.subject_representations:
            return cluster_wrapper.subject_representations[subject_id]

    raw = features[subject_id]
    combined = []
    for key in ("train", "test"):
        sess = raw.get(key, raw)
        if isinstance(sess, dict) and "combined" in sess:
            combined.append(sess["combined"])
    if not combined:
        raise RuntimeError(f"No combined features for subject {subject_id}")
    Xall = np.concatenate(combined, axis=0)
    return Xall.mean(axis=0)
