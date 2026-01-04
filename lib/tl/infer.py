import torch
import numpy as np
from torch.utils.data import DataLoader
from lib.dataset.dataset import TLSubjectDataset
from lib.pipeline.cluster.utils import assign_cluster, get_subject_repr
from lib.utils.utils import state_has_head, extract_head_keys_from_state

class TLInferencer:
    def __init__(self, trainer):
        self.trainer = trainer
        self.device = trainer.device
        self.subject_ids = trainer.subject_ids
        self.data = trainer.data
        self.n_clusters = trainer.n_clusters
        self.batch_size = trainer.batch_size
        self.features = trainer.features
        self.cluster_wrapper = trainer.cluster_wrapper
        self._build_model = trainer._build_model

    def eval_subject_pooled(self, state, subject_id):
        return self._eval_with_head(state, subject_id, head_key="0")

    def eval_subject_specific(self, state, subject_id):
        return self._eval_with_head(state, subject_id, head_key=f"subj_{subject_id}")

    def _eval_with_head(self, state, subject_id, head_key: str):
        X0 = self.data[self.subject_ids[0]]["train"].get_data()
        n_ch, win = X0.shape[1], X0.shape[2]
        m = self._build_model(n_ch, win, self.n_clusters)

        _ = m.add_new_head(0)  # always create base head
        m.add_new_head(head_key)  # create needed head (e.g. subj_1 or 0)

        m.load_state_dict(state, strict=False)

        if not state_has_head(state, head_key):
            avail = extract_head_keys_from_state(state.keys())
            raise RuntimeError(
                f"[TL DEBUG] Loaded state missing head '{head_key}'. "
                f"Available heads: {avail[:12]}"
            )

        m.eval()
        splits = self.data[subject_id]["test"]
        Xte, yte = splits.get_data(), splits.events[:, -1]
        loader = DataLoader(TLSubjectDataset(Xte, yte), batch_size=self.batch_size, shuffle=False)

        preds = []
        with torch.no_grad():
            for Xb, _ in loader:
                Xb = Xb.to(self.device)
                out = m(Xb, [head_key] * len(Xb))
                preds.extend(out.argmax(dim=1).cpu().numpy())

        return {
            "ground_truth": yte.astype(int),
            "predictions": np.array(preds, dtype=int)
        }

    def eval_subject_clustered_zero_shot(self, subject_id: int):
        """Zero-shot evaluation using cluster head."""
        cid, _ = assign_cluster(
            subject_id=subject_id,
            cluster_wrapper=self.cluster_wrapper,
            get_subject_repr_fn=lambda sid: get_subject_repr(sid, self.features, self.cluster_wrapper)
        )

        Xte, yte = self.data[subject_id]["test"].get_data(), self.data[subject_id]["test"].events[:, -1]
        preds = self.predict_cluster_head_on_array(Xte, cluster_id=cid)
        return {"ground_truth": yte.astype(int), "predictions": preds}

    def predict_universal(self, state, X):
        return self.predict_with_state(state, X, subject_id=0)

    def predict_subject(self, state, X, subject_id):
        return self.predict_with_state(state, X, subject_id=subject_id)

    def predict_with_state(self, state: dict, X: np.ndarray, subject_id: int):
        """Predict outputs using subject-specific head."""
        X0 = self.data[self.subject_ids[0]]["train"].get_data()
        n_ch, win = X0.shape[1], X0.shape[2]
        m = self._build_model(n_ch, win, self.n_clusters)

        _ = m.add_new_head(0)
        subj_key = m.add_new_head(subject_id)
        m.load_state_dict(state, strict=False)

        if not state_has_head(state, subj_key):
            avail = extract_head_keys_from_state(state.keys())
            raise RuntimeError(
                f"[TL DEBUG] Loaded state missing subject head '{subj_key}'. "
                f"Available heads: {avail[:12]}"
            )

        m.eval()
        preds = []
        loader = DataLoader(TLSubjectDataset(X, np.zeros(X.shape[0])), batch_size=self.batch_size, shuffle=False)
        with torch.no_grad():
            for Xb, _ in loader:
                Xb = Xb.to(self.device)
                out = m(Xb, [subj_key] * len(Xb))
                preds.extend(out.argmax(dim=1).cpu().numpy())
        return preds

    def predict_cluster_head_on_array(self, X: np.ndarray, cluster_id: int):
        """Predict using a cluster-specific head."""
        X0 = self.data[self.subject_ids[0]]["train"].get_data()
        n_ch, win = X0.shape[1], X0.shape[2]
        m = self._build_model(n_ch, win, self.n_clusters)

        # Load pretrained cluster heads (keys: '0', '1', ...)
        m.load_state_dict(self.cluster_wrapper.model_state, strict=False)

        head_key = str(cluster_id)  # <- direct key, no add_new_head

        if not state_has_head(self.cluster_wrapper.model_state, head_key):
            avail = extract_head_keys_from_state(self.cluster_wrapper.model_state.keys())
            raise RuntimeError(
                f"[TL DEBUG] Cluster model state missing head '{head_key}'. "
                f"Available heads: {avail[:12]}"
            )

        m.eval()
        preds = []
        loader = DataLoader(TLSubjectDataset(X, np.zeros(X.shape[0])), batch_size=self.batch_size, shuffle=False)
        with torch.no_grad():
            for Xb, _ in loader:
                Xb = Xb.to(self.device)
                out = m(Xb, [head_key] * len(Xb))
                preds.extend(out.argmax(dim=1).cpu().numpy())
        return np.array(preds, dtype=int)

    

    def get_subject_repr(self, subject_id):
        """Return D-dimensional feature vector for a subject."""
        if self.cluster_wrapper and hasattr(self.cluster_wrapper, "subject_representations"):
            if subject_id in self.cluster_wrapper.subject_representations:
                return self.cluster_wrapper.subject_representations[subject_id]

        raw = self.features[subject_id]
        combined = []
        for key in ("train", "test"):
            sess = raw.get(key, raw)
            if isinstance(sess, dict) and "combined" in sess:
                combined.append(sess["combined"])
        if not combined:
            raise RuntimeError(f"No combined features for subject {subject_id}")

        Xall = np.concatenate(combined, axis=0)
        return Xall.mean(axis=0)
