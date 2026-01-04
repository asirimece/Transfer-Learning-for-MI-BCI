import os
import random
import pickle
import re
from typing import Dict, Tuple, List, Optional, Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, ConcatDataset
from tqdm.auto import tqdm
from omegaconf import DictConfig

from lib.augment.augment import mixup_batch_torch
from lib.dataset.dataset import TLSubjectDataset
from lib.tl.model import TLModel
from lib.utils.utils import prefix_mtl_keys, state_has_head, extract_head_keys_from_state
from lib.logging import logger

logger = logger.get()


def freeze_backbone_layers(backbone: nn.Module, freeze_until_layer: Optional[str] = None):
    """
    Freeze all backbone parameters up to (and including) the named layer.
    If freeze_until_layer is None, freeze entire backbone.
    """
    found = False
    for name, module in backbone.named_children():
        for p in module.parameters():
            p.requires_grad = False
        if freeze_until_layer and name == freeze_until_layer:
            found = True
            break
    if freeze_until_layer and not found:
        raise ValueError(f"freeze_until_layer '{freeze_until_layer}' not found")


class TLTrainer:
    def __init__(self, config: DictConfig):
        # clear, distinct groups
        self.experiment = config.experiment     # data paths, mtl outputs, etc.
        self.mode_cfg   = config.mode           # <- per-mode hyperparams (few_shot.yaml, loso.yaml, ...)
        self.model_cfg  = config.model
        self.augment    = config.augment
        self.device = config.experiment.device

        # TL-level augmentation
        mixup_cfg = (self.augment.augmentations.mixup)
        self.do_mixup    = bool(self.experiment.augment and mixup_cfg.enabled)
        self.mixup_alpha = float(mixup_cfg.alpha)

        # offline data
        with open(self.experiment.preprocessed_file, "rb") as f:
            self.data = pickle.load(f)
        self.subject_ids = sorted(self.data.keys())

        # pretrained checkpoint (for cluster heads)
        self._pretrained = None
        if (not self.mode_cfg.init_from_scratch) and self.mode_cfg.pretrained_mtl_model:
            state = torch.load(self.mode_cfg.pretrained_mtl_model, map_location=self.device)
            self._pretrained = prefix_mtl_keys(state)
            logger.info("TLTrainer: loaded pretrained MTL weights")

        # cluster wrapper
        wrapper_path = os.path.join(self.experiment.mtl.mtl_model_output, "cluster_wrapper.pkl")
        self.cluster_wrapper = None
        if os.path.exists(wrapper_path):
            with open(wrapper_path, "rb") as f:
                self.cluster_wrapper = pickle.load(f)
            ncl = (self.cluster_wrapper.get_num_clusters()
                if hasattr(self.cluster_wrapper, "get_num_clusters")
                else getattr(self.cluster_wrapper, "n_clusters_", None)
                or self.cluster_wrapper.model.n_clusters)
            logger.info(f"TLTrainer: loaded cluster wrapper (n_clusters={ncl})")
            if self._pretrained is not None:
                self.cluster_wrapper.model_state = self._pretrained

        # features for offline subject representations
        with open(self.experiment.features_file, "rb") as f:
            self.features = pickle.load(f)

        # --- hyperparams from the mode file ---
        self.n_runs       = int(self.mode_cfg.n_runs)
        self.seed_start   = int(self.mode_cfg.seed_start)
        self.batch_size   = int(self.mode_cfg.batch_size)
        self.weight_decay = float(self.mode_cfg.weight_decay)

        # universal loop controls (keep these keys in each mode that needs them)
        self.pooled_epochs  = int(self.mode_cfg.pooled_epochs)
        self.patience     = int(self.mode_cfg.early_stop_patience)
        self.val_frac     = float(self.mode_cfg.val_fraction)

        self.backbone_lr        = float(self.mode_cfg.backbone_lr)
        self.head_lr            = float(self.mode_cfg.head_lr)
        self.freeze_backbone    = bool(self.mode_cfg.freeze_backbone)
        self.freeze_until_layer = self.mode_cfg.freeze_until_layer

        # mode-specific toggles/blocks
        self.use_clusters = bool(getattr(self.mode_cfg, "use_clusters", False))
        self.online_cfg   = getattr(self.mode_cfg, "online", None)

        # outputs
        os.makedirs(self.mode_cfg.tl_model_output, exist_ok=True)
        self.pooled_out = os.path.join(self.mode_cfg.tl_model_output, "tl_pooled.pth")

        # model params (now inside the mode file)
        self.n_outputs = int(self.mode_cfg.model.n_outputs)
        self.n_clusters = int(self.mode_cfg.model.n_clusters_pretrained)
        self.head_hidden_dim = int(self.mode_cfg.head_hidden_dim)
        self.head_dropout = float(self.mode_cfg.head_dropout)

        # online extras
        self.target_features = {}
        if hasattr(self.experiment, "target_features_file") and self.experiment.target_features_file:
            with open(self.experiment.target_features_file, "rb") as f:
                self.target_features = pickle.load(f)

        self.features_mask = None
        if hasattr(self.experiment, "features_mask_file") and self.experiment.features_mask_file:
            with open(self.experiment.features_mask_file, "rb") as f:
                self.features_mask = pickle.load(f)

        self._feat_scaler = self.cluster_wrapper.scaler if (self.cluster_wrapper and hasattr(self.cluster_wrapper, "scaler")) else None
        self._feat_pca    = self.cluster_wrapper.pca    if (self.cluster_wrapper and hasattr(self.cluster_wrapper, "pca")) else None


    def get_input_shape(self):
        """Returns (n_chans, window) from any subject's training data."""
        any_subj = self.subject_ids[0]
        X = self.data[any_subj]["train"].get_data()
        return X.shape[1], X.shape[2]

    # ------------------------------ CORE TRAIN/EVAL ------------------------------ #
    def _train_pooled(
        self,
        n_chans: int,
        window: int,
        n_clusters: int,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ):
        self._set_seed(self.seed_start)

        model    = self._build_model(n_chans, window, n_clusters)
        old_keys = set(model.heads.keys())

        head_key = model.add_new_head(0)  # "subj_0" (pooled head)
        print(f"[TLTrainer._train_pooled] pooled head_key={head_key} | heads={list(model.heads.keys())[:10]}")

        new_keys = set(model.heads.keys()) - old_keys
        if len(new_keys) != 1:
            raise RuntimeError(f"Expected exactly one new head, got {new_keys!r}")
        head_str = new_keys.pop()

        optim_params = []
        if not self.freeze_backbone:
            optim_params.append({"params": model.shared_backbone.parameters(), "lr": self.backbone_lr})
        optim_params.append({"params": model.heads[head_str].parameters(), "lr": self.head_lr})
        optimizer = torch.optim.Adam(optim_params, weight_decay=self.weight_decay)
        criterion = nn.CrossEntropyLoss()

        best_val, no_imp, best_state = float("inf"), 0, None
        for ep in range(1, self.pooled_epochs + 1):
            model.train()
            t_loss = 0.0
            for Xb, yb in train_loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                if self.do_mixup:
                    Xmix, ya, yb2, lam = mixup_batch_torch(Xb, yb, self.mixup_alpha)
                    out  = model(Xmix, [head_key] * len(Xmix))
                    loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb2)
                else:
                    out = model(Xb, [head_key] * len(Xb))
                    loss  = criterion(out, yb)
                loss.backward()
                optimizer.step()
                t_loss += loss.item() * yb.size(0)
            t_loss /= len(train_loader.dataset)

            model.eval()
            v_loss = 0.0
            with torch.no_grad():
                for Xv, yv in val_loader:
                    Xv, yv = Xv.to(self.device), yv.to(self.device)
                    out = model(Xv, [head_key] * len(Xv))
                    v_loss += criterion(out, yv).item() * yv.size(0)
            v_loss /= len(val_loader.dataset)

            logger.info(f"[TLTrainer] Epoch {ep}: train={t_loss:.4f}, val={v_loss:.4f}")
            if v_loss < best_val - 1e-4:
                best_val   = v_loss
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                no_imp     = 0
            else:
                no_imp += 1
                if no_imp >= self.patience:
                    logger.info(f"[TLTrainer] Early stop at epoch {ep}")
                    break

        if best_state is None:
            raise RuntimeError("No checkpoint saved during pooled fine-tuning")
        return best_state

    def _evaluate_with_state(self, state: dict):
        """
        Evaluate a given pooled state for all subjects' TEST sets.
        Route each subject to its numeric cluster head ('0','1',...) if present; else fallback to '0'.
        """
        results = {}
        for subj, splits in self.data.items():
            Xref = self.data[self.subject_ids[0]]["train"].get_data()
            n_ch, win = Xref.shape[1], Xref.shape[2]
            m = self._build_model(n_ch, win, self.n_clusters)
            m.load_state_dict(state, strict=False)
            m.to(self.device)
            m.eval()

            # pick cluster id for this offline subject
            if self.cluster_wrapper is not None and hasattr(self.cluster_wrapper, "model"):
                if hasattr(self.cluster_wrapper, "get_cluster_for_subject"):
                    cid = int(self.cluster_wrapper.get_cluster_for_subject(subj))
                else:
                    rep = self._get_subject_repr(subj)
                    cid = int(self.cluster_wrapper.model.predict(rep[None, :])[0])
            else:
                cid = 0

            head_key = str(cid)
            print(f"[TLTrainer._evaluate_with_state] use head_key={head_key}")

            if not state_has_head(state, head_key):
                avail = extract_head_keys_from_state(state.keys())
                raise RuntimeError(
                    f"[TL DEBUG] Loaded state missing cluster head '{head_key}'. "
                    f"Available heads: {avail[:12]}"
                )

            Xte, yte = splits["test"].get_data(), splits["test"].events[:, -1]
            loader = DataLoader(TLSubjectDataset(Xte, yte), batch_size=self.batch_size, shuffle=False)
            preds = []
            with torch.no_grad():
                for Xb, _ in loader:
                    Xb = Xb.to(self.device)
                    out = m(Xb, [head_key] * len(Xb))
                    preds.extend(out.argmax(dim=1).cpu().numpy())
            results[subj] = {"ground_truth": np.array(yte, dtype=int), "predictions": np.array(preds, dtype=int)}
        return results


    

    # ------------------------------ CALIBRATION ------------------------------ #
    def calibrate_subject(
        self,
        pooled_state: dict,
        subject_id: int | str,
        X_calib: np.ndarray,
        y_calib: np.ndarray,
        calib_epochs: int = 10,
        calib_lr: Optional[float] = None
    ) -> dict:
        """
        Pooled few-shot (for LOSO/IN-SESSION): start from pooled trunk+head0; freeze trunk; add new subject head; fine-tune that head.
        """
        if calib_lr is None:
            calib_lr = self.head_lr

        X0 = self.data[self.subject_ids[0]]["train"].get_data()
        n_ch, win = X0.shape[1], X0.shape[2]
        m = self._build_model(n_ch, win, self.n_clusters)
        m.add_new_head(0)
        m.load_state_dict(pooled_state, strict=False)

        freeze_backbone_layers(m.shared_backbone)
        subj_key = m.add_new_head(subject_id)
        print(f"[TLTrainer.calibrate_subject] subj={subject_id} subj_key={subj_key}")

        optimizer = torch.optim.Adam(m.heads[subj_key].parameters(), lr=calib_lr)
        criterion = nn.CrossEntropyLoss()
        loader = DataLoader(TLSubjectDataset(X_calib, y_calib), batch_size=self.batch_size, shuffle=True)

        m.train()
        for ep in range(1, calib_epochs + 1):
            total = 0.0
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                if self.do_mixup:
                    Xmix, ya, yb2, lam = mixup_batch_torch(Xb, yb, self.mixup_alpha)
                    out  = m(Xmix, [subj_key] * len(Xmix))
                    loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb2)
                else:
                    out   = m(Xb, [subj_key] * len(Xb))
                    loss  = criterion(out, yb)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(yb)
            logger.info(f"[Calib subj={subject_id}] Ep{ep}/{calib_epochs} loss={(total/len(loader.dataset)):.4f}")
        return m.state_dict()

    def calibrate_subject_from_cluster(
        self,
        pooled_state: dict,
        cluster_id: int,
        subject_id: int,
        X_calib: np.ndarray,
        y_calib: np.ndarray,
    ) -> dict:
        """
        Clustered few-shot: start from pooled trunk; copy the assigned cluster head into a new subject head; freeze trunk; fine-tune that head.
        """
        X0 = self.data[self.subject_ids[0]]["train"].get_data()
        n_chans, window = X0.shape[1], X0.shape[2]

        m = self._build_model(n_chans, window, self.n_clusters)
        if self._pretrained is not None:
            m.load_state_dict(self._pretrained, strict=False)  # to get cluster head weights
        m.load_state_dict(pooled_state, strict=False)

        m.add_new_head(0)

        subj_key = m.add_new_head(subject_id)
        cluster_key = str(int(cluster_id))
        assert cluster_key in m.heads, f"Cluster head '{cluster_key}' missing; have {list(m.heads.keys())[:10]}"
        m.heads[subj_key].load_state_dict(m.heads[cluster_key].state_dict())
        print(f"[TLTrainer.calibrate_subject_from_cluster] subj={subject_id} ← cluster_key={cluster_key} → subj_key={subj_key}")

        freeze_backbone_layers(m.shared_backbone, self.freeze_until_layer)
        optimizer = torch.optim.Adam(m.heads[subj_key].parameters(),
                                     lr=(self.online_cfg.calib_lr if self.online_cfg else self.head_lr))
        criterion = nn.CrossEntropyLoss()
        loader = DataLoader(TLSubjectDataset(X_calib, y_calib), batch_size=self.batch_size, shuffle=True)

        m.train()
        for epoch in range(1, (self.online_cfg.calib_epochs if self.online_cfg else 10) + 1):
            total = 0.0
            for Xb, yb in loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                if self.do_mixup:
                    Xmix, ya, yb2, lam = mixup_batch_torch(Xb, yb, self.mixup_alpha)
                    out  = m(Xmix, [subj_key] * len(Xmix))
                    loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb2)
                else:
                    out = m(Xb, [subj_key] * len(Xb))
                    loss = criterion(out, yb)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(yb)
            logger.info(f"[Cluster-Calib subj={subject_id}] Ep{epoch} loss={total/len(loader.dataset):.4f}")

        return m.state_dict()

    # ------------------------------ PREDICT/EVAL UTIL ------------------------------ #
    def _test_with_state(self, state: dict, subject_id: int):
        """
        Evaluate a (calibrated) state using subject-specific head on that subject's TEST set.
        """
        X0 = self.data[self.subject_ids[0]]["train"].get_data()
        n_ch, win = X0.shape[1], X0.shape[2]
        m = self._build_model(n_ch, win, self.n_clusters)

        _ = m.add_new_head(0)                 # not used in forward
        subj_key = m.add_new_head(subject_id) # returns actual subject head key
        print(f"[TLTrainer._test_with_state] subj={subject_id} subj_key={subj_key}")
        m.load_state_dict(state, strict=False)
        if not state_has_head(state, subj_key):
            avail = extract_head_keys_from_state(state.keys())
            raise RuntimeError(
                f"[TL DEBUG] Loaded state missing cluster head '{subj_key}'. "
                f"Available heads: {avail[:12]}"
            )
        m.eval()

        splits = self.data[subject_id]["test"]
        Xte, yte = splits.get_data(), splits.events[:, -1]
        loader = DataLoader(TLSubjectDataset(Xte, yte), batch_size=self.batch_size, shuffle=False)
        preds = []
        with torch.no_grad():
            for Xb, _ in loader:
                Xb  = Xb.to(self.device)
                out = m(Xb, [subj_key] * len(Xb))
                preds.extend(out.argmax(dim=1).cpu().numpy())
        return {"ground_truth": yte.astype(int), "predictions": np.array(preds, dtype=int)}

    
    # ------------------------------ DATA BUILD/SPLIT ------------------------------ #
    def _build_pooled_loaders(self, exclude_subj=None) -> Tuple[DataLoader, DataLoader]:
        """
        Build subject-disjoint train/val loaders:
          - Train uses TRAIN trials from training subjects
          - Val uses TRAIN trials from disjoint validation subjects
        """
        pool = [sid for sid in self.subject_ids if sid != exclude_subj]
        n_subj = len(pool)
        if n_subj < 2:
            raise RuntimeError(f"Need at least 2 subjects to form a subject-disjoint val split; got {n_subj}.")

        n_val_subj = max(1, int(round(self.val_frac * n_subj)))
        perm = np.random.permutation(n_subj)
        val_subj   = [pool[i] for i in perm[:n_val_subj]]
        train_subj = [s for s in pool if s not in val_subj]

        train_dsets, val_dsets = [], []
        for sid in train_subj:
            splits = self.data[sid]
            X, y = splits["train"].get_data(), splits["train"].events[:, -1]
            train_dsets.append(TLSubjectDataset(X, y))
        for sid in val_subj:
            splits = self.data[sid]
            X, y = splits["train"].get_data(), splits["train"].events[:, -1]
            val_dsets.append(TLSubjectDataset(X, y))

        train_full = ConcatDataset(train_dsets)
        val_full   = ConcatDataset(val_dsets)

        print(
            "[Val audit] subject-disjoint "
            f"train_subj={len(train_subj)} val_subj={len(val_subj)} "
            f"train_trials={len(train_full)} val_trials={len(val_full)} "
            f"| val_ids={val_subj[:8]}"
        )

        train_loader = DataLoader(train_full, batch_size=self.batch_size, shuffle=True)
        val_loader   = DataLoader(val_full,   batch_size=self.batch_size, shuffle=False)
        return train_loader, val_loader
    

    def _build_model(self, n_chans: int, window: int, n_clusters: int) -> TLModel:
        head_kw = {"hidden_dim": self.head_hidden_dim, "dropout": self.head_dropout}
        model = TLModel(
            n_chans=n_chans,
            n_outputs=self.n_outputs,
            n_clusters_pretrained=n_clusters,
            window_samples=window,
            head_kwargs=head_kw
        ).to(self.device)
        if self._pretrained is not None:
            model.load_state_dict(self._pretrained, strict=False)
        if self.freeze_backbone or self.freeze_until_layer:
            freeze_backbone_layers(model.shared_backbone, self.freeze_until_layer)
        return model


    def _set_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _sample_k_shots_per_class(self, X: np.ndarray, y: np.ndarray, k_per_class: int, seed: int):
        rng = np.random.default_rng(seed)
        Xc_list, yc_list = [], []
        for cls in np.unique(y):
            idx = np.where(y == cls)[0]
            if len(idx) < k_per_class:
                raise ValueError(f"Class {cls}: need {k_per_class}, have {len(idx)}")
            take = rng.choice(idx, size=k_per_class, replace=False)
            Xc_list.append(X[take]); yc_list.append(y[take])
        return np.concatenate(Xc_list, axis=0), np.concatenate(yc_list, axis=0)


