from lib.logging import logger
from omegaconf import DictConfig
from tqdm.auto import tqdm
import numpy as np
import torch
from lib.tl.train import TLTrainer
from lib.tl.infer import TLInferencer
from lib.tl.in_session import (
    extract_online_splits,
    split_k_shot_rest,
)
from lib.pipeline.cluster.utils import assign_cluster, get_subject_repr

logger = logger.get()


class TLRunner:
    def __init__(self, config: DictConfig):
        self.config = config
        self.trainer = TLTrainer(config)
        self.inferencer = TLInferencer(self.trainer)
        self.n_chans, self.window = self.trainer.get_input_shape()

    def run_zero_shot(self) -> dict:
        zero_pooled = {}
        zero_clustered = {}

        for held in tqdm(self.trainer.subject_ids, desc="zero-shot"):
            tr, vl = self.trainer._build_pooled_loaders(exclude_subj=held)
            base_state = self.trainer._train_pooled(self.n_chans, self.window, 1, tr, vl)

            pooled_result = self.inferencer.eval_subject_pooled(base_state, subject_id=held)
            zero_pooled[held] = pooled_result

            if self.trainer.cluster_wrapper is not None and self.trainer.n_clusters > 1:
                clustered_result = self.inferencer.eval_subject_clustered_zero_shot(held)
                zero_clustered[held] = clustered_result

        runs = {0: zero_pooled}
        if len(zero_clustered) > 0:
            runs[1] = zero_clustered

        return runs

    def run_few_shot(self) -> dict:
        k = int(self.trainer.mode_cfg.k_shots)
        if k <= 0:
            raise RuntimeError("few_shot requires mode.k_shots > 0.")
        
        subject_repr_fn = lambda sid: get_subject_repr(
            sid, self.trainer.features, self.trainer.cluster_wrapper
        )
        
        results = {}
        for held in tqdm(self.trainer.subject_ids, desc="few-shot"):
            tr, vl = self.trainer._build_pooled_loaders(exclude_subj=held)
            base_state = self.trainer._train_pooled(self.n_chans, self.window, 1, tr, vl)

            Xtr, ytr = self.trainer.data[held]["train"].get_data(), self.trainer.data[held]["train"].events[:, -1]
            Xc, yc = self.trainer._sample_k_shots_per_class(Xtr, ytr, k_per_class=k, seed=self.trainer.seed_start)

            if self.trainer.use_clusters and self.trainer.cluster_wrapper is not None and self.trainer.n_clusters > 1:
                cid, _ = assign_cluster(
                    subject_id=held,
                    cluster_wrapper=self.trainer.cluster_wrapper,
                    get_subject_repr_fn=subject_repr_fn
                )
                cstate = self.trainer.calibrate_subject_from_cluster(base_state, cid, held, Xc, yc)
            else:
                cstate = self.trainer.calibrate_subject(
                    base_state, held, Xc, yc,
                    calib_epochs=(self.trainer.online_cfg.calib_epochs if self.trainer.online_cfg else 10),
                    calib_lr=(self.trainer.online_cfg.calib_lr if self.trainer.online_cfg else self.trainer.head_lr),
                )
            results[held] = self.trainer._test_with_state(cstate, held)
        return {0: results}

    def run_pooled(self) -> dict:
        all_runs = {}
        for run_i in range(self.trainer.n_runs):
            self.trainer._set_seed(self.trainer.seed_start + run_i)
            tr, vl = self.trainer._build_pooled_loaders(exclude_subj=None)
            state = self.trainer._train_pooled(self.n_chans, self.window, self.trainer.n_clusters, tr, vl)

            if run_i == self.trainer.n_runs - 1:
                torch.save(state, self.trainer.pooled_out)

            results = self.trainer._evaluate_with_state(state)
            all_runs[run_i] = results
        return all_runs
    
    def run_in_session(self) -> dict:
        """
        Online / in-session evaluation WITHOUT retraining the universal model.
        Reuses:
        - self.trainer._pretrained  (MTL universal trunk + cluster heads)
        - self.trainer.cluster_wrapper (KMeans + scaler/pca/featurizer if present)

        For each subject in cfg.transfer.online.data_path:
        1) Assign cluster from unlabeled eval-day evidence (preferred) or calib-day (conservative).
        2) Zero-shot: evaluate assigned cluster head on eval set.
        3) Few-shot: k-per-class calibration of a subject head from universal
            (and, if available, from the assigned cluster head).

        Returns:
        {0: { subject_id: {"zero_shot": {...}, "few_shot": {k: [runs...]}} }}
        """


        # ---- required artifacts (match old behavior) ----
        if self.trainer._pretrained is None:
            raise RuntimeError(
                "[online] No pretrained universal state found. "
                "Set cfg.transfer.pretrained_mtl_model and ensure it was saved offline."
            )
        if self.trainer.cluster_wrapper is None or not hasattr(self.trainer.cluster_wrapper, "model"):
            raise RuntimeError(
                "[online] Cluster wrapper with a fitted .model (e.g., KMeans) is required. "
                "Provide cluster_wrapper.pkl from the offline clustering step."
            )

        # ---- infer dims from offline data (no training) ----
        any_sid = self.trainer.subject_ids[0]
        X0 = self.trainer.data[any_sid]["train"].get_data()
        self.n_chans, self.window = X0.shape[1], X0.shape[2]

        # ---- load online data ----
        import pickle, numpy as np
        with open(self.config.mode.preprocessed_file, "rb") as f:
            online_data = pickle.load(f)

        # ---- hyperparams ----
        R = int(getattr(self.trainer.online_cfg, "n_repeats", 50))
        if hasattr(self.trainer.online_cfg, "k_grid"):
            k_grid = list(self.trainer.online_cfg.k_grid)
        elif hasattr(self.trainer.online_cfg, "k_calib"):
            k_grid = [int(self.trainer.online_cfg.k_calib)]
        else:
            k_grid = [1, 2, 4, 8]
        assign_both = bool(getattr(self.trainer.online_cfg, "assignment_both", True))

        # Use the pretrained universal state directly
        universal_state = self.trainer._pretrained

        # Disable mixup for tiny calibration sets (restore later)
        old_mixup = self.trainer.do_mixup
        self.trainer.do_mixup = False

        from tqdm.auto import tqdm
        try:
            results = {}
            for sid, splits in tqdm(online_data.items(), desc="in-session subjects"):
                # Standardize input structure (handles day1/day2 or train/test)
                ex = extract_online_splits(splits)
                X_cal_lab, y_cal_lab = ex["calib_labeled_X"], ex["calib_labeled_y"]
                Xu_cal, Xu_eval = ex["calib_unlabeled_Xu"], ex["eval_unlabeled_Xu"]
                X_eval, y_eval = ex["eval_X"], ex["eval_y"]

                # ----- online cluster assignment -----
                zero_shot = {}
                # Preferred: eval-day evidence (domain match with test)
                try:
                    cid_eval, dist_eval = self.trainer._assign_cluster_online(
                        sid, unlabeled_epochs=Xu_eval, prefer_eval=True
                    )
                    zs_preds_eval = self.inferencer.predict_cluster_head_on_array(X_eval, cid_eval)
                    zero_shot["online_assignment"] = {
                        "assigned_cluster": int(cid_eval),
                        "assignment_distance": dist_eval,
                        "assignment_source": (
                            "online_features" if sid in getattr(self.trainer, "online_features", {}) else "eval_unlabeled"
                        ),
                        "predictions": np.asarray(zs_preds_eval, dtype=int),
                        "ground_truth": y_eval.astype(int),
                    }
                except Exception as e:
                    logger.warning(f"[online] eval-day assignment for subj {sid} failed: {e}")

                # Conservative: calibration-day evidence
                if assign_both:
                    try:
                        cid_cal, dist_cal = self.trainer._assign_cluster_online(
                            sid, unlabeled_epochs=Xu_cal, prefer_eval=False
                        )
                        zs_preds_cal = self.inferencer.predict_cluster_head_on_array(X_eval, cid_cal)
                        zero_shot["conservative_assignment"] = {
                            "assigned_cluster": int(cid_cal),
                            "assignment_distance": dist_cal,
                            "assignment_source": (
                                "online_features" if sid in getattr(self.trainer, "online_features", {}) else "calib_unlabeled"
                            ),
                            "predictions": np.asarray(zs_preds_cal, dtype=int),
                            "ground_truth": y_eval.astype(int),
                        }
                    except Exception as e:
                        logger.warning(f"[online] calib-day assignment for subj {sid} failed: {e}")

                # ----- few-shot calibration -----
                few_shot = {}
                for k in k_grid:
                    runs_k = []
                    for r in range(R):
                        # FIXED: consistent seed across all runs
                        seed = self.trainer.seed_start + r
                        (Xc, yc), _ = split_k_shot_rest(X_cal_lab, y_cal_lab, k=int(k), seed=seed)

                        clustered_preds = None
                        init_from = None
                        # Prefer eval-day assignment if available; else conservative
                        if "online_assignment" in zero_shot:
                            cid_use = int(zero_shot["online_assignment"]["assigned_cluster"])
                            init_from = "online_assignment"
                        elif "conservative_assignment" in zero_shot:
                            cid_use = int(zero_shot["conservative_assignment"]["assigned_cluster"])
                            init_from = "conservative_assignment"
                        else:
                            cid_use = None

                        # Cluster-initialized subject head (if assignment available)
                        if cid_use is not None:
                            cstate = self.trainer.calibrate_subject_from_cluster(
                                universal_state, cid_use, sid, Xc, yc
                            )
                            clustered_preds = self.inferencer.predict_with_state(cstate, X_eval, subject_id=sid)

                        # Pooled-universal initialized subject head (baseline few-shot)
                        pstate = self.trainer.calibrate_subject(
                            universal_state, sid, Xc, yc,
                            calib_epochs=getattr(self.trainer.online_cfg, "calib_epochs", 10),
                            calib_lr=getattr(self.trainer.online_cfg, "calib_lr", self.trainer.head_lr),
                        )
                        pooled_preds = self.inferencer.predict_with_state(pstate, X_eval, subject_id=sid)

                        runs_k.append({
                            "k": int(k),
                            "repeat": int(r),
                            "pooled_preds": pooled_preds,
                            "clustered_preds": clustered_preds,
                            "ground_truth": y_eval.astype(int),
                            "cluster_init_from": init_from,
                        })
                    few_shot[int(k)] = runs_k

                results[sid] = {"zero_shot": zero_shot, "few_shot": few_shot}

            return {0: results}
        finally:
            self.trainer.do_mixup = old_mixup




    def run_mode(self) -> dict:
        mode = self.config.mode.name.lower()
        if mode == "few_shot":
            return self.run_few_shot()
        elif mode == "zero_shot":
            return self.run_zero_shot()
        elif mode == "pooled":
            return self.run_pooled()
        elif mode == "in_session":
            return self.run_in_session()
        else:
            raise ValueError(f"Unsupported mode '{mode}'. Allowed: few_shot, zero_shot, pooled, in_session")
