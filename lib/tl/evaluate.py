import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from collections import defaultdict
from lib.pipeline.cluster.utils import assign_cluster_online, compute_subject_repr_from_epochs, repr_from_precomputed_features
from lib.tl.train import TLTrainer
from omegaconf import DictConfig, OmegaConf
from lib.base.train import BaseWrapper
from lib.evaluate.metrics import MetricsEvaluator
from lib.evaluate.visuals import VisualEvaluator
from lib.utils.loader import load_preprocessed_data
from lib.logging import logger
from lib.tl.infer import TLInferencer

logger = logger.get()


class TLEvaluator:
    def __init__(self, tl_results: dict[int, dict[int, dict]], config: DictConfig):
        # If someone accidentally passed a TLWrapper, unwrap it
        if hasattr(tl_results, "results_by_subject"):
            raise ValueError(
                "TLEvaluator now expects a dict of runs→subjects, not a TLWrapper.\n"
                "Make sure your TLTrainer.run() returns that dict."
            )
        self.tl_results = tl_results

        if not isinstance(config, DictConfig):
            config = OmegaConf.create(config)
        while "evaluators" not in config and "experiment" in config:
            config = config.experiment
        self.config = config

        n_out = self.config.mtl.model.n_outputs
        qc = self.config.evaluators.quantitative
        self.metrics = MetricsEvaluator({"metrics": qc.metrics, "n_outputs": n_out})

        qv = self.config.evaluators.qualitative
        out_dir = self.config.evaluators.tl_output_dir
        labels = list(range(n_out))
        self.visuals = VisualEvaluator({
            "visualizations":   qv.visualizations,
            "pca_n_components": qv.pca_n_components,
            "tsne":             qv.tsne,
            "output_dir":       out_dir,
            "labels":           labels,
        })
        os.makedirs(out_dir, exist_ok=True)

        # optionally load baseline & mtl for comparisons
        try:
            base_config = OmegaConf.load("config/experiment/base.yaml")
            single = pickle.load(open(base_config.logging.single_results_path, "rb"))
            pooled = pickle.load(open(base_config.logging.pooled_results_path, "rb"))
            bw = BaseWrapper({"single": single, "pooled": pooled})
            self.baseline = bw.get_experiment_results("single")
        except Exception:
            self.baseline = None

        try:
            mtl_wrapped = pickle.load(open(
                os.path.join(self.config.mtl.mtl_model_output, "mtl_wrapper.pkl"), "rb"
            ))
            self.mtl = mtl_wrapped.results_by_subject
        except Exception:
            self.mtl = None


    def evaluate(self):
        logger.info("TLEvaluator initialized.")
        rows = []
        for run_idx, subj_dict in self.tl_results.items():
            for subj, res in subj_dict.items():
                gt, pr = res["ground_truth"], res["predictions"]
                m = self.metrics.evaluate(gt, pr)
                row = {"run": run_idx, "subject": subj}
                row.update(m)
                rows.append(row)

                if run_idx == 0 and "confusion_matrix" in self.visuals.visualizations:
                    self.visuals.plot_confusion_matrix(
                        gt, pr,
                        filename=f"cm_tl_subject_{subj}.png"
                    )

        df_runs = pd.DataFrame(rows)
        out = self.config.evaluators.tl_output_dir
        df_runs.to_csv(os.path.join(out, "tl_subject_run_metrics.csv"), index=False)

        # subject‐level stats
        subj_stats = df_runs.groupby("subject").agg(["mean","std"])
        subj_stats.columns = [f"{met}_{st}" for met, st in subj_stats.columns]
        subj_stats = subj_stats.reset_index()
        subj_stats.to_csv(os.path.join(out, "tl_subject_stats.csv"), index=False)

        # pooled: all runs & subjects
        pooled = df_runs.drop(columns=["subject","run"]).agg(["mean","std"]).T
        pooled.columns = ["mean","std"]
        pooled = pooled.reset_index().rename(columns={"index":"metric"})
        pooled.to_csv(os.path.join(out, "tl_pooled_stats.csv"), index=False)

        outputs = {
            "tl_subject_run": df_runs,
            "tl_subject_stats": subj_stats,
            "tl_pooled_stats": pooled
        }

        # TL vs baseline
        if self.baseline is not None:
            cmp_df = self._compare(self.tl_results, self.baseline, "tl", "baseline")
            cmp_df.to_csv(os.path.join(out, "tl_vs_baseline.csv"), index=False)
            outputs["tl_vs_baseline"] = cmp_df

        # TL vs MTL vs baseline
        if self.baseline is not None and self.mtl is not None:
            all_rows = []
            for label, src in (("baseline", self.baseline),
                               ("tl", self.tl_results),
                               ("mtl", self.mtl)):
                if label == "tl":
                    for run_idx, subj_dict in src.items():
                        for subj, res in subj_dict.items():
                            m = self.metrics.evaluate(res["ground_truth"], res["predictions"])
                            row = {"model":label,"run":run_idx,"subject":subj}
                            row.update(m)
                            all_rows.append(row)
                else:
                    for subj, runs in src.items():
                        for i, res in enumerate(runs):
                            m = self.metrics.evaluate(res["ground_truth"], res["predictions"])
                            row = {"model":label,"run":i,"subject":subj}
                            row.update(m)
                            all_rows.append(row)

            df_all = pd.DataFrame(all_rows)
            df_all.to_csv(os.path.join(out, "all_model_comparison.csv"), index=False)
            try:
                plt.figure(figsize=(8,4))
                sns.boxplot(data=df_all, x="model", y="accuracy", palette="pastel")
                plt.title("Accuracy: Baseline vs TL vs MTL")
                plt.tight_layout()
                plt.savefig(os.path.join(out, "model_accuracy_boxplot.png"))
                plt.close()
            except Exception:
                pass
            outputs["all_model_comparison"] = df_all

        logger.info("TL evaluation complete.")
        return outputs

    def _compare(self, a_runs, b_runs, la, lb):
        rows = []
        def flatten(src, label):
            tmp = {}
            if label == "tl":
                for run_idx, subj_dict in src.items():
                    for subj, res in subj_dict.items():
                        tmp.setdefault(subj, []).append(res)
            else:
                tmp = src
            return tmp

        A = flatten(a_runs, la)
        B = flatten(b_runs, lb)

        for subj, runs_a in A.items():
            runs_b = B.get(subj, [])
            for i in range(min(len(runs_a), len(runs_b))):
                ra, rb = runs_a[i], runs_b[i]
                ma = self.metrics.evaluate(ra["ground_truth"], ra["predictions"])
                mb = self.metrics.evaluate(rb["ground_truth"], rb["predictions"])
                row = {"subject": subj, "run": i}
                for k in ma:
                    row[f"{la}_{k}"]   = ma[k]
                    row[f"{lb}_{k}"]   = mb[k]
                    row[f"delta_{k}"] = ma[k] - mb[k]
                rows.append(row)

        return pd.DataFrame(rows)
    
    """def evaluate_online(self, trainer: TLTrainer):
        import os, pickle, numpy as np, pandas as pd, matplotlib.pyplot as plt

        # 1) load online_data & cluster_wrapper
        with open(trainer.online_config.data_path, "rb") as f:
            online_data = pickle.load(f)
        cw        = trainer.cluster_wrapper
        k_calib   = trainer.online_config.k_calib
        dist_rows = []
        inc_rows  = []

        for subj, splits in online_data.items():
            Xall, yall = splits["train"].get_data(), splits["train"].events[:, -1]

            # --- Cluster distance diagnostics ---
            # reconstruct the exact 16-D rep for this subj:
            subj_repr = trainer._get_subject_repr(subj)    # shape (16,)
            # compute distances to each cluster centroid:
            centroids  = cw.model.cluster_centers_         # (n_clusters,16)
            dists      = np.linalg.norm(centroids - subj_repr[None, :], axis=1)
            assigned   = int(cw.model.predict(subj_repr[None, :])[0])
            dist_rows.append({
                "subject":          subj,
                "assigned_cluster": assigned,
                "cluster_distance": float(dists[assigned])
            })

            # --- Incremental calibration k=1..k_calib ---
            for k in range(1, k_calib + 1):
                Xc, yc = Xall[:k], yall[:k]
                Xt, yt = Xall[k:], yall[k:]

                if cw is not None and trainer.config.model.n_clusters_pretrained > 1:
                    # re-assign cluster based on the first k trials:
                    # we can average those trials in feature-space
                    # so we need the per-trial features; assume trainer.features[subj]['train']['combined']
                    raw_feats = trainer.features[subj].get("train", trainer.features[subj])
                    per_trial = raw_feats["combined"]
                    fvec_k    = per_trial[:k].mean(axis=0)
                    cid_k     = int(cw.model.predict(fvec_k[None, :])[0])
                    state_k   = trainer.calibrate_subject_from_cluster(
                        universal_state=trainer._pretrained or {},
                        cluster_id=cid_k,
                        subject_id=subj,
                        X_calib=Xc, y_calib=yc
                    )
                else:
                    state_k = trainer.calibrate_subject(
                        universal_state=trainer._pretrained or {},
                        subject_id=subj,
                        X_calib=Xc, y_calib=yc,
                        calib_epochs=trainer.online_config.calib_epochs,
                        calib_lr=trainer.online_config.calib_lr
                    )

                preds_k = trainer._predict_with_state(state_k, Xt, subj)
                m_k     = self.metrics.evaluate(yt, np.array(preds_k))
                m_k.update({"subject": subj, "k_calib": k})
                inc_rows.append(m_k)

        # --- Save distance + incremental CSVs ---
        df_dist = pd.DataFrame(dist_rows)
        df_inc  = pd.DataFrame(inc_rows)
        out_dir = self.config.evaluators.tl_output_dir
        os.makedirs(out_dir, exist_ok=True)
        df_dist.to_csv(os.path.join(out_dir, "online_cluster_distances.csv"), index=False)
        df_inc.to_csv(os.path.join(out_dir, "online_incremental.csv"), index=False)

        # --- Plot: Accuracy vs # Calibration Trials ---
        plt.figure()
        for subj, grp in df_inc.groupby("subject"):
            plt.plot(grp["k_calib"], grp["accuracy"], "-o", label=f"S{subj}")
        plt.xlabel("Calibration Trials")
        plt.ylabel("Accuracy")
        plt.title("Online TL: Accuracy vs # Calibration Trials")
        plt.legend(bbox_to_anchor=(1,1))
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "online_acc_vs_k.png"))
        plt.close()

        # --- Plot: Cluster Distance vs Final Accuracy ---
        final_acc = df_inc[df_inc["k_calib"] == k_calib][["subject","accuracy"]]
        df_merge  = df_dist.merge(final_acc, on="subject")
        plt.figure()
        plt.scatter(df_merge["cluster_distance"], df_merge["accuracy"])
        plt.xlabel("Cluster Distance")
        plt.ylabel("Final Accuracy")
        plt.title("Cluster Distance vs Accuracy")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "distance_vs_accuracy.png"))
        plt.close()

        # --- OPTIONAL: Overlay new subjects on original cluster scatter, colored by assigned cluster ---
        from sklearn.decomposition import PCA

        # 1) Prepare original subjects
        from sklearn.decomposition import PCA
        import seaborn as sns

        # 1) Prepare original subjects
        orig_ids    = list(trainer.cluster_wrapper.subject_representations.keys())
        orig_repr   = np.stack([ trainer._get_subject_repr(s) for s in orig_ids ], axis=0)
        orig_labels = np.array([ trainer.cluster_wrapper.get_cluster_for_subject(s) for s in orig_ids ])

        # 2) Fit PCA on originals and transform
        pca2 = PCA(n_components=2)
        proj_orig = pca2.fit_transform(orig_repr)

        plt.figure(figsize=(6,6))
        # plot originals (circles)
        for cid in np.unique(orig_labels):
            mask = orig_labels == cid
            plt.scatter(
                proj_orig[mask,0],
                proj_orig[mask,1],
                label=f"cluster {cid}",
                alpha=0.4,
                s=40,
                edgecolor="none",
                color=sns.color_palette("tab10")[cid]
            )

        # 3) Plot new subjects (stars) with plt.plot so legend uses a star
        for rec in dist_rows:
            sid  = rec["subject"]
            cid  = rec["assigned_cluster"]
            subj_repr = trainer._get_subject_repr(sid)[None,:]
            new_proj  = pca2.transform(subj_repr)
            plt.plot(
                new_proj[:,0],
                new_proj[:,1],
                marker="*",
                markersize=15,
                markeredgecolor="k",
                markerfacecolor=sns.color_palette("tab10")[cid],
                linestyle="",
                label=f"subject {sid} \n (cluster {cid})"
            )
        
        plt.title("Original Clusters + New Subjects")
        plt.xlabel("PCA 1")
        plt.ylabel("PCA 2")
        plt.legend(bbox_to_anchor=(1,1), fontsize="small", frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(
            self.config.evaluators.tl_output_dir,
            "online_overlay_new_subjects_colored.png"))
        plt.close()
        
    # 3) Now do the *recordings*‐based curve (you have 5 .fif sessions per subj)
        rec_rows = []
        for subj, splits in online_data.items():
            # assume splits["recordings"] is a list of Epochs objects (one per .fif)
            recs = splits.get("recordings", None)
            if recs is None:
                # fallback: if your data_path dict only has one big "train" block,
                # you’ll need to split that into chunks yourself.
                continue
 
            # for each possible num_recs = 1..len(recs)
            for num_recs in range(1, len(recs)+1):
                # 1) calibrate on first num_recs
                #    you’ll need a helper to collapse a list of MNE Epochs → (X,y)
                Xc, yc = self._epochs_list_to_Xy(recs[:num_recs])
                # 2) test on the *remaining* recs
                Xtest, ytest = self._epochs_list_to_Xy(recs[num_recs:])

                # clone the same logic you already have for cluster vs pooled
                if trainer.config.model.n_clusters_pretrained > 1 and trainer.cluster_wrapper:
                    # assign cluster once per subject
                    subj_repr = trainer._get_subject_repr(subj)[None, :]
                    cid = int(trainer.cluster_wrapper.model.predict(subj_repr)[0])
                    state_r = trainer.calibrate_subject_from_cluster(
                        universal_state=trainer._pretrained or {},
                        cluster_id=cid,
                        subject_id=subj,
                        X_calib=Xc, y_calib=yc
                    )
                else:
                    state_r = trainer.calibrate_subject(
                        universal_state=trainer._pretrained or {},
                        subject_id=subj,
                        X_calib=Xc, y_calib=yc,
                        calib_epochs=trainer.online_config.calib_epochs,
                        calib_lr=trainer.online_config.calib_lr
                    )

                preds_r = trainer._predict_with_state(state_r, Xtest, subj)
                m_r = self.metrics.evaluate(ytest, np.array(preds_r))
                m_r.update({
                    "subject":      subj,
                    "n_recordings": num_recs
                })
                rec_rows.append(m_r)

        # dump the recordings‐curve CSV and plot
        # Only proceed if we actually have any rows
        if len(rec_rows) > 0:
            df_rec = pd.DataFrame(rec_rows)
            # sanity check: ensure 'subject' is in the columns
            if "subject" not in df_rec.columns:
                raise RuntimeError("Internal error: recording‐curve DataFrame has no 'subject' column")
            df_rec.to_csv(
                os.path.join(out_dir, "online_incremental_by_recording.csv"),
                index=False
            )

            plt.figure()
            for subj, grp in df_rec.groupby("subject"):
                plt.plot(
                    grp["n_recordings"],
                    grp["accuracy"],
                    "-s",
                    label=f"S{subj}"
                )
            plt.xlabel("Number of .fif Recordings Used for Calibration")
            plt.ylabel("Accuracy on Remaining Recordings")
            plt.title("Online TL: Accuracy vs # Recordings")
            plt.legend(bbox_to_anchor=(1,1))
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "online_acc_vs_recordings.png"))
            plt.close()
        else:
            logger.warning("No recording‐based rows to plot; skipping online_acc_vs_recordings.png")
 
        logger.info("Online evaluation complete.")
        
    def _epochs_list_to_Xy(self, epochs_list):
        # assume TLSubjectDataset or similar wants X shape (n_trials, nch, win)
        Xs, ys = [], []
        for ep in epochs_list:
            Xs.append(ep.get_data())          # shape (n_trials_i, nch, win)
            ys.append(ep.events[:, -1])       # length n_trials_i
        X = np.concatenate(Xs, axis=0)
        y = np.concatenate(ys, axis=0)
        return X, y"""




"""WORKS"""
"""
class OnlineTLEvaluator:
    Evaluate online transfer-learning performance:
      - baseline (<transfer mode>) head accuracy on new subjects before calibration
      - cluster distance diagnostics
      - incremental calibration curves vs. k trials
      - delta vs distance scatter and summary
      - post-calibration confusion matrices
      - PCA overlay of new subjects on original clusters
    def __init__(self, trainer, config):
        self.trainer = trainer
        self.config     = config
        self.mode    = trainer.mode  # e.g. 'universal'

        # Load online data exactly as TLTrainer does
        data_path = trainer.online_config.data_path
        with open(data_path, 'rb') as f:
            self.online_data = pickle.load(f)

        # Prepare metrics evaluator
        n_out = self.config.transfer.model.n_outputs
        mconfig = {
            'metrics':  self.config.evaluators.quantitative.metrics,
            'n_outputs': n_out
        }
        self.metrics = MetricsEvaluator(mconfig)

        # Prepare visual evaluator
        vconfig = {
            'visualizations':   self.config.evaluators.qualitative.visualizations,
            'pca_n_components': self.config.evaluators.qualitative.pca_n_components,
            'tsne':             self.config.evaluators.qualitative.tsne,
            'output_dir':       self.config.evaluators.tl_output_dir,
            'labels':           list(range(n_out))
        }
        self.visuals = VisualEvaluator(vconfig)

        # Ensure output directory exists
        self.out_dir = self.config.evaluators.tl_output_dir
        os.makedirs(self.out_dir, exist_ok=True)

    def evaluate(self):
        Run all online evaluations and save results.
        # 1) baseline performance
        df_base = self._baseline_online()
        # 2) cluster distance diagnostics
        df_dist = self._cluster_distance()
        # 3) incremental calibration vs trials
        df_inc  = self._incremental_by_trials()
        # 4) delta vs distance scatter and summary file
        self._plot_delta_vs_distance(df_base, df_dist, df_inc)
        # 5) confusion matrices after final calibration
        self._plot_confusion_after_calib()
        # 6) PCA overlay of clusters
        self._plot_cluster_overlay()
        logger.info('Online evaluation complete.')

    def _baseline_online(self):
        Evaluate pretrained <mode> head on each unseen subject before calibration.
        col_name = f'online_{self.mode}_accuracy'
        rows = []
        for subj, splits in self.online_data.items():
            X, y = splits['train'].get_data(), splits['train'].events[:, -1]
            preds = self.trainer._predict_with_state(
                self.trainer._pretrained or {}, X, head_id=0
            )
            m = self.metrics.evaluate(y, np.array(preds))
            rows.append({'subject': subj, col_name: m.get('accuracy', np.nan)})
            # Per-subject confusion matrix
            if 'confusion_matrix' in self.metrics.metrics:
                self.visuals.plot_confusion_matrix(
                    y, np.array(preds),
                    filename=f'cm_online_{self.mode}_subject_{subj}.png'
                )
        df = pd.DataFrame(rows)
        df.to_csv(
            os.path.join(self.out_dir, f'online_{self.mode}.csv'),
            index=False
        )
        return df

    def _cluster_distance(self):
        Compute and save distance of each new subject to its assigned cluster.
        cw = self.trainer.cluster_wrapper
        rows = []
        for subj in self.online_data:
            rep = self.trainer._get_subject_repr(subj)
            centroids = cw.model.cluster_centers_
            dists = np.linalg.norm(centroids - rep[None, :], axis=1)
            cid = int(cw.model.predict(rep[None, :])[0])
            rows.append({'subject': subj, 'assigned_cluster': cid, 'cluster_distance': float(dists[cid])})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.out_dir, 'online_cluster_distances.csv'), index=False)
        self._dist_rows = rows
        return df

    def _incremental_by_trials(self):
        Fine-tune on 1..k_calib trials and evaluate on remaining, save curve.
        k_max = self.config.transfer.online.k_calib
        inc_rows = []
        for subj, splits in self.online_data.items():
            Xall, yall = splits['train'].get_data(), splits['train'].events[:, -1]
            for k in range(1, k_max + 1):
                Xc, yc = Xall[:k], yall[:k]
                Xt, yt = Xall[k:], yall[k:]
                # calibration logic
                if self.trainer.cluster_wrapper and self.config.transfer.model.n_clusters_pretrained > 1:
                    rep = self.trainer._get_subject_repr(subj)
                    cid = int(self.trainer.cluster_wrapper.model.predict(rep[None, :])[0])
                    state = self.trainer.calibrate_subject_from_cluster(
                        universal_state=self.trainer._pretrained or {},
                        cluster_id=cid,
                        subject_id=subj,
                        X_calib=Xc, y_calib=yc
                    )
                else:
                    state = self.trainer.calibrate_subject(
                        universal_state=self.trainer._pretrained or {},
                        subject_id=subj,
                        X_calib=Xc, y_calib=yc,
                        calib_epochs=self.config.transfer.online.calib_epochs,
                        calib_lr=self.config.transfer.online.calib_lr
                    )
                preds = self.trainer._predict_with_state(state, Xt, subj)
                m = self.metrics.evaluate(yt, np.array(preds))
                m.update({'subject': subj, 'k_calib': k})
                inc_rows.append(m)
        df = pd.DataFrame(inc_rows)
        df.to_csv(os.path.join(self.out_dir, 'online_incremental.csv'), index=False)
        # Plot accuracy vs k
        import matplotlib.pyplot as plt
        plt.figure()
        for subj, grp in df.groupby('subject'):
            plt.plot(grp['k_calib'], grp['accuracy'], '-o', label=f'S{subj}')
        plt.xlabel('Calibration Trials')
        plt.ylabel('Accuracy')
        plt.title(f'Online TL ({self.mode}): Accuracy vs # Calibration Trials')
        plt.legend(bbox_to_anchor=(1,1))
        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, f'online_acc_vs_k_{self.mode}.png'))
        plt.close()
        return df

    def _plot_delta_vs_distance(self, df_base, df_dist, df_inc):
        Plot delta accuracy vs cluster distance and save summary.
        k_max = self.config.transfer.online.k_calib
        df_final = df_inc[df_inc['k_calib'] == k_max][['subject', 'accuracy']]
        df_final = df_final.rename(columns={'accuracy': 'acc_after_calib'})
        df_merge = df_base.merge(df_final, on='subject').merge(df_dist, on='subject')
        df_merge['accuracy_delta'] = df_merge['acc_after_calib'] - df_merge[f'online_{self.mode}_accuracy']
        df_merge.to_csv(os.path.join(self.out_dir, 'online_subject_summary.csv'), index=False)
        import matplotlib.pyplot as plt
        plt.figure()
        plt.scatter(df_merge['cluster_distance'], df_merge['accuracy_delta'])
        plt.xlabel('Cluster Distance')
        plt.ylabel('Delta Accuracy')
        plt.title(f'ΔAccuracy vs Distance ({self.mode})')
        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, f'online_delta_vs_distance_{self.mode}.png'))
        plt.close()
        if 'delta_by_cluster' in self.visuals.visualizations:
            self.visuals.plot_delta_by_cluster(
                df_merge, cluster_assignments=dict(zip(df_merge.subject, df_merge.assigned_cluster))
            )

    def _plot_confusion_after_calib(self):
        Plot confusion matrix after final calibration for each subject.
        k_max = self.config.transfer.online.k_calib
        for subj, splits in self.online_data.items():
            Xall, yall = splits['train'].get_data(), splits['train'].events[:, -1]
            Xc, yc = Xall[:k_max], yall[:k_max]
            Xt, yt = Xall[k_max:], yall[k_max:]
            if self.trainer.cluster_wrapper and self.config.transfer.model.n_clusters_pretrained > 1:
                rep = self.trainer._get_subject_repr(subj)
                cid = int(self.trainer.cluster_wrapper.model.predict(rep[None, :])[0])
                state = self.trainer.calibrate_subject_from_cluster(
                    universal_state=self.trainer._pretrained or {},
                    cluster_id=cid,
                    subject_id=subj,
                    X_calib=Xc, y_calib=yc
                )
            else:
                state = self.trainer.calibrate_subject(
                    universal_state=self.trainer._pretrained or {},
                    subject_id=subj,
                    X_calib=Xc, y_calib=yc,
                    calib_epochs=self.config.transfer.online.calib_epochs,
                    calib_lr=self.config.transfer.online.calib_lr
                )
            preds = self.trainer._predict_with_state(state, Xt, subj)
            if 'confusion_matrix' in self.metrics.metrics:
                self.visuals.plot_confusion_matrix(
                    yt, np.array(preds),
                    filename=f'cm_online_{self.mode}_after_{k_max}_subject_{subj}.png'
                )

    def _plot_cluster_overlay(self):
        Overlay new subjects on original cluster PCA scatter.
        orig_ids    = list(self.trainer.cluster_wrapper.subject_representations.keys())
        orig_repr   = np.stack([self.trainer._get_subject_repr(s) for s in orig_ids], axis=0)
        orig_labels = np.array([
            self.trainer.cluster_wrapper.get_cluster_for_subject(s) for s in orig_ids
        ])
        from sklearn.decomposition import PCA
        import seaborn as sns
        pca2 = PCA(n_components=2)
        proj_orig = pca2.fit_transform(orig_repr)
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6,6))
        for cid in np.unique(orig_labels):
            mask = orig_labels == cid
            plt.scatter(
                proj_orig[mask,0], proj_orig[mask,1],
                label=f'cluster {cid}', alpha=0.4, s=40,
                edgecolor='none', color=sns.color_palette('tab10')[cid]
            )
        for rec in self._dist_rows:
            sid = rec['subject']
            cid = rec['assigned_cluster']
            subj_repr = self.trainer._get_subject_repr(sid)[None, :]
            new_proj = pca2.transform(subj_repr)
            plt.plot(
                new_proj[:,0], new_proj[:,1], marker='*', markersize=15,
                markeredgecolor='k', markerfacecolor=sns.color_palette('tab10')[cid],
                linestyle='', label=f'S{sid} (cluster {cid})'
            )
        plt.title('Original Clusters + New Subjects')
        plt.xlabel('PCA 1')
        plt.ylabel('PCA 2')
        plt.legend(bbox_to_anchor=(1,1), fontsize='small', frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, f'online_overlay_{self.mode}.png'))
        plt.close()
"""


class OnlineTLEvaluator:
    """
    Evaluate online transfer-learning performance:
      1) baseline (<mode>) head accuracy on the unseen subject
      2) cluster-distance diagnostics
      3) incremental calibration curves vs. k trials
      4) Δ accuracy vs. cluster-distance scatter & summary CSV
      5) confusion matrices post-calibration
      6) PCA overlay of new vs. original clusters
      7) cluster-mate comparison (violin + new-subject points)
      8) similarity vs. offline cluster-mate accuracy scatter
    """
    def __init__(self, trainer, config, results=None):
        self.config     = config
        self.experiment = config.experiment
        self.mode    = config.mode
        self.trainer = trainer
        self.results = results or {}
        self.inferencer = TLInferencer(trainer)

        # Load online data
        self.online_data = load_preprocessed_data(self.config.mode.preprocessed_file)
            
        # Metrics & visuals
        n_out = self.mode.model.n_outputs
        self.metrics = MetricsEvaluator({
            'metrics':   self.config.experiment.evaluators.quantitative.metrics,
            'n_outputs': n_out
        })
        self.visuals = VisualEvaluator({
            'visualizations':   self.config.experiment.evaluators.qualitative.visualizations,
            'pca_n_components': self.config.experiment.evaluators.qualitative.pca_n_components,
            'tsne':             self.config.experiment.evaluators.qualitative.tsne,
            'output_dir':       self.config.experiment.evaluators.tl_output_dir,
            'labels':           list(range(n_out))
        })

        # Output dir
        self.out_dir = self.config.experiment.evaluators.tl_output_dir
        os.makedirs(self.out_dir, exist_ok=True)
    
    def _get_universal_state(self):
        """Return a state dict for the universal model, if available.

        Priority:
          1) self.trainer.universal_offline (path) – legacy/offline
          2) self.trainer._pretrained         – already loaded weights
        """
        # legacy path (offline runs)
        if hasattr(self.trainer, "universal_offline") and self.trainer.universal_offline:
            path = self.trainer.universal_offline
            if isinstance(path, str) and os.path.exists(path):
                return torch.load(path, map_location="cpu")

        # online fallback: use the already-loaded universal weights
        if getattr(self.trainer, "_pretrained", None):
            return self.trainer._pretrained

        # nothing available
        return None

    def evaluate(self):
        """Run all online evaluations and save results."""
        # 1) baseline performance
        df_base = self._baseline_online()
        # 2) cluster distance diagnostics
        df_dist = self._cluster_distance()
        # 3) incremental calibration vs trials
        df_inc  = self._incremental_by_trials()
        # 4) delta vs distance scatter and summary file
        self._plot_delta_vs_distance(df_base, df_dist, df_inc)
        # 5) confusion matrices after final calibration
        self._plot_confusion_after_calib()
        # 6) PCA overlay of clusters
        self._plot_cluster_overlay()
        # 7) cluster‐mate comparison (pass df_dist as well!)
        self._plot_cluster_comparison(df_base, df_inc, df_dist)
        # 8) similarity vs. accuracy scatter
        self._plot_similarity_vs_accuracy(df_inc)
        logger.info('Online evaluation complete.')


    def _baseline_online(self):
        """
        Write BOTH no-calibration baselines:
        - universal head-0 → universal_online_accuracy
        - zero-shot via online cluster assignment → zero_shot_cluster_accuracy
        Also store assigned_cluster and cluster_distance (if available).
        """
        col_uni = 'universal_online_accuracy'
        col_zs  = 'zero_shot_cluster_accuracy'
        rows = []

        for subj, splits in self.online_data.items():
            X, y = splits['train'].get_data(), splits['train'].events[:, -1]

            # universal head-0
            preds_uni = self.inferencer.predict_universal(self.trainer._pretrained or {}, X, subject_id=subj)
            m_uni = self.metrics.evaluate(y, np.array(preds_uni))

            # zero-shot cluster (if we can assign)
            cid = dist = None
            preds_zs = None
            if (self.trainer.cluster_wrapper is not None and
                self.config.transfer.model.n_clusters_pretrained > 1):
                try:
                    # prefer eval-day evidence if your online_data has it; fall back to X
                    cid, dist = assign_cluster_online(subj, unlabeled_epochs=X, prefer_eval=True)
                    preds_zs = self.inferencer.predict_with_state(self.trainer._pretrained or {}, X, head_id=cid)
                    m_zs = self.metrics.evaluate(y, np.array(preds_zs))
                    acc_zs = m_zs['accuracy']
                except Exception as e:
                    logger.warning(f"[In-session] zero-shot cluster baseline failed for {subj}: {e}")
                    acc_zs = np.nan
            else:
                acc_zs = np.nan

            rows.append({
                'subject': subj,
                col_uni: m_uni['accuracy'],
                col_zs:  acc_zs,
                'assigned_cluster': (None if cid is None else int(cid)),
                'cluster_distance': (None if dist is None else float(dist)),
            })

            if 'confusion_matrix' in self.metrics.metrics:
                self.visuals.plot_confusion_matrix(
                    y, np.array(preds_uni),
                    filename=f'cm_online_universal_subject_{subj}.png'
                )
                if preds_zs is not None:
                    self.visuals.plot_confusion_matrix(
                        y, np.array(preds_zs),
                        filename=f'cm_online_zero_shot_subject_{subj}.png'
                    )

        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.out_dir, f'online_baselines.csv'), index=False)
        return df



    def _cluster_distance(self):
        """
        Compute cluster id and distance for EVERY online subject.
        Prefer the online assignment path (eval-day unlabeled if present),
        and fall back to wrapper geometry. Always return 'subject',
        'assigned_cluster', and 'cluster_distance'.
        """
        import numpy as np
        import pandas as pd

        rows = []
        for subj, splits in self.online_data.items():
            subj_str = str(subj)

            # Try to get some unlabeled epochs (prefer eval-day)
            Xu = None
            try:
                if isinstance(splits, dict):
                    if "day2" in splits and "unlabeled" in splits["day2"]:
                        Xu = splits["day2"]["unlabeled"].get_data()
                    elif "train" in splits:
                        Xu = splits["train"].get_data()
            except Exception:
                Xu = None

            cid, dist = None, None
            # Preferred: online assignment (consistent features/mask/scaler/pca)
            try:
                cid, dist = assign_cluster_online(subj_str, unlabeled_epochs=Xu, prefer_eval=True)
            except Exception:
                # Fallback: use stored subject representation + KMeans geometry
                try:
                    rep = self.trainer._get_subject_repr(subj_str)
                    km  = self.trainer.cluster_wrapper.model
                    cid = int(km.predict(rep[None, :])[0])
                    if hasattr(km, "transform"):
                        dist = float(np.min(km.transform(rep[None, :])[0]))
                    else:
                        d = np.linalg.norm(km.cluster_centers_ - rep[None, :], axis=1)
                        dist = float(d[cid])
                except Exception as e:
                    logger.warning(f"[In-session] distance/cluster failed for {subj_str}: {e}")

            rows.append({
                "subject":          subj_str,
                "assigned_cluster": (None if cid  is None else int(cid)),
                "cluster_distance": (None if dist is None else float(dist)),
            })

        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.out_dir, "online_cluster_distances.csv"), index=False)
        self._dist_rows = rows
        # quick lookup map for robust merging later
        self._dist_map = {r["subject"]: r.get("cluster_distance") for r in rows}
        return df



    def _incremental_by_trials(self):
        """
        Few-shot curves for BOTH inits per subject:
        - approach='cluster' (init from assigned cluster head)
        - approach='pooled'  (init from universal head-0)
        Returns a long-form DataFrame with an 'approach' column.
        """
        k_max = int(self.config.transfer.online.k_calib)
        rows  = []

        for subj, splits in self.online_data.items():
            Xall, yall = splits['train'].get_data(), splits['train'].events[:, -1]

            # try to assign a cluster once per subject (used by the 'cluster' approach)
            cid = None
            if (self.trainer.cluster_wrapper is not None and
                self.config.transfer.model.n_clusters_pretrained > 1):
                try:
                    cid, _ = assign_cluster_online(subj, unlabeled_epochs=Xall, prefer_eval=True)
                    cid = int(cid)
                except Exception as e:
                    logger.warning(f"[In-session] could not assign cluster for {subj}: {e}")
                    cid = None

            for k in range(1, k_max + 1):
                Xc, yc = Xall[:k], yall[:k]
                Xt, yt = Xall[k:], yall[k:]

                # --- cluster-init few-shot (if we have a cluster id) ---
                if cid is not None:
                    state_c = self.trainer.calibrate_subject_from_cluster(
                        universal_state=self.trainer._pretrained or {},
                        cluster_id=cid,
                        subject_id=subj,
                        X_calib=Xc, y_calib=yc
                    )
                    preds_c = self.inferencer.predict_with_state(state_c, Xt, subject_id=subj)
                    mc = self.metrics.evaluate(yt, np.array(preds_c))
                    mc.update({'subject': subj, 'k_calib': k, 'approach': 'cluster'})
                    rows.append(mc)

                # --- pooled-init few-shot (always available) ---
                state_p = self.trainer.calibrate_subject(
                    universal_state=self.trainer._pretrained or {},
                    subject_id=subj,
                    X_calib=Xc, y_calib=yc,
                    calib_epochs=self.config.transfer.online.calib_epochs,
                    calib_lr=self.config.transfer.online.calib_lr
                )
                preds_p = self.inferencer.predict_subject(state_p, Xt, subject_id=subj)
                mp = self.metrics.evaluate(yt, np.array(preds_p))
                mp.update({'subject': subj, 'k_calib': k, 'approach': 'pooled'})
                rows.append(mp)

        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.out_dir, 'online_incremental_both.csv'), index=False)

        # quick plot: accuracy vs k (both approaches)
        import matplotlib.pyplot as plt
        for subj, gsub in df.groupby('subject'):
            plt.figure()
            for app, g in gsub.groupby('approach'):
                plt.plot(g['k_calib'], g['accuracy'], '-o', label=app)
            plt.xlabel('Calibration Trials'); plt.ylabel('Accuracy')
            plt.title(f'Online TL ({self.mode}): Accuracy vs # Calibration Trials — {subj}')
            plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(self.out_dir, f'online_acc_vs_k_{self.mode}_{subj}.png'))
            plt.close()

        return df



    def _plot_delta_vs_distance(self, df_base, df_dist, df_inc):
        import pandas as pd
        import matplotlib.pyplot as plt

        # normalize subject dtype
        for df in (df_base, df_inc, df_dist):
            if df is not None and "subject" in getattr(df, "columns", []):
                df["subject"] = df["subject"].astype(str)

        # ensure distances exist
        need_dist = (
            df_dist is None
            or "cluster_distance" not in getattr(df_dist, "columns", [])
            or df_dist.empty
            or not set(df_base["subject"]).issubset(set(df_dist["subject"]))
        )
        if need_dist:
            df_dist = self._cluster_distance()

        # pick final-k rows per approach
        k = int(self.config.transfer.online.k_calib)
        finals = (
            df_inc.loc[df_inc.k_calib == k, ["subject", "accuracy", "approach"]]
                .rename(columns={"accuracy": "acc_after"})
        )

        # merge baselines + distances
        base = df_base.merge(df_dist[["subject", "cluster_distance"]], on="subject", how="left")

        # split per approach and compute correct deltas
        pooled = finals[finals.approach == "pooled"].merge(base, on="subject", how="left")
        if "universal_online_accuracy" in pooled.columns:
            pooled["accuracy_delta"] = pooled["acc_after"] - pooled["universal_online_accuracy"]
        else:
            pooled["accuracy_delta"] = pd.NA

        cluster = finals[finals.approach == "cluster"].merge(base, on="subject", how="left")
        if "zero_shot_cluster_accuracy" in cluster.columns:
            cluster["accuracy_delta"] = cluster["acc_after"] - cluster["zero_shot_cluster_accuracy"]
        else:
            cluster["accuracy_delta"] = pd.NA

        # save combined summary
        out = pd.concat([pooled.assign(approach="pooled"),
                        cluster.assign(approach="cluster")], ignore_index=True)
        out.to_csv(os.path.join(self.out_dir, "online_subject_summary.csv"), index=False)

        # if distances missing, skip plot
        if "cluster_distance" not in out.columns or out["cluster_distance"].isna().all():
            logger.warning("[In-session] cluster_distance unavailable after merge; skipping Δ vs Distance plot.")
            return

        # plot both approaches
        plt.figure()
        g_p = out[out.approach == "pooled"].dropna(subset=["accuracy_delta", "cluster_distance"])
        g_c = out[out.approach == "cluster"].dropna(subset=["accuracy_delta", "cluster_distance"])
        if not g_p.empty:
            plt.scatter(g_p["cluster_distance"], g_p["accuracy_delta"], alpha=0.8, label="pooled → Δ vs universal")
        if not g_c.empty:
            plt.scatter(g_c["cluster_distance"], g_c["accuracy_delta"], alpha=0.8, marker="^", label="cluster → Δ vs zero-shot")

        plt.xlabel("Cluster Distance")
        plt.ylabel("Δ Accuracy")
        plt.title(f"ΔAccuracy vs Distance ({self.mode})")
        if (not g_p.empty) or (not g_c.empty):
            plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, f"online_delta_vs_distance_{self.mode}.png"))
        plt.close()





    def _plot_confusion_after_calib(self):
        k = self.config.transfer.online.k_calib
        for subj, splits in self.online_data.items():
            Xall, yall = splits['train'].get_data(), splits['train'].events[:,-1]
            Xc,yc = Xall[:k], yall[:k]; Xt,yt = Xall[k:], yall[k:]
            if self.trainer.cluster_wrapper and self.config.transfer.model.n_clusters_pretrained>1:
                rep = self.trainer._get_subject_repr(subj)
                cid = int(self.trainer.cluster_wrapper.model.predict(rep[None,:])[0])
                state = self.trainer.calibrate_subject_from_cluster(
                    universal_state=self.trainer._pretrained or {},
                    cluster_id=cid, subject_id=subj, X_calib=Xc, y_calib=yc
                )
            else:
                state = self.trainer.calibrate_subject(
                    universal_state=self.trainer._pretrained or {},
                    subject_id=subj, X_calib=Xc, y_calib=yc,
                    calib_epochs=self.config.transfer.online.calib_epochs,
                    calib_lr=self.config.transfer.online.calib_lr
                )
            preds = self.inferencer.predict_with_state(state, Xt, subject_id=subj)
            if 'confusion_matrix' in self.metrics.metrics:
                self.visuals.plot_confusion_matrix(
                    yt, np.array(preds),
                    filename=f'cm_online_{self.mode}_after_{k}_subject_{subj}.png'
                )

    def _plot_cluster_overlay(self):
        from sklearn.decomposition import PCA
        import seaborn as sns, matplotlib.pyplot as plt

        # original (offline) subjects
        orig_ids  = list(self.trainer.cluster_wrapper.subject_representations)
        orig_repr = np.stack([self.trainer._get_subject_repr(s) for s in orig_ids], axis=0)
        orig_lbls = np.array([self.trainer.cluster_wrapper.get_cluster_for_subject(s) for s in orig_ids])

        pca2 = PCA(n_components=2)
        proj = pca2.fit_transform(orig_repr)

        plt.figure(figsize=(6,6))
        for cid in np.unique(orig_lbls):
            mask = orig_lbls == cid
            plt.scatter(proj[mask,0], proj[mask,1], label=f'cluster {cid}', alpha=0.4, s=40, edgecolor='none',
                        color=sns.color_palette('tab10')[cid])

        # new subjects: compute representation via the same online pathway used for assignment
        for rec in self._dist_rows:
            sid = rec['subject']
            Xunl = self.online_data[sid]['train'].get_data()
            # build rep in KMeans space: featurizer → (mask) → scaler → (pca) → mean
            if sid in getattr(self.trainer, "online_features", {}):
                rep = self.trainer._repr_from_precomputed_features(sid, prefer_eval=True)
            else:
                rep = self.trainer._compute_subject_repr_from_epochs(Xunl)
            nr = pca2.transform(rep[None, :])
            cid = int(rec['assigned_cluster'])
            plt.plot(nr[:,0], nr[:,1], '*', markersize=15, markeredgecolor='k',
                    markerfacecolor=sns.color_palette('tab10')[cid], label=f'S{sid} (cluster {cid})')

        plt.title('Original Clusters + New Subjects')
        plt.xlabel('PCA 1'); plt.ylabel('PCA 2')
        plt.legend(bbox_to_anchor=(1,1), fontsize='small', frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, f'online_overlay_{self.mode}.png'))
        plt.close()


    def _plot_cluster_comparison(self, df_base, df_inc, df_dist):
        import matplotlib.pyplot as plt
        import seaborn as sns
        from collections import defaultdict

        univ_state = self._get_universal_state()
        if univ_state is None:
            logger.warning("[In-session] No universal state available; skipping cluster-mate comparison.")
            return

        # Evaluate all original (training) subjects with universal/cluster heads
        off = self.trainer._evaluate_with_state(univ_state)
        accs = {
            subj: self.metrics.evaluate(r['ground_truth'], r['predictions'])['accuracy']
            for subj, r in off.items()
        }

        cm = self.trainer.cluster_wrapper
        cluster_accs = defaultdict(list)
        for subj, acc in accs.items():
            cluster_accs[cm.get_cluster_for_subject(subj)].append(acc)

        # Handle every online subject (avoid picking only the first)
        for new_subj in df_base['subject'].unique():
            new_cid = int(df_dist.loc[df_dist.subject == new_subj, 'assigned_cluster'].iloc[0])

            # Baseline (universal) accuracy for THIS subject routed to its cluster head
            splits = self.online_data[new_subj]
            Xb, yb = splits['train'].get_data(), splits['train'].events[:, -1]
            base_preds = self.inferencer.predict_with_state(univ_state, Xb, head_id=new_cid)
            uni_acc = self.metrics.evaluate(yb, np.array(base_preds))['accuracy']

            # Calibrated accuracy at k_max
            k_max = self.config.transfer.online.k_calib
            cal_acc = float(
                df_inc[(df_inc.subject == new_subj) & (df_inc.k_calib == k_max)]['accuracy'].iloc[0]
            )

            mates = cluster_accs.get(new_cid, [])
            if not mates:
                logger.warning(f"[In-session] No cluster-mate accuracies for cluster {new_cid}; skipping.")
                continue

            plt.figure(figsize=(5,4))
            sns.violinplot(data=[mates], inner='quart')
            plt.scatter([-0.1], [uni_acc], s=100, color='blue', marker='o', label='new universal')
            plt.scatter([+0.1], [cal_acc], s=100, color='red',  marker='*', label='new calibrated')
            plt.xticks([], [])
            plt.ylabel('Accuracy')
            plt.title(f'Cluster {new_cid} mates (n={len(mates)}) vs S{new_subj}')
            plt.legend()
            plt.tight_layout()
            out = os.path.join(self.out_dir, f'online_cluster_{new_cid}_S{new_subj}_comparison.png')
            plt.savefig(out); plt.close()

    def _plot_similarity_vs_accuracy(self, df_inc):
        univ_state = self._get_universal_state()
        if univ_state is None:
            logger.warning("[In-session] No universal state available; skipping similarity vs. accuracy plot.")
            return

        off = self.trainer._evaluate_with_state(univ_state)

        # new subject → build representation in the SAME space as KMeans
        new_subj = str(df_inc["subject"].iloc[0])
        try:
            if new_subj in getattr(self.trainer, "online_features", {}):
                rep_new = repr_from_precomputed_features(new_subj, prefer_eval=True)
            else:
                # prefer eval-day unlabeled if present; else train
                splits = self.online_data[new_subj]
                Xu = None
                if isinstance(splits, dict):
                    if "day2" in splits and "unlabeled" in splits["day2"]:
                        Xu = splits["day2"]["unlabeled"].get_data()
                    elif "train" in splits:
                        Xu = splits["train"].get_data()
                rep_new = compute_subject_repr_from_epochs(Xu)
        except Exception as e:
            logger.warning(f"[In-session] Could not form online representation for {new_subj}: {e}")
            return

        rows = []
        for s, r in off.items():
            acc  = self.metrics.evaluate(r['ground_truth'], r['predictions'])['accuracy']
            rep_s = self.trainer.cluster_wrapper.subject_representations[s]
            dist = float(np.linalg.norm(rep_s - rep_new))
            rows.append({'subject': s, 'distance_to_new': dist, 'accuracy': float(acc)})
        df = pd.DataFrame(rows)

        new_cal = df_inc[df_inc.k_calib == self.config.transfer.online.k_calib].iloc[0].accuracy

        import matplotlib.pyplot as plt
        plt.figure(figsize=(6,4))
        plt.scatter(df.distance_to_new, df.accuracy, alpha=0.5, label='cluster mates')
        plt.scatter(0, new_cal, s=120, marker='*', label='new calibrated')
        plt.xlabel('Distance to New Subject'); plt.ylabel('Offline Accuracy')
        plt.title('Similarity vs. Accuracy')
        plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir,'online_similarity_vs_accuracy.png'))
        plt.close()
