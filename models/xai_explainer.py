"""
Unified Explainable AI (XAI) Wrapper and SHAP Pipeline for RA-SAFE.

Connects SHAP KernelExplainer directly to the trained RA-SAFE checkpoint,
ModalityReliabilityEstimator, and SelectiveClassifier temperature scaler
without duplicating the architecture or altering trained weights.

Why KernelExplainer:
  RA-SAFE combines (1) a non-differentiable NumPy ModalityReliabilityEstimator
  computing Q_c and Q_p, (2) custom Keras 3 layers (ReliabilityAdaptiveFusionGate,
  SqueezeExcite), and (3) post-hoc temperature scaling calibration on logits.
  KernelExplainer explains the exact end-to-end calibrated probability function
  (N, 32) -> (N, 5) accurately without forcing incompatible gradient graphs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import tensorflow as tf
from sklearn.model_selection import train_test_split

from models.ra_safe_model import CYBER_DIM, PHYS_DIM, ReliabilityAdaptiveFusionGate, SqueezeExcite
from models.reliability_estimator import ModalityReliabilityEstimator
from models.selective_classifier import SelectiveClassifier
from scripts.attack_labels import ATTACK_CLASS_NAMES, ATTACK_DISPLAY_NAMES, NUM_ATTACK_CLASSES
from utils.xai_utils import (
    ALL_FEATURE_NAMES,
    CYBER_DIM as XAI_CYBER_DIM,
    FEATURE_MODALITIES,
    PHYS_DIM as XAI_PHYS_DIM,
    TOTAL_DIM,
    build_feature_contribution_table,
    explain_selective_decision,
    format_explainable_alert_text,
    normalize_shap_array,
    summarize_modality_shap,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"


def load_ra_safe_components(
    checkpoint_dir: Path | str = CHECKPOINT_DIR,
) -> tuple[tf.keras.Model, ModalityReliabilityEstimator, SelectiveClassifier]:
    """Load the trained RA-SAFE Keras model, reliability estimator, and selective classifier."""
    ckpt = Path(checkpoint_dir)
    model_path = ckpt / "ra_safe_model.keras"
    rel_path = ckpt / "reliability_estimator.json"
    cls_path = ckpt / "selective_classifier.json"

    if not model_path.exists():
        raise FileNotFoundError(f"RA-SAFE checkpoint not found: {model_path}")
    if not rel_path.exists():
        raise FileNotFoundError(f"Reliability estimator not found: {rel_path}")
    if not cls_path.exists():
        raise FileNotFoundError(f"Selective classifier not found: {cls_path}")

    custom_objs = {
        "ReliabilityAdaptiveFusionGate": ReliabilityAdaptiveFusionGate,
        "SqueezeExcite": SqueezeExcite,
    }
    model = tf.keras.models.load_model(model_path, custom_objects=custom_objs)
    estimator = ModalityReliabilityEstimator.load(rel_path)
    classifier = SelectiveClassifier.load(cls_path)
    return model, estimator, classifier


def sample_training_background(
    x_all: np.ndarray,
    y_all: np.ndarray | None = None,
    background_size: int = 50,
    random_state: int = 42,
) -> np.ndarray:
    """
    Sample a representative SHAP background dataset strictly from the training split.

    Reproduces the exact 70/30 split index used in training/train_ra_safe.py so zero
    validation/test samples or test labels leak into the SHAP background.
    """
    x_arr = np.asarray(x_all, dtype=np.float32)
    if y_all is not None:
        x_train, _, _, _ = train_test_split(
            x_arr, np.asarray(y_all), test_size=0.30, random_state=42, stratify=y_all
        )
    else:
        x_train, _ = train_test_split(x_arr, test_size=0.30, random_state=42)

    n_bg = min(int(background_size), len(x_train))
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(x_train), size=n_bg, replace=False)
    return np.asarray(x_train[idx], dtype=np.float32)


class RASafeXAIExplainer:
    """
    Unified SHAP explainer and prediction diagnostic wrapper for RA-SAFE.

    Preserves the exact 32-feature order (21 Cyber + 11 Physical), quality estimator,
    trained weights, temperature scaling, and selective thresholds.
    """

    def __init__(
        self,
        model: tf.keras.Model,
        estimator: ModalityReliabilityEstimator,
        classifier: SelectiveClassifier,
        background_data: np.ndarray,
        inference_batch_size: int = 512,
    ) -> None:
        self.model = model
        self.estimator = estimator
        self.classifier = classifier
        self.inference_batch_size = int(inference_batch_size)
        self.class_names: list[str] = [ATTACK_CLASS_NAMES[i] for i in range(NUM_ATTACK_CLASSES)]

        bg = np.asarray(background_data, dtype=np.float32)
        if bg.ndim != 2 or bg.shape[1] != TOTAL_DIM:
            raise ValueError(f"Expected background shape (N, {TOTAL_DIM}), got {bg.shape}.")
        self.background_data = bg

        self.explainer = shap.KernelExplainer(self.predict_proba, self.background_data)
        self.expected_value = np.asarray(self.explainer.expected_value, dtype=np.float64).reshape(-1)
        if len(self.expected_value) != NUM_ATTACK_CLASSES:
            raise ValueError(
                f"Expected {NUM_ATTACK_CLASSES} base values from KernelExplainer, got {self.expected_value.shape}."
            )

    @classmethod
    def from_checkpoints(
        cls,
        background_data: np.ndarray,
        checkpoint_dir: Path | str = CHECKPOINT_DIR,
        inference_batch_size: int = 512,
    ) -> "RASafeXAIExplainer":
        model, estimator, classifier = load_ra_safe_components(checkpoint_dir)
        return cls(
            model=model,
            estimator=estimator,
            classifier=classifier,
            background_data=background_data,
            inference_batch_size=inference_batch_size,
        )

    def _forward_batch(self, x_32: np.ndarray) -> dict[str, np.ndarray]:
        """Run exact inference-mode forward pass through estimator and trained RA-SAFE model."""
        x = np.asarray(x_32, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != TOTAL_DIM:
            raise ValueError(f"Expected input shape (N, {TOTAL_DIM}), got {x.shape}.")

        n = len(x)
        bs = self.inference_batch_size

        probs_list, weights_list, r_list, u_list = [], [], [], []
        c_aux_list, p_aux_list, logits_list = [], [], []
        qc_list, qp_list = [], []

        for start in range(0, n, bs):
            chunk = x[start : start + bs]
            xc = chunk[:, :CYBER_DIM]
            xp = chunk[:, CYBER_DIM : CYBER_DIM + PHYS_DIM]

            qc, qp = self.estimator.estimate(xc, xp)
            xc_t = tf.convert_to_tensor(xc.reshape(-1, CYBER_DIM, 1), dtype=tf.float32)
            xp_t = tf.convert_to_tensor(xp.reshape(-1, PHYS_DIM, 1), dtype=tf.float32)
            qc_t = tf.convert_to_tensor(qc, dtype=tf.float32)
            qp_t = tf.convert_to_tensor(qp, dtype=tf.float32)

            out = self.model([xc_t, xp_t, qc_t, qp_t], training=False)
            probs_list.append(out[0].numpy())
            weights_list.append(out[1].numpy())
            r_list.append(out[2].numpy())
            u_list.append(out[3].numpy())
            c_aux_list.append(out[4].numpy())
            p_aux_list.append(out[5].numpy())
            logits_list.append(out[6].numpy())
            qc_list.append(qc)
            qp_list.append(qp)

        logits = np.vstack(logits_list)
        cal_probs = self.classifier.calibrate_probs(logits)

        return {
            "raw_probs": np.vstack(probs_list),
            "cal_probs": cal_probs,
            "weights": np.vstack(weights_list),
            "reliabilities": np.vstack(r_list),
            "uncertainties": np.vstack(u_list),
            "cyber_aux": np.vstack(c_aux_list),
            "phys_aux": np.vstack(p_aux_list),
            "logits": logits,
            "q_cyber": np.vstack(qc_list),
            "q_phys": np.vstack(qp_list),
        }

    def predict_proba(self, x_32: np.ndarray) -> np.ndarray:
        """
        SHAP-compatible prediction wrapper accepting (N, 32) and returning (N, 5)
        temperature-calibrated class probabilities in canonical class order.
        """
        batch_out = self._forward_batch(x_32)
        return np.asarray(batch_out["cal_probs"], dtype=np.float64)

    def inspect_sample(self, x_row_32: np.ndarray) -> dict[str, Any]:
        """Return full RA-SAFE inference, reliability, fusion, and selective decision diagnostics."""
        x_row = np.asarray(x_row_32, dtype=np.float32).reshape(1, TOTAL_DIM)
        out = self._forward_batch(x_row)

        weights = out["weights"][0]
        r_pair = out["reliabilities"][0]
        u_pair = out["uncertainties"][0]
        logits = out["logits"][0]

        decision_info = self.classifier.predict_sample(
            logits=logits,
            r_c=float(r_pair[0]),
            r_p=float(r_pair[1]),
            w_c=float(weights[0]),
            w_p=float(weights[1]),
            class_names=self.class_names,
        )
        decision_expl = explain_selective_decision(
            decision_info=decision_info,
            conf_threshold=self.classifier.conf_threshold,
            rel_threshold=self.classifier.rel_threshold,
        )

        return {
            "x_row": x_row[0],
            "q_c": float(out["q_cyber"][0, 0]),
            "q_p": float(out["q_phys"][0, 0]),
            "u_c": float(u_pair[0]),
            "u_p": float(u_pair[1]),
            "r_c": float(r_pair[0]),
            "r_p": float(r_pair[1]),
            "w_c": float(weights[0]),
            "w_p": float(weights[1]),
            "raw_probs": out["raw_probs"][0],
            "cal_probs": out["cal_probs"][0],
            "cyber_aux_probs": out["cyber_aux"][0],
            "phys_aux_probs": out["phys_aux"][0],
            "logits": logits,
            "decision_info": decision_info,
            "decision_expl": decision_expl,
        }

    def explain_instance(
        self,
        x_row_32: np.ndarray,
        target_class_id: int | None = None,
        nsamples: int = 128,
    ) -> dict[str, Any]:
        """
        Compute local SHAP attributions for one sample across all 5 classes,
        returning structured tables for all 32, Cyber (21), and Physical (11) features.
        """
        x_row = np.asarray(x_row_32, dtype=np.float32).reshape(1, TOTAL_DIM)
        diag = self.inspect_sample(x_row)

        if target_class_id is None:
            target_class_id = int(diag["decision_info"]["raw_predicted_class_id"])
        if not (0 <= int(target_class_id) < NUM_ATTACK_CLASSES):
            raise ValueError(f"target_class_id must be in 0..{NUM_ATTACK_CLASSES - 1}, got {target_class_id}")

        raw_sv = self.explainer.shap_values(x_row, nsamples=int(nsamples), silent=True)
        shap_arr = normalize_shap_array(raw_sv, n_classes=NUM_ATTACK_CLASSES)  # (1, 32, 5)

        return self.build_instance_views(diag=diag, shap_all_classes=shap_arr[0], target_class_id=int(target_class_id))

    def build_instance_views(
        self,
        diag: dict[str, Any],
        shap_all_classes: np.ndarray,
        target_class_id: int,
    ) -> dict[str, Any]:
        """Slice precomputed (32, 5) local SHAP array for any target class without recomputing SHAP."""
        shap_vec = np.asarray(shap_all_classes[:, int(target_class_id)], dtype=np.float64)
        base_val = float(self.expected_value[int(target_class_id)])
        x_vals = diag["x_row"]

        contrib_all = build_feature_contribution_table(shap_vec, x_vals, modality_filter=None)
        contrib_cyber = build_feature_contribution_table(shap_vec, x_vals, modality_filter="Cyber")
        contrib_phys = build_feature_contribution_table(shap_vec, x_vals, modality_filter="Physical")
        modality_summary = summarize_modality_shap(shap_vec)

        alert_text = format_explainable_alert_text(
            decision_info=diag["decision_info"],
            decision_expl=diag["decision_expl"],
            contrib_df=contrib_all,
            explained_class_id=int(target_class_id),
            top_k=5,
        )

        return {
            "diagnostics": diag,
            "target_class_id": int(target_class_id),
            "target_class_name": ATTACK_DISPLAY_NAMES[int(target_class_id)],
            "shap_all_classes": shap_all_classes,  # (32, 5)
            "shap_vec": shap_vec,                  # (32,)
            "base_value": base_val,
            "expected_values": self.expected_value,
            "contrib_all": contrib_all,
            "contrib_cyber": contrib_cyber,
            "contrib_phys": contrib_phys,
            "modality_summary": modality_summary,
            "alert_text": alert_text,
        }

    def explain_global(
        self,
        x_samples_32: np.ndarray,
        nsamples: int = 100,
    ) -> dict[str, Any]:
        """
        Compute global SHAP explanations over a batch of samples (M, 32), returning:
          - shap_tensor: (M, 32, 5)
          - overall_ranking: Top 32 features across all classes (mean |SHAP|)
          - cyber_ranking: 21 Cyber features ranked by mean |SHAP|
          - phys_ranking: 11 Physical features ranked by mean |SHAP|
          - classwise_importance: (32, 5) mean |SHAP| matrix per attack class
        """
        x_batch = np.asarray(x_samples_32, dtype=np.float32)
        if x_batch.ndim != 2 or x_batch.shape[1] != TOTAL_DIM:
            raise ValueError(f"Expected batch shape (M, {TOTAL_DIM}), got {x_batch.shape}.")

        raw_sv = self.explainer.shap_values(x_batch, nsamples=int(nsamples), silent=True)
        shap_tensor = normalize_shap_array(raw_sv, n_classes=NUM_ATTACK_CLASSES)  # (M, 32, 5)

        # Mean |SHAP| per feature and class: (32, 5)
        mean_abs_per_class = np.mean(np.abs(shap_tensor), axis=0)
        # Overall importance: mean |SHAP| averaged across all classes
        mean_abs_overall = np.mean(mean_abs_per_class, axis=1)

        overall_rows = []
        for idx, (fname, mod, score) in enumerate(zip(ALL_FEATURE_NAMES, FEATURE_MODALITIES, mean_abs_overall)):
            row: dict[str, Any] = {
                "feature_index": idx,
                "feature_name": fname,
                "modality": mod,
                "mean_abs_shap": float(score),
            }
            for cid in range(NUM_ATTACK_CLASSES):
                row[ATTACK_DISPLAY_NAMES[cid]] = float(mean_abs_per_class[idx, cid])
            overall_rows.append(row)

        overall_df = pd.DataFrame(overall_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        cyber_df = overall_df[overall_df["modality"] == "Cyber"].reset_index(drop=True)
        phys_df = overall_df[overall_df["modality"] == "Physical"].reset_index(drop=True)

        classwise_cols = [ATTACK_DISPLAY_NAMES[cid] for cid in range(NUM_ATTACK_CLASSES)]
        classwise_df = overall_df.set_index("feature_name")[classwise_cols]

        return {
            "x_samples": x_batch,
            "shap_tensor": shap_tensor,
            "expected_values": self.expected_value,
            "overall_ranking": overall_df,
            "top_10": overall_df.head(10).reset_index(drop=True),
            "cyber_ranking": cyber_df,
            "phys_ranking": phys_df,
            "classwise_importance": classwise_df,
        }
