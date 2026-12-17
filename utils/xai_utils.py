"""
Utility helpers for RA-SAFE Explainable AI (XAI).

Provides:
  - Canonical 32-feature mapping (21 Cyber + 11 Physical) matching the trained dataset.
  - Safe normalization of multi-class SHAP outputs into (N, 32, 5) arrays.
  - Local/global feature attribution tables and cyber vs physical modality breakdowns.
  - Accept/Abstain 4-case selective decision explanation matching SelectiveClassifier.
  - Dynamic human-readable explainable alert formatting.
  - Matplotlib visualization helpers for SHAP and RA-SAFE reliability diagnostics.
"""
from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from scripts.attack_labels import ATTACK_CLASS_NAMES, ATTACK_DISPLAY_NAMES, NUM_ATTACK_CLASSES
from scripts.prepare_dataset import ALL_FEATURE_COLS, CYBER_COLS, PHYSICAL_COLS

CYBER_FEATURE_NAMES: list[str] = list(CYBER_COLS)
PHYSICAL_FEATURE_NAMES: list[str] = list(PHYSICAL_COLS)
ALL_FEATURE_NAMES: list[str] = list(ALL_FEATURE_COLS)
CYBER_DIM: int = len(CYBER_FEATURE_NAMES)
PHYS_DIM: int = len(PHYSICAL_FEATURE_NAMES)
TOTAL_DIM: int = len(ALL_FEATURE_NAMES)

FEATURE_MODALITIES: list[str] = ["Cyber"] * CYBER_DIM + ["Physical"] * PHYS_DIM


def normalize_shap_array(raw_shap_values: Any, n_classes: int = NUM_ATTACK_CLASSES) -> np.ndarray:
    """
    Normalize SHAP output across SHAP versions into a unified 3D array (N, F, C).

    Handles:
      - numpy ndarray of shape (N, F, C) (SHAP >= 0.45 KernelExplainer multi-class)
      - list of C ndarrays each of shape (N, F) (legacy SHAP format)
      - numpy ndarray of shape (F, C) for single-instance squeeze edge cases
    """
    if isinstance(raw_shap_values, list):
        arr = np.stack([np.asarray(v, dtype=np.float64) for v in raw_shap_values], axis=-1)
    else:
        arr = np.asarray(raw_shap_values, dtype=np.float64)

    if arr.ndim == 2:
        # Either (N, F) single-output or (F, C) single-sample
        if arr.shape[1] == n_classes and arr.shape[0] == TOTAL_DIM:
            arr = arr[np.newaxis, :, :]
        else:
            arr = arr[:, :, np.newaxis]
    elif arr.ndim != 3:
        raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")

    if arr.shape[1] != TOTAL_DIM or arr.shape[2] != n_classes:
        raise ValueError(
            f"Expected SHAP shape (N, {TOTAL_DIM}, {n_classes}), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("SHAP output contains NaN or Inf values.")
    return arr


def build_feature_contribution_table(
    shap_vec: np.ndarray,
    feature_values: np.ndarray,
    modality_filter: str | None = None,
) -> pd.DataFrame:
    """
    Create a sorted contribution DataFrame for a single prediction and target class.

    Args:
        shap_vec: (32,) SHAP values for one sample and one class.
        feature_values: (32,) standardized model input values for the sample.
        modality_filter: None, "Cyber", or "Physical".
    """
    shap_1d = np.asarray(shap_vec, dtype=np.float64).reshape(-1)
    val_1d = np.asarray(feature_values, dtype=np.float64).reshape(-1)
    if len(shap_1d) != TOTAL_DIM or len(val_1d) != TOTAL_DIM:
        raise ValueError(f"Expected {TOTAL_DIM} features, got {len(shap_1d)} and {len(val_1d)}.")

    rows = []
    for idx, (name, mod, val, sv) in enumerate(zip(ALL_FEATURE_NAMES, FEATURE_MODALITIES, val_1d, shap_1d)):
        if modality_filter and mod.lower() != modality_filter.lower():
            continue
        if sv > 1e-9:
            direction = "Towards class (+)"
        elif sv < -1e-9:
            direction = "Away from class (-)"
        else:
            direction = "Neutral (0)"

        rows.append(
            {
                "feature_index": idx,
                "feature_name": name,
                "modality": mod,
                "feature_value": float(val),
                "shap_value": float(sv),
                "abs_shap_value": float(abs(sv)),
                "direction": direction,
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("abs_shap_value", ascending=False).reset_index(drop=True)
    return df


def summarize_modality_shap(shap_vec: np.ndarray) -> dict[str, float]:
    """
    Aggregate SHAP feature attributions separately across the 21 Cyber and 11 Physical features.

    Note: These quantify marginal feature attribution magnitudes assigned by SHAP
    and are strictly distinct from RA-SAFE's learned gate weights (w_c, w_p).
    """
    sv = np.asarray(shap_vec, dtype=np.float64).reshape(-1)
    cyber_sv = sv[:CYBER_DIM]
    phys_sv = sv[CYBER_DIM:]

    cyber_abs = float(np.sum(np.abs(cyber_sv)))
    phys_abs = float(np.sum(np.abs(phys_sv)))
    total_abs = cyber_abs + phys_abs

    cyber_share = float(cyber_abs / total_abs) if total_abs > 1e-12 else 0.5
    phys_share = float(phys_abs / total_abs) if total_abs > 1e-12 else 0.5

    return {
        "cyber_abs_sum": cyber_abs,
        "phys_abs_sum": phys_abs,
        "total_abs_sum": total_abs,
        "cyber_net_sum": float(np.sum(cyber_sv)),
        "phys_net_sum": float(np.sum(phys_sv)),
        "cyber_pos_sum": float(np.sum(cyber_sv[cyber_sv > 0])),
        "cyber_neg_sum": float(np.sum(cyber_sv[cyber_sv < 0])),
        "phys_pos_sum": float(np.sum(phys_sv[phys_sv > 0])),
        "phys_neg_sum": float(np.sum(phys_sv[phys_sv < 0])),
        "cyber_shap_share": cyber_share,
        "phys_shap_share": phys_share,
    }


def explain_selective_decision(
    decision_info: dict[str, Any],
    conf_threshold: float,
    rel_threshold: float,
) -> dict[str, Any]:
    """
    Produce structured 4-case decision-level explanation matching SelectiveClassifier.predict_sample.

    Condition in SelectiveClassifier:
      Accept iff (confidence >= conf_threshold) AND (max(R_c, R_p) >= rel_threshold)
    """
    confidence = float(decision_info["confidence"])
    r_c = float(decision_info["cyber_reliability"])
    r_p = float(decision_info["phys_reliability"])
    max_rel = max(r_c, r_p)

    conf_passed = confidence >= conf_threshold
    rel_passed = max_rel >= rel_threshold
    accepted = conf_passed and rel_passed

    raw_class_id = int(decision_info["raw_predicted_class_id"])
    raw_class_display = ATTACK_DISPLAY_NAMES.get(raw_class_id, str(decision_info["raw_predicted_class_name"]))

    if accepted:
        case_id = 1
        case_title = "Case 1: Accepted — All Safety Thresholds Met"
        reason = (
            f"Calibrated confidence ({confidence:.1%}) meets the threshold ({conf_threshold:.1%}), "
            f"and branch reliability max(R_c={r_c:.2f}, R_p={r_p:.2f}) = {max_rel:.2f} "
            f"meets the reliability threshold ({rel_threshold:.2f}). "
            f"Prediction confirmed as {raw_class_display}."
        )
    elif (not conf_passed) and rel_passed:
        case_id = 2
        case_title = "Case 2: Abstained — Low Calibrated Confidence"
        reason = (
            f"Reliability passed (max(R_c={r_c:.2f}, R_p={r_p:.2f}) = {max_rel:.2f} >= {rel_threshold:.2f}), "
            f"but calibrated confidence ({confidence:.1%}) is below the threshold ({conf_threshold:.1%}). "
            f"Top tentative class was {raw_class_display}, but evidence is too ambiguous for automated action."
        )
    elif conf_passed and (not rel_passed):
        case_id = 3
        case_title = "Case 3: Abstained — Low Modality Reliability"
        reason = (
            f"Calibrated confidence ({confidence:.1%}) reached {conf_threshold:.1%}, "
            f"but both modality reliability scores failed (R_c={r_c:.2f}, R_p={r_p:.2f}; "
            f"max={max_rel:.2f} < {rel_threshold:.2f}). Softmax confidence cannot be trusted when "
            f"both cyber and physical inputs are degraded."
        )
    else:
        case_id = 4
        case_title = "Case 4: Abstained — Confidence & Reliability Failed"
        reason = (
            f"Both selective conditions failed: calibrated confidence ({confidence:.1%} < {conf_threshold:.1%}) "
            f"AND max branch reliability (max(R_c={r_c:.2f}, R_p={r_p:.2f}) = {max_rel:.2f} < {rel_threshold:.2f}). "
            f"Human operator verification is mandatory."
        )

    return {
        "case_id": case_id,
        "case_title": case_title,
        "accepted": accepted,
        "decision": "ACCEPTED" if accepted else "ABSTAINED - Human Review Required",
        "conf_passed": conf_passed,
        "rel_passed": rel_passed,
        "confidence": confidence,
        "conf_threshold": float(conf_threshold),
        "r_c": r_c,
        "r_p": r_p,
        "max_rel": max_rel,
        "rel_threshold": float(rel_threshold),
        "reason": reason,
        "operator_recommendation": str(decision_info["operator_recommendation"]),
    }


def format_explainable_alert_text(
    decision_info: dict[str, Any],
    decision_expl: dict[str, Any],
    contrib_df: pd.DataFrame,
    explained_class_id: int,
    top_k: int = 5,
) -> str:
    """
    Generate a dynamic, human-readable explanation report grounded strictly in
    actual RA-SAFE inference values and SHAP attributions.
    """
    pred_id = int(decision_info["raw_predicted_class_id"])
    pred_name = ATTACK_DISPLAY_NAMES.get(pred_id, decision_info["raw_predicted_class_name"]).upper()
    explained_name = ATTACK_DISPLAY_NAMES.get(
        explained_class_id, ATTACK_CLASS_NAMES.get(explained_class_id, str(explained_class_id))
    )

    is_accepted = decision_expl["accepted"]
    header_pred = pred_name if is_accepted else f"UNCERTAIN (TENTATIVE: {pred_name})"

    lines = [
        f"PREDICTION: {header_pred}",
        f"EXPLAINED CLASS: {explained_name}",
        f"MODEL CONFIDENCE (CALIBRATED): {decision_info['confidence']:.1%}",
        f"CYBER RELIABILITY (R_c): {decision_info['cyber_reliability']:.2f}",
        f"PHYSICAL RELIABILITY (R_p): {decision_info['phys_reliability']:.2f}",
        "",
        f"IMPORTANT CONTRIBUTING FEATURES (Top {top_k} by |SHAP| for {explained_name}):",
    ]

    for idx, row in contrib_df.head(top_k).iterrows():
        sign_word = "positive contribution (+)" if row["shap_value"] >= 0 else "negative contribution (-)"
        lines.append(
            f"{idx + 1}. {row['feature_name']} [{row['modality']}] = {row['feature_value']:.3f} "
            f"-> {sign_word}: {row['shap_value']:+.4f}"
        )

    lines.extend(
        [
            "",
            "FUSION (Learned Adaptive Gate Weights):",
            f"Cyber branch weight (w_c): {decision_info['cyber_weight']:.1%}",
            f"Physical branch weight (w_p): {decision_info['phys_weight']:.1%}",
            "",
            f"DECISION: {decision_expl['decision']}",
            "",
            "EXPLANATION:",
            decision_expl["reason"],
            (
                "SHAP attributions reflect each feature's marginal contribution to the RA-SAFE "
                "calibrated class probability relative to the training background baseline (not causal proof)."
            ),
            f"RECOMMENDED OPERATOR ACTION: {decision_expl['operator_recommendation']}",
        ]
    )
    return "\n".join(lines)


def _make_explanation_obj(
    shap_values: np.ndarray,
    base_value: float | np.ndarray,
    data: np.ndarray,
    feature_names: list[str] | None = None,
) -> shap.Explanation:
    return shap.Explanation(
        values=shap_values,
        base_values=base_value,
        data=data,
        feature_names=feature_names or ALL_FEATURE_NAMES,
    )


def plot_shap_waterfall(
    shap_vec: np.ndarray,
    base_value: float,
    feature_values: np.ndarray,
    class_label: str,
    max_display: int = 12,
) -> plt.Figure:
    """Create a SHAP waterfall plot for a single sample and selected class."""
    exp = _make_explanation_obj(shap_vec, float(base_value), feature_values, ALL_FEATURE_NAMES)
    fig = plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    plt.title(f"SHAP Waterfall Plot — Target: {class_label}", fontsize=11, pad=12)
    plt.tight_layout()
    return plt.gcf()


def plot_shap_force_matplotlib(
    shap_vec: np.ndarray,
    base_value: float,
    feature_values: np.ndarray,
    class_label: str,
) -> plt.Figure:
    """Create a static Matplotlib SHAP force plot for a single sample."""
    rounded_vals = np.round(np.asarray(feature_values, dtype=np.float64), 3)
    shap.force_plot(
        float(base_value),
        np.asarray(shap_vec, dtype=np.float64),
        rounded_vals,
        feature_names=ALL_FEATURE_NAMES,
        matplotlib=True,
        show=False,
    )
    fig = plt.gcf()
    fig.set_size_inches(11, 3.2)
    plt.title(f"SHAP Force Plot — Target: {class_label}", fontsize=11, pad=18)
    plt.tight_layout()
    return fig


def render_shap_force_html(
    shap_vec: np.ndarray,
    base_value: float,
    feature_values: np.ndarray,
) -> str | None:
    """Build interactive JS SHAP force plot HTML wrapped with shap.getjs()."""
    try:
        rounded_vals = np.round(np.asarray(feature_values, dtype=np.float64), 3)
        fp = shap.force_plot(
            float(base_value),
            np.asarray(shap_vec, dtype=np.float64),
            rounded_vals,
            feature_names=ALL_FEATURE_NAMES,
            matplotlib=False,
        )
        return f"<head>{shap.getjs()}</head><body>{fp.html()}</body>"
    except Exception:
        return None


def plot_local_shap_bar(
    contrib_df: pd.DataFrame,
    title: str,
    top_n: int = 12,
) -> plt.Figure:
    """Plot signed horizontal SHAP bar chart for local cyber, physical, or combined view."""
    sub = contrib_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, max(3.6, 0.36 * len(sub) + 1.0)))
    colors = ["#d62728" if v >= 0 else "#1f77b4" for v in sub["shap_value"]]
    labels = [f"{r['feature_name']} ({r['modality'][0]})" for _, r in sub.iterrows()]
    ax.barh(labels, sub["shap_value"], color=colors, edgecolor="none", alpha=0.9)
    ax.axvline(0.0, color="#333333", linewidth=1.0)
    ax.set_xlabel("SHAP Contribution to Class Probability")
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    fig.tight_layout()
    return fig


def plot_shap_summary_or_beeswarm(
    shap_matrix: np.ndarray,
    base_value: float,
    x_data: np.ndarray,
    class_label: str,
    plot_type: str = "beeswarm",
    max_display: int = 15,
) -> plt.Figure:
    """Create a SHAP beeswarm or global bar plot for multiple samples (N, 32)."""
    base_vec = np.repeat(float(base_value), len(x_data))
    exp = _make_explanation_obj(shap_matrix, base_vec, x_data, ALL_FEATURE_NAMES)
    fig = plt.figure(figsize=(9.5, 5.8))
    if plot_type == "bar":
        shap.plots.bar(exp, max_display=max_display, show=False)
        plt.title(f"Global Feature Importance (Mean |SHAP|) — {class_label}", fontsize=11)
    else:
        shap.plots.beeswarm(exp, max_display=max_display, show=False)
        plt.title(f"SHAP Summary (Beeswarm) Plot — {class_label}", fontsize=11)
    plt.tight_layout()
    return plt.gcf()


def plot_modality_comparison(
    shap_summary: dict[str, float],
    w_c: float,
    w_p: float,
) -> plt.Figure:
    """
    Side-by-side comparison of SHAP modality attribution share vs RA-SAFE gate weights.
    Clearly labels their separate meanings so they are never conflated.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    labels = ["Cyber (21 feat)", "Physical (11 feat)"]
    shap_pcts = [shap_summary["cyber_shap_share"] * 100.0, shap_summary["phys_shap_share"] * 100.0]
    bars1 = ax1.bar(labels, shap_pcts, color=["#2ca02c", "#ff7f0e"], width=0.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Share of Total |SHAP| (%)")
    ax1.set_title("SHAP Modality Attribution Share\n(Feature-Level Contribution)", fontsize=10.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, val in zip(bars1, shap_pcts):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", fontweight="bold")

    gate_pcts = [float(w_c) * 100.0, float(w_p) * 100.0]
    bars2 = ax2.bar(labels, gate_pcts, color=["#1f77b4", "#9467bd"], width=0.5)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Gate Weight (%)")
    ax2.set_title("RA-SAFE Gate Fusion Weights\n(Learned Branch Mixing Weight)", fontsize=10.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    for bar, val in zip(bars2, gate_pcts):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", fontweight="bold")

    fig.tight_layout()
    return fig


def plot_reliability_decomposition(
    q_c: float,
    q_p: float,
    u_c: float,
    u_p: float,
    r_c: float,
    r_p: float,
    w_c: float,
    w_p: float,
    rel_threshold: float,
) -> plt.Figure:
    """Visualize Q, U, R = Q*(1-U), and fusion weights w for Cyber and Physical modalities."""
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    metrics = ["Input Quality (Q)", "Branch Uncertainty (U)", "Branch Reliability (R)", "Fusion Weight (w)"]
    cyber_vals = [q_c, u_c, r_c, w_c]
    phys_vals = [q_p, u_p, r_p, w_p]

    x = np.arange(len(metrics))
    width = 0.34
    b1 = ax.bar(x - width / 2, cyber_vals, width, label="Cyber Branch (21)", color="#1f77b4")
    b2 = ax.bar(x + width / 2, phys_vals, width, label="Physical Branch (11)", color="#ff7f0e")

    ax.axhline(
        rel_threshold,
        color="#d62728",
        linestyle="--",
        linewidth=1.3,
        label=f"Reliability Threshold (tau_rel={rel_threshold:.2f})",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score / Weight [0, 1]")
    ax.set_title("RA-SAFE Modality Diagnostics: R = Q × (1 - U) and Adaptive Gate Weights", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.5)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", fontsize=8.5)

    fig.tight_layout()
    return fig
